"""8xH200 resource orchestration and deterministic CPU scheduling simulation.

This module plans candidate training topologies (two disjoint 4-GPU lanes and
one 8-GPU lane), explicit GPU-UUID leases, lane port groups, DAG dependencies,
shared-asset single production, bounded queues/cancellation/orphan ownership
and site-probe/short-benchmark selection.  It does not inspect real GPUs, does
not hard-code H200 UUIDs/capacity/throughput and performs no model/GPU work.
"""
from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, write

GLOBAL_BATCH = 32
SUPPORTED_TRAIN_WIDTHS = (4, 8)
LAYOUT_CANDIDATES = (
    {"name": "two_x4", "lane_widths": [4, 4], "description": "two disjoint 4-GPU lanes"},
    {"name": "one_x8", "lane_widths": [8], "description": "single 8-GPU lane"},
)
SITE_PROBE_REQUIRED = (
    "gpus", "nvlink_or_nvswitch", "p2p_matrix", "driver_version",
    "cuda_version", "torch_version", "vllm_version", "fsdp_available",
    "cpu_cores", "host_memory_bytes", "storage_type", "storage_read_write_bandwidth",
)
GPU_PROBE_REQUIRED = ("uuid", "name", "memory_total_mb", "memory_free_mb")


class OrchestrationError(ValueError):
    """Invalid topology, lease, memory, or site evidence."""


def geometry(lane_gpu_count, *, micro_batch_size=1, global_batch_size=GLOBAL_BATCH,
             tensor_parallel_size=1, tp_validated=False):
    """Return batch geometry keeping global 32 invariant.

    DP world = lane_gpu_count / tensor_parallel_size.  A formal lane must keep
    micro * accumulation * dp_world == global_batch_size.  TP>1 is rejected
    unless explicitly proven/validated by the site short test.
    """
    if type(lane_gpu_count) is not int or lane_gpu_count not in SUPPORTED_TRAIN_WIDTHS:
        raise OrchestrationError("Training lane width must be 4 or 8 in the formal path")
    if type(tensor_parallel_size) is not int or tensor_parallel_size < 1:
        raise OrchestrationError("tensor_parallel_size must be positive int")
    if tensor_parallel_size != 1 and not tp_validated:
        raise OrchestrationError("TP>1 requires explicit site validation; never use unproven TP=3")
    if lane_gpu_count % tensor_parallel_size:
        raise OrchestrationError("lane width must be divisible by tensor_parallel_size")
    dp_world = lane_gpu_count // tensor_parallel_size
    if type(micro_batch_size) is not int or micro_batch_size < 1:
        raise OrchestrationError("micro_batch_size must be positive int")
    if type(global_batch_size) is not int or global_batch_size < 1:
        raise OrchestrationError("global_batch_size must be positive int")
    if global_batch_size % (dp_world * micro_batch_size):
        raise OrchestrationError("global batch cannot be preserved by micro/accum/dp geometry")
    accum = global_batch_size // (dp_world * micro_batch_size)
    return {
        "lane_gpu_count": lane_gpu_count, "tensor_parallel_size": tensor_parallel_size,
        "data_parallel_world": dp_world, "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": accum, "global_batch_size": global_batch_size,
        "fsdp": "none" if dp_world == 1 else "native_transformers_fsdp2",
        "invariant": "micro_batch_size*gradient_accumulation_steps*data_parallel_world==32",
    }


def layouts_for_available_gpus(total_gpus):
    if total_gpus != 8:
        raise OrchestrationError("The 8xH200 entry requires exactly 8 explicitly leased GPUs")
    return [
        {**cand, "lane_geometry": [geometry(w) for w in cand["lane_widths"]]}
        for cand in LAYOUT_CANDIDATES
    ]


def validate_site_probe(probe):
    """Validate explicit site evidence; never infer H200 memory/bandwidth."""
    if not isinstance(probe, dict):
        raise OrchestrationError("Site probe must be a JSON object")
    missing = [key for key in SITE_PROBE_REQUIRED if key not in probe or probe[key] in (None, "")]
    gpus = probe.get("gpus")
    if not isinstance(gpus, list) or len(gpus) != 8:
        missing.append("gpus[8]")
        gpus = []
    seen = set()
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            missing.append(f"gpus[{index}]")
            continue
        for key in GPU_PROBE_REQUIRED:
            if gpu.get(key) in (None, ""):
                missing.append(f"gpus[{index}].{key}")
        uuid = gpu.get("uuid")
        if not isinstance(uuid, str) or not uuid.startswith("GPU-") or "," in uuid:
            missing.append(f"gpus[{index}].uuid_format")
        elif uuid in seen:
            missing.append(f"gpus[{index}].duplicate_uuid")
        seen.add(uuid)
    if missing:
        raise OrchestrationError("Site probe is incomplete: " + ", ".join(sorted(set(missing))))
    return {
        "validated": True, "gpu_uuids": [g["uuid"] for g in gpus],
        "probe_hash": digest(probe), "memory_free_mb_by_uuid":
            {g["uuid"]: int(g["memory_free_mb"]) for g in gpus},
    }


def choose_layout(short_test_results, *, fallback_layout=None):
    """Choose from measured short tests only; no fabricated throughput."""
    if not short_test_results:
        return {"status": "pending_site_short_test", "selected": None,
                "fallback": fallback_layout}
    valid = []
    for row in short_test_results:
        if not isinstance(row, dict):
            raise OrchestrationError("Short test row must be object")
        if row.get("invariants_preserved") is not True:
            continue
        if row.get("oom") is True or row.get("peak_memory_ok") is not True:
            continue
        for key in ("layout", "tokens_per_second", "total_seconds", "peak_memory_mb"):
            if row.get(key) in (None, ""):
                raise OrchestrationError("Short test row missing measured field: " + key)
        valid.append(row)
    if not valid:
        return {"status": "no_valid_measured_layout_fallback", "selected": None,
                "fallback": fallback_layout,
                "rule": "only measured layouts with preserved invariants and memory fit are eligible"}
    winner = min(valid, key=lambda r: (float(r["total_seconds"]),
                                       -float(r["tokens_per_second"]),
                                       str(r["layout"])))
    return {
        "status": "selected_from_measured_short_test", "selected": winner["layout"],
        "measured": {k: winner[k] for k in ("layout", "tokens_per_second",
                                            "total_seconds", "peak_memory_mb")},
        "rule": "require invariants/memory fit; minimize total_seconds then maximize tokens_per_second",
        "fallback": fallback_layout,
    }


def fallback_after_oom(selected_layout, verified_layouts, *, error):
    """OOM may only fall back to an already verified topology, never alter recipe."""
    if not verified_layouts:
        raise OrchestrationError("No verified fallback topology; block instead of changing recipe")
    if selected_layout not in verified_layouts:
        raise OrchestrationError("Selected layout was never verified; cannot execute")
    candidates = [name for name in verified_layouts if name != selected_layout]
    if not candidates:
        raise OrchestrationError("No other verified topology for fallback; record OOM and block")
    return {"previous_layout": selected_layout, "fallback_layout": candidates[0],
            "reason": str(error), "recipe_changed": False,
            "algorithms_changed": False, "completed_jobs_rerun": False}


@dataclass
class Task:
    task_id: str
    stage: str
    kind: str  # cpu_asset | train | eval | summarize
    depends_on: list[str] = field(default_factory=list)
    branch_key: str | None = None
    gpus: int = 0
    shared_asset_key: str | None = None
    min_free_gb: float = 0.0
    duration: float = 1.0
    payload: dict[str, Any] = field(default_factory=dict)


class LeaseManager:
    """Explicit UUID leases; never uses global CUDA_VISIBLE_DEVICES mutation."""

    def __init__(self, available_uuids, *, memory_free_mb=None):
        if not isinstance(available_uuids, list) or len(set(available_uuids)) != len(available_uuids):
            raise OrchestrationError("Available GPU UUIDs must be unique explicit list")
        self.available = list(available_uuids)
        self.free_mb = dict(memory_free_mb or {u: 10**9 for u in available_uuids})
        self.leases = {}  # task_id -> list[uuid]
        self.wait_queue = []

    def try_acquire(self, task, *, reserved_ports=()):
        need = int(task.gpus)
        if need == 0:
            return []
        free = sorted([u for u in self.available if u not in {
            x for vals in self.leases.values() for x in vals}
                       and self.free_mb.get(u, 0) >= task.min_free_gb * 1024],
                      key=lambda u: (-self.free_mb.get(u, 0), u))
        if len(free) < need:
            self.wait_queue.append({"task_id": task.task_id, "need_gpus": need,
                                    "min_free_gb": task.min_free_gb,
                                    "reason": "insufficient_free_gpus_or_memory"})
            return None
        chosen = free[:need]
        self.leases[task.task_id] = chosen
        return chosen

    def release(self, task_id):
        return self.leases.pop(task_id, [])


def plan_ports(layout_name, *, base_port=8100, stride=10, per_lane=4):
    if layout_name == "two_x4":
        return {f"lane{i}": list(range(base_port + i * stride,
                                        base_port + i * stride + per_lane))
                for i in range(2)}
    if layout_name == "one_x8":
        return {"lane0": list(range(base_port, base_port + per_lane))}
    raise OrchestrationError("Unknown layout: " + str(layout_name))


def build_task_graph(jobs, *, shared_assets=None, config=None):
    """Convert frozen formal jobs into a DAG; shared assets get one producer."""
    jobs = list(jobs or [])
    shared_assets = list(shared_assets or [])
    tasks = []
    producers = {}
    for asset in shared_assets:
        key = str(asset["key"])
        if key in producers:
            continue
        producer_id = "asset:" + key
        producers[key] = producer_id
        tasks.append(Task(task_id=producer_id, stage="cpu_asset", kind="cpu_asset",
                          gpus=int(asset.get("gpus", 0)), shared_asset_key=key,
                          duration=float(asset.get("duration", 1.0)),
                          payload={"asset_kind": asset.get("kind"),
                                   "producer_identity": asset.get("producer_identity")}))
    for job in jobs:
        job_id = str(job["job_id"])
        blockers = list(job.get("blockers") or [])
        status = job.get("status", "prepared")
        if blockers or status == "blocked":
            # Missing assets block only the affected branch; still expose a
            # blocked leaf so the matrix/queue records the isolation.
            tasks.append(Task(task_id="blocked:" + job_id, stage="blocked",
                              kind="blocked", payload={"blockers": blockers,
                                                       "dataset": job.get("dataset"),
                                                       "model": job.get("model"),
                                                       "method": job.get("method")}))
            continue
        reuse = job.get("reuse_status") in ("reuse_verified", "already_complete")
        deps = []
        for dep_key in list(job.get("shared_asset_keys") or []):
            if dep_key in producers:
                deps.append(producers[dep_key])
        branch = str(job.get("branch_key") or job_id)
        if not reuse:
            train_id = "train:" + job_id
            tasks.append(Task(task_id=train_id, stage="train", kind="train",
                              depends_on=sorted(set(deps)), branch_key=branch,
                              gpus=int(job.get("gpus", 4)),
                              min_free_gb=float(job.get("min_free_gb", 1.0)),
                              duration=float(job.get("estimated_duration", 4.0)),
                              payload={"model": job.get("model"),
                                       "dataset": job.get("dataset"),
                                       "method": job.get("method"),
                                       "consumption_order": job.get("consumption_order"),
                                       "global_batch_size": job.get("global_batch_size", GLOBAL_BATCH)}))
            eval_id = "eval:" + job_id
            tasks.append(Task(task_id=eval_id, stage="eval", kind="eval",
                              depends_on=[train_id], branch_key=branch,
                              gpus=int(job.get("eval_gpus", 0)),
                              min_free_gb=0.0, duration=float(job.get("eval_duration", 1.0)),
                              payload={"benchmarks": list(job.get("benchmarks") or [])}))
    tasks.append(Task(task_id="summarize", stage="summarize", kind="summarize",
                      depends_on=sorted(t.task_id for t in tasks if t.stage in ("train", "eval")),
                      payload={}))
    return tasks


def validate_consumption_order(jobs):
    """Training order is frozen per job and never changed by scheduling."""
    problems = []
    for job in jobs:
        order = job.get("consumption_order")
        if order is None:
            continue
        if not isinstance(order, list) or len(set(order)) != len(order):
            problems.append({"job_id": job.get("job_id"),
                             "reason": "duplicate_or_invalid_consumption_order"})
        expected = job.get("expected_order")
        if expected is not None and list(order) != list(expected):
            problems.append({"job_id": job.get("job_id"),
                             "reason": "consumption_order_changed"})
    return problems


def simulate(tasks, *, gpu_uuids, layout="two_x4", memory_free_mb=None,
             cancel_task_ids=(), owned_processes=None, max_wall=500.0,
             branch_max_parallel=1):
    """Deterministic discrete-time CPU simulation of scheduling/leases/queue."""
    widths = dict(LAYOUT_CANDIDATES_BY_NAME := {c["name"]: c["lane_widths"] for c in LAYOUT_CANDIDATES})
    if layout not in widths:
        raise OrchestrationError("Unknown layout")
    if len(gpu_uuids) != 8 or len(set(gpu_uuids)) != 8:
        raise OrchestrationError("Simulation requires eight unique explicit GPU UUIDs")
    lanes = []
    cursor = 0
    for index, width in enumerate(widths[layout]):
        lanes.append({"lane": index, "gpus": gpu_uuids[cursor:cursor + width],
                      "ports": plan_ports(layout)[f"lane{index}"]})
        cursor += width
    if len({tuple(lane["gpus"]) for lane in lanes}) != len(lanes) or \
            sum(len(lane["gpus"]) for lane in lanes) != len(gpu_uuids):
        raise OrchestrationError("Lane GPU partition is not disjoint/exhaustive")
    port_sets = [set(lane["ports"]) for lane in lanes]
    if sum(len(p) for p in port_sets) != len(set().union(*port_sets)):
        raise OrchestrationError("Lane port groups overlap")
    by_id = {t.task_id: t for t in tasks}
    for task in tasks:
        for dep in task.depends_on:
            if dep not in by_id:
                raise OrchestrationError(f"Task {task.task_id} depends on unknown {dep}")
        if task.kind == "train" and task.gpus and task.gpus not in widths[layout]:
            raise OrchestrationError(f"Task {task.task_id} GPU width {task.gpus} "
                                     "does not match selected lane layout")
    remaining = {t.task_id: set(t.depends_on) for t in tasks}
    dependents = {t.task_id: [] for t in tasks}
    for task in tasks:
        for dep in task.depends_on:
            dependents[dep].append(task.task_id)
    time_now = 0.0
    running = {}  # task_id -> (end_time, assignments)
    completed, queued, cancelled, blocked = [], [], [], []
    wait_log, events = [], []
    gpu_busy = {u: 0.0 for u in gpu_uuids}
    lease_events = []
    owned_processes = dict(owned_processes or {})
    active_branch = {}
    max_parallel_same_branch = {}
    finished = set()
    cancel_set = set(cancel_task_ids)

    def log(event_kind, **kw):
        events.append({"time": round(time_now, 3), "kind": event_kind, **kw})

    while time_now <= max_wall:
        # finish running tasks whose end time elapsed
        for tid in sorted(list(running)):
            end, allocation = running[tid]
            if end <= time_now + 1e-9:
                task = by_id[tid]
                del running[tid]
                finished.add(tid)
                completed.append(tid)
                for child in dependents.get(tid, ()):
                    remaining[child].discard(tid)
                for busy_uuid in allocation["uuid"]:
                    gpu_busy[busy_uuid] = gpu_busy.get(busy_uuid, 0.0) + task.duration
                branch = task.branch_key
                if branch and active_branch.get(branch) == tid:
                    active_branch.pop(branch, None)
                lease_events.append({"time": time_now, "action": "release",
                                     "task_id": tid, "uuids": allocation["uuid"]})
                log("task_complete", task_id=tid)
        # resolve dependencies to ready set
        ready = []
        for task in tasks:
            tid = task.task_id
            if tid in finished or tid in running:
                continue
            if remaining[tid]:
                continue
            if task.branch_key and active_branch.get(task.branch_key):
                continue
            # branch serialization: if branch has a running task skip
            ready.append(task)
        ready.sort(key=lambda t: (0 if t.kind == "cpu_asset" else 1, t.task_id))
        progress = False
        for task in ready:
            tid = task.task_id
            if tid in cancelled or tid in blocked:
                continue
            if task.kind == "blocked":
                blocked.append(tid)
                finished.add(tid)
                log("branch_blocked", task_id=tid, blockers=task.payload.get("blockers"))
                progress = True
                continue
            if tid in cancel_set:
                cancelled.append(tid)
                finished.add(tid)
                log("task_cancelled", task_id=tid)
                progress = True
                continue
            if task.kind == "summarize":
                finished.add(tid)
                completed.append(tid)
                log("summarize", tasks=len(completed))
                progress = True
                continue
            if task.gpus:
                free_uuids = [u for u in gpu_uuids if not any(
                    u in alloc["uuid"] for _, alloc in running.values())
                              and u not in {x for vals in lease_events[-0:] for x in []}]
                # compute currently leased UUIDs from running allocations
                leased_now = {u for _, alloc in running.values() for u in alloc["uuid"]}
                free_uuids = [u for u in gpu_uuids if u not in leased_now
                              and (memory_free_mb or {}).get(u, 10**9) >= task.min_free_gb * 1024]
                # lane-constrained width
                chosen = None
                for lane in lanes:
                    if len(lane["gpus"]) == task.gpus and not any(
                            g in leased_now for g in lane["gpus"]):
                        chosen = lane
                        break
                if chosen is None:
                    wait_log.append({"time": time_now, "task_id": tid,
                                     "reason": "insufficient_lane_gpus_or_memory",
                                     "need_width": task.gpus,
                                     "min_free_gb": task.min_free_gb})
                    log("wait", task_id=tid, reason="insufficient_lane_gpus_or_memory")
                    continue
                ports_used = set()
                for other_id, (_, alloc) in running.items():
                    ports_used.update(alloc.get("ports", []))
                if set(chosen["ports"]) & ports_used:
                    wait_log.append({"time": time_now, "task_id": tid,
                                     "reason": "lane_port_conflict"})
                    continue
                allocation = {"uuid": list(chosen["gpus"]), "ports": list(chosen["ports"]),
                              "lane": chosen["lane"]}
                lease_events.append({"time": time_now, "action": "acquire",
                                     "task_id": tid, "uuids": allocation["uuid"],
                                     "ports": allocation["ports"]})
                running[tid] = (time_now + task.duration, allocation)
                if task.branch_key:
                    active_branch[task.branch_key] = tid
                    max_parallel_same_branch[task.branch_key] = max(
                        max_parallel_same_branch.get(task.branch_key, 0), 1)
                log("task_start", task_id=tid, kind=task.kind,
                    lane=chosen["lane"], uuids=allocation["uuid"])
                progress = True
            else:
                allocation = {"uuid": [], "ports": [], "lane": None}
                running[tid] = (time_now + task.duration, allocation)
                if task.branch_key:
                    active_branch[task.branch_key] = tid
                log("task_start", task_id=tid, kind=task.kind)
                progress = True
        # propagate cancellation to dependents
        for task in tasks:
            if task.task_id in cancel_set:
                continue
            if any(dep in cancelled for dep in task.depends_on):
                cancel_set.add(task.task_id)
                cancelled.append(task.task_id)
                finished.add(task.task_id) if task.task_id not in running else None
                log("task_cancelled_by_dependency", task_id=task.task_id)
                progress = True
        for tid in list(running):
            if tid in cancel_set:
                end, allocation = running.pop(tid)
                cancelled.append(tid)
                finished.add(tid)
                task = by_id[tid]
                lease_events.append({"time": time_now, "action": "release_cancelled",
                                     "task_id": tid, "uuids": allocation["uuid"]})
                log("running_task_cancelled", task_id=tid,
                    uuids=allocation["uuid"])
                progress = True
        # detect deadlock/no progress
        done_count = len(completed) + len(blocked) + len(cancelled)
        if done_count == len(tasks):
            break
        if not running and not progress and not ready:
            remaining_ids = [t.task_id for t in tasks if t.task_id not in finished]
            log("deadlock", remaining=remaining_ids)
            break
        if not running and not progress:
            # tasks all waiting on resources; advance earliest event not possible
            log("stalled_waiting_resources",
                waiting=[t.task_id for t in tasks if t.task_id not in finished])
            break
        if running:
            next_end = min(end for end, _ in running.values())
            if next_end <= time_now:
                time_now += 1e-6
            else:
                time_now = next_end
        else:
            time_now += 1e-6
    # orphan cleanup boundary: only processes recorded as owned by scheduler
    cleanup = [{"pid": pid, "owned": True, "action": "terminate_owned_after_cancel"}
               for pid, meta in sorted(owned_processes.items())
               if meta.get("owner") == "scheduler" and meta.get("cancelled")]
    unowned = [pid for pid, meta in sorted(owned_processes.items())
               if meta.get("owner") != "scheduler"]
    return {
        "layout": layout, "lanes": lanes,
        "completed": completed, "blocked": blocked, "cancelled": cancelled,
        "wait_events": wait_log, "lease_events": lease_events, "events": events,
        "gpu_busy_seconds_by_uuid": gpu_busy,
        "total_gpu_seconds": sum(gpu_busy.values()),
        "wall_seconds": time_now,
        "max_parallel_same_branch": max_parallel_same_branch,
        "orphan_cleanup": cleanup, "unowned_processes_untouched": unowned,
        "deadlock": any(e["kind"] == "deadlock" for e in events),
        "remaining": [t.task_id for t in tasks if t.task_id not in finished],
    }


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="h200-orchestrator")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate-probe")
    p.add_argument("--probe", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", required=True)
    p.add_argument("--formal-plan")
    p.add_argument("--output", required=True)
    p = sub.add_parser("choose-layout")
    p.add_argument("--short-tests", required=True)
    p.add_argument("--fallback")
    args = parser.parse_args(argv)
    if args.command == "validate-probe":
        result = validate_site_probe(read(args.probe))
    elif args.command == "choose-layout":
        result = choose_layout(read(args.short_tests), fallback_layout=args.fallback)
    else:
        result = build_h200_plan(args.config, args.formal_plan)
        write(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_h200_plan(config_path, plan_path, *, formal_plan=None):
    """Build H200_SCHEDULER_PLAN.json from config/formal plan without fake site data."""
    config = read(config_path)
    resources = config.get("resources") or {}
    topology_options = resources.get("topology_options") or {}
    formal = read(plan_path) if plan_path else {}
    jobs = []
    for job in formal.get("jobs", []):
        jobs.append({
            "job_id": job["job_id"], "model": job["model"], "dataset": job["dataset"],
            "method": job["method"], "blockers": list(job.get("blockers") or []),
            "status": job.get("status"),
            "shared_asset_keys": [],
            "consumption_order": None,
            "gpus": int(resources.get("default_gpu_count", 4)),
        })
    shared_assets = list(formal.get("shared_baseline_resources") or [])
    for row in shared_assets:
        row.setdefault("key", row.get("resource_key"))
    plan = {
        "schema": "exp002-h200-scheduler-plan-v1",
        "scope": "CPU orchestration plan/rule only; no real GPU UUID, H200 capacity or throughput fabricated",
        "site_probe_required_fields": list(SITE_PROBE_REQUIRED),
        "gpu_probe_required_fields": list(GPU_PROBE_REQUIRED),
        "candidate_layouts": layouts_for_available_gpus(8),
        "batch_geometry": {
            "global_batch_size_required": GLOBAL_BATCH,
            "supported_training_widths": list(SUPPORTED_TRAIN_WIDTHS),
            "micro_x_accum_x_dp_world_equals_32": True,
            "tp_policy": "tp=1 only in default path; TP>1 requires explicit site validation and never TP=3 by assumption",
            "config_topology_options": topology_options,
        },
        "resource_leases": {
            "explicit_gpu_uuids_only": True,
            "mutex_per_uuid": True,
            "no_global_cuda_visible_devices_mutation": True,
            "lane_port_groups": {
                "two_x4": plan_ports("two_x4"),
                "one_x8": plan_ports("one_x8"),
            },
            "process_ownership": "track child PIDs per task; on cancel/failure terminate owned children only",
        },
        "queue_and_dependencies": {
            "dag_stages": ["cpu_asset", "train", "eval", "summarize"],
            "same_branch_serial": True,
            "independent_branches_may_parallelize": True,
            "shared_asset_single_producer": True,
            "wait_when_insufficient_gpu_or_memory": True,
            "cancel_propagates_to_dependents": True,
            "blocked_branch_isolated": True,
            "orphan_cleanup_boundary": "owned scheduler child processes only; never kill other users' services",
        },
        "short_test_selection": {
            "status": "pending_site_short_test",
            "required_metrics": ["layout", "tokens_per_second", "total_seconds",
                                 "peak_memory_mb", "invariants_preserved", "oom",
                                 "peak_memory_ok", "peak_memory_ok"],
            "rule": "eligible only if invariants preserved and memory fit; minimize measured total_seconds, tie-break max tokens_per_second then layout name",
            "oom_fallback": "only to an already verified topology; never change recipe/model/algorithm or rerun completed jobs",
            "no_hardcoded_throughput_or_uuid": True,
        },
        "storage_and_caching": {
            "local_ssd_readonly_cache_after_checksum_verification": True,
            "original_assets_and_receipts_preserved": True,
            "paths_do_not_change_identity": True,
            "shared_cpu_assets_single_producer": True,
        },
        "monitoring_fields": ["gpu_utilization", "peak_memory", "tokens_per_second",
                              "samples_per_second", "steps_per_second", "cpu_io",
                              "wait_reason", "gpu_seconds", "wall_seconds",
                              "api_cost", "failures_retries", "cache_hits"],
        "matrix_jobs": len(jobs),
        "reuse_scope": "63 baseline jobs are an upper matrix, classified by reuse/blocked/scheduled; not 63 automatic new trainings",
        "lane_layout_candidates": [c["name"] for c in LAYOUT_CANDIDATES],
    }
    plan["plan_hash"] = digest({k: v for k, v in plan.items() if k != "plan_hash"})
    return plan


if __name__ == "__main__":
    raise SystemExit(main())
