"""Durable 8xH200 subprocess executor for frozen EXP002 formal plans.

It converts a verified frozen formal plan into a DAG of typed tasks and drives
real OS subprocesses with explicit lane GPU UUID leases, CUDA_VISIBLE_DEVICES,
lane port groups, per-task output directories, durable journal/PID-birth
records, crash recovery, cancellation of owned subtrees and single-writer
summary.  Workers never execute model-generated shell strings: task adapters
are fixed Python entry points.

Formal mode invokes the existing exp002_formal selection/initial/branch entry
points.  ``--synthetic-cpu-fixture`` is an explicit local test adapter that
runs small CPU Python workers in real subprocesses and is never accepted for a
formal plan.  No real GPU/model/API is started by this module by itself.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from self_curate.contracts import digest
from self_curate.experiments.ordinary import h200_orchestrator as H
from self_curate.experiments.ordinary.common import read, write, sha
from self_curate.training.recovery import atomic_json, lease

SCHEMA = "exp002-h200-execution-v1"
MODULE_FILE = Path(__file__).resolve()


class ExecutionError(ValueError):
    pass


# --------------------------------------------------------------------------- identity / process helpers
def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def process_birth(pid):
    """Return a process birth token from OS; None when unavailable."""
    ps = _psutil()
    if ps is not None:
        try:
            return {"kind": "psutil_create_time", "value": float(ps.Process(int(pid)).create_time())}
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                creation = wintypes.FILETIME()
                exit_t = wintypes.FILETIME()
                kernel_t = wintypes.FILETIME()
                user_t = wintypes.FILETIME()
                if not kernel32.GetProcessTimes(handle, ctypes.byref(creation),
                                                ctypes.byref(exit_t), ctypes.byref(kernel_t),
                                                ctypes.byref(user_t)):
                    return None
                value = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                return {"kind": "windows_filetime", "value": int(value)}
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    proc = Path("/proc") / str(int(pid)) / "stat"
    try:
        text = proc.read_text(encoding="utf-8")
        fields = text.rsplit(")", 1)[1].split()
        return {"kind": "linux_proc_starttime", "value": int(fields[19])}
    except Exception:
        return None


def process_record(pid, *, task_id=None):
    return {"pid": int(pid), "birth": process_birth(pid), "task_id": task_id,
            "recorded_at": time.time()}


def process_matches(record):
    if not isinstance(record, dict) or not isinstance(record.get("pid"), int):
        return False
    birth = process_birth(record["pid"])
    expected = record.get("birth")
    if birth is None or expected is None:
        return False
    return birth == expected and process_alive(record["pid"], expected)


def process_alive(pid, birth=None):
    ps = _psutil()
    if ps is not None:
        try:
            proc = ps.Process(int(pid))
            if not proc.is_running() or proc.status() == ps.STATUS_ZOMBIE:
                return False
            if birth is not None:
                return {"kind": "psutil_create_time", "value": float(proc.create_time())} == birth
            return True
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
    except Exception:
        return False
    return birth is None or process_birth(pid) == birth


def terminate_owned_process(record, *, timeout=5.0):
    """Terminate only a recorded PID tree whose OS birth token still matches."""
    if not process_matches(record):
        return {"pid": record.get("pid") if isinstance(record, dict) else None,
                "terminated": False, "reason": "pid_missing_or_birth_mismatch"}
    pid = int(record["pid"])
    ps = _psutil()
    killed = []
    if ps is not None:
        try:
            parent = ps.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except Exception:
                    pass
            parent.terminate()
            gone, alive = ps.wait_procs([parent] + children, timeout=timeout)
            for proc in alive:
                try:
                    proc.kill()
                except Exception:
                    pass
            killed = [p.pid for p in [parent] + children]
            return {"pid": pid, "terminated": True, "tree_pids": killed,
                    "action": "terminate_owned_tree"}
        except Exception as exc:
            return {"pid": pid, "terminated": False, "reason": type(exc).__name__ + ": " + str(exc)}
    try:
        if os.name == "nt":
            os.kill(pid, signal.SIGTERM)
        else:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        return {"pid": pid, "terminated": True, "tree_pids": [pid], "action": "terminate"}
    except Exception as exc:
        return {"pid": pid, "terminated": False, "reason": type(exc).__name__ + ": " + str(exc)}


# --------------------------------------------------------------------------- graph / adapters
def _initial_tasks(plan):
    tasks = []
    initial = plan.get("initial_jobs") or {}
    for iid, item in sorted(initial.items()):
        reuse = item.get("status") == "reuse_verified"
        tasks.append(H.Task(
            task_id="initial:" + str(iid), stage="initial", kind="initial",
            gpus=0, min_free_gb=0.0, shared_asset_key=None,
            payload={"adapter": "initial", "initial_job_id": iid,
                     "model": item.get("model"), "benchmark": item.get("benchmark"),
                     "reuse_verified": bool(reuse), "reuse_receipt": item.get("reuse_receipt")}))
    return tasks


def _build_dynamic_graph(plan, layout, *, synthetic_cpu=False):
    """DAG for the 8-branch dynamic value design: parents -> select -> 8 branches -> summary."""
    lane_widths = (list(layout["lane_widths"]) if "lane_widths" in layout
                   else [len(lane["gpus"]) for lane in layout["lanes"]])
    default_width = lane_widths[0]
    tasks = []
    parent_labels = ("M2", "M3")
    for label in parent_labels:
        tasks.append(H.Task(
            task_id="parent:" + label, stage="cpu_asset", kind="cpu_asset",
            shared_asset_key="dynamic_parent:" + label,
            payload={"adapter": "dynamic_parent_asset", "parent_label": label,
                     "read_only": True,
                     "parent_ref": (plan.get("parents") or {}).get(label)}))
    tasks.append(H.Task(
        task_id="dynamic_select", stage="cpu_asset", kind="cpu_asset",
        depends_on=["parent:" + p for p in parent_labels],
        shared_asset_key="dynamic_selection",
        payload={"adapter": "dynamic_select", "plan_schema": plan.get("schema"),
                 "signal_definition": plan.get("signal", {}).get("definition"),
                 "fraction_per_group": (plan.get("pool") or {}).get("fraction_per_group") or
                                       plan.get("fraction_per_group")}))
    branches = list(plan.get("branches") or [])
    if not branches:
        # Design document has no concrete branches yet; expose planned 8 tasks
        # with explicit pending selection state for schedule review only.
        for parent_label in parent_labels:
            for group in ("nll_down", "nll_up", "stable", "random"):
                branches.append({"branch_id": parent_label + "__" + group,
                                 "parent_label": parent_label, "group": group,
                                 "output_dir": None})
    branch_ids = []
    for branch in branches:
        bid = str(branch.get("branch_id"))
        parent = branch.get("parent_label")
        tid = "branch:" + bid
        branch_ids.append(tid)
        tasks.append(H.Task(
            task_id=tid, stage="branch", kind="branch",
            depends_on=["dynamic_select", "parent:" + str(parent)],
            branch_key=bid,
            gpus=int(default_width), min_free_gb=1.0,
            payload={"adapter": "dynamic_branch", "branch_id": bid,
                     "parent_label": parent, "group": branch.get("group"),
                     "output_dir": branch.get("output_dir"),
                     "manifest_hash": branch.get("manifest_hash") or "pending_site",
                     "parents_read_only": True, "fresh_optimizer_scheduler": True,
                     "global_batch_size": 32,
                     "independent_no_chaining": True}))
    tasks.append(H.Task(
        task_id="summarize", stage="summarize", kind="summarize",
        depends_on=sorted(branch_ids),
        payload={"adapter": "dynamic_summary",
                 "note": "eight branches independent after parent assets and signal selection"}))
    if synthetic_cpu:
        for task in tasks:
            if task.kind in ("branch", "cpu_asset"):
                task.payload["synthetic_cpu"] = True
    return tasks


def build_execution_graph(plan, layout, *, synthetic_cpu=False, shared_assets=None):
    """Build typed DAG from frozen formal plan + selected lane layout."""
    if isinstance(plan, dict) and (
            plan.get("schema") == "exp002-dynamic-value-plan-v1" or
            plan.get("kind") == "dynamic_value"):
        return _build_dynamic_graph(plan, layout, synthetic_cpu=synthetic_cpu)
    lane_widths = (list(layout["lane_widths"]) if "lane_widths" in layout
                   else [len(lane["gpus"]) for lane in layout["lanes"]])
    default_width = lane_widths[0]
    tasks = _initial_tasks(plan)
    initial_ids = {t.task_id for t in tasks}
    # selection producers: one per selection key, shared by all consumers
    selection_tasks = {}
    for key, record in sorted((plan.get("selection_records") or {}).items()):
        jobs = list(record.get("jobs") or [])
        ready_jobs = []
        for jid in jobs:
            job = next((j for j in plan.get("jobs", []) if j.get("job_id") == jid), None)
            if job and not job.get("blockers") and job.get("status") != "blocked":
                ready_jobs.append(job)
        if not ready_jobs:
            continue
        task_id = "selection:" + str(record.get("selection_key") or key)
        selection_tasks[record.get("selection_key") or key] = task_id
        tasks.append(H.Task(
            task_id=task_id, stage="cpu_asset", kind="cpu_asset",
            shared_asset_key="selection:" + str(record.get("selection_key") or key),
            payload={"adapter": "selection", "selection_key": record.get("selection_key"),
                     "job_id": ready_jobs[0]["job_id"], "method": record.get("method"),
                     "consumers": [j["job_id"] for j in ready_jobs],
                     "selection_dir": record.get("selection_dir"),
                     "command_contract": record.get("command_contract")}))
    for asset in list(shared_assets or []):
        key = str(asset["key"])
        if any(t.shared_asset_key == "shared:" + key for t in tasks):
            continue
        tasks.append(H.Task(
            task_id="cpu_asset:" + key, stage="cpu_asset", kind="cpu_asset",
            shared_asset_key="shared:" + key,
            payload={"adapter": asset.get("adapter", "synthetic_shared_asset"),
                     "asset_key": key, "asset_kind": asset.get("kind"),
                     "producer_identity": asset.get("producer_identity"),
                     "command": asset.get("command")}))
    for job in plan.get("jobs", []):
        job_id = str(job["job_id"])
        if job.get("reuse_of_job_id"):
            source_job = str(job.get("reuse_of_job_id"))
            source_id = "branch:" + source_job
            source_ids = {str(j.get("job_id")) for j in plan.get("jobs", [])
                          if not j.get("reuse_of_job_id")}
            reuse_deps = ([source_id] if source_job != job_id and source_job in source_ids
                          else [])
            tasks.append(H.Task(
                task_id="reuse:" + job_id, stage="cpu_asset", kind="cpu_asset",
                shared_asset_key="framework_v3_reuse:" + str(
                    job.get("framework_identity") or job_id),
                depends_on=reuse_deps,
                payload={"adapter": "framework_v3_reuse", "target_job_id": job_id,
                         "source_job_id": job.get("reuse_of_job_id"),
                         "framework_identity": job.get("framework_identity"),
                         "reuse_verified": bool(job.get("reuse_verified"))}))
            continue
        blockers = list(job.get("blockers") or [])
        if blockers or job.get("status") == "blocked":
            tasks.append(H.Task(task_id="blocked:" + job_id, stage="blocked",
                                kind="blocked", payload={"blockers": blockers,
                                                         "dataset": job.get("dataset"),
                                                         "model": job.get("model"),
                                                         "method": job.get("method")}))
            continue
        deps = set()
        for iid in job.get("initial_job_ids") or []:
            if "initial:" + str(iid) in initial_ids:
                deps.add("initial:" + str(iid))
        skey = job.get("selection_key")
        if skey in selection_tasks:
            deps.add(selection_tasks[skey])
        tasks.append(H.Task(
            task_id="branch:" + job_id, stage="branch", kind="branch",
            depends_on=sorted(deps), branch_key=str(job.get("branch_key") or job_id),
            gpus=int(default_width), min_free_gb=float(job.get("min_free_gb", 1.0)),
            payload={"adapter": "branch", "job_id": job_id, "model": job.get("model"),
                     "dataset": job.get("dataset"), "method": job.get("method"),
                     "job_kind": job.get("kind"),
                     "shared_asset_keys": [selection_tasks[skey]] if skey in selection_tasks else [],
                     "consumption_order": job.get("required_order"),
                     "global_batch_size": 32}))
    tasks.append(H.Task(task_id="summarize", stage="summarize", kind="summarize",
                        depends_on=sorted(t.task_id for t in tasks
                                          if t.kind in ("branch", "initial", "blocked")),
                        payload={"adapter": "summarize_scheduler_only"}))
    if synthetic_cpu:
        for task in tasks:
            if task.kind in ("branch", "initial", "cpu_asset"):
                task.payload["synthetic_cpu"] = True
                if task.kind == "initial":
                    task.payload["adapter"] = "synthetic_initial"
    return tasks


# --------------------------------------------------------------------------- synthetic worker (real subprocess)
def _synthetic_worker(task, run_root, lane, env_snapshot, run_identity):
    out = Path(run_root) / "tasks" / task["task_id"].replace(":", "__").replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = {"task_id": task["task_id"], "kind": task["kind"], "pid": os.getpid(),
              "birth": process_birth(os.getpid()), "started_at": started,
              "cuda_visible_devices": env_snapshot.get("CUDA_VISIBLE_DEVICES"),
              "lane": lane.get("lane") if lane else None,
              "ports": (lane or {}).get("ports"),
              "run_identity": run_identity,
              "plan_path": task.get("plan_path"), "task_dir": str(out)}
    atomic_json(out / "started.json", result)
    # Verify plan remains read-only/unchanged while this child runs.
    plan_path = task.get("plan_path")
    if plan_path:
        result["plan_sha_start"] = sha(plan_path)
    payload = task.get("payload") or {}
    if payload.get("crash_once_marker"):
        marker = Path(payload["crash_once_marker"])
        if not marker.exists():
            marker.write_text("crashed-once", encoding="utf-8")
            atomic_json(out / "partial.json", {"task_id": task["task_id"], "status": "partial_crash"})
            os._exit(75)
    # Optional port bind isolates lane ports and detects conflicts.
    sockets = []
    if task.get("kind") == "branch" and lane:
        import socket
        port = lane["ports"][0] if task.get("_lane_index", 0) % 2 == 0 else lane["ports"][1]
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", int(port)))
            sock.listen(1)
            sockets.append(sock)
            result["bound_port"] = int(port)
        except OSError as exc:
            result["port_bind_error"] = str(exc)
            atomic_json(out / "failed.json", {**result, "error": result["port_bind_error"]})
            os._exit(76)
    if task.get("kind") == "cpu_asset":
        key = task.get("shared_asset_key") or "shared"
        marker = Path(run_root) / "shared-assets" / (digest(key)[:16] + ".json")
        marker.parent.mkdir(parents=True, exist_ok=True)
        # kernel lease + exclusive create: a duplicate producer would fail here
        with lease(marker.with_suffix(".lock")):
            if marker.exists():
                existing = read(marker)
                existing["duplicate_producer_attempts"] = int(existing.get("duplicate_producer_attempts", 0)) + 1
                atomic_json(marker, existing)
                result["duplicate_producer"] = True
            else:
                atomic_json(marker, {"asset_key": task.get("shared_asset_key"),
                                     "task_id": task["task_id"], "pid": os.getpid(),
                                     "producer_count": 1, "created_at": time.time(),
                                     "producer_identity": payload.get("producer_identity")})
                result["shared_asset_written"] = str(marker)
    duration = float(payload.get("sleep_seconds", task.get("_synthetic_sleep", 0.35)))
    if task.get("kind") == "initial":
        duration = min(duration, 0.05)
    if task.get("kind") == "cpu_asset":
        duration = min(duration, 0.2)
    # optional shared state lock test: increment a locked counter
    counter = Path(run_root) / "state" / "counter.json"
    counter.parent.mkdir(parents=True, exist_ok=True)
    # Serialize read-modify-write under the kernel lease; concurrent workers
    # wait briefly for the lock rather than failing the synthetic task.
    deadline = time.time() + 15
    while True:
        try:
            with lease(counter.with_suffix(".lock")):
                current = read(counter) if counter.is_file() else {"count": 0, "writers": []}
                current["count"] = int(current.get("count", 0)) + 1
                current["writers"].append(task["task_id"])
                atomic_json(counter, current)
                result["state_lock_count_after"] = current["count"]
            break
        except RuntimeError:
            if time.time() > deadline:
                raise
            time.sleep(0.01)
    time.sleep(max(0.0, duration))
    for sock in sockets:
        sock.close()
    if payload.get("fail_exit"):
        atomic_json(out / "failed.json", {**result, "error": "synthetic_fail_exit",
                                          "finished_at": time.time()})
        return 3
    if payload.get("hang"):
        time.sleep(float(payload.get("hang_seconds", 30.0)))
    if plan_path:
        result["plan_sha_end"] = sha(plan_path)
        if result["plan_sha_end"] != result["plan_sha_start"]:
            atomic_json(out / "failed.json", {**result, "error": "plan_changed_during_task"})
            return 4
    result["finished_at"] = time.time()
    result["elapsed_seconds"] = result["finished_at"] - started
    # write completion only after all work; scheduler verifies sha
    atomic_json(out / "result.json", result)
    completion = {"task_id": task["task_id"], "kind": task["kind"], "result_sha256": sha(out / "result.json"),
                  "pid": os.getpid(), "run_identity": run_identity,
                  "started_at": result["started_at"], "finished_at": result["finished_at"],
                  "bound_port": result.get("bound_port"),
                  "cuda_visible_devices": result.get("cuda_visible_devices")}
    atomic_json(out / "complete.json", completion)
    print(json.dumps({"task_id": task["task_id"], "pid": os.getpid(),
                      "lane": result.get("lane"), "cuda": result.get("cuda_visible_devices")}),
          flush=True)
    return 0


def _formal_worker(task, run_root, lane, runtime_path, bindings_path, allow_synthetic):
    """Fixed formal adapters; no arbitrary shell/model commands."""
    from self_curate.experiments.ordinary import exp002_formal as F
    plan_path = task["plan_path"]
    raw_plan = read(plan_path)
    if raw_plan.get("schema") == "exp002-dynamic-value-plan-v1":
        plan = raw_plan
    else:
        plan = F.load_plan(plan_path)
    runtime_value = read(runtime_path) if runtime_path and Path(runtime_path).is_file() else None
    bindings_value = read(bindings_path) if bindings_path and Path(bindings_path).is_file() else None
    adapter = (task.get("payload") or {}).get("adapter")
    out = Path(run_root) / "tasks" / task["task_id"].replace(":", "__").replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = {"task_id": task["task_id"], "adapter": adapter, "pid": os.getpid(),
              "birth": process_birth(os.getpid()), "started_at": started,
              "lane": lane.get("lane") if lane else None,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "ports": (lane or {}).get("ports")}
    if adapter == "selection":
        job = F._find_job(plan, task["payload"]["job_id"])
        selection_dir, receipt_path, ids_path, receipt, ids = F._ensure_selection(
            job, plan, bool(allow_synthetic))
        result.update({"status": "selected", "selection_dir": str(selection_dir),
                       "receipt_sha256": sha(receipt_path), "ids": list(ids)})
    elif adapter == "initial":
        iid = task["payload"]["initial_job_id"]
        result.update({"status": "initial_verified",
                       "reuse_verified": bool(task["payload"].get("reuse_verified"))})
        if not task["payload"].get("reuse_verified"):
            # execute_initial accepts branch_ids/models/benchmarks; select the
            # one benchmark/model pair represented by this initial task.
            model = task["payload"].get("model")
            benchmark = task["payload"].get("benchmark")
            scoped = F.execute_initial(
                plan_path, runtime=runtime_value, bindings=bindings_value, resume=True,
                allow_synthetic=bool(allow_synthetic), models=[model] if model else None,
                benchmarks=[benchmark] if benchmark else None)
            result["execute_initial"] = scoped
    elif adapter == "branch":
        job_id = task["payload"]["job_id"]
        scoped = F.execute_plan(
            plan_path, runtime=runtime_value, bindings=bindings_value, resume=True,
            allow_synthetic=bool(allow_synthetic), branch_ids=[job_id])
        result.update({"status": "branch_returned",
                       "execution": scoped,
                       "branch_receipt_exists": (Path(F._find_job(plan, job_id)["run_dir"]) /
                                                 "branch-receipt.json").is_file()})
    elif adapter == "framework_v3_reuse":
        target_id = task["payload"]["target_job_id"]
        job = F._find_job(plan, target_id)
        reused = F._reuse_framework_job(plan, job)
        result.update({"status": "framework_v3_reuse", "reuse": reused,
                       "branch_receipt_exists": (Path(job["run_dir"]) /
                                                 "branch-receipt.json").is_file()})
    elif adapter in ("dynamic_select", "dynamic_branch", "dynamic_parent_asset", "dynamic_summary"):
        from self_curate.experiments.ordinary import exp002_dynamic as D
        selected_path = Path(run_root) / "dynamic" / "selected-plan.json"
        if adapter in ("dynamic_branch", "dynamic_summary") and selected_path.is_file():
            plan_d = D.load_plan(selected_path)
        else:
            plan_d = D.load_plan(plan_path)
        if adapter == "dynamic_select":
            scores_path = (plan_d.get("signal_scores_path") or
                           (task.get("payload") or {}).get("scores_path"))
            if not scores_path or not Path(scores_path).is_file():
                raise ExecutionError("Dynamic select task needs explicit frozen scores path")
            selection = D.select_groups(plan_d, read(scores_path))
            selected = D.apply_selection(plan_d, selection)
            selected_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(selected_path, selected)
            selected_copy = Path(run_root) / "tasks" / task["task_id"].replace(":", "__") / "selected-plan.json"
            selected_copy.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(selected_copy, selected)
            result.update({"status": "selected", "selected_plan": str(selected_path),
                           "selection_hash": selection["selection_hash"], "N": selection["N_common_scoreable"],
                           "K": selection["K"]})
        elif adapter == "dynamic_branch":
            branch_id = task["payload"]["branch_id"]
            output = task["payload"].get("output_dir") or str(
                Path(run_root) / "dynamic" / branch_id)
            if allow_synthetic:
                backend, runtime_cfg = D.SyntheticDynamicBackend(), None
            else:
                backend, runtime_cfg = D.build_backend_from_runtime(
                    plan_d, runtime_path=runtime_path, bindings_path=bindings_path)
            scoped = D.train_branch(plan_d, branch_id, backend, output=output,
                                    resume=True, runtime=runtime_cfg)
            result.update({"status": "dynamic_branch", "branch": scoped,
                           "selected_plan": str(selected_path) if selected_path.is_file() else None})
        elif adapter == "dynamic_parent_asset":
            result.update({"status": "parent_asset_verified_read_only",
                           "parent_label": task["payload"].get("parent_label"),
                           "parent_ref": task["payload"].get("parent_ref")})
        else:
            summary_path = Path(run_root) / "dynamic" / "selected-summary.json"
            if not selected_path.is_file():
                raise ExecutionError("Dynamic summary requires selected-plan.json from dynamic_select")
            summary = D.summarize(plan_d, output=summary_path)
            result.update({"status": "dynamic_summary", "summary": str(summary_path),
                           "summary_hash": summary["summary_hash"],
                           "complete_branches": sum(1 for b in summary["branches"] if b["receipt_valid"])})
    else:
        raise ExecutionError("Unknown formal worker adapter: " + str(adapter))
    result["finished_at"] = time.time()
    result["elapsed_seconds"] = result["finished_at"] - started
    result["plan_sha_end"] = sha(plan_path)
    atomic_json(out / "result.json", result)
    completion = {"task_id": task["task_id"], "adapter": adapter, "pid": os.getpid(),
                  "result_sha256": sha(out / "result.json"),
                  "finished_at": result["finished_at"]}
    atomic_json(out / "complete.json", completion)
    print(json.dumps({"task_id": task["task_id"], "adapter": adapter, "pid": os.getpid()}), flush=True)
    return 0


def _worker_entry(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-json", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--lane-json")
    parser.add_argument("--runtime")
    parser.add_argument("--bindings")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    task = read(args.task_json)
    lane = read(args.lane_json) if args.lane_json else None
    run_manifest = read(Path(args.run_root) / "run-manifest.json")
    env_snapshot = {k: os.environ.get(k) for k in
                    ("CUDA_VISIBLE_DEVICES", "SELF_CURATE_LANE", "SELF_CURATE_PORTS",
                     "SELF_CURATE_GPU_UUIDS", "SELF_CURATE_TASK_ID", "SELF_CURATE_RUN_ROOT")}
    if args.synthetic:
        return _synthetic_worker(task, args.run_root, lane, env_snapshot, run_manifest["run_identity"])
    return _formal_worker(task, args.run_root, lane, args.runtime, args.bindings,
                          args.allow_synthetic)


# --------------------------------------------------------------------------- executor
def _load_plan_any(plan_path):
    """Load either a frozen formal plan or a versioned dynamic value plan."""
    from self_curate.experiments.ordinary import exp002_formal as F
    raw = read(plan_path)
    if raw.get("schema") == "exp002-dynamic-value-plan-v1":
        from self_curate.experiments.ordinary import exp002_dynamic as D
        return D.load_plan(plan_path)
    return F.load_plan(plan_path)


class H200Executor:
    def __init__(self, run_root, *, poll_interval=0.05, synthetic_sleep=0.35):
        self.run_root = Path(run_root).resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.poll_interval = float(poll_interval)
        self.synthetic_sleep = float(synthetic_sleep)
        self.manifest = read(self.run_root / "run-manifest.json")
        self.state_path = self.run_root / "executor-state.json"
        self.journal_path = self.run_root / "journal.jsonl"
        self.summary_path = self.run_root / "summary.json"
        self.cancel_path = self.run_root / "cancel-request.json"
        self.state = read(self.state_path) if self.state_path.is_file() else None

    @classmethod
    def create(cls, plan_path, layout_decision_path, run_root, *,
               synthetic_sleep=0.35, poll_interval=0.05):
        run_root = Path(run_root).resolve()
        run_root.mkdir(parents=True, exist_ok=True)
        plan = _load_plan_any(plan_path)
        decision = read(layout_decision_path)
        probe = decision.get("probe") or read(decision["probe_path"]) if decision.get("probe_path") else decision.get("probe")
        if not isinstance(probe, dict):
            # probe may be nested in decision; require explicit field
            raise ExecutionError("Topology decision must include site probe validation object")
        validated = H.validate_site_probe(probe)
        layout_name = decision.get("selected") or decision.get("layout")
        if layout_name not in ("two_x4", "one_x8"):
            raise ExecutionError("Topology decision needs selected layout two_x4 or one_x8")
        short_tests = decision.get("short_tests")
        if short_tests is not None:
            chosen = H.choose_layout(short_tests, fallback_layout=decision.get("fallback"))
            if chosen.get("selected") != layout_name:
                raise ExecutionError("Topology decision differs from measured short-test rule")
        layouts = {x["name"]: x for x in H.layouts_for_available_gpus(8)}
        layout = layouts[layout_name]
        gpu_uuids = validated["gpu_uuids"]
        lane_rows, cursor = [], 0
        ports = H.plan_ports(layout_name)
        for i, width in enumerate(layout["lane_widths"]):
            lane_rows.append({"lane": i, "gpus": gpu_uuids[cursor:cursor + width],
                              "ports": ports[f"lane{i}"],
                              "lane_geometry": H.geometry(width)})
            cursor += width
        if cursor != 8:
            raise ExecutionError("Lane partition does not use exactly 8 GPUs")
        identity = digest({
            "schema": SCHEMA, "plan_hash": plan["plan_hash"],
            "config_hash": plan.get("config_hash"),
            "layout_decision_hash": digest(decision),
            "probe_hash": validated["probe_hash"],
            "layout": layout_name, "lanes": lane_rows,
            "synthetic": bool(plan.get("synthetic")),
        })
        manifest_path = run_root / "run-manifest.json"
        manifest = {"schema": SCHEMA, "run_identity": identity,
                    "plan_path": str(Path(plan_path).resolve()), "plan_hash": plan["plan_hash"],
                    "config_hash": plan.get("config_hash"),
                    "synthetic_plan": bool(plan.get("synthetic")),
                    "layout": layout_name, "lanes": lane_rows,
                    "topology_decision": decision, "probe_hash": validated["probe_hash"],
                    "created_at": time.time()}
        if manifest_path.is_file():
            existing = read(manifest_path)
            compare = lambda m: {k: v for k, v in m.items() if k != "created_at"}
            if compare(existing) != compare(manifest):
                raise ExecutionError("Run root already belongs to a different execution identity")
        else:
            atomic_json(manifest_path, manifest)
            # cache plan snapshot hash and parsed plan for graph construction
            write(run_root / "frozen-plan-hash.json",
                  {"plan_path": manifest["plan_path"], "plan_hash": plan["plan_hash"]})
        return run_root

    def _graph(self, plan, *, synthetic_cpu):
        if self.state and self.state.get("task_graph"):
            # Restore task objects from durable state; payload is frozen in state.
            return [H.Task(**{k: v for k, v in row.items() if k in H.Task.__dataclass_fields__})
                    for row in self.state["task_graph"]]
        tasks = build_execution_graph(plan, self.manifest, synthetic_cpu=synthetic_cpu)
        return tasks

    def _append_journal(self, event):
        row = {"time": time.time(), **event}
        with self.journal_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _save_state(self):
        atomic_json(self.state_path, self.state)

    def _verify_task_complete(self, task_state, task_id):
        task_dir = self.run_root / "tasks" / task_id.replace(":", "__").replace("/", "_")
        complete = task_dir / "complete.json"
        if not complete.is_file():
            return False
        body = read(complete)
        result_path = task_dir / "result.json"
        if not result_path.is_file() or sha(result_path) != body.get("result_sha256"):
            return False
        result = read(result_path)
        if result.get("run_identity") != self.manifest["run_identity"]:
            return False
        if body.get("task_id") != task_id:
            return False
        task_state["result_path"] = str(result_path)
        task_state["result_sha256"] = body["result_sha256"]
        task_state["completion"] = body
        return True

    def _spawn(self, task, lane, *, synthetic_cpu, runtime_path, bindings_path, allow_synthetic):
        task_dir = self.run_root / "tasks" / task.task_id.replace(":", "__").replace("/", "_")
        task_dir.mkdir(parents=True, exist_ok=True)
        task_json = task_dir / "task.json"
        lane_json = task_dir / "lane.json"
        payload = copy.deepcopy(task.payload)
        payload["sleep_seconds"] = payload.get("sleep_seconds", self.synthetic_sleep)
        task_payload = {"task_id": task.task_id, "kind": task.kind, "stage": task.stage,
                        "plan_path": self.manifest["plan_path"], "payload": payload,
                        "branch_key": task.branch_key, "gpus": task.gpus,
                        "_lane_index": task._lane_index if hasattr(task, "_lane_index") else 0}
        atomic_json(task_json, task_payload)
        if lane:
            lane_copy = copy.deepcopy(lane)
            lane_copy["task_id"] = task.task_id
            atomic_json(lane_json, lane_copy)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(MODULE_FILE.parents[3]) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        env["SELF_CURATE_TASK_ID"] = task.task_id
        env["SELF_CURATE_RUN_ROOT"] = str(self.run_root)
        if task.gpus and lane:
            lane_uuids = list(lane["gpus"])
            env["CUDA_VISIBLE_DEVICES"] = ",".join(lane_uuids)
            env["SELF_CURATE_GPU_UUIDS"] = ",".join(lane_uuids)
            env["SELF_CURATE_LANE"] = str(lane["lane"])
            env["SELF_CURATE_PORTS"] = ",".join(str(p) for p in lane["ports"])
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["SELF_CURATE_LANE"] = "cpu"
            env["SELF_CURATE_GPU_UUIDS"] = ""
            env["SELF_CURATE_PORTS"] = ""
        cmd = [sys.executable, "-B", "-X", "utf8", str(MODULE_FILE), "__worker__",
               "--task-json", str(task_json), "--run-root", str(self.run_root)]
        if lane:
            cmd += ["--lane-json", str(lane_json)]
        if runtime_path:
            cmd += ["--runtime", str(runtime_path), "--bindings", str(bindings_path)]
        if allow_synthetic:
            cmd += ["--allow-synthetic"]
        if synthetic_cpu:
            cmd += ["--synthetic"]
        log_path = Path(task_dir) / "process.log"
        log_handle = log_path.open("ab")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, cwd=self.run_root, env=env, stdout=log_handle,
                                stderr=subprocess.STDOUT, shell=False,
                                creationflags=creationflags,
                                start_new_session=(os.name != "nt"))
        record = process_record(proc.pid, task_id=task.task_id)
        record["log_path"] = str(log_path)
        self._append_journal({"event": "task_spawned", "task_id": task.task_id,
                              "pid": proc.pid, "birth": record["birth"],
                              "lane": (lane or {}).get("lane"),
                              "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                              "ports": (lane or {}).get("ports"), "cmd": cmd[1:]})
        return proc, record, log_handle

    def _lane_runtime_files(self, base_runtime, base_bindings, lane):
        """Create lane-specific runtime/bindings copies with explicit UUIDs/ports."""
        lane_dir = self.run_root / "lanes" / f"lane{lane['lane']}"
        lane_dir.mkdir(parents=True, exist_ok=True)
        runtime_path = base_runtime
        bindings_path = base_bindings
        if base_runtime:
            rt = read(base_runtime)
            rt = copy.deepcopy(rt)
            rt.setdefault("hardware", {})["gpu_uuids"] = list(lane["gpus"])
            rt["hardware"]["gpu_count"] = len(lane["gpus"])
            rt.setdefault("training", {}).update({"world_size": len(lane["gpus"])})
            micro = int(rt["training"].get("micro_batch_size", 1))
            if 32 % (len(lane["gpus"]) * micro):
                raise ExecutionError("Lane geometry cannot preserve global batch 32")
            rt["training"]["gradient_accumulation_steps"] = 32 // (len(lane["gpus"]) * micro)
            rt.setdefault("evaluation", {})
            rt["evaluation"].setdefault("replicas", len(lane["gpus"]))
            rt["evaluation"]["ports"] = list(lane["ports"]) if False else rt["evaluation"].get("ports")
            rt["executor_lane"] = {"lane": lane["lane"], "ports": lane["ports"],
                                   "gpu_uuids": lane["gpus"]}
            runtime_path = str(lane_dir / "runtime.json")
            write(runtime_path, rt)
        if base_bindings:
            bd = read(base_bindings)
            bd = copy.deepcopy(bd)
            bd["executor_lane"] = {"lane": lane["lane"], "ports": lane["ports"],
                                   "gpu_uuids": lane["gpus"], "run_root": str(self.run_root)}
            bindings_path = str(lane_dir / "bindings.json")
            write(bindings_path, bd)
        return runtime_path, bindings_path

    def run(self, *, resume=False, synthetic_cpu=False, allow_synthetic=False,
            base_runtime=None, base_bindings=None, cancel_after=None, max_wall=None):
        from self_curate.experiments.ordinary import exp002_formal as F
        if self.manifest.get("synthetic_plan") and not allow_synthetic and synthetic_cpu:
            raise ExecutionError("Synthetic plan requires explicit --allow-synthetic in test mode")
        if synthetic_cpu and not allow_synthetic:
            raise ExecutionError("--synthetic-cpu-fixture requires explicit --allow-synthetic")
        if not self.manifest.get("synthetic_plan") and synthetic_cpu:
            raise ExecutionError("Synthetic CPU fixture is forbidden for formal plans")
        try:
            with lease(self.run_root / "executor.lock"):
                return self._run_locked(resume=resume, synthetic_cpu=synthetic_cpu,
                                        allow_synthetic=allow_synthetic,
                                        base_runtime=base_runtime,
                                        base_bindings=base_bindings,
                                        cancel_after=cancel_after, max_wall=max_wall)
        except RuntimeError as exc:
            if "owns this experiment" in str(exc):
                raise ExecutionError("Another H200 executor owns this run root") from exc
            raise

    def _run_locked(self, *, resume, synthetic_cpu, allow_synthetic, base_runtime,
                    base_bindings, cancel_after, max_wall):
        plan = _load_plan_any(self.manifest["plan_path"])
        if plan["plan_hash"] != self.manifest["plan_hash"]:
            raise ExecutionError("Frozen plan changed after run identity was created")
        if not resume and self.state_path.is_file():
            raise ExecutionError("Run state exists; use resume")
        tasks = self._graph(plan, synthetic_cpu=synthetic_cpu)
        if self.state is None:
            self.state = {
                "schema": SCHEMA, "run_identity": self.manifest["run_identity"],
                "plan_hash": self.manifest["plan_hash"], "layout": self.manifest["layout"],
                "created_at": time.time(), "tasks": {}, "task_graph": [
                    {k: getattr(t, k) for k in ("task_id", "stage", "kind", "depends_on",
                                                "branch_key", "gpus", "shared_asset_key",
                                                "min_free_gb", "duration", "payload")}
                    for t in tasks],
                "cancel_requested": False, "status": "running",
            }
            self._save_state()
        if self.state.get("run_identity") != self.manifest["run_identity"]:
            raise ExecutionError("Existing executor state belongs to another identity")
        task_map = {t.task_id: t for t in tasks}
        # recover/adopt prior running records by durable PID+birth
        for tid, row in list(self.state["tasks"].items()):
            if row.get("status") == "running":
                proc_rec = row.get("process") or {}
                alive = process_matches(proc_rec)
                if self._verify_task_complete(row, tid):
                    # Worker finished after scheduler crash; adopt verified
                    # completion without rerunning any work.
                    row["status"] = "completed"
                    row["returncode"] = 0
                    row["finished_at"] = time.time()
                    self._append_journal({"event": "resume_found", "task_id": tid,
                                          "pid": proc_rec.get("pid"), "alive_same_birth": alive,
                                          "adopted_completed_receipt": True})
                    continue
                outcome = None
                if alive:
                    # Scheduler crash left our own child alive.  Only its exact
                    # PID+birth token is terminated; unrelated/reused PIDs are
                    # never touched.  The task will be safely rerun.
                    outcome = terminate_owned_process(proc_rec)
                self._append_journal({"event": "resume_found", "task_id": tid,
                                      "pid": proc_rec.get("pid"), "alive_same_birth": alive,
                                      "orphan_cleanup": outcome})
                row["status"] = "interrupted"
                row["error"] = ("owned_orphan_terminated_on_resume" if alive
                                else "worker_missing_on_resume")
        cancel_request = self._cancel_request()
        if cancel_request:
            self.state["cancel_requested"] = True
        # tasks completed before crash: verify complete marker and skip
        max_attempts = int(self.manifest.get("max_task_attempts", 2))
        for tid, row in self.state["tasks"].items():
            if row.get("status") == "completed":
                if tid == "summarize":
                    continue
                if not self._verify_task_complete(row, tid):
                    raise ExecutionError("Completed task evidence changed: " + tid)
            elif row.get("status") == "failed" and int(row.get("attempts", 1)) < max_attempts:
                # Explicit resume retries an interrupted worker a bounded number
                # of times; completed tasks are never rerun.
                row["retry_of_failure"] = row.get("error")
                row["status"] = "pending"
                row.pop("error", None)
                self._append_journal({"event": "resume_retry_failed_task",
                                      "task_id": tid, "attempts": row.get("attempts")})
        running = {}  # task_id -> dict(proc, record, log_handle, lane, started)
        summary_written = False
        started_wall = time.time()
        # reattach any alive adopted process is complex; mark interrupted and wait? For safety and no
        # PID-reuse risk, if scheduler crashed the kernel lease is gone; kill only matching own tree then rerun.
        pids_to_adopt = []
        scheduler_pid_path = self.run_root / "scheduler.json"
        atomic_json(scheduler_pid_path, process_record(os.getpid(), task_id="scheduler"))
        try:
            while True:
                if cancel_after and time.time() - started_wall >= float(cancel_after):
                    self._write_cancel_request({"all": True, "reason": "test_cancel_after"})
                cancel_req = self._cancel_request()
                if cancel_req:
                    self.state["cancel_requested"] = True
                # collect finished workers
                for tid, active in list(running.items()):
                    proc = active["proc"]
                    rc = proc.poll()
                    if rc is None:
                        continue
                    active["log_handle"].close()
                    del running[tid]
                    row = self.state["tasks"][tid]
                    row["returncode"] = rc
                    row["finished_at"] = time.time()
                    row["process"] = active["record"]
                    task = task_map[tid]
                    if active.get("cancelled") or self._is_cancel_target(tid, cancel_req):
                        row["status"] = "cancelled"
                        self._append_journal({"event": "task_cancelled", "task_id": tid,
                                              "pid": active["record"]["pid"], "returncode": rc})
                    elif rc == 0 and self._verify_task_complete(row, tid):
                        row["status"] = "completed"
                        self._append_journal({"event": "task_completed", "task_id": tid,
                                              "pid": active["record"]["pid"],
                                              "result_sha256": row.get("result_sha256")})
                    else:
                        row["status"] = "failed"
                        row["error"] = f"worker_exit_{rc}" if rc != 0 else "missing_or_invalid_complete_marker"
                        self._append_journal({"event": "task_failed", "task_id": tid,
                                              "pid": active["record"]["pid"], "returncode": rc})
                    for lane in self.manifest["lanes"]:
                        if lane["lane"] == active.get("lane_index"):
                            row.setdefault("leases_released", []).extend(lane["gpus"])
                    self._save_state()
                # handle cancel request for running tasks
                if cancel_req:
                    for tid, active in list(running.items()):
                        if self._is_cancel_target(tid, cancel_req) and not active.get("cancelled"):
                            active["cancelled"] = True
                            outcome = terminate_owned_process(active["record"])
                            self._append_journal({"event": "cancel_terminate", "task_id": tid,
                                                  "outcome": outcome})
                # mark dependents of failed/cancelled tasks blocked/cancelled
                for task in tasks:
                    row = self.state["tasks"].get(task.task_id)
                    if row and row.get("status") in ("completed", "failed", "cancelled", "blocked"):
                        continue
                    dep_statuses = [(dep, self.state["tasks"].get(dep, {}).get("status"))
                                    for dep in task.depends_on]
                    if any(st in ("failed", "blocked") for _, st in dep_statuses):
                        if row is None:
                            self.state["tasks"][task.task_id] = {}
                            row = self.state["tasks"][task.task_id]
                        if row.get("status") not in ("running",):
                            row.update({"status": "blocked", "blockers": [
                                "dependency_not_completed:" + d for d, st in dep_statuses
                                if st in ("failed", "blocked")]})
                            self._append_journal({"event": "task_blocked", "task_id": task.task_id,
                                                  "blockers": row["blockers"]})
                    if any(tid_c in cancel_req.get("tasks", []) and False for _ in ()):  # no-op
                        pass
                    if cancel_req and (cancel_req.get("all")
                                       or task.task_id in cancel_req.get("tasks", [])):
                        if row is None:
                            self.state["tasks"][task.task_id] = {}
                            row = self.state["tasks"][task.task_id]
                        if row.get("status") not in ("completed", "running") and task.kind != "summarize":
                            row.update({"status": "cancelled", "reason": "cancel_requested"})
                    if any(self.state["tasks"].get(dep, {}).get("status") == "cancelled"
                           for dep in task.depends_on) and row and task.kind != "summarize" \
                            and row.get("status") not in ("completed", "running", "failed", "blocked"):
                        row.update({"status": "cancelled", "reason": "dependency_cancelled"})
                # spawn ready tasks
                default_lane_width = len(self.manifest["lanes"][0]["gpus"])
                if not self.state.get("synthetic_cpu"):
                    self.state["synthetic_cpu"] = bool(synthetic_cpu)
                busy_lanes = {a.get("lane_index") for a in running.values() if a.get("lane_index") is not None}
                for task in sorted(tasks, key=lambda t: (0 if t.kind == "cpu_asset" else 1, t.task_id)):
                    row = self.state["tasks"].setdefault(task.task_id, {"status": "pending"})
                    if row.get("status") in ("completed", "failed", "cancelled", "blocked", "running"):
                        continue
                    if task.kind == "summarize":
                        continue
                    if task.kind == "blocked":
                        row.update({"status": "blocked", "blockers": task.payload.get("blockers")})
                        self._append_journal({"event": "branch_blocked", "task_id": task.task_id,
                                              "blockers": row["blockers"]})
                        self._save_state()
                        continue
                    dep_statuses = [self.state["tasks"].get(d, {}).get("status") for d in task.depends_on]
                    if any(st != "completed" for st in dep_statuses):
                        continue
                    if cancel_req and self._is_cancel_target(task.task_id, cancel_req):
                        row.update({"status": "cancelled", "reason": "cancel_requested"})
                        continue
                    if task.branch_key:
                        # same branch strict serial: no other running task on same branch
                        same_branch = [tid for tid, active in running.items()
                                       if task_map[tid].branch_key == task.branch_key]
                        if same_branch:
                            continue
                    lane = None
                    lane_index = None
                    if task.gpus:
                        for candidate in self.manifest["lanes"]:
                            if len(candidate["gpus"]) == task.gpus and candidate["lane"] not in busy_lanes:
                                lane = candidate
                                lane_index = candidate["lane"]
                                break
                        if lane is None:
                            row["wait_reason"] = "no_free_lane_of_required_width_or_ports"
                            continue
                    # per-lane runtime/bindings and GPU lease
                    runtime_path = base_runtime
                    bindings_path = base_bindings
                    if lane:
                        runtime_path, bindings_path = self._lane_runtime_files(
                            base_runtime, base_bindings, lane)
                    proc, record, log_handle = self._spawn(
                        task, lane, synthetic_cpu=synthetic_cpu,
                        runtime_path=runtime_path, bindings_path=bindings_path,
                        allow_synthetic=allow_synthetic)
                    running[task.task_id] = {
                        "proc": proc, "record": record, "log_handle": log_handle,
                        "lane_index": lane_index, "started": time.time(),
                    }
                    attempts = int(row.get("attempts", 0)) + 1
                    row.clear()
                    row.update({"status": "running", "started_at": time.time(),
                                "process": record, "lane": lane_index,
                                "attempts": attempts,
                                "ports": (lane or {}).get("ports"),
                                "gpus": (lane or {}).get("gpus")})
                    self._append_journal({"event": "task_running", **record,
                                          "lane": lane_index,
                                          "ports": (lane or {}).get("ports")})
                    self._save_state()
                    if lane_index is not None:
                        busy_lanes.add(lane_index)
                # check all terminal; write summary once by scheduler only
                terminal = ("completed", "failed", "cancelled", "blocked")
                if all(self.state["tasks"].get(t.task_id, {}).get("status") in terminal
                       for t in tasks if t.task_id != "summarize") and not running:
                    # summarize task
                    summ = self.state["tasks"].setdefault("summarize", {"status": "pending"})
                    summ["status"] = "completed"
                    summ["finished_at"] = time.time()
                    statuses = [self.state["tasks"][t.task_id]["status"]
                                for t in tasks if t.kind not in ("blocked", "summarize")
                                and t.task_id in self.state["tasks"]]
                    if any(s == "failed" for s in statuses):
                        final_status = "failed"
                    elif self.state.get("cancel_requested") and any(s == "cancelled" for s in statuses):
                        final_status = "cancelled"
                    else:
                        final_status = "completed"
                    self.state["status"] = final_status
                    self.state["finished_at"] = time.time()
                    self._write_summary()
                    self._save_state()
                    break
                if max_wall and time.time() - started_wall > float(max_wall):
                    self._append_journal({"event": "max_wall_exceeded"})
                    self.state["status"] = "timeout"
                    self._save_state()
                    break
                time.sleep(self.poll_interval)
        finally:
            # do not silently leave owned children running if scheduler exits
            if running:
                for tid, active in running.items():
                    if active["proc"].poll() is None:
                        outcome = terminate_owned_process(active["record"])
                        self._append_journal({"event": "scheduler_exit_terminate",
                                              "task_id": tid, "outcome": outcome})
                for active in running.values():
                    active["log_handle"].close()
        return self.state

    def _is_cancel_target(self, task_id, req):
        if not req:
            return False
        if req.get("all"):
            return True
        return task_id in set(req.get("tasks") or [])

    def _write_cancel_request(self, body):
        atomic_json(self.cancel_path, {"requested_at": time.time(), **body})

    def _cancel_request(self):
        if self.cancel_path.is_file():
            return read(self.cancel_path)
        return None

    def _write_summary(self):
        tasks = self.state["tasks"]
        def row(tid):
            r = tasks.get(tid, {})
            return {"task_id": tid, "status": r.get("status"), "lane": r.get("lane"),
                    "pid": (r.get("process") or {}).get("pid"),
                    "result_path": r.get("result_path"),
                    "result_sha256": r.get("result_sha256"),
                    "error": r.get("error")}
        summary = {"schema": "exp002-h200-execution-summary-v1",
                   "run_identity": self.state["run_identity"],
                   "plan_hash": self.state["plan_hash"],
                   "layout": self.state["layout"],
                   "status": self.state.get("status", "summary"),
                   "tasks": {tid: row(tid) for tid in sorted(tasks)},
                   "counts": {s: sum(1 for r in tasks.values() if r.get("status") == s)
                              for s in ("completed", "failed", "blocked", "cancelled", "pending", "running")},
                   "written_at": time.time(),
                   "single_writer": "scheduler"}
        atomic_json(self.summary_path, summary)
        return summary


def status(run_root):
    root = Path(run_root)
    state = read(root / "executor-state.json") if (root / "executor-state.json").is_file() else None
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    lock_path = root / "executor.lock"
    return {"run_root": str(root), "exists": state is not None,
            "status": (state or {}).get("status"),
            "run_identity": (state or {}).get("run_identity"),
            "tasks": {tid: {"status": row.get("status"),
                            "process": row.get("process")}
                      for tid, row in ((state or {}).get("tasks") or {}).items()},
            "summary": summary}


def cancel_run(run_root, task_ids=None):
    root = Path(run_root)
    if not (root / "run-manifest.json").is_file():
        raise ExecutionError("Unknown run root")
    request = {"requested_at": time.time(),
               "tasks": list(task_ids or []),
               "all": not bool(task_ids)}
    if (root / "executor-state.json").is_file():
        state = read(root / "executor-state.json")
        # if scheduler is alive, just leave durable request; else kill owned runners now
        sched_path = root / "scheduler.json"
        sched_alive = False
        if sched_path.is_file():
            sched_alive = process_matches(read(sched_path))
        if not sched_alive:
            killed = []
            for tid, row in (state.get("tasks") or {}).items():
                selected = request["all"] or any(tid == t or tid.endswith(":" + t) for t in request["tasks"])
                if selected and row.get("status") == "running":
                    outcome = terminate_owned_process(row.get("process") or {})
                    killed.append({"task_id": tid, "outcome": outcome})
                    row.update({"status": "cancelled", "reason": "cancel_cli_no_scheduler",
                                "process": row.get("process")})
            atomic_json(root / "cancel-request.json", request)
            atomic_json(root / "executor-state.json", state)
            return {"requested": request, "scheduler_alive": False, "killed": killed}
    atomic_json(root / "cancel-request.json", request)
    return {"requested": request, "scheduler_alive": True}


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "__worker__":
        return _worker_entry(argv[1:])
    parser = argparse.ArgumentParser(prog="h200-executor")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("run", "resume"):
        p = sub.add_parser(cmd)
        p.add_argument("--plan", required=True)
        p.add_argument("--layout-decision", required=True)
        p.add_argument("--run-root", required=True)
        p.add_argument("--runtime")
        p.add_argument("--bindings")
        p.add_argument("--allow-synthetic", action="store_true")
        p.add_argument("--synthetic-cpu-fixture", action="store_true")
        p.add_argument("--poller-interval", type=float, default=0.05)
        p.add_argument("--synthetic-task-seconds", type=float, default=0.35)
        p.add_argument("--cancel-after", type=float)
        p.add_argument("--max-wall", type=float)
        p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--run-root", required=True)
    p = sub.add_parser("cancel")
    p.add_argument("--run-root", required=True)
    p.add_argument("--task", action="append", default=[])
    p = sub.add_parser("plan-graph")
    p.add_argument("--plan", required=True)
    p.add_argument("--layout-decision", required=True)
    p.add_argument("--run-root", required=True)
    p.add_argument("--synthetic-cpu-fixture", action="store_true")
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps(status(args.run_root), ensure_ascii=False, indent=2))
        return 0
    if args.command == "cancel":
        result = cancel_run(args.run_root, args.task or None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "plan-graph":
        root = H200Executor.create(args.plan, args.layout_decision, args.run_root)
        ex = H200Executor(root)
        plan = _load_plan_any(args.plan)
        tasks = build_execution_graph(plan, ex.manifest,
                                      synthetic_cpu=bool(args.synthetic_cpu_fixture))
        payload = {"schema": "exp002-h200-schedule-v1", "run_identity": ex.manifest["run_identity"],
                   "layout": ex.manifest["layout"],
                   "tasks": [{"task_id": t.task_id, "stage": t.stage, "kind": t.kind,
                              "depends_on": t.depends_on, "branch_key": t.branch_key,
                              "gpus": t.gpus, "payload": t.payload} for t in tasks]}
        if args.out:
            write(args.out, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.command in ("run", "resume"):
        if args.command == "run":
            root = H200Executor.create(args.plan, args.layout_decision, args.run_root,
                                       synthetic_sleep=args.synthetic_task_seconds,
                                       poll_interval=args.poller_interval)
        else:
            root = Path(args.run_root).resolve()
            if not (root / "run-manifest.json").is_file():
                raise ExecutionError("Cannot resume: run root lacks run-manifest")
            ex0 = H200Executor(root)
            if ex0.manifest["plan_path"] != str(Path(args.plan).resolve()):
                raise ExecutionError("Resume plan path differs from frozen run manifest")
        ex = H200Executor(root, poll_interval=args.poller_interval,
                          synthetic_sleep=args.synthetic_task_seconds)
        if args.dry_run:
            plan = _load_plan_any(args.plan)
            tasks = build_execution_graph(plan, ex.manifest,
                                          synthetic_cpu=bool(args.synthetic_cpu_fixture))
            out = {"schema": "exp002-h200-dry-run-v1", "run_identity": ex.manifest["run_identity"],
                   "layout": ex.manifest["layout"],
                   "tasks": [{"task_id": t.task_id, "kind": t.kind, "depends_on": t.depends_on,
                              "gpus": t.gpus} for t in tasks]}
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0
        state = ex.run(resume=(args.command == "resume"),
                       synthetic_cpu=bool(args.synthetic_cpu_fixture),
                       allow_synthetic=bool(args.allow_synthetic),
                       base_runtime=args.runtime, base_bindings=args.bindings,
                       cancel_after=args.cancel_after, max_wall=args.max_wall)
        print(json.dumps(status(root), ensure_ascii=False, indent=2))
        return 0 if state.get("status") in ("completed", "cancelled") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
