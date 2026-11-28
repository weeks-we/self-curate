"""Bridge a baseline selection into the project's existing train/evaluate plan.

A baseline only produces ``selected_ids.jsonl``.  This module joins those IDs to
the frozen pool (by ID, never by row position), writes the full records the
ordinary trainer expects, and emits an ``ordinary-plan-v1`` that the existing
``workflow.execute`` + ``ServerBackend`` can run unchanged.

Initial evaluation is included as usual: the plan runs the same hard gate before
any SFT.  If a receipt for the same Initial already exists, the operator can
reuse it by copying the plan's state; the code never assumes it.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .common import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .contracts import verify_receipt
from .data import PoolView
from .errors import BaselineError, Codes


def materialize_selection(pool_dir, selection_dir, output):
    pool = PoolView.load(pool_dir)
    selection = Path(selection_dir)
    receipt = read_json(selection / "selection_receipt.json")
    verify_receipt(receipt)
    if receipt.get("status") != "completed":
        raise BaselineError(Codes.INTEGRITY, "Selection is not completed", status=receipt.get("status"))
    ids = [row["sample_id"] for row in read_jsonl(selection / "selected_ids.jsonl")]
    if ids != list(receipt["ids"]):
        raise BaselineError(Codes.INTEGRITY, "selected_ids.jsonl disagrees with the receipt")
    if receipt["pool_hash"] != pool.fingerprint():
        raise BaselineError(Codes.STALE_CACHE, "Selection was made on a different pool", method=receipt["method"])
    index = {}
    for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = read_json_line(line)
        index[row["id"]] = row
    missing = [sample_id for sample_id in ids if sample_id not in index]
    if missing:
        raise BaselineError(Codes.INTEGRITY, "Selected ID is not in the pool", sample_id=missing[0])
    rows = [index[sample_id] for sample_id in ids]
    if [row["id"] for row in rows] != ids:
        raise BaselineError(Codes.INTEGRITY, "ID join reordered the selection")
    output = Path(output)
    write_jsonl(output, rows)
    artifact = None
    artifact_identity = None
    artifact_dir = selection / "selection"
    if artifact_dir.exists():
        from .selection_artifact import load_selection_artifact

        loaded = load_selection_artifact(artifact_dir)
        if loaded["ids"] != ids:
            raise BaselineError(Codes.INTEGRITY, "Selection artifact order disagrees with the receipt")
        if loaded["identity"].get("pool_sha256") != pool.fingerprint():
            raise BaselineError(Codes.STALE_CACHE, "Selection artifact was made on a different pool")
        artifact = str(artifact_dir.resolve())
        artifact_identity = loaded["identity"]
    return {
        "data": str(output.resolve()),
        "data_sha256": sha256_file(output),
        "ids": ids,
        "count": len(ids),
        "supervised_tokens": sum(int(row.get("supervised_tokens") or row.get("answer_tokens") or 0) for row in rows),
        "pool_sha256": pool.manifest.get("pool_sha256"),
        "selection_artifact": artifact,
        "selection_identity": artifact_identity,
    }


def read_json_line(line):
    import json

    return json.loads(line)


def make_subpool(pool_dir, ids_path, output):
    """Write a pool directory restricted to a list of IDs (same records, new manifest).

    Used by NICE/LESS when the method's candidate set is a frozen 3,000-row
    subset rather than the whole domain pool.
    """
    pool = PoolView.load(pool_dir)
    index = {}
    for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = read_json_line(line)
            index[row["id"]] = row
    ids = []
    for line in Path(ids_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = read_json_line(line)
        sample_id = row.get("sample_id") or row.get("id")
        if sample_id is None:
            raise BaselineError(Codes.INVALID_CONFIG, "ID file row has no sample_id/id")
        ids.append(sample_id)
    if not ids or len(set(ids)) != len(ids):
        raise BaselineError(Codes.INVALID_CONFIG, "Subpool IDs must be nonempty and unique", count=len(ids))
    missing = [sample_id for sample_id in ids if sample_id not in index]
    if missing:
        raise BaselineError(Codes.INTEGRITY, "Subpool ID is not in the source pool", sample_id=missing[0])
    output = Path(output)
    if (output / "manifest.json").exists():
        raise BaselineError(Codes.INTEGRITY, "Subpool output already exists", path=str(output))
    output.mkdir(parents=True, exist_ok=True)
    rows = [index[sample_id] for sample_id in ids]
    write_jsonl(output / "pool.jsonl", rows)
    manifest = dict(pool.manifest)
    manifest.update(
        {
            "count": len(rows),
            "pool_sha256": sha256_file(output / "pool.jsonl"),
            "subset_of": str(pool.root.resolve()),
            "subset_ids_sha256": sha256_file(ids_path),
            "coverage": {},
            "label_policy": "inherited_from_source_pool",
        }
    )
    for row in rows:
        for skill in row.get("skills") or ():
            manifest["coverage"][skill] = manifest["coverage"].get(skill, 0) + 1
    write_json(output / "manifest.json", manifest)
    return {"pool": str(output.resolve()), "count": len(rows), "pool_sha256": manifest["pool_sha256"]}


def build_plan(
    config,
    *,
    model,
    selections,
    output,
    gpu_uuids,
    epochs=3,
    learning_rates=None,
    seed=None,
    benchmarks_by_domain=None,
    uds=None,
    evaluation_epochs=None,
    trainer_config=None,
):
    """Emit an ordinary plan with Initial + one job per (selection, LR).

    ``selections``: list of {"method", "pool", "selection" paths, "online": bool}.
    ``uds``: optional training.uds block; when set, every SFT job in this plan is
    an online UDS run and its data is the full pool.
    """
    from ..experiments.ordinary.workflow import code_hash, run_id

    if model not in config["models"]:
        raise BaselineError(Codes.INVALID_CONFIG, "Model is not declared in the config", model=model)
    if not config["approvals"]["approved"]:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Plan generation needs an approved config")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "epochs must be a positive integer")
    if not gpu_uuids or len(set(gpu_uuids)) != len(gpu_uuids):
        raise BaselineError(Codes.INVALID_CONFIG, "Distinct GPU UUIDs are required")
    if config["training"].get("max_length") is None:
        config_max_length = config["training"].get("max_seq_length")
        if config_max_length is None:
            raise BaselineError(Codes.INVALID_CONFIG, "training.max_length must be resolved")
        config["training"]["max_length"] = config_max_length
    rates = list(learning_rates or config["training"].get("learning_rates") or [config["training"]["learning_rate"]])
    if any(not isinstance(rate, (int, float)) or rate <= 0 for rate in rates):
        raise BaselineError(Codes.INVALID_CONFIG, "Invalid learning rate", rates=rates)
    benchmarks = benchmarks_by_domain or (config.get("evaluation") or {}).get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Benchmark lists are not locked; pass benchmarks_by_domain from the approved config",
        )
    output = Path(output)
    if (output / "plan.json").exists():
        raise BaselineError(Codes.INTEGRITY, "Plan output already exists", path=str(output))
    output.mkdir(parents=True, exist_ok=True)
    selections_dir = output / "selections"
    selections_dir.mkdir(exist_ok=True)
    domains = list(config["data"]["domains"])
    max_length = config["training"]["max_length"]
    plan_config = copy.deepcopy(config)
    if trainer_config:
        base = read_json(trainer_config)
        if not isinstance(base, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "Trainer config must be a JSON object")
        if base.get("approved") is not True:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "The ordinary trainer config must be approved; baselines do not bypass its gate",
                path=str(trainer_config),
            )
        # Reuse the ordinary contract (training/runtime/evaluation/hardware) and
        # overlay only what the baseline owns.
        plan_config["training"] = {
            **copy.deepcopy(base.get("training") or {}),
            **{key: value for key, value in (config.get("training") or {}).items() if value is not None},
        }
        plan_config["runtime"] = copy.deepcopy(base.get("runtime") or {})
        plan_config["evaluation"] = copy.deepcopy(base.get("evaluation") or {})
        plan_config["hardware"] = {
            **copy.deepcopy(base.get("hardware") or {}),
            **copy.deepcopy(config.get("hardware") or {}),
        }
        plan_config["seed"] = base.get("seed", plan_config.get("seed", 42))
    plan_config["model"] = model
    plan_config.setdefault("hardware", {})
    plan_config["hardware"]["gpu_uuids"] = list(gpu_uuids)
    plan_config["hardware"]["gpu_count"] = len(gpu_uuids)
    if uds:
        # The upstream protocol stops on epochs (run_mmlu.sh: num_epochs=1) and
        # has no response-token gate.  A token budget is optional here: if it is
        # absent the run stops on its epoch schedule, and token accounting is
        # still recorded.  Do not invent a budget to align with Ours.
        budget = uds.get("response_token_budget")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                raise BaselineError(Codes.INVALID_CONFIG, "response_token_budget must be a positive integer", value=repr(budget))
        elif uds.get("save_at_token_fractions"):
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "save_at_token_fractions needs response_token_budget; omit both for the epoch protocol",
            )
        selected = uds.get("selected_per_microbatch")
        if isinstance(selected, bool) or not isinstance(selected, int) or selected < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "selected_per_microbatch must be a positive integer", value=repr(selected))
        world = int(plan_config["training"].get("world_size") or 0)
        accumulation = int(plan_config["training"].get("gradient_accumulation_steps") or 0)
        configured = int(plan_config["training"].get("global_batch_size") or 0)
        if not (world and accumulation and configured):
            raise BaselineError(Codes.INVALID_CONFIG, "UDS plan needs world_size, accumulation and global batch")
        if world * selected * accumulation != configured:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "UDS update batch mismatch: world_size*selected_per_microbatch*accumulation != global_batch_size",
                expected=world * selected * accumulation,
                configured=configured,
            )
        plan_config["training"]["uds"] = dict(uds)
    plan_config["training"]["epochs"] = int(epochs)
    plan_config["training"]["world_size"] = int(plan_config["training"].get("world_size") or max(1, len(gpu_uuids) // 2))
    plan_config["evaluation"] = dict(plan_config.get("evaluation") or {})
    plan_config["evaluation"]["benchmarks"] = {domain: list(benchmarks[domain]) for domain in domains}
    plan_config["evaluation"]["epochs"] = list(evaluation_epochs or range(1, int(epochs) + 1))
    plan_config["runtime"].setdefault("pipeline", {})["enabled"] = True
    pipeline = plan_config["runtime"]["pipeline"]
    pipeline.setdefault("lanes", 2)
    pipeline.setdefault("gpus_per_lane", max(1, len(gpu_uuids) // 2))
    pipeline.setdefault("cpu_grading_workers", 2)
    pipeline.setdefault("base_port", 8000)
    pipeline.setdefault("port_stride", 100)
    if seed is None:
        seed = (config.get("experiment") or {}).get("seeds", [config.get("seed", 0)])[0]
    plan_config["seed"] = int(seed)
    plan_config.setdefault("domains", domains)
    plan_config["approved"] = True
    plan_config.setdefault("hardware", {})["gpu_uuids"] = list(gpu_uuids)
    jobs = []
    pool_manifests = {}
    pool_paths = {}
    empty = output / "empty-selection.jsonl"
    empty.write_text("", encoding="utf-8", newline="\n")
    for domain in domains:
        if domain not in benchmarks:
            raise BaselineError(Codes.INVALID_CONFIG, "No benchmark list for domain", domain=domain)
        jobs.append(
            {
                "job_id": f"{model}-{domain}-initial",
                "model": model,
                "domain": domain,
                "method": "initial",
                "seed": plan_config["seed"],
                "pool_sha256": None,
                "count": 0,
                "ids": [],
                "data": str(empty.resolve()),
                "data_sha256": sha256_file(empty),
                "preview": False,
                "tokenized": True,
                "pool_max_length": max_length,
                "benchmarks": list(benchmarks[domain]),
                "supervised_tokens": 0,
                "learning_rate": None,
                "epochs": 0,
            }
        )
    for entry in selections:
        method = entry["method"]
        pool = PoolView.load(entry["pool"])
        if pool.domain not in domains:
            raise BaselineError(Codes.INVALID_CONFIG, "Selection domain is not in the config", domain=pool.domain)
        if entry.get("online"):
            # Online methods consume the whole frozen pool; the trainer selects
            # per microbatch.  No static subset receipt exists.
            index = {}
            for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = read_json_line(line)
                    index[row["id"]] = row
            ids = list(pool.ids)
            target = selections_dir / f"{method}-{pool.domain}-online.jsonl"
            write_jsonl(target, [index[sample_id] for sample_id in ids])
            materialized = {
                "data": str(target.resolve()),
                "data_sha256": sha256_file(target),
                "ids": ids,
                "count": len(ids),
                "supervised_tokens": sum(int(index[i].get("supervised_tokens") or index[i].get("answer_tokens") or 0) for i in ids),
                "pool_sha256": pool.manifest.get("pool_sha256"),
            }
        else:
            if not entry.get("selection"):
                raise BaselineError(Codes.INVALID_CONFIG, "Offline selection needs a selection directory", method=method)
            materialized = materialize_selection(entry["pool"], entry["selection"], selections_dir / f"{method}-{pool.domain}.jsonl")
        pool_manifests[pool.domain] = pool.manifest.get("pool_sha256")
        pool_paths[pool.domain] = entry["pool"]
        for rate in rates:
            suffix = "" if len(rates) == 1 else "-lr" + format(rate, ".8g")
            jobs.append(
                {
                    "job_id": f"{model}-{pool.domain}-{method}{suffix}",
                    "model": model,
                    "domain": pool.domain,
                    "method": method,
                    "seed": plan_config["seed"],
                    "pool_sha256": materialized["pool_sha256"],
                    "count": materialized["count"],
                    "ids": materialized["ids"],
                    "data": materialized["data"],
                    "data_sha256": materialized["data_sha256"],
                    "selection_artifact": materialized.get("selection_artifact"),
                    "selection_identity": materialized.get("selection_identity"),
                    "preview": False,
                    "tokenized": True,
                    "pool_max_length": max_length,
                    "benchmarks": list(benchmarks[pool.domain]),
                    "supervised_tokens": materialized["supervised_tokens"],
                    "learning_rate": float(rate),
                    "epochs": int(epochs),
                }
            )
    plan = {
        "schema": "ordinary-plan-v1",
        "pools": {domain: str(Path(path).resolve()) for domain, path in pool_paths.items()},
        "synthetic": False,
        "config": plan_config,
        "config_hash": digest(plan_config),
        "jobs": jobs,
        "run_id": run_id(),
        "nice_plan": None,
        "nice_plan_sha256": None,
        "independent_branches": True,
        "label_publication": False,
        "source_code_hash": code_hash(),
    }
    plan["plan_hash"] = digest(plan)
    write_json(output / "plan.json", plan)
    return plan


def execute(plan_path, bindings, *, resume=False):
    """Run the emitted plan through the existing ServerBackend."""
    from ..experiments.ordinary.backend import ServerBackend
    from ..experiments.ordinary.workflow import execute as run_plan

    backend = ServerBackend(bindings)
    try:
        return run_plan(plan_path, backend, resume=resume)
    finally:
        if hasattr(backend, "stop"):
            backend.stop()
