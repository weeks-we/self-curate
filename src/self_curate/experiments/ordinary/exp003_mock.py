"""Deterministic mock consumption of the EXP003 48+54 branch plan.

This is *not* model training.  It proves that the frozen plan expands into real
train/evaluate/cleanup node identities and that the mock backend consumes the
same branch geometry.  Every receipt is explicitly synthetic.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from self_curate.experiments.ordinary.backend import MockBackend
from self_curate.experiments.ordinary.common import digest, read, sha, write
from self_curate.experiments.ordinary.exp003_plan import branch_key, validate_plan

SCHEMA = "ordinary-exp003-mock-state-v1"


def _branch_key(branch):
    return branch_key(branch)


def _train_config(branch):
    return {
        "schema": "ordinary-exp003-mock-config-v1", "seed": 42, "model": branch["model"],
        "training": {
            "learning_rate": branch["learning_rate"], "epochs": branch["epochs"],
            "global_batch_size": branch["global_batch_size"],
            "max_length": branch["max_length"],
            "micro_batch_size": branch["micro_batch_size"],
            "gradient_accumulation_steps": branch["gradient_accumulation_steps"],
        },
    }


def _job(branch):
    return {
        "job_id": "exp003-mock-" + _branch_key(branch)[:12],
        "data_sha256": digest({"data": branch["data"], "domain": branch["domain"],
                               "model": branch["model"]}),
        "count": 100000, "data": "mock://" + branch["data"],
        "benchmarks": list(branch["benchmarks"]),
    }


def _node_cost(branch, epoch, benchmark):
    return {
        "schema": "exp003-mock-cost-v1", "synthetic": True,
        "branch": _branch_key(branch), "epoch": epoch, "benchmark": benchmark,
        "seconds": 0.01, "input_tokens": 1, "output_tokens": 1,
    }


def _load_state(output, plan):
    path = Path(output) / "state.json"
    if not path.exists():
        return {"schema": SCHEMA, "plan_hash": plan["plan_hash"],
                "backend": "mock", "synthetic": True, "completed": {},
                "pending": None}
    state = read(path)
    if state.get("plan_hash") != plan["plan_hash"] or state.get("backend") != "mock":
        raise ValueError("EXP003 mock resume identity changed")
    return state


def execute(plan_path, output, *, resume=False, stop_after=None, keys=None):
    plan = validate_plan(plan_path)
    selected = set(keys) if keys is not None else None
    branches = [branch for branch in plan["branches"]
                if selected is None or _branch_key(branch) in selected]
    if selected is not None:
        missing = selected - {_branch_key(branch) for branch in branches}
        if missing:
            raise ValueError("EXP003 plan has no branches for keys: " + str(sorted(missing)))
    output = Path(output)
    state_path = output / "state.json"
    if output.exists() and state_path.exists() and not resume:
        raise ValueError("EXP003 mock output exists; request resume")
    output.mkdir(parents=True, exist_ok=True)
    state = _load_state(output, plan)
    backend = MockBackend()
    processed = 0
    for branch in branches:
        key = _branch_key(branch)
        if key in state["completed"]:
            receipt = read(Path(state["completed"][key]["receipt"]))
            if receipt.get("plan_hash") != plan["plan_hash"] or receipt.get("branch") != key:
                raise ValueError("EXP003 mock branch receipt changed")
            continue
        if stop_after is not None and processed >= stop_after:
            raise RuntimeError("EXP003 mock injected stop after " + str(stop_after) + " branch(es)")
        folder = output / "branches" / key
        folder.mkdir(parents=True, exist_ok=True)
        state["pending"] = {"branch": key, "phase": "train"}
        write(state_path, state)
        config = _train_config(branch)
        job = _job(branch)
        trained = backend.train(job, config, folder / "training", resume=resume)
        checkpoints = []
        for epoch in range(1, branch["epochs"] + 1):
            checkpoint = folder / "training" / ("checkpoint-" + str(epoch))
            checkpoint.mkdir(parents=True, exist_ok=True)
            write(checkpoint / "mock-epoch.json",
                  {"epoch": epoch, "branch": key, "synthetic": True})
            checkpoints.append(str(checkpoint))
        evaluations = {}
        state["pending"] = {"branch": key, "phase": "evaluate"}
        write(state_path, state)
        for epoch in branch["eval_epochs"]:
            stage = next(item for item in trained["epoch_checkpoints"]
                         if item["epoch"] == epoch)
            for benchmark in branch["benchmarks"]:
                stage_folder = folder / "evaluations" / ("epoch-" + str(epoch).zfill(2))
                stage_folder.mkdir(parents=True, exist_ok=True)
                result = backend.evaluate(job, config, stage["model"], benchmark,
                                          stage_folder, resume=resume)
                cost_path = stage_folder / (benchmark + "-cost.json")
                write(cost_path, _node_cost(branch, epoch, benchmark))
                result = {**result, "cost_path": str(cost_path.resolve()),
                          "cost_sha256": sha(cost_path)}
                backend.verify_result(result)
                evaluations[str(epoch) + "/" + benchmark] = result
        # Every evaluation/cost identity is verified before retiring checkpoints.
        for result in evaluations.values():
            backend.verify_result(result)
        stop = {"schema": "exp003-service-stop-v1", "branch": key,
                "synthetic": True, "all_evaluations_verified": True}
        write(folder / "service-stop.json", stop)
        retired = []
        files = {}
        for path in checkpoints:
            path = Path(path)
            files[path.name] = {str(p.relative_to(path)): sha(p)
                                for p in path.rglob("*") if p.is_file()}
            retired.append(str(path))
        retirement = {"schema": "exp003-retirement-v1", "branch": key,
                      "synthetic": True, "evaluations": sorted(evaluations),
                      "checkpoints": retired, "files": files}
        write(folder / "retirement.json", retirement)
        for path in retired:
            path = Path(path)
            if not path.is_dir() or not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unsafe EXP003 mock retirement path")
            shutil.rmtree(path)
        if any(Path(path).exists() for path in retired):
            raise ValueError("EXP003 mock checkpoint retirement failed")
        receipt = {"schema": "exp003-branch-mock-v1", "plan_hash": plan["plan_hash"],
                   "branch": key, "config": config, "training": trained,
                   "evaluations": evaluations, "retired": len(retired),
                   "synthetic": True}
        receipt_path = folder / "branch-receipt.json"
        write(receipt_path, receipt)
        state["completed"][key] = {"receipt": str(receipt_path.resolve()),
                                   "receipt_sha256": sha(receipt_path),
                                   "nodes": len(evaluations)}
        state["pending"] = None
        write(state_path, state)
        processed += 1
    summary = {
        "schema": "exp003-mock-summary-v1", "plan_hash": plan["plan_hash"],
        "synthetic": True, "branches": len(state["completed"]),
        "expected_branches": len(branches),
        "old": sum(1 for b in branches if b["data"] == "old"),
        "new": sum(1 for b in branches if b["data"] == "new"),
        "evaluation_nodes": sum(item["nodes"] for item in state["completed"].values()),
        "retired_checkpoints": sum(
            read(Path(item["receipt"]))["retired"] for item in state["completed"].values()),
    }
    if summary["branches"] != summary["expected_branches"]:
        raise ValueError("EXP003 mock did not consume every branch")
    write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(execute(args.plan, args.output, resume=args.resume,
                             stop_after=args.stop_after), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
