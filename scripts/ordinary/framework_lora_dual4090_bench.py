#!/usr/bin/env python3
"""Initial/Final frozen IF benchmark runner for the explicit dual4090 profile.

Reuses ServerBackend.evaluate and existing frozen benchmark/task/grader assets
through the dual4090 compute-card backend proxy.  Benchmark outputs are kept in
an independent directory and never enter V3 role/NICE optimization state.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_CODE / "src"))
# The benchmark coordinator never touches CUDA; child vLLM/torch processes get
# their own explicit single-card env from the dual4090 runtime.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

from self_curate.contracts import ModelRef
from self_curate.contracts.parsing import model_ref as parse_model_ref
from self_curate.experiments.ordinary.common import digest, read, sha, write
from self_curate.experiments.ordinary.framework_dual4090 import (
    Dual4090Error, PROFILE, resolved_bundle_settings, validate_config,
)
from self_curate.experiments.ordinary.framework_lab24 import Lab24Error
from self_curate.experiments.ordinary.site_builder import build_site
from self_curate.training.artifacts import checkpoint_fingerprint

DEFAULT_BENCHMARKS = ("ifbench", "multi_if", "ifscale")


def _model_dict(ref, *, adapter, base_path, adapter_fp):
    return {
        "identity": ref.model_hash,
        "base_identity": ref.weights_hash,
        "weights_hash": ref.weights_hash,
        "base_path": str(Path(base_path).resolve()),
        "adapter": str(Path(adapter).resolve()),
        "adapter_hash": ref.adapter_hash,
        "adapter_fingerprint": adapter_fp,
        "parameterization": "lora",
        "model_ref": ref.to_dict(),
    }


def _initial_model(site, bundle):
    ref = site["model_ref"]
    adapter = Path(bundle["initial_adapter"]).resolve()
    adapter_fp = checkpoint_fingerprint(adapter)[0]
    if ref.adapter_hash != adapter_fp:
        raise Dual4090Error("Initial adapter hash differs from bundle identity")
    base_path = site["initial"]["base_path"]
    return _model_dict(ref, adapter=adapter, base_path=base_path, adapter_fp=adapter_fp)


def _round_checkpoint(state, state_path, index):
    rounds = state.get("rounds", [])
    if state.get("complete") is not True or [r["round"] for r in rounds] != [1,2,3] or index not in (1,2,3):
        raise Dual4090Error("Round benchmarks require three committed rounds")
    row = rounds[index-1]
    stage = read(Path(state_path).parent / f"round-{index}" / "v3-stage.json")
    trained = stage["trained"]
    model = trained["model_ref"]
    if (stage["stage"] != "committed" or stage["identity"] !=
            {key: row[key] for key in ("round", "program_hash", "batch_id", "training_order")}
            or stage["decision"]["outcome"] != row["decision"]
            or trained["training_order"] != row["training_order"]
            or trained["model_hash"] != model["identity"]
            or trained["cost_receipt_hash"] != row["cost_receipt_hash"]
            or (row["decision"] == "accept" and model != row["model_after"])):
        raise Dual4090Error("Committed round disagrees with trained checkpoint", round=index)
    return model


def _final_model(site, bundle, state_path, round_index=None):
    state = read(state_path)
    if state.get("complete") is not True:
        raise Dual4090Error("Final benchmark requires a complete V3 state", state=str(state_path))
    current = (_round_checkpoint(state, state_path, round_index)
               if round_index is not None else state.get("current_model"))
    if not isinstance(current, dict):
        raise Dual4090Error("V3 state has no current_model", state=str(state_path))
    nested = current.get("model_ref") if isinstance(current.get("model_ref"), dict) else None
    base_ref = site["model_ref"]
    if nested and nested.get("base_model_id") and nested.get("schema_version"):
        ref = parse_model_ref(nested)
    else:
        adapter_hash = current.get("adapter_hash")
        if not adapter_hash:
            raise Dual4090Error("Final current_model lacks adapter_hash")
        ref = ModelRef(
            base_model_id=base_ref.base_model_id,
            revision=base_ref.revision,
            weights_hash=(current.get("weights_hash")
                          or current.get("base_identity")
                          or base_ref.weights_hash),
            tokenizer=base_ref.tokenizer,
            parameterization="lora",
            adapter_hash=adapter_hash,
        )
    adapter = current.get("adapter") or current.get("base_path")
    if not adapter or not Path(adapter).is_dir():
        raise Dual4090Error("Final current_model adapter path is missing", adapter=adapter)
    adapter_fp = checkpoint_fingerprint(Path(adapter))[0]
    if round_index is not None and (
            not nested or ref.model_hash != current["identity"] or ref.adapter_hash != adapter_fp
            or ref.weights_hash != base_ref.weights_hash or ref.tokenizer != base_ref.tokenizer
            or ref.revision != base_ref.revision or ref.base_model_id != base_ref.base_model_id):
        raise Dual4090Error("Checkpoint fingerprint or base identity mismatch")
    base_path = site["initial"]["base_path"]
    manager = site["dual4090_manager"]
    manager._store_record({
        "identity": ref.model_hash,
        "base_identity": ref.weights_hash,
        "base_path": str(Path(base_path).resolve()),
        "adapter": str(Path(adapter).resolve()),
        "adapter_hash": ref.adapter_hash,
        "adapter_fingerprint": adapter_fp,
        "parameterization": "lora",
        "model_ref": ref.to_dict(),
    }, [ref.model_hash, ref.adapter_hash, current.get("identity"),
        current.get("model_hash"), adapter_fp])
    return _model_dict(ref, adapter=adapter, base_path=base_path, adapter_fp=adapter_fp)


def _evaluation_config(bundle, config, serving):
    role_id = bundle.get("role_model_id") or bundle.get("model_id") or "lora-role"
    evaluation = {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": int(serving["context_output_reserve"]),
        "math_max_tokens": int(serving["context_output_reserve"]),
        "model_family": bundle.get("model_family"),
        "thinking": False,
        "replicas": 1,
        "tensor_parallel_size": 1,
        "max_num_seqs_per_replica": int(serving["max_num_seqs"]),
        "max_model_len": int(serving["max_model_len"]),
        "gpu_memory_utilization": float(serving["gpu_memory_utilization"]),
        "max_num_batched_tokens": int(serving["max_num_batched_tokens"]),
        "enable_tool_calling": bool(serving.get("enable_tool_calling", True)),
        "enable_chunked_prefill": bool(serving.get("enable_chunked_prefill", True)),
        "tool_parser": serving.get("tool_parser"),
        "runtime_lora_switching": True,
        "max_lora_rank": int(serving.get("max_lora_rank", 16)),
        "served_model_name": role_id + "-base",
        "lora_module_name": role_id,
        "selection_on_test": False,
        "final_benchmark_visible_to_roles": False,
    }
    merged = copy.deepcopy(config)
    merged["evaluation"] = evaluation
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description="dual4090 Initial/Final IF benchmark runner")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--stage", choices=("initial", "final"), required=True)
    parser.add_argument("--round-index", type=int, choices=(1,2,3))
    parser.add_argument("--state", help="v3-state.json for final stage")
    parser.add_argument("--output", required=True)
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.round_index and args.stage != "final":
        parser.error("--round-index requires --stage final")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = read(args.bundle)
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle["config"])
    validate_config(config)
    serving, low_memory = resolved_bundle_settings(bundle)
    benchmarks = list(args.benchmark or DEFAULT_BENCHMARKS)
    bindings_path = bundle.get("bindings")
    if not bindings_path or not Path(bindings_path).is_file():
        raise Dual4090Error("Missing bindings for benchmark evaluation",
                            path=bindings_path, missing=["bindings"])
    bindings = read(bindings_path)
    benchmark_assets = bindings.get("benchmarks") or {}
    missing = [name for name in benchmarks
               if name not in benchmark_assets
               or not benchmark_assets[name].get("path")
               or not Path(benchmark_assets[name]["path"]).is_file()]
    if missing:
        raise Dual4090Error("Benchmark assets are missing; refusing to substitute tasks",
                            missing=missing)
    site_output = output / "site-state"
    site = build_site(bundle=bundle, output=site_output)
    manager = site["dual4090_manager"]
    summary = {
        "schema": "framework-lora-dual4090-benchmark-run-v1",
        "profile": PROFILE,
        "stage": args.stage,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle": str(Path(args.bundle).resolve()),
        "output": str(output.resolve()),
        "benchmarks": {},
        "role_context_updated": False,
        "note": ("Frozen IF benchmark evaluation on the compute card through the "
                 "existing ServerBackend/generate/grader; results stay outside V3 "
                 "role/NICE optimization state."),
    }
    try:
        if args.stage == "initial":
            model = _initial_model(site, bundle)
        else:
            if not args.state or not Path(args.state).is_file():
                raise Dual4090Error("Final benchmark requires --state v3-state.json")
            model = _final_model(site, bundle, args.state, args.round_index)
            if args.round_index:
                summary["trained_round"] = args.round_index
                pin = output / "checkpoint-pin.json"
                identity = {"round":args.round_index, "model":model["identity"],
                            "bindings":sha(bindings_path), "config":digest(config)}
                if pin.exists() and read(pin) != identity:
                    raise Dual4090Error("Benchmark output belongs to a different checkpoint")
                if not pin.exists():
                    if (output / "evals").exists():
                        raise Dual4090Error("Cannot resume unpinned benchmark outputs")
                    write(pin, identity)
        summary["model"] = model
        eval_config = _evaluation_config(bundle, config, serving)
        backend = site["backend"]
        for benchmark in benchmarks:
            dataset = benchmark_assets[benchmark]
            tasks_path = Path(dataset["path"])
            if dataset.get("sha256") and sha(tasks_path) != dataset["sha256"]:
                raise Dual4090Error("Frozen benchmark task file changed", benchmark=benchmark)
            job = {"data": str(tasks_path), "data_sha256": sha(tasks_path),
                   "benchmark": benchmark}
            prior = output / "receipts" / (benchmark + ".json")
            if args.round_index and args.resume and prior.is_file():
                receipt = read(prior)
                backend.verify_result(receipt["result"])
                if (receipt["benchmark"] != benchmark or receipt["tasks_sha256"] != job["data_sha256"]
                        or receipt["model_hash"] != model["identity"]
                        or receipt["adapter_fingerprint"] != model["adapter_fingerprint"]
                        or read(receipt["result"]["cost_path"])["model_identity"] != model["identity"]):
                    raise Dual4090Error("Saved benchmark identity mismatch")
                summary["benchmarks"][benchmark] = receipt
                continue
            result = backend.evaluate(
                job, eval_config, copy.deepcopy(model), benchmark,
                output / "evals", resume=bool(args.resume))
            backend.verify_result(result)
            receipt = {
                "benchmark": benchmark,
                "tasks_path": str(tasks_path.resolve()),
                "tasks_sha256": sha(tasks_path),
                "result": result,
                "model_hash": model["identity"],
                "adapter": model["adapter"],
                "adapter_fingerprint": model["adapter_fingerprint"],
                "monetary_cost": None,
                "monetary_cost_status": "missing_see_evaluation_cost_receipt",
            }
            write(output / "receipts" / (benchmark + ".json"), receipt)
            summary["benchmarks"][benchmark] = receipt
            print(json.dumps({"benchmark": benchmark, "result": result,
                              "model_hash": model["identity"]}, ensure_ascii=False),
                  flush=True)
        summary["gpu_cost_receipt"] = str((manager.root / "gpu-cost.json").resolve())
        write(output / ("summary-" + args.stage + ".json"), summary)
        return 0
    finally:
        manager.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Lab24Error as exc:
        print(json.dumps({"status": "blocked", "error": str(exc),
                          "details": getattr(exc, "details", {})},
                         ensure_ascii=False, default=str), file=sys.stderr)
        raise SystemExit(2)
