"""Resolve a coding-only baseline short-test bundle from verified site assets.

Does not download, train, call APIs, or modify the supplied assets/configuration.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from self_curate.baselines.common import read_json, write_json, write_jsonl, sha256_file
from self_curate.baselines.data import PoolView
from self_curate.baselines.integration import make_subpool
from self_curate.baselines.splits import family_of, assert_dev_isolated
from self_curate.experiments.ordinary.nice_experiment import as_task
from self_curate.baselines import config as config_module


def model_tokenization_identity(model_path, *, receipt_path=None, bindings=None):
    """Resolve the expected tokenizer/template identity from the model asset.

    The model directory is the trusted source; an optional preparation receipt
    must repeat the same identities and cannot substitute a directory name.
    """
    try:
        from transformers import AutoTokenizer
        from self_curate.preparation.ordinary_tokenization import renderer
    except ImportError as exc:
        raise ValueError("Tokenizer identity verification needs transformers on the CPU preparation host") from exc
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    identity = renderer(tokenizer).identity.to_dict()
    expected = {
        "tokenizer_hash": identity.get("tokenizer_hash"),
        "template_hash": identity.get("template_hash"),
        "tokenizer_id": identity.get("tokenizer_id"),
        "template_id": identity.get("template_id"),
    }
    if not expected["tokenizer_hash"] or not expected["template_hash"]:
        raise ValueError("Model asset did not expose tokenizer/template hashes")
    if receipt_path:
        receipt = read_json(receipt_path)
        for key in ("tokenizer_hash", "template_hash"):
            if receipt.get(key) != expected[key]:
                raise ValueError(f"Preparation receipt {key} differs from the model asset")
        if receipt.get("tokenizer_id") not in (None, expected["tokenizer_id"]):
            raise ValueError("Preparation receipt tokenizer_id differs from the model asset")
        if receipt.get("template_id") not in (None, expected["template_id"]):
            raise ValueError("Preparation receipt template_id differs from the model asset")
    model_binding = ((bindings or {}).get("models") or {}).get("qwen3_4b") or {}
    for key in ("tokenizer_hash", "template_hash"):
        if model_binding.get(key) not in (None, expected[key]):
            raise ValueError(f"Site binding {key} differs from the model asset")
    return expected


def validate_pool_tokenization(pool, model_path, *, receipt_path=None, bindings=None,
                               expected_max_length=None):
    """Require one exact Qwen3-4B tokenizer/template on every frozen row."""
    expected = model_tokenization_identity(model_path, receipt_path=receipt_path, bindings=bindings)
    manifest = pool.manifest
    if manifest.get("tokenized") is not True:
        raise ValueError("Frozen pool is not tokenized; rebuild it with the Qwen3-4B tokenizer")
    if expected_max_length is not None and manifest.get("max_length") != expected_max_length:
        raise ValueError("Frozen pool max_length differs from the short-test preparation cap")
    missing, mixed = [], []
    for example in pool.examples():
        tokenization = example.length_tokenization
        if not isinstance(tokenization, dict) or not example.tokenizer_hash:
            missing.append(example.sample_id)
            continue
        if (tokenization.get("tokenizer_hash") != expected["tokenizer_hash"]
                or tokenization.get("template_hash") != expected["template_hash"]
                or example.tokenizer_hash != expected["tokenizer_hash"]):
            mixed.append(example.sample_id)
    if missing:
        raise ValueError(f"Frozen pool rows lack tokenizer/template identity; rebuild the Qwen3-4B tokenized pool: {missing[:5]}")
    if mixed:
        raise ValueError(f"Frozen pool mixes old/different tokenizer or template identities; rebuild the Qwen3-4B tokenized pool: {mixed[:5]}")
    return expected


def prepare(*, pool_path, output, model_path, proxy_path, bindings_path, gpu_uuids,
            preparation_receipt=None):
    profile = read_json(ROOT / "configs/baselines/short-test.json")
    pool = PoolView.load(pool_path)
    if pool.domain != "coding" or pool.manifest.get("preview"):
        raise ValueError("Supply a real, Qwen3-4B-tokenized coding frozen pool")
    tokenization_identity = validate_pool_tokenization(
        pool, model_path, receipt_path=preparation_receipt,
        bindings=read_json(bindings_path), expected_max_length=profile["shared_warmup"]["max_length"],
    )
    # Asset identity is accepted by the server preflight, not inferred from a directory name.
    for path in (model_path, proxy_path):
        if not (Path(path) / "config.json").is_file():
            raise ValueError(f"Missing local model asset: {path}")
    if len(gpu_uuids) != 4 or len(set(gpu_uuids)) != 4:
        raise ValueError("Supply four distinct, currently idle GPU UUIDs")
    bindings = read_json(bindings_path)
    bound_model = bindings.get("models", {}).get("qwen3_4b") or {}
    if not bound_model.get("path") or Path(bound_model["path"]).resolve() != Path(model_path).resolve():
        raise ValueError("Qwen3-4B path differs from the site model binding")
    template = bindings.get("benchmarks", {}).get("taco_dev")
    if not template:
        raise ValueError("Bindings need an existing verified taco_dev checker registration")
    records = [json.loads(line) for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(r.get("source", {}).get("split") != "train" or not r.get("metadata", {}).get("tests") for r in records):
        raise ValueError("All short-test source records must be TACO train with executable tests")
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError("Use a fresh short-test directory; previous evidence is never overwritten")
    ordered = sorted(records, key=lambda r: r["id"])
    random.Random(profile["seed"]).shuffle(ordered)
    dev, hashes, families = [], set(), set()
    def family(row):
        return family_of(row.get("source"), row.get("metadata"), row["question_hash"])
    for row in ordered:
        if row["question_hash"] not in hashes and family(row) not in families:
            dev.append(row); hashes.add(row["question_hash"]); families.add(family(row))
        if len(dev) == profile["dev_tasks"]:
            break
    if len(dev) != profile["dev_tasks"]:
        raise ValueError("Cannot isolate 20 development problems; do not relax source isolation silently")
    dev_ids = {row["id"] for row in dev}
    candidate = [r for r in records if r["id"] not in dev_ids and r["question_hash"] not in hashes and family(r) not in families]
    if len(candidate) < profile["claude_pool_rows"]:
        raise ValueError("Isolated pool is too small; inspect family metadata rather than duplicate records")
    out.mkdir(parents=True)
    ids_path = out / "candidate-ids.jsonl"
    write_jsonl(ids_path, [{"sample_id": r["id"]} for r in candidate])
    make_subpool(pool.root, ids_path, out / "pool")
    candidate_pool = PoolView.load(out / "pool")
    dev_rows = [{**r, "sample_id": r["id"], "groups": ["taco_dev"]} for r in dev]
    assert_dev_isolated(candidate_pool, dev_rows)
    write_jsonl(out / "selection_dev.jsonl", dev_rows)
    write_jsonl(out / "tasks.jsonl", [as_task(r) for r in dev])
    small_ids = out / "claude-ids.jsonl"
    write_jsonl(small_ids, [{"sample_id": r["id"]} for r in sorted(candidate, key=lambda r:r["id"])[:profile["claude_pool_rows"]]])
    make_subpool(out / "pool", small_ids, out / "claude-pool")
    ordinary = read_json(ROOT / "configs/ordinary/exp001_qwen3_4b.json")
    ordinary.update(experiment="baseline_short_test", approved=True, domains=["coding"])
    ordinary["training"].update(epochs=2, learning_rate=5e-6, learning_rates=[5e-6], world_size=4,
        micro_batch_size=2, gradient_accumulation_steps=8, global_batch_size=32,
        fsdp="native_transformers_fsdp2", save_total_limit=None)
    ordinary["runtime"].setdefault("pipeline", {}).update(enabled=True, lanes=1, gpus_per_lane=4)
    ordinary["runtime"].setdefault("checkpoint_cleanup", {})["enabled"] = False
    ordinary.setdefault("hardware", {})["gpu_uuids"] = list(gpu_uuids)
    ordinary["evaluation"].update(benchmarks={"coding":["taco_dev"]}, final_benchmarks=[], replicas=4,
        tensor_parallel_size=1, max_num_seqs_per_replica=8, max_model_len=16384, gpu_memory_utilization=0.7)
    ordinary["evaluation"]["dev_task_file"] = str(out / "tasks.jsonl")
    ordinary["runtime"]["short_dev"] = {"benchmark":"taco_dev", "task_file": str(out / "tasks.jsonl"),
        "output":str(out / "autoselection-dev")}
    write_json(out / "ordinary.json", ordinary)
    # Bind only the new dev tasks; preserve every existing asset/checker identity.
    template = bindings.get("benchmarks", {}).get("taco_dev")
    if not template:
        raise ValueError("Bindings must already register a verified taco_dev checker; no guessed grader path")
    binding = copy.deepcopy(template)
    binding.update(path=str(out / "tasks.jsonl"), sha256=sha256_file(out / "tasks.jsonl"))
    bindings["benchmarks"]["taco_dev"] = binding
    write_json(out / "bindings.json", bindings)
    config = read_json(ROOT / "configs/baselines/exp-baselines.json")
    config["experiment"].update(name="baseline_short_test", primary_model="qwen3_4b", seeds=[42], reused_results=[])
    config["models"] = {"qwen3_4b":{"model_id":profile["model"]["repo"], "revision":profile["model"]["revision"], "variant":"instruct"}}
    config["data"].update(domains=["coding"], selection_ratio=.05, split_seed=42,
        pool_manifest=str(out / "pool/manifest.json"), final_benchmarks=[])
    config["training"].update(epochs_static=1, epochs=1, learning_rate=5e-6, learning_rates=[5e-6],
        max_seq_length=8192, max_length=8192, effective_update_batch=32, world_size=4,
        micro_batch_size=2, gradient_accumulation_steps=8, global_batch_size=32)
    config["methods"]["enabled"] = ["base","length","superfiltering","less","nice","uds","autoselection_k","claude_code_fixed_pool"]
    config["methods"]["uds"].update(candidate_batch=2, selected_per_microbatch=1, max_seq_length=8192,
        response_token_budget=None, save_at_token_fractions=None, token_budget_gate=False)
    config["methods"]["autoselection_k"].update(max_evaluations=2, n_lhs_seeds=1)
    config["methods"]["claude_code_fixed_pool"]["max_reads"] = profile["claude_pool_rows"]
    config["methods"]["superfiltering"]["scorer"].update(model_path=str(Path(proxy_path).resolve()), context_limit=1024)
    config["runtime"].update(ordinary_config=str(out / "ordinary.json"), bindings=str(out / "bindings.json"),
        dev_evaluator_module="self_curate.baselines.autoselection.short_dev", output_root=str(out), devices=4)
    from self_curate.baselines.opencode_go import apply_profile
    config = apply_profile(config)
    config["approvals"].update(approved=True, benchmarks_locked=False, auto_launch_full_matrix=False)
    config_module.validate(config)
    write_json(out / "baseline.json", config)
    auto_ordinary = copy.deepcopy(ordinary)
    auto_ordinary["training"].update(epochs=1, gradient_accumulation_steps=4)
    write_json(out / "ordinary-auto.json", auto_ordinary)
    auto_config = copy.deepcopy(config)
    auto_config["training"]["gradient_accumulation_steps"] = 4
    auto_config["runtime"]["ordinary_config"] = str(out / "ordinary-auto.json")
    auto_config["runtime"]["candidate_output"] = str(out / "autoselection")
    write_json(out / "baseline-auto.json", auto_config)
    write_json(out / "benchmarks.json", {"coding":["taco_dev"]})
    write_json(out / "short-test-receipt.json", {"schema":"baseline-short-test-preparation-v1", "profile":profile,
        "source_pool":str(pool.root), "source_fingerprint":pool.fingerprint(), "pool_fingerprint":candidate_pool.fingerprint(),
        "candidate_count":len(candidate), "dev_count":len(dev), "quota":config_module.quotas(config,len(candidate))["k"],
        "claude_count":profile["claude_pool_rows"], "source_bindings_sha256":sha256_file(bindings_path),
        "tokenizer_hash":tokenization_identity["tokenizer_hash"], "template_hash":tokenization_identity["template_hash"],
        "note":"Preparation only. Model/tokenizer/asset seals, method-specific pending fields and real services still require server preflight."})
    return str(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "out", "model-path", "proxy-path", "bindings", "gpu-uuids"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--preparation-receipt", help="trusted tokenizer/template preparation receipt")
    args = parser.parse_args()
    print(prepare(pool_path=args.pool, output=args.out, model_path=args.model_path,
                  proxy_path=args.proxy_path, bindings_path=args.bindings,
                  gpu_uuids=args.gpu_uuids.split(","),
                  preparation_receipt=args.preparation_receipt))
