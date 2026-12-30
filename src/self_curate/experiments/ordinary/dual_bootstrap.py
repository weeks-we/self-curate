"""Offline preparation of IF benchmark manifests and the initial CPU adapter."""
import argparse
import os
from pathlib import Path
import tempfile

from .common import digest, read, rows, sha, write
from .benchmarks import prepare_benchmarks
from .exp003_bundle import init_adapter
from .framework_skill_protocol import select_skill_dev, freeze_training_pool
from self_curate.preparation.ordinary import normalize_question


def prepare_inputs(root, config, *, model_path=None, tokenizer=None, pool=None,
                   lengths=None, ifbench_source=None, multi_if_source=None,
                   ifscale_source=None, out_dir=None):
    root = Path(root).resolve()
    assets = root / "assets"
    pool = Path(pool).resolve() if pool else root / "if-pool.jsonl"
    model = Path(model_path).resolve() if model_path else assets / "models/qwen3_4b"
    tokenizer_path = Path(tokenizer).resolve() if tokenizer else model
    lengths_path = Path(lengths).resolve() if lengths else root / "lengths-qwen3_4b.json"
    lengths = read(lengths_path)
    pool_sha = sha(pool)
    receipt = read(str(pool) + ".receipt.json")
    if (pool_sha != receipt["pool_sha256"] or pool_sha != lengths["pool_sha256"]
            or lengths["identity"] != digest({k:v for k,v in lengths.items() if k != "identity"})
            or lengths["missing"] or lengths["tokenizer_hash"] != sha(tokenizer_path / "tokenizer.json")
            or lengths["tokenizer"] != str(tokenizer_path)):
        raise ValueError("Pool, tokenizer or length receipt mismatch")
    data = list(rows(pool))
    if len(data) != 29960 or {r["id"] for r in data} != set(lengths["lengths"]):
        raise ValueError("IF publication IDs or count mismatch")
    out = Path(out_dir).resolve() if out_dir else root / "dual4090"
    out.mkdir(parents=True, exist_ok=True)
    registry = read(Path(config).resolve().with_name("sources_qwen3_4b.json"))["sources"]
    paths = {
        "ifbench": str(Path(ifbench_source).resolve() if ifbench_source
                       else assets / "datasets" / "ifbench"),
        "multi_if": str(Path(multi_if_source).resolve() if multi_if_source
                        else assets / "datasets" / "multi_if"),
        "ifscale": str(Path(ifscale_source).resolve() if ifscale_source
                       else assets / "ifscale"),
    }
    lock = {"sources": {k:registry[k] for k in paths}}
    lock["sources"]["multi_if"]["identity_policy"] = "revision_row_record_v1"
    lock["lock_hash"] = digest(lock)
    dest = out / "if-benchmarks"
    with tempfile.TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / "tasks"
        info = prepare_benchmarks(lock, {"paths":paths,"lock_hash":lock["lock_hash"]}, stage)
        for spec in info.values():
            for key in ("path","excluded_path"):
                if key in spec:
                    spec[key] = str(dest / Path(spec[key]).name)
        manifest = read(stage / "manifest.json")
        manifest["benchmarks"] = info
        write(stage / "manifest.json", manifest)
        if dest.exists():
            for f in stage.iterdir():
                if sha(f) != sha(dest / f.name):
                    raise ValueError("Frozen benchmark changed: " + f.name)
        else:
            stage.rename(dest)
    questions = set()
    for spec in info.values():
        for task in rows(spec["path"]):
            questions.add(task["question_hash"])
            for message in task.get("turns") or []:
                questions.add(digest(normalize_question(message["content"])))
    excluded = sorted(r["id"] for r in data if r["question_hash"] in questions)
    target = out / "benchmark-excluded-ids.txt"
    content = "".join(i+"\n" for i in excluded).encode()
    if target.exists() and target.read_bytes() != content:
        raise ValueError("Existing exclusions differ")
    if not target.exists():
        target.write_bytes(content)
    skills = "format lexical length case language punctuation composition required_content boundary".split()
    dev = select_skill_dev(data, skills=skills, benchmark_ids=excluded)
    if dev["gaps"]:
        raise ValueError(dev["gaps"])
    train = freeze_training_pool(data, max_length=2048, length_by_id=lengths["lengths"],
                                 excluded_ids=set(dev["unique_ids"]), benchmark_ids=excluded)
    print("IF counts", {k:v["count"] for k,v in info.items()}, "excluded",len(excluded),
          "dev",dev["unique_tasks"],"train",len(train["admitted_ids"]),"quotas",train["quotas"],flush=True)
    write(out / "if-split-preview.json", {"dev":dev,"pool_sha256":pool_sha,
          "exclusions_sha256":sha(target),"quotas":train["quotas"]})
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = args.root.resolve()
    cfg = read(args.config)
    if cfg["profile"] != "framework_lora_dual4090":
        raise ValueError("Expected dual4090 profile")
    model = prepare_inputs(root,args.config)
    from self_curate.training.artifacts import checkpoint_fingerprint
    parent = root / "initial/qwen3_4b"
    revision = cfg["model"]["revision"]
    parent.parent.mkdir(parents=True, exist_ok=True)
    if not parent.exists():
        import torch
        torch.manual_seed(cfg["training"]["seed"])
        with tempfile.TemporaryDirectory(dir=parent.parent) as tmp:
            staging = Path(tmp) / "initial"
            staging.mkdir()
            meta = init_adapter(args.config,base=model,tokenizer=model,
                                output=staging/"adapter",model_id="qwen3_4b",revision=revision)
            meta["adapter_path"] = str(parent/"adapter")
            write(staging/"initial-model.json",meta)
            staging.rename(parent)
    meta = read(parent/"initial-model.json")
    if (meta["adapter_hash"] != checkpoint_fingerprint(parent/"adapter")[0]
            or meta["base_fingerprint"] != checkpoint_fingerprint(model)[0]
            or meta["lora"] != cfg["lora"] or meta["model_ref"]["revision"] != revision):
        raise ValueError("Initial model mismatch")
    print("A0",meta["adapter_hash"])
    print("CPU inputs prepared. GPU probes and scoring NOT verified.")


if __name__ == "__main__":
    main()
