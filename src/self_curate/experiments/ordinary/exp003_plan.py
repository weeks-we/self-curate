"""Expand the independent EXP003 profile into ordinary production jobs.

This keeps the legacy EXP001 loader semantics untouched.  The plan records
actual model/domain/method/LR/epoch/benchmark-node/global-batch identities and
can be consumed by the existing ordinary executor after asset binding.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

from self_curate.experiments.ordinary.common import digest, write, read, sha, rows, jsonl, run_id

SCHEMA = "ordinary-exp003-plan-v1"
MODEL_KEYS = ("qwen3_4b", "llama8b", "mistral7b")


def branch_key(branch):
    return digest({k: branch[k] for k in ("data", "model", "domain", "method",
                                          "epochs", "learning_rate")})


def expand(config):
    if config.get("schema") != "ordinary-exp003-three-model-v1":
        raise ValueError("Unsupported EXP003 config schema")
    training = config["training"]
    branches = []
    for data_kind, spec in (("old", config["old_data"]), ("new", config["new_data"])):
        for model in spec["models"]:
            if model not in config["models"]:
                raise ValueError("Unknown model in matrix: " + model)
            for domain in spec["domains"]:
                for method, epochs in spec["methods"].items():
                    for lr in spec["learning_rates"]:
                        branches.append({
                            "data": data_kind, "model": model, "domain": domain,
                            "method": method, "epochs": int(epochs), "learning_rate": float(lr),
                            "global_batch_size": training["global_batch_size"],
                            "max_length": training["max_length"],
                            "micro_batch_size": training["micro_batch_size"],
                            "gradient_accumulation_steps": training["gradient_accumulation_steps"],
                            "benchmarks": list(config["benchmarks"][domain]),
                            "eval_epochs": ([int(epochs)] if data_kind == "old"
                                            else list(range(1, int(epochs) + 1))),
                            "epoch_reporting": spec.get("epoch_reporting"),
                            "approved": False,
                        })
    expected = {"old": config["old_data"]["branches"], "new": config["new_data"]["branches"]}
    actual = {k: sum(1 for b in branches if b["data"] == k) for k in expected}
    if actual != expected:
        raise ValueError(f"EXP003 matrix expansion mismatch: {actual} != {expected}")
    return branches


def training_plan(config_path, output, pools, selection_files=None):
    from .workflow import code_hash
    config = read(config_path)
    if config.get("schema") != "ordinary-exp003-three-model-v1":
        raise ValueError("Unsupported EXP003 config schema")
    branches = expand(config)
    jobs = []
    missing = []
    root = Path(output)
    if root.exists():
        raise FileExistsError("Training plan output exists")
    root.mkdir(parents=True)
    materialized = {}
    for branch in branches:
        key = branch_key(branch)
        pool_key = branch["data"] + ":" + branch["domain"]
        pool = (pools or {}).get(pool_key)
        if not pool or not Path(pool).is_dir():
            missing.append(pool_key)
        manifest = None
        data = Path(pool).resolve() / "pool.jsonl" if pool else None
        if data is not None and data.is_file():
            manifest = read(Path(pool).resolve() / "manifest.json")
        elif pool:
            missing.append(pool_key)
        count = 0
        if manifest is not None:
            if manifest.get('synthetic') or manifest.get('preview'):
                raise ValueError('Formal plan cannot consume a synthetic/preview pool')
            expected = manifest.get('pool_sha256') or manifest.get('files', {}).get('pool.jsonl')
            if not expected or sha(data) != expected:
                raise ValueError('Pool manifest checksum mismatch: ' + pool_key)
            cache_key = (pool_key, branch['method'])
            if cache_key not in materialized:
                values = list(rows(data))
                ids = [r['id'] for r in values]
                if len(ids) != len(set(ids)):
                    raise ValueError('Duplicate pool IDs')
                values.sort(key=lambda r: (digest({'seed': config['seed'], 'id': r['id']}), r['id']))
                fraction = 1.0 if branch['method'] == 'full' else int(branch['method'][6:]) / 100
                selected = values[:int(len(values) * fraction)]
                frozen_ids = (selection_files or {}).get(pool_key + ':' + branch['method'])
                if frozen_ids:
                    raw = read(frozen_ids)
                    wanted = raw if isinstance(raw, list) else raw['ids']
                    index = {r['id']:r for r in values}
                    if len(wanted)!=len(set(wanted)) or len(wanted)!=len(selected) or not set(wanted)<=set(index):
                        raise ValueError('Historical selection does not match admitted pool/quota')
                    selected = [index[i] for i in wanted]
                if not selected:
                    raise ValueError('Empty training subset')
                subset = root / 'selections' / (digest(list(cache_key)) + '.jsonl')
                jsonl(subset, selected)
                materialized[cache_key] = (subset.resolve(), len(selected))
            data, count = materialized[cache_key]
        job = {
            **branch, "job_id": key, "data_kind": branch["data"],
            "data": str(data) if data else None,
            "data_sha256": sha(data) if data and data.is_file() else None,
            "pool_manifest": str(Path(pool).resolve() / "manifest.json") if pool else None,
            "count": count,
            "ids": [r['id'] for r in rows(data)] if count else [],
            "pool_max_length": config["training"]["max_length"],
            "approved": False, "preview": manifest is None,
            "tokenized": bool((manifest or {}).get("tokenizers") or (manifest or {}).get('tokenized')),
        }
        jobs.append(job)
    for kind in ('old','new'):
        for domain in config['benchmarks']:
            previous=set()
            for method in ('random10','random20','random30','full'):
                entry=materialized.get((kind+':'+domain,method))
                if entry:
                    current={r['id'] for r in rows(entry[0])}
                    if not previous<=current:raise ValueError('Random selections are not nested')
                    previous=current
    payload = {
        "schema": "ordinary-exp003-training-plan-v1",
        "source_code_hash": code_hash(),
        "run_id": run_id(),
        "config": str(Path(config_path).resolve()),
        "config_hash": digest(config),
        "pools": dict(sorted((pools or {}).items())),
        "selection_inputs": {k:{'path':str(Path(p).resolve()),'sha256':sha(p)} for k,p in (selection_files or {}).items()},
        "branches": jobs, "missing_pools": sorted(set(missing)),
        "counts": {"total": len(jobs),
                   "old": sum(j["data_kind"] == "old" for j in jobs),
                   "new": sum(j["data_kind"] == "new" for j in jobs)},
        "approved": False, "profile": "exp003_three_models",
    }
    payload["plan_hash"] = digest({k: v for k, v in payload.items() if k != "plan_hash"})
    write(root / "plan.json", payload)
    return payload


def plan(config_path, output):
    config = read(config_path)
    branches = expand(config)
    if (config["training"]["micro_batch_size"]
            * config["training"]["gradient_accumulation_steps"]
            * int(config["training"].get("world_size", 1))
            != config["training"]["global_batch_size"]):
        raise ValueError("EXP003 effective global batch differs from declared global size")
    payload = {
        "schema": SCHEMA, "config": str(Path(config_path).resolve()),
        "config_hash": digest(config), "seed": config["seed"],
        "branches": branches, "counts": {"total": len(branches), "old": 48, "new": 54},
        "approved": False, "profile": "exp003_three_models",
        "note": "New profile; legacy EXP001/EXP002 loaders are not silently reused.",
    }
    payload["plan_hash"] = digest(payload)
    root = Path(output)
    if root.exists():
        raise FileExistsError("Plan output exists")
    root.mkdir(parents=True)
    write(root / "plan.json", payload)
    return payload


def validate_plan(path):
    payload = read(path)
    if payload.get("schema") != SCHEMA:
        raise ValueError("Unsupported EXP003 plan schema")
    if payload.get("plan_hash") != digest({k: v for k, v in payload.items() if k != "plan_hash"}):
        raise ValueError("EXP003 plan was modified")
    if payload.get("counts") != {"total": 102, "old": 48, "new": 54}:
        raise ValueError("EXP003 plan branch counts changed")
    for branch in payload["branches"]:
        if branch["model"] not in MODEL_KEYS:
            raise ValueError("Unknown model in plan")
        if branch["global_batch_size"] != 32 or branch["max_length"] != 8192:
            raise ValueError("EXP003 plan geometry changed")
        expected_eval = ([branch["epochs"]] if branch["data"] == "old"
                          else list(range(1, branch["epochs"] + 1)))
        if branch.get("eval_epochs") != expected_eval or not branch.get("benchmarks"):
            raise ValueError("EXP003 plan evaluation nodes changed")
        if branch["approved"]:
            raise ValueError("New profile cannot be pre-approved")
    return payload


def select_branches(payload, *, models=(), domains=(), data=None):
    selected = []
    for branch in payload["branches"]:
        if models and branch["model"] not in models:
            continue
        if domains and branch["domain"] not in domains:
            continue
        if data and branch["data"] != data:
            continue
        selected.append(branch)
    if not selected:
        raise ValueError("Branch selection is empty")
    return selected


def run(plan_path, output, *, models=(), domains=(), data=None,
        preflight_only=False, resume=False, mock=False, bundle_dir=None):
    payload = validate_plan(plan_path)
    branches = select_branches(payload, models=models, domains=domains, data=data)
    if mock:
        from .exp003_mock import execute as execute_mock
        return execute_mock(plan_path, output, resume=resume,
                            keys={branch_key(branch) for branch in branches})
    if not preflight_only and not payload.get("approved"):
        raise ValueError("Real EXP003 execution needs an explicitly approved plan")
    if not bundle_dir:
        raise ValueError("Real EXP003 execution needs --bundle-dir with one frozen bundle per branch")
    from .v3_production import build_v3_bundle, preflight_server_v3_bundle
    results = []
    missing = []
    for branch in branches:
        key = branch_key(branch)
        bundle = Path(bundle_dir) / (key + ".json")
        if not bundle.is_file():
            missing.append({"branch": key, "bundle": str(bundle)})
            continue
        branch_output = Path(output) / key
        if preflight_only:
            report = preflight_server_v3_bundle(bundle, output=branch_output)
            results.append({"branch": key, "status": report.get("status"),
                            "missing": report.get("missing") or []})
            if report.get("missing"):
                missing.append({"branch": key, "missing": report["missing"]})
        else:
            state = build_v3_bundle(bundle, output=branch_output, resume=resume)
            results.append({"branch": key, "state": str(state)})
    summary = {"schema": "ordinary-exp003-run-v1", "selected": len(branches),
               "preflight_only": bool(preflight_only), "mock": bool(mock),
               "results": results, "missing": missing}
    Path(output).mkdir(parents=True, exist_ok=True)
    write(Path(output) / "run-summary.json", summary)
    if missing:
        raise ValueError("EXP003 run has missing assets: " + str(missing))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("validate")
    p.add_argument("--plan", required=True)
    p = sub.add_parser("training-plan")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pool", action="append", default=[],
                   help="data:domain=/path/to/prepared-pool")
    p.add_argument('--selection',action='append',default=[],help='data:domain:method=/path/to/ids.json (array or {ids:[...]})')
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--models", action="append", default=[])
    p.add_argument("--domains", action="append", default=[])
    p.add_argument("--data", choices=("old", "new"))
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--bundle-dir")
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = plan(args.config, args.output)
        print(json.dumps({"count": result["counts"], "output": args.output}))
    elif args.command == "validate":
        result = validate_plan(args.plan)
        print(json.dumps({"count": result["counts"]}))
    elif args.command == "training-plan":
        pools = {}
        for item in args.pool:
            if "=" not in item:
                raise SystemExit("--pool must be data:domain=/path")
            key, path = item.split("=", 1)
            pools[key] = path
        selections=dict(v.split('=',1) for v in args.selection)
        result = training_plan(args.config, args.output, pools, selections)
        print(json.dumps({"count": result["counts"],
                          "missing_pools": result["missing_pools"]}))
    else:
        result = run(args.plan, args.output, models=tuple(args.models),
                     domains=tuple(args.domains), data=args.data,
                     preflight_only=args.preflight_only, resume=args.resume,
                     mock=args.mock, bundle_dir=args.bundle_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "results"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
