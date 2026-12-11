"""Generate real server V3 bundles from versioned configs and explicit assets.

Generation is intentionally separate from preflight/execution: a bundle may be
written with `missing_assets`, approved=false, and then handed to the server
operator.  Placeholders never become a pinned revision or a real run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, write

SCHEMA = "exp002-v3-bundle-v1"
ASSET_KEYS = ("pool", "program", "bindings", "site_module", "model_path",
              "tokenizer", "endpoint", "model_id", "revision", "skill_catalog",
              "initial_adapter", "initial_adapter_hash", "refresh_module",
              "if_generator_module", "if_checker_module", "if_dev_rows",
              "if_dev_usage")


def _missing(config, assets):
    missing = [key for key in ASSET_KEYS if assets.get(key) in (None, "")]
    if not assets.get("revision") or str(assets["revision"]).lower() in (
            "main", "pin_from_local_asset_manifest", "placeholder"):
        missing.append("revision")
    if not assets.get("skill_catalog"):
        missing.append("skill_catalog")
    if config.get("schema") != "ordinary-framework-lora-smoke-v1":
        raise ValueError("Only the framework LoRA smoke config is supported here")
    if config.get("approved") is not False:
        raise ValueError("Generated bundle config must remain approved=false")
    return sorted(set(missing))


def make_bundle(config_path, output, *, assets=None, test_profile=False):
    config = read(config_path)
    assets = dict(assets or {})
    configured = dict(config.get("assets") or {})
    assets = {**configured, **{k: v for k, v in assets.items() if v is not None}}
    missing = _missing(config, assets)
    lora = dict(config["lora"])
    if lora.get("parameterization") != "lora" or not lora.get("base_frozen"):
        raise ValueError("Framework smoke must freeze the base and train LoRA only")
    training = dict(config.get("training") or {})
    training.update({
        "parameterization": "lora", "lora": lora,
        "method": "lora", "world_size": int(lora.get("world_size", 1)),
        "micro_batch_size": int(lora.get("micro_batch_size", 1)),
        "gradient_accumulation_steps": int(lora.get("gradient_accumulation_steps", 1)),
        "global_batch_size": int(lora.get("global_batch_size", 1)),
        "max_length": int(lora.get("max_length", 2048)),
        "gradient_checkpointing": True,
    })
    config = {**config, "training": training}
    bundle = {
        "schema": SCHEMA, "mode": "v3", "execution": "server",
        "test_profile": bool(test_profile), "approved": False,
        "profile": config["profile"], "config": config,
        "domain": assets.get("domain", "if"),
        "model_path": assets.get("model_path"), "pool": assets.get("pool"),
        "program": assets.get("program"), "bindings": assets.get("bindings"),
        "site_module": assets.get("site_module") or
        "self_curate.experiments.ordinary.site_builder",
        "tokenizer": assets.get("tokenizer"),
        "endpoint": assets.get("endpoint"), "model_id": assets.get("model_id"),
        "revision": assets.get("revision"),
        "dev_evaluator_module": assets.get("dev_evaluator_module", "builtin_if"),
        "refresh_module": assets.get("refresh_module"),
        "if_generator_module": assets.get("if_generator_module"),
        "if_checker_module": assets.get("if_checker_module"),
        "if_dev_rows": assets.get("if_dev_rows"),
        "if_dev_usage": assets.get("if_dev_usage"),
        "skill_catalog": list(assets.get("skill_catalog") or ()),
        "round_budgets": list(lora["round_budgets"]),
        "inner_mode": config["inner_mode"], "epoch_policy": {"epochs": 1},
        "dev_count": 8, "improvement_threshold": 0.0,
        "budget": {"token_target": 4096, "token_tolerance": 1.0,
                   "effective_batch": 1, "max_samples": 12},
        "parameterization": "lora", "lora": lora,
        "initial_adapter": assets.get("initial_adapter"),
        "initial_adapter_hash": assets.get("initial_adapter_hash"),
        "missing_assets": missing,
        "bundle_identity": None,
    }
    bundle["bundle_identity"] = digest({k: v for k, v in bundle.items()
                                        if k != "bundle_identity"})
    output = Path(output)
    if output.exists():
        raise FileExistsError("Bundle output is immutable")
    output.mkdir(parents=True)
    write(output / "bundle.json", bundle)
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pool")
    p.add_argument("--program")
    p.add_argument("--bindings")
    p.add_argument("--site-module")
    p.add_argument("--model-path")
    p.add_argument("--tokenizer")
    p.add_argument("--endpoint")
    p.add_argument("--model-id")
    p.add_argument("--revision")
    p.add_argument("--skill", action="append", default=[])
    p.add_argument("--initial-adapter")
    p.add_argument("--initial-adapter-hash")
    p.add_argument("--refresh-module")
    p.add_argument("--if-generator-module")
    p.add_argument("--if-checker-module")
    p.add_argument("--if-dev-rows")
    p.add_argument("--if-dev-usage")
    p.add_argument("--domain", default="if")
    p.add_argument("--test-profile", action="store_true")
    args = parser.parse_args(argv)
    assets = {key.replace("-", "_"): getattr(args, key.replace("-", "_"))
              for key in ("pool", "program", "bindings", "site_module", "model_path",
                          "tokenizer", "endpoint", "model_id", "revision")}
    assets["skill_catalog"] = list(args.skill)
    assets["initial_adapter"] = args.initial_adapter
    assets["initial_adapter_hash"] = args.initial_adapter_hash
    assets["refresh_module"] = args.refresh_module
    assets["if_generator_module"] = args.if_generator_module
    assets["if_checker_module"] = args.if_checker_module
    assets["if_dev_rows"] = args.if_dev_rows
    assets["if_dev_usage"] = args.if_dev_usage
    assets["domain"] = args.domain
    bundle = make_bundle(args.config, args.output, assets=assets,
                         test_profile=args.test_profile)
    print(json.dumps({"output": str(Path(args.output) / "bundle.json"),
                      "missing_assets": bundle["missing_assets"],
                      "bundle_identity": bundle["bundle_identity"]}, indent=2))
    return 0 if not bundle["missing_assets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
