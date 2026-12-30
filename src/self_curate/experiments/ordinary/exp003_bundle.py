"""Generate real server V3 bundles from versioned configs and explicit assets.

Generation is intentionally separate from preflight/execution: a bundle may be
written with `missing_assets`, approved=false, and then handed to the server
operator.  Placeholders never become a pinned revision or a real run.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, write

SCHEMA = "exp002-v3-bundle-v1"
ASSET_KEYS = ("pool", "program", "bindings", "site_module", "model_path",
              "tokenizer", "endpoint", "model_id", "revision",
              "skill_catalog", "initial_adapter", "initial_adapter_hash",
              "refresh_module", "if_generator_module", "if_checker_module",
              "if_dev_rows", "if_dev_usage")


def _missing(config, assets):
    if config.get("schema") not in ("ordinary-framework-lora-smoke-v1",
                                    "ordinary-framework-full-smoke-v1"):
        raise ValueError("Unsupported framework smoke config schema")
    if config.get("approved") is not False:
        raise ValueError("Generated bundle config must remain approved=false")
    missing = [key for key in ASSET_KEYS if assets.get(key) in (None, "", [], {})]
    if not assets.get("revision") or str(assets["revision"]).lower() in (
            "main", "pin_from_local_asset_manifest", "placeholder"):
        missing.append("revision")
    return sorted(set(missing))


def make_bundle(config_path, output, *, assets=None, test_profile=False):
    config = read(config_path)
    lab24 = None
    dual4090 = None
    if config.get("profile") == "framework_lora_lab24":
        from .framework_lab24 import validate_config as validate_lab24
        lab24 = validate_lab24(config)
    elif config.get("profile") == "framework_lora_dual4090":
        from .framework_dual4090 import validate_config as validate_dual4090
        dual4090 = validate_dual4090(config)
    assets = dict(assets or {})
    configured = dict(config.get("assets") or {})
    assets = {**configured, **{k: v for k, v in assets.items() if v is not None}}
    missing = _missing(config, assets)
    full = config.get("schema") == "ordinary-framework-full-smoke-v1"
    lora = {} if full else dict(config["lora"])
    if not full and (lora.get("parameterization") != "lora"
                     or not lora.get("base_frozen")):
        raise ValueError("Framework LoRA smoke must freeze the base and train LoRA only")
    from self_curate.experiments.ordinary.framework_skill_protocol import (
        quota_plan,
    )
    pool_size = assets.get("pool_size")
    if pool_size is not None:
        quota = quota_plan(int(pool_size))
        round_budgets = list(quota["quotas"])
    else:
        round_budgets = list(config.get("round_budgets") or lora.get(
            "round_budgets") or ())
        quota = None
    if not round_budgets:
        raise ValueError(
            "The 10% round quota must be frozen from a real pool size; "
            "do not hardcode [2,2,2] in production")
    training = dict(config.get("training") or {})
    training.update({
        "parameterization": "full" if full else "lora",
        **({} if full else {"lora": lora}),
        "method": "full" if full else "lora",
        "world_size": int((lora or training).get("world_size", 1)),
        "micro_batch_size": int((lora or training).get("micro_batch_size", 1)),
        "gradient_accumulation_steps": int(
            (lora or training).get("gradient_accumulation_steps", 1)),
        "global_batch_size": int((lora or training).get("global_batch_size", 1)),
        "max_length": int((lora or training).get("max_length", 8192 if full else 2048)),
        "epochs": int(training.get("epochs", 1)),
        # Explicit config epoch is authoritative; legacy configs default to 1.
        "learning_rate": float(training.get("learning_rate", 5e-6)),
        "seed": int(training.get("seed", 42)),
        "weight_decay": float(training.get("weight_decay", 0.01)),
        "warmup_ratio": float(training.get("warmup_ratio", 0.03)),
        "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
        "save_strategy": "epoch", "save_total_limit": 1,
        "logging_steps": training.get('logging_steps',1),
        "dataloader_num_workers": int(training.get("dataloader_num_workers", 0)),
        "gradient_checkpointing": True, "bf16": True,
        "pad_to_multiple_of": int(training.get("pad_to_multiple_of", 8)),
        "supervision_policy": training.get("supervision_policy",
                                            "last_assistant_only_v1"),
        "max_grad_norm": float(training.get("max_grad_norm", 1.0)),
    })
    from self_curate.training.ordinary import validate_batch_geometry
    world = assets.get("world_size") or training["world_size"]
    if world not in ((4, 8) if full else (1,)):
        raise ValueError("Full needs 4 or 8 GPUs; LoRA needs 1")
    if world != training["world_size"]:
        training["world_size"] = world
        training["gradient_accumulation_steps"] = 32 // (world * training["micro_batch_size"])
    if validate_batch_geometry(training, world) != 32:
        raise ValueError("Framework outer SFT requires global batch 32")
    gpu_ids = list(assets.get("gpu_uuids") or [])
    if dual4090 is not None:
        role_uuid = assets.get("role_gpu_uuid")
        compute_uuid = assets.get("compute_gpu_uuid")
        if not role_uuid or not compute_uuid:
            raise ValueError(
                "Dual4090 bundle requires explicit role_gpu_uuid and compute_gpu_uuid")
        from .framework_dual4090 import _validate_device_pair
        _validate_device_pair({"role_gpu_uuid": role_uuid,
                               "compute_gpu_uuid": compute_uuid})
        if gpu_ids:
            raise ValueError(
                "Dual4090 uses hardware.role_gpu_uuid/compute_gpu_uuid, not a single-gpu gpu_uuids list")
    config["resources"] = {**config.get("resources", {}),
                           "gpus": (2 if dual4090 is not None else world)}
    config["seed"] = training["seed"]
    config["domains"] = [assets.get("domain", "if")]
    if gpu_ids:
        if len(gpu_ids) != world or len(set(gpu_ids)) != world or not all(gpu_ids):
            raise ValueError("Expected one distinct GPU UUID per rank")
        config["hardware"] = {"gpu_uuids": gpu_ids}
    if dual4090 is not None:
        config["hardware"] = {"role_gpu_uuid": role_uuid,
                              "compute_gpu_uuid": compute_uuid}
    model_metadata = dict(config.get("model") or {})
    if assets.get("model_key") and not test_profile:
        from .exp003_six_run import MODELS, FAMILIES
        key = assets["model_key"]
        if key not in MODELS:
            raise ValueError("Unknown framework model")
        if (assets.get("revision") not in (None, MODELS[key]["revision"])
                or assets.get("model_family") not in (None, FAMILIES[key])):
            raise ValueError("Model family/revision differs from the six-run plan")
        model_metadata.update(hf=MODELS[key]["repo"], family=FAMILIES[key],
                              revision=MODELS[key]["revision"])
    config = {**config, "model_metadata": model_metadata,
              "model": assets.get("model_key", "qwen3_4b"),
              "training": training}
    from .model_profiles import PROFILE_KEYS, ModelProfileError, validate_profile_metadata
    model_profile = assets.get("model_key")
    if model_profile not in PROFILE_KEYS:
        model_profile = None
    if model_profile and not test_profile:
        meta_input = {key: model_metadata.get(key)
                      for key in ("hf", "revision", "family", "thinking")}
        validate_profile_metadata(model_profile, meta_input,
                                  require_tool_parser=False)
        serving_cfg = config.get("serving")
        if isinstance(serving_cfg, dict) and "tool_parser" in serving_cfg:
            from .model_profiles import MODEL_PROFILES
            if serving_cfg["tool_parser"] != MODEL_PROFILES[model_profile]["tool_parser"]:
                raise ModelProfileError(
                    "Bundle serving tool_parser differs from explicit model profile",
                    profile=model_profile,
                    expected=MODEL_PROFILES[model_profile]["tool_parser"],
                    actual=serving_cfg.get("tool_parser"))
    guided_block = None
    if config.get("guided_forms") is not None:
        from self_curate.agents.knowledge_forms import (
            guided_block_from_config, GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
        )
        guided_block = guided_block_from_config(config)
        if guided_block is None or not guided_block.get("enabled"):
            raise ValueError("guided_forms must be explicitly enabled with the new protocol")
        domain_value = assets.get("domain") or (
            (config.get("domains") or ["if"])[0] if isinstance(config.get("domains"), list)
            and config.get("domains") else "if")
        from self_curate.agents.knowledge_forms import resolve_domain
        canonical_domain = resolve_domain(config_domain=domain_value)
        if guided_block.get("domain") not in (None, canonical_domain):
            raise ValueError("guided_forms domain differs from bundle domain")
        guided_block["domain"] = canonical_domain
    elif os.environ.get("SELF_CURATE_GUIDED_FORMS") == "1":
        raise ValueError(
            "SELF_CURATE_GUIDED_FORMS=1 requires an explicit config guided_forms "
            "block with protocol, knowledge_forms_version and domain; the bundle "
            "must freeze them and will not silently fall back to the legacy protocol")
    scoring_calibration = None
    raw_calibration = config.get("scoring_calibration")
    if raw_calibration is not None:
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            normalize_scoring_calibration_config, validate_scoring_calibration_binding,
        )
        scoring_calibration = normalize_scoring_calibration_config(
            raw_calibration, source=str(config_path))
        if scoring_calibration and scoring_calibration.get("enabled"):
            binding = assets.get("scoring_calibration")
            if not isinstance(binding, dict):
                raise ValueError(
                    "scoring_calibration enabled config requires framework_prepare "
                    "resolved pool/lengths/exclusions/template/plan binding")
            validate_scoring_calibration_binding(
                binding, check_plan=True, config_value=config)
            if Path(binding.get("config_path", "")).resolve() != Path(config_path).resolve():
                raise ValueError("Scoring calibration binding belongs to another config path")
            scoring_calibration = binding
    bundle = {
        "schema": SCHEMA, "mode": "v3", "execution": "server",
        "test_profile": bool(test_profile),
        "proxy_test": bool(test_profile), "approved": False,
        "profile": config["profile"], "config": config,
        "acceptance": config["acceptance"],
        "domain": assets.get("domain", "if"),
        "model_path": assets.get("model_path"), "pool": assets.get("pool"),
        "program": assets.get("program"), "bindings": assets.get("bindings"),
        "site_module": assets.get("site_module") or
        "self_curate.experiments.ordinary.site_builder",
        "tokenizer": assets.get("tokenizer"),
        "role_endpoint": assets.get("role_endpoint") or assets.get("endpoint"),
        "role_model_id": assets.get("role_model_id") or assets.get("model_id"),
        "model_family": assets.get("model_family") or
        (config.get("model_metadata") or {}).get("family"),
        "model_profile": model_profile,
        "role_identity_check": assets.get("role_identity_check") or
        "self_curate.experiments.ordinary.site_builder:default_identity_check",
        "revision": assets.get("revision"),
        "dev_evaluator_module": assets.get("dev_evaluator_module", "builtin_if"),
        "refresh_module": assets.get("refresh_module"),
        "if_generator_module": assets.get("if_generator_module"),
        "if_checker_module": assets.get("if_checker_module"),
        "if_dev_rows": assets.get("if_dev_rows"),
        "if_dev_usage": assets.get("if_dev_usage"),
        "nice_evaluator_module": assets.get("nice_evaluator_module"),
        "skill_catalog": list(assets.get("skill_catalog") or ()),
        "protocol": config.get("protocol") or "skill_conditioned_v1",
        "history_protocol": (config.get("history_protocol")
                             or "structured_round_v1"),
        **({"guided_forms": guided_block,
            "interaction_protocol": GUIDED_FORMS_PROTOCOL,
            "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION}
           if guided_block else {}),
        "round_budgets": round_budgets,
        "quota": quota,
        "pool_size": (int(pool_size) if pool_size is not None else None),
        "inner_mode": config["inner_mode"],
        "nice_rollouts": int(config.get("nice_rollouts", 1 if not full else 4)),
        "dev_per_skill": int(config.get("dev_per_skill", 20)),
        "epoch_policy": {"epochs": int(training["epochs"])},
        "dev_count": int(config.get("dev_count", 20)),
        "improvement_threshold": 0.0,
        "run_initial_dev": True,
        "budget": {"token_target": int(training.get("max_length") or (8192 if full else 2048)),
                   "token_tolerance": 0.9,
                   "effective_batch": 1, "max_samples": (
                       max(round_budgets) if round_budgets else 12)},
        "context_tokens": int(config.get(
            "agent_context_tokens",
            lora.get("agent_context_tokens", 16384 if full else 8192))),
        "context_tokens_max": int(config.get(
            "agent_context_tokens_max", lora.get("agent_context_tokens_max", 32768))),
        "context_limits": list(config.get("context_limits") or
                               [8192, 16384, 32768]),
        "parameterization": "full" if full else "lora",
        "lora": lora or None,
        "scoring_assets": dict(assets.get("scoring_assets") or {}),
        **({"scoring_calibration": scoring_calibration}
           if scoring_calibration is not None else {}),
        "initial_adapter": assets.get("initial_adapter"),
        "initial_adapter_hash": assets.get("initial_adapter_hash"),
        "missing_assets": missing,
        "bundle_identity": None,
    }
    if lab24 is not None:
        bundle["serving"] = copy.deepcopy(lab24["serving"])
        bundle["low_memory"] = copy.deepcopy(lab24["low_memory"])
        bundle["context_output_reserve"] = int(lab24["serving"]["context_output_reserve"])
        bundle["context_margin"] = int(lab24["serving"]["context_margin"])
        if training.get("gradient_checkpointing") is not True:
            raise ValueError("lab24 trainer did not receive gradient_checkpointing=true")
    if dual4090 is not None:
        bundle["serving"] = copy.deepcopy(dual4090["serving"])
        bundle["low_memory"] = copy.deepcopy(dual4090["low_memory"])
        bundle["hardware"] = {
            "role_gpu_uuid": config["hardware"]["role_gpu_uuid"],
            "compute_gpu_uuid": config["hardware"]["compute_gpu_uuid"],
        }
        bundle["context_output_reserve"] = int(dual4090["serving"]["context_output_reserve"])
        bundle["context_margin"] = int(dual4090["serving"]["context_margin"])
        if training.get("gradient_checkpointing") is not True:
            raise ValueError("dual4090 trainer did not receive gradient_checkpointing=true")
    bundle["missing_assets"] = []
    from self_curate.experiments.ordinary.site_builder import missing as site_missing
    gaps = set(site_missing(bundle))
    if not assets.get("revision") or str(assets["revision"]).lower() in (
            "main", "pin_from_local_asset_manifest", "placeholder"):
        gaps.add("revision")
    bundle["missing_assets"] = sorted(gaps)
    bundle["bundle_identity"] = digest({k: v for k, v in bundle.items()
                                        if k != "bundle_identity"})
    output = Path(output)
    if output.exists():
        raise FileExistsError("Bundle output is immutable")
    output.mkdir(parents=True)
    write(output / "bundle.json", bundle)
    return bundle


def init_adapter(config_path, *, base, tokenizer, output, model_id, revision,
                 loader="AutoModelForCausalLM", dtype="bfloat16"):
    """Publish the common initial LoRA adapter and its composite ModelRef."""
    from self_curate.contracts import ModelRef
    from self_curate.preparation.ordinary_tokenization import renderer
    from self_curate.training.artifacts import checkpoint_fingerprint
    from self_curate.training.peft_store import LoRASettings, initialize_adapter
    import torch
    import transformers
    config = read(config_path)
    settings = LoRASettings.from_dict(config["lora"])
    tokenizer_ref = renderer(transformers.AutoTokenizer.from_pretrained(
        tokenizer, local_files_only=True)).identity
    base = Path(base)
    if any(path.is_symlink() for path in base.rglob("*")):
        from self_curate.training.artifacts import materialize_private_snapshot
        private = Path(output).parent / "base-private"
        allowed_root = (base.parent.parent if base.parent.name == "snapshots"
                        else base.parent)
        _, base_fp = materialize_private_snapshot(
            base, private, allowed_root=allowed_root)
        base = private
    else:
        base_fp = checkpoint_fingerprint(base)[0]
    model_cls = getattr(transformers, loader)
    model = model_cls.from_pretrained(base, local_files_only=True,
                                      dtype=getattr(torch, dtype))
    adapter_fp = initialize_adapter(model, output, settings,
                                    base_model_id=model_id, revision=revision)
    reference = ModelRef(model_id, revision, base_fp, tokenizer_ref,
                         parameterization="lora", adapter_hash=adapter_fp)
    manifest = {
        "schema": "framework-lora-initial-v1",
        "model_ref": reference.to_dict(),
        "base_path": str(Path(base).resolve()),
        "base_fingerprint": base_fp,
        "adapter_path": str(Path(output).resolve()),
        "adapter_hash": adapter_fp,
        "lora": config["lora"],
    }
    write(Path(output).parent / "initial-model.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    scoring = sub.add_parser("import-scoring-asset")
    scoring.add_argument("--receipt", required=True)
    scoring.add_argument("--model-identity", required=True)
    scoring.add_argument("--adapter-hash", default="")
    scoring.add_argument("--output", required=True)
    scoring.add_argument("--parameter-order", action="append", default=[])
    scoring.add_argument("--warmup-data-sha")
    scoring.add_argument("--warmup-config-hash")
    init = sub.add_parser("init-adapter")
    init.add_argument("--config", required=True)
    init.add_argument("--base", required=True)
    init.add_argument("--tokenizer", required=True)
    init.add_argument("--output", required=True)
    init.add_argument("--model-id", required=True)
    init.add_argument("--revision", required=True)
    init.add_argument("--loader", default="AutoModelForCausalLM")
    init.add_argument("--dtype", default="bfloat16")
    p = sub.add_parser("make")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--world-size", type=int, choices=(1, 4, 8))
    p.add_argument("--gpu-uuid", action="append")
    p.add_argument("--pool")
    p.add_argument("--program")
    p.add_argument("--bindings")
    p.add_argument("--site-module")
    p.add_argument("--model-path")
    p.add_argument("--tokenizer")
    p.add_argument("--endpoint")
    p.add_argument("--model-id")
    p.add_argument("--role-endpoint")
    p.add_argument("--role-model-id")
    p.add_argument("--role-identity-check")
    p.add_argument("--model-family", default="qwen3")
    p.add_argument("--scoring-model-ref")
    p.add_argument("--scoring-adam-receipt")
    p.add_argument("--scoring-adam-identity")
    p.add_argument("--scoring-coordinates")
    p.add_argument("--scoring-parameter-order", action="append", default=[])
    p.add_argument("--scoring-step", type=int, default=1)
    p.add_argument("--revision")
    p.add_argument("--skill", action="append", default=[])
    p.add_argument("--initial-adapter")
    p.add_argument("--initial-adapter-hash")
    p.add_argument("--role-gpu-uuid")
    p.add_argument("--compute-gpu-uuid")
    p.add_argument("--refresh-module")
    p.add_argument("--if-generator-module")
    p.add_argument("--if-checker-module")
    p.add_argument("--if-dev-rows")
    p.add_argument("--if-dev-usage")
    p.add_argument("--domain", default="if")
    p.add_argument("--model-key", default="qwen3_4b")
    p.add_argument("--test-profile", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "import-scoring-asset":
        from self_curate.training.peft_store import load as load_named
        from self_curate.experiments.ordinary.nice_optimizer import create as create_receipt
        from self_curate.experiments.ordinary.framework_adapters import export_scoring_asset
        raw = read(args.receipt) if Path(args.receipt).suffix == ".json" else None
        if raw and raw.get("schema") == "nice-named-adam-v1":
            receipt = raw
        else:
            data_sha = (raw.get("warmup_data_sha256") if raw
                        else args.warmup_data_sha)
            config_hash = (raw.get("warmup_config_hash") if raw
                           else args.warmup_config_hash)
            if not data_sha or not config_hash:
                raise ValueError("New Adam state needs warmup data/config identities")
            receipt = create_receipt(args.receipt, args.model_identity,
                                     data_sha, config_hash)
        value = export_scoring_asset(
            receipt=receipt, model_identity=args.model_identity,
            adapter_hash=(args.adapter_hash or None), output=args.output,
            parameter_order=tuple(args.parameter_order) or None)
        print(json.dumps(value, indent=2))
        return 0
    if args.command == "init-adapter":
        value = init_adapter(args.config, base=args.base, tokenizer=args.tokenizer,
                             output=args.output, model_id=args.model_id,
                             revision=args.revision, loader=args.loader,
                             dtype=args.dtype)
        print(json.dumps(value, indent=2))
        return 0
    assets = {key.replace("-", "_"): getattr(args, key.replace("-", "_"))
              for key in ("pool", "program", "bindings", "site_module", "model_path",
                          "tokenizer", "endpoint", "model_id", "revision")}
    assets.update(world_size=args.world_size, gpu_uuids=args.gpu_uuid)
    assets["role_gpu_uuid"] = args.role_gpu_uuid
    assets["compute_gpu_uuid"] = args.compute_gpu_uuid
    assets["skill_catalog"] = list(args.skill)
    assets["initial_adapter"] = args.initial_adapter
    assets["initial_adapter_hash"] = args.initial_adapter_hash
    assets["refresh_module"] = args.refresh_module
    assets["if_generator_module"] = args.if_generator_module
    assets["if_checker_module"] = args.if_checker_module
    assets["if_dev_rows"] = args.if_dev_rows
    assets["if_dev_usage"] = args.if_dev_usage
    assets["domain"] = args.domain
    assets["model_key"] = args.model_key
    assets["role_endpoint"] = args.role_endpoint
    assets["role_model_id"] = args.role_model_id
    assets["role_identity_check"] = args.role_identity_check
    assets["model_family"] = args.model_family
    assets["scoring_assets"] = {
        "scoring_model_ref": ({"adam_model_identity": args.scoring_adam_identity}
                              if args.scoring_model_ref or args.scoring_adam_identity
                              else None),
        "adam_receipt": args.scoring_adam_receipt,
        "adam_identity": args.scoring_adam_identity,
        "coordinates": args.scoring_coordinates,
        "parameter_order": list(args.scoring_parameter_order),
        "step": args.scoring_step,
    }
    bundle = make_bundle(args.config, args.output, assets=assets,
                         test_profile=args.test_profile)
    print(json.dumps({"output": str(Path(args.output) / "bundle.json"),
                      "missing_assets": bundle["missing_assets"],
                      "bundle_identity": bundle["bundle_identity"]}, indent=2))
    return 0 if not bundle["missing_assets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
