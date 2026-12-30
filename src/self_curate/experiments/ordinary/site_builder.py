"""Configurable real-server site builder for the framework short-test profile.

The execution site supplies data/model paths, bindings and three small adapter
modules (development evaluator, refresh, optional NICE evaluator).  Core V3
flow, role harness and contracts remain in this project.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

from self_curate.agents.smol_client import SmolSharedRoleClient
from self_curate.experiments.ordinary.backend import ServerBackend
from self_curate.experiments.ordinary.common import read, sha
from self_curate.experiments.ordinary.exp002_entry import HFModelStore
from self_curate.experiments.ordinary.v1_factory import BackendTrainer
from self_curate.experiments.ordinary.v3_production import EngineeringAcceptCompleted
from self_curate.agents.context import ContextPolicy, tokenizer_counter
from self_curate.preparation.pool_m1 import frozen_pool_to_records


def _module(spec):
    path = Path(spec)
    if path.is_file():
        name = "_self_curate_site_" + __import__("hashlib").sha256(str(path.resolve()).encode()).hexdigest()[:12]
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        return module
    return __import__(spec, fromlist=["build_dev_evaluator"])


def default_identity_check(model_ref, model_id):
    """Local structural check; real sites must use an endpoint/weights probe."""
    from self_curate.contracts import ModelRef
    return (isinstance(model_ref, ModelRef) and model_ref.base_model_id
            and isinstance(model_id, str) and bool(model_id.strip())
            and (model_ref.parameterization != "lora" or model_ref.adapter_hash))


def _identity_check(bundle):
    value = bundle.get("role_identity_check")
    if callable(value):
        return value
    if isinstance(value, dict):
        module_name = value.get("module")
        function_name = value.get("function") or "check_identity"
        if not module_name:
            raise ValueError("role_identity_check dict needs module/function")
        module = _module(module_name)
        function = getattr(module, function_name, None)
        if not callable(function):
            raise ValueError("role_identity_check module function is not callable")
        return function
    if isinstance(value, str) and ":" in value:
        module_name, function_name = value.split(":", 1)
        function = getattr(_module(module_name), function_name, None)
        if not callable(function):
            raise ValueError("role_identity_check string is not a callable")
        return function
    raise ValueError("role_identity_check must be callable or module:function")


def missing(bundle):
    required = ("bindings", "pool", "program", "config", "model_path", "tokenizer",
                "dev_evaluator_module", "refresh_module", "role_endpoint", "role_model_id",
                "role_identity_check", "model_family", "model_profile")
    gaps = [name for name in required if bundle.get(name) in (None, "", [], {})]
    config_value = None
    if isinstance(bundle.get("config"), dict):
        config_value = bundle["config"]
    elif isinstance(bundle.get("config"), str) and Path(bundle["config"]).is_file():
        try:
            config_value = read(bundle["config"])
        except Exception:
            config_value = None
    profiles = ("framework_full_smoke", "framework_lora_smoke", "framework_lora_lab24",
                "framework_lora_dual4090")
    dual4090 = (config_value is not None
                and config_value.get("profile") == "framework_lora_dual4090")
    if config_value is not None and config_value.get("profile") == "framework_lora_lab24":
        from self_curate.experiments.ordinary.framework_lab24 import lab24_missing
        gaps.extend(lab24_missing(bundle))
    if dual4090:
        from self_curate.experiments.ordinary.framework_dual4090 import dual4090_missing
        gaps.extend(dual4090_missing(bundle))
    if not bundle.get("test_profile") and config_value is not None and not dual4090:
        config = config_value
        if config.get("profile") in profiles:
            from self_curate.training.ordinary import validate_batch_geometry
            training = config["training"]
            world = training["world_size"]
            ids = (config.get("hardware") or {}).get("gpu_uuids") or []
            if len(ids) != world or len(set(ids)) != world or not all(ids):
                gaps.append("hardware.gpu_uuids")
            if (world not in ((1,) if bundle.get("parameterization") == "lora" else (4, 8))
                    or validate_batch_geometry(training, world) != 32):
                gaps.append("training.batch_geometry")
    for name in ("bindings", "model_path", "tokenizer", "pool", "config", "program"):
        value = bundle.get(name)
        if value and isinstance(value, str) and not Path(value).exists():
            gaps.append(name + ":missing_file")
    for name in ("dev_evaluator_module", "refresh_module", "acceptance_module",
                 "nice_evaluator_module"):
        value = bundle.get(name)
        if value and isinstance(value, str) and value.endswith(".py") and not Path(value).is_file():
            gaps.append(name + ":missing_file")
    endpoint = bundle.get("role_endpoint")
    if endpoint and not str(endpoint).startswith(("http://", "https://")):
        gaps.append("role_endpoint:not_http")
    if bundle.get("model_family") and bundle["model_family"] not in (
            "qwen3", "qwen3_5", "llama3", "mistral", "deepseek"):
        gaps.append("model_family:unsupported")
    profile_key = bundle.get("model_profile")
    if profile_key:
        try:
            from self_curate.experiments.ordinary.model_profiles import (
                MODEL_PROFILES, validate_framework_config, validate_profile_metadata,
            )
            if profile_key not in MODEL_PROFILES:
                gaps.append("model_profile:unsupported")
            else:
                expected = MODEL_PROFILES[profile_key]
                if bundle.get("model_family") != expected["family"]:
                    gaps.append("model_profile:model_family_mismatch")
                if config_value is not None:
                    meta = None
                    if isinstance(config_value, dict):
                        meta = (config_value.get("model")
                                if isinstance(config_value.get("model"), dict)
                                else config_value.get("model_metadata"))
                    if isinstance(meta, dict):
                        validate_profile_metadata(profile_key, meta,
                                                  require_tool_parser=False)
                    if isinstance(config_value, dict):
                        validate_framework_config(config_value, profile_key=profile_key)
        except Exception:
            gaps.append("model_profile:config_mismatch")
    if bundle.get("role_identity_check"):
        try:
            if not callable(_identity_check(bundle)):
                gaps.append("role_identity_check:not_callable")
            elif (not bundle.get("test_profile")
                  and str(bundle["role_identity_check"]).endswith("default_identity_check")):
                gaps.append("role_identity_check:requires_real_endpoint_probe")
        except Exception:
            gaps.append("role_identity_check:not_callable")
    if bundle.get("dev_evaluator_module") == "builtin_if":
        for name in ("if_generator_module", "if_checker_module", "if_dev_rows",
                     "if_dev_usage"):
            if bundle.get(name) in (None, "", [], {}):
                gaps.append(name)
    if bundle.get("parameterization") == "lora":
        for name in ("lora", "initial_adapter", "initial_adapter_hash"):
            if bundle.get(name) in (None, "", [], {}):
                gaps.append(name)
        if bundle.get("initial_adapter") and not Path(bundle["initial_adapter"]).exists():
            gaps.append("initial_adapter:missing_file")
    try:
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            scoring_calibration_missing,
        )
        gaps.extend(scoring_calibration_missing(bundle))
    except Exception as exc:
        gaps.append("scoring_calibration:check_failed:" + type(exc).__name__)
    return sorted(set(gaps))


def resolve_site_guided_forms(bundle):
    """Resolve guided forms consistently from bundle or embedded config."""
    if not isinstance(bundle, dict):
        return None
    guided = bundle.get("guided_forms")
    if guided is None:
        config = bundle.get("config")
        if isinstance(config, dict):
            candidate = config.get("guided_forms")
            if isinstance(candidate, dict):
                guided = candidate
    if guided is None:
        return None
    from self_curate.agents.knowledge_forms import normalize_guided_forms_config
    return normalize_guided_forms_config(guided, source="bundle/embedded-config guided_forms")


def build_site(*, bundle, output):
    gaps = missing(bundle)
    if gaps:
        raise ValueError("Missing real-site fields: " + ", ".join(gaps))
    bindings = read(bundle["bindings"])
    config = read(bundle["config"]) if isinstance(bundle["config"], str) else dict(bundle["config"])
    lab24 = config.get("profile") == "framework_lora_lab24"
    dual4090 = config.get("profile") == "framework_lora_dual4090"
    if dual4090:
        # Coordinator stays CUDA-free before tokenizer/store/service setup.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["NVIDIA_VISIBLE_DEVICES"] = ""
        from self_curate.experiments.ordinary.device_env import sanitize_ray_env_inplace
        sanitize_ray_env_inplace(tmpdir=Path(output) / "dual4090" / "ray-parent-tmp")
    backend = ServerBackend(
        bindings, execution_profile=("framework_lora_lab24" if lab24 else
                                     "framework_lora_dual4090" if dual4090 else
                                     "framework_lora_smoke"
                                     if bundle.get("parameterization") == "lora"
                                     else "ordinary_full"))
    initial = backend.initial(config)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"], local_files_only=True)
    from self_curate.preparation.ordinary_tokenization import (
        RequestTemplateTokenizer, renderer,
    )
    from self_curate.experiments.ordinary.model_profiles import (
        MODEL_PROFILES, validate_tokenizer_profile,
    )
    profile_key = bundle["model_profile"]
    tokenizer_check = validate_tokenizer_profile(tokenizer, profile_key)
    pool = Path(bundle["pool"])
    rows = [json.loads(line) for line in (pool / "pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    records = frozen_pool_to_records(rows, domain=bundle["domain"], tokenizer=tokenizer)
    tokenizer_identity = renderer(tokenizer).identity
    from self_curate.experiments.ordinary.framework_scoring_assets import (
        validate_scoring_calibration_bundle,
    )
    validate_scoring_calibration_bundle(
        bundle, tokenizer_identity=tokenizer_identity, check_plan=True)
    request_tokenizer = RequestTemplateTokenizer(
        tokenizer,
        chat_template_kwargs=dict(MODEL_PROFILES[profile_key]["request_chat_template_kwargs"]),
        identity=tokenizer_identity)
    from self_curate.contracts import ModelRef
    parameterization = bundle.get("parameterization", "full")
    weights_hash = initial["identity"]
    if parameterization == "lora":
        from self_curate.training.artifacts import (
            checkpoint_fingerprint, materialize_private_snapshot,
        )
        source = Path(initial["base_path"])
        if any(path.is_symlink() for path in source.rglob("*")):
            private = Path(output) / "_assets" / "base"
            allowed_root = (source.parent.parent
                            if source.parent.name == "snapshots" else source.parent)
            _, weights_hash = materialize_private_snapshot(
                source, private, allowed_root=allowed_root)
            initial["base_path"] = str(private)
        else:
            weights_hash = checkpoint_fingerprint(source)[0]
    model_ref = ModelRef(
        base_model_id=bundle.get("model_id", config["model"]),
        revision=bundle.get("revision", "server"),
        weights_hash=weights_hash, tokenizer=tokenizer_identity,
        parameterization=parameterization,
        adapter_hash=bundle.get("initial_adapter_hash"))
    if parameterization == "lora":
        from self_curate.training.peft_store import LoRASettings, PeftModelStore
        if not bundle.get("initial_adapter"):
            raise ValueError("LoRA site needs initial_adapter path")
        store = PeftModelStore(
            base_path=initial["base_path"], initial_model=model_ref,
            initial_adapter=bundle["initial_adapter"],
            settings=LoRASettings.from_dict(bundle["lora"]),
            dtype=bundle.get("dtype", "bfloat16"), loader=initial["loader"],
            base_fingerprint=weights_hash)
    else:
        paths = {model_ref.model_hash: initial["base_path"], initial["identity"]: initial["base_path"]}
        store = HFModelStore(paths, device=bundle.get("device", "cuda"),
                             dtype=bundle.get("dtype", "bfloat16"))
    trainer = BackendTrainer(backend=backend, config=config, records=rows, output=Path(output) / "train")
    if bundle["dev_evaluator_module"] == "builtin_if":
        from self_curate.experiments.ordinary.framework_adapters import build_if_dev_adapter
        generator_module = _module(bundle["if_generator_module"])
        checker_module = _module(bundle["if_checker_module"])
        if not hasattr(generator_module, "generate") or not hasattr(checker_module, "check"):
            raise ValueError("builtin IF adapters need generate/check callables")
        dev_rows = [json.loads(line) for line in
                    Path(bundle["if_dev_rows"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        dev = build_if_dev_adapter(
            rows=dev_rows, generator=generator_module.generate,
            checker=checker_module.check, output=Path(output) / "dev",
            usage=bundle.get("if_dev_usage"))
    else:
        dev_module = _module(bundle["dev_evaluator_module"])
        if not hasattr(dev_module, "build_dev_evaluator"):
            raise ValueError("Development adapter must expose build_dev_evaluator")
        dev = dev_module.build_dev_evaluator(bundle=bundle, output=Path(output) / "dev")
    refresh_module = _module(bundle["refresh_module"])
    if not hasattr(refresh_module, "build_refresh"):
        raise ValueError("Refresh adapter must expose build_refresh")
    import inspect
    builder = refresh_module.build_refresh
    params = inspect.signature(builder).parameters
    kwargs = dict(bundle=bundle, records=records, output=Path(output) / "refresh")
    # The runtime registers accepted checkpoints on this same store each round.
    if "store" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs["store"] = store
    refresh = builder(**kwargs)
    nice = None
    if bundle.get("nice_evaluator_module") and not dual4090:
        if bundle.get("parameterization") == "full":
            from self_curate.experiments.ordinary.framework_full_contract import (
                validate_full_nice_module, wrap_full_nice_evaluator,
            )
            validate_full_nice_module(str(bundle["nice_evaluator_module"]), bundle=bundle)
            nice_module = _module(bundle["nice_evaluator_module"])
            nice = wrap_full_nice_evaluator(
                nice_module.build_nice_evaluator(bundle=bundle, output=Path(output) / "nice"))
        else:
            nice_module = _module(bundle["nice_evaluator_module"])
            nice = nice_module.build_nice_evaluator(bundle=bundle, output=Path(output) / "nice")

    identity_check = _identity_check(bundle)

    guided_forms = resolve_site_guided_forms(bundle)
    from self_curate.agents.ordinary import make_role_client

    def role_client_factory(model_ref, tools_by_role):
        return make_role_client(
            model_ref, endpoint=bundle["role_endpoint"], model_id=bundle["role_model_id"],
            output=Path(output) / "roles", tools_by_role=tools_by_role,
            identity_check=identity_check,
            proxy_test=bool(bundle.get("proxy_test")), model_family=bundle.get("model_family"),
            model_profile=bundle.get("model_profile"),
            max_tokens=int(bundle.get("context_output_reserve", 2048)),
            guided_forms=guided_forms,
        )

    acceptance = (EngineeringAcceptCompleted()
                  if bundle.get("acceptance") == "accept_completed" else None)
    if acceptance is None:
        acc_module = _module(bundle["acceptance_module"])
        acceptance = acc_module.build_acceptance(bundle=bundle)
    site = {
        "backend": backend, "records": records, "rows": rows, "initial": initial,
        "store": store, "model_ref": model_ref,
        "trainer": trainer, "dev_evaluator": dev, "refresh": refresh,
        "role_client_factory": role_client_factory, "acceptance": acceptance,
        "nice_evaluator": nice, "synthetic": bool(bundle.get("synthetic")),
        "proxy_test": bool(bundle.get("proxy_test")),
        "scoring_calibration": bundle.get("scoring_calibration"),
        "model_family": bundle.get("model_family"),
        "model_profile": bundle.get("model_profile"),
        "tokenizer": tokenizer,
        "request_tokenizer": request_tokenizer,
        "tokenizer_profile_check": tokenizer_check,
        "prompts": bundle.get("prompts", "configs/ordinary/prompts"),
        "context_policy": ContextPolicy(
            limit=int(bundle.get("context_tokens", 16384)),
            output_reserve=int(bundle.get("context_output_reserve", 2048)),
            margin_tokens=int(bundle.get("context_margin", 64)),
        ),
        "token_counter": tokenizer_counter(request_tokenizer, kind="transformers"),
    }
    if lab24:
        from self_curate.experiments.ordinary.framework_lab24 import attach_lab24_site
        site = attach_lab24_site(
            site, bundle=bundle, config=config, backend=backend, store=store,
            output=Path(output), initial_model=initial, model_ref=model_ref)
    elif dual4090:
        from self_curate.experiments.ordinary.framework_dual4090 import (
            attach_dual4090_site,
        )
        site = attach_dual4090_site(
            site, bundle=bundle, config=config, backend=backend, store=store,
            output=Path(output), initial_model=initial, model_ref=model_ref)
    return site
