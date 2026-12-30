"""Explicit formal startup path for the three target-model agent profiles.

``framework_dual4090`` remains the frozen Qwen3-4B LoRA laboratory runtime and
is intentionally not generalized.  This module supplies the common, explicit
entry for Qwen3-4B, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 full
framework roles: versioned guided configs, validated vLLM launch args,
tokenizer/template checks at the site, and bundle-route validation.

No weights are downloaded and no GPU work runs at import time.  A launch plan
records which checks are static and which remain execution-site acceptance.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import digest, read, write
from .model_profiles import (
    MODEL_PROFILES, PROFILE_KEYS, ModelProfileError, build_vllm_launch_args,
    profile, validate_framework_config, validate_launch_environment,
    validate_model_directory, validate_profile_metadata, validate_tokenizer_profile,
)

SCHEMA = "ordinary-three-model-agent-launch-plan-v1"
PROFILE_CONFIGS = {
    "qwen3_4b": "configs/ordinary/exp002_agent_qwen3_4b.json",
    "llama8b": "configs/ordinary/exp002_agent_llama8b.json",
    "mistral7b": "configs/ordinary/exp002_agent_mistral7b.json",
}


def _root(root=None):
    return Path(root) if root is not None else Path(__file__).resolve().parents[4]


def agent_config_path(model_key, *, root=None):
    if model_key not in PROFILE_CONFIGS:
        raise ModelProfileError("No explicit three-model agent config for profile",
                                profile=model_key, allowed=list(PROFILE_KEYS))
    path = _root(root) / PROFILE_CONFIGS[model_key]
    if not path.is_file():
        raise ModelProfileError("Three-model agent config is missing",
                                profile=model_key, path=str(path))
    return path


def validate_agent_config(model_key, *, root=None):
    path = agent_config_path(model_key, root=root)
    config = read(path)
    expected = profile(model_key)
    model = config.get("model") or {}
    validate_profile_metadata(model_key, model, require_tool_parser=False)
    if model.get("hf") != expected["hf"] or model.get("revision") != expected["revision"] \
            or model.get("family") != expected["family"]:
        raise ModelProfileError("Agent config model identity differs from profile",
                                profile=model_key)
    if config.get("model_profile") not in (None, model_key):
        raise ModelProfileError("Agent config declares another model profile",
                                profile=model_key, actual=config.get("model_profile"))
    if config.get("schema") != "ordinary-framework-full-smoke-v1":
        raise ModelProfileError("Three-model formal agent config must be full-parameter profile",
                                profile=model_key, schema=config.get("schema"))
    guided = config.get("guided_forms")
    if not isinstance(guided, dict) or guided.get("enabled") is not True:
        raise ModelProfileError("Agent config must enable explicit guided forms",
                                profile=model_key)
    if guided.get("protocol") != "guided-knowledge-forms-v1" or \
            guided.get("knowledge_forms_version") != "knowledge_forms_v1":
        raise ModelProfileError("Agent config guided protocol/version differs",
                                profile=model_key)
    # Validate resource hash/domain through the same loader used at runtime.
    from self_curate.agents.knowledge_forms import guided_block_from_config
    block = guided_block_from_config(config)
    if not block or not block.get("enabled"):
        raise ModelProfileError("Agent config guided forms block is invalid",
                                profile=model_key)
    validate_framework_config(config, profile_key=model_key)
    return {
        "profile": model_key,
        "config_path": str(path.resolve()),
        "config_sha256": digest(config),
        "schema": config.get("schema"),
        "interaction_protocol": block.get("protocol"),
        "knowledge_forms_version": block.get("knowledge_forms_version"),
        "tool_parser": expected["tool_parser"],
        "request_chat_template_kwargs": dict(expected["request_chat_template_kwargs"]),
        "stop_token_strings": list(expected["stop_token_strings"]),
    }


def build_role_service_plan(
    model_key,
    *,
    model_path,
    tokenizer_path,
    served_model_name,
    host,
    port,
    gpu_uuid,
    python=None,
    adapter=None,
    lora_name=None,
    max_lora_rank=None,
    root=None,
):
    """Validate static launch inputs for one explicit target-model role service."""
    if model_key not in MODEL_PROFILES:
        raise ModelProfileError("Unknown model profile for role service",
                                profile=model_key, allowed=list(PROFILE_KEYS))
    expected = profile(model_key)
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-") or "," in gpu_uuid:
        raise ModelProfileError("Role service needs one explicit physical GPU UUID",
                                gpu_uuid=gpu_uuid)
    model_path = Path(model_path)
    tokenizer_path = Path(tokenizer_path)
    if not model_path.is_dir():
        raise ModelProfileError("Target model directory is missing",
                                profile=model_key, path=str(model_path))
    if not tokenizer_path.is_dir():
        raise ModelProfileError("Target tokenizer directory is missing",
                                profile=model_key, path=str(tokenizer_path))
    model_check = validate_model_directory(model_path, model_key)
    if not any((tokenizer_path / name).is_file()
               for name in ("tokenizer.json", "tokenizer_config.json")):
        raise ModelProfileError("Target tokenizer directory lacks tokenizer files",
                                profile=model_key, path=str(tokenizer_path))
    py = python or sys.executable
    command, launch = build_vllm_launch_args(
        model_key, python=py, model_path=str(model_path),
        served_model_name=served_model_name, host=host, port=port,
        serving=expected["serving"], adapter=adapter, lora_name=lora_name,
        max_lora_rank=max_lora_rank)
    agent_config = validate_agent_config(model_key, root=root)
    plan = {
        "schema": SCHEMA,
        "profile": model_key,
        "family": expected["family"],
        "tool_parser": expected["tool_parser"],
        "thinking": False,
        "request_extra_body": (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if expected["request_chat_template_kwargs"] else {}),
        "stop_token_strings": list(expected["stop_token_strings"]),
        "context": {
            "max_model_len": int(expected["serving"]["max_model_len"]),
            "output_reserve": int(expected["serving"]["context_output_reserve"]),
            "margin": int(expected["serving"]["context_margin"]),
            "parallel_tool_calls": False,
            "one_tool_call_per_response": True,
        },
        "model_path": str(model_path.resolve()),
        "tokenizer_path": str(tokenizer_path.resolve()),
        "gpu_uuid": gpu_uuid,
        "role_model_id": served_model_name,
        "command": command,
        "launch_receipt": launch,
        "model_directory_check": model_check,
        "agent_config": agent_config,
        "service_ready": False,
        "pending_site_checks": [
            "tokenizer_profile_probe: validate_tokenizer_profile(tokenizer, profile)",
            "actual_model_weights_sha256_and_revision_binding",
            "vllm_/v1/models_identity_probe_and_recording_proxy",
            "gpu_free_memory_and_process_ownership",
        ],
        "note": ("This CPU-checked plan is not a running service. Site must execute "
                 "the tokenizer/template probe, identity probe and owned GPU launch. "
                 "Llama/Mistral are never routed through the Qwen dual4090 profile."),
    }
    plan["plan_hash"] = digest(plan)
    return plan


def validate_bundle_route(bundle, *, model_key=None, root=None):
    """Verify bundle/config/site routing matches one explicit target profile."""
    if not isinstance(bundle, dict):
        raise ModelProfileError("Bundle must be an object")
    key = model_key or bundle.get("model_profile")
    if key not in MODEL_PROFILES:
        raise ModelProfileError("Bundle lacks an explicit supported model_profile",
                                profile=key)
    expected = MODEL_PROFILES[key]
    config = bundle.get("config")
    if isinstance(config, str):
        config = read(config)
    if not isinstance(config, dict):
        raise ModelProfileError("Bundle lacks embedded config object", profile=key)
    meta = config.get("model") if isinstance(config.get("model"), dict) \
        else config.get("model_metadata")
    validate_profile_metadata(key, meta, require_tool_parser=False)
    if bundle.get("model_family") != expected["family"]:
        raise ModelProfileError("Bundle model_family differs from profile",
                                profile=key, expected=expected["family"],
                                actual=bundle.get("model_family"))
    if bundle.get("model_profile") != key:
        raise ModelProfileError("Bundle model_profile differs", profile=key,
                                actual=bundle.get("model_profile"))
    if config.get("model") == "qwen3_4b" and key != "qwen3_4b":
        raise ModelProfileError("Bundle would silently run Qwen for another profile",
                                profile=key)
    validate_framework_config(config, profile_key=key)
    guided = bundle.get("guided_forms")
    if isinstance(guided, dict) and guided.get("enabled"):
        from self_curate.agents.knowledge_forms import guided_block_from_config
        block = guided_block_from_config({"guided_forms": guided})
        if not block or block.get("protocol") != "guided-knowledge-forms-v1":
            raise ModelProfileError("Bundle guided protocol is invalid", profile=key)
    return {
        "profile": key,
        "family": expected["family"],
        "tool_parser": expected["tool_parser"],
        "config_profile": config.get("profile"),
        "route": "explicit_target_role_service",
        "site_requires_profile_validation": True,
    }


def start_role_service(plan, *, output, env=None, execute=False):
    """Launch the owned role vLLM service only with explicit execute=True."""
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ModelProfileError("Unsupported role service launch plan")
    if plan.get("plan_hash") != digest({k: v for k, v in plan.items()
                                        if k != "plan_hash"}):
        raise ModelProfileError("Role service launch plan was modified")
    site = Path(output)
    site.mkdir(parents=True, exist_ok=True)
    if not execute:
        write(site / "launch-plan.json", plan)
        return {"status": "plan_only", "path": str((site / "launch-plan.json").resolve()),
                "plan_hash": plan["plan_hash"]}
    gpu_uuid = plan["gpu_uuid"]
    child = dict(os.environ if env is None else env)
    child["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    child.setdefault("HF_HUB_OFFLINE", "1")
    child.setdefault("TRANSFORMERS_OFFLINE", "1")
    child.setdefault("HF_DATASETS_OFFLINE", "1")
    child.setdefault("TOKENIZERS_PARALLELISM", "false")
    validate_launch_environment(
        child, gpu_uuid=gpu_uuid,
        required_extra=("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"))
    log_path = site / "vllm.log"
    if log_path.exists():
        raise ModelProfileError("Role service log already exists; use fresh output",
                                path=str(log_path))
    stream = log_path.open("a", encoding="utf-8")
    process = subprocess.Popen(plan["command"], env=child, stdout=stream,
                               stderr=subprocess.STDOUT,
                               start_new_session=os.name != "nt")
    receipt = {
        "schema": "ordinary-three-model-role-service-start-v1",
        "profile": plan["profile"],
        "pid": int(process.pid),
        "gpu_uuid": gpu_uuid,
        "plan_hash": plan["plan_hash"],
        "command": list(plan["command"]),
        "status": "started_pending_health_and_identity_probe",
        "pending_site_checks": list(plan.get("pending_site_checks") or []),
    }
    write(site / "start-receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Explicit three-model formal agent route and role-service launch plan")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-config")
    validate.add_argument("--model", required=True, choices=tuple(PROFILE_KEYS))
    validate.add_argument("--root")
    plan = sub.add_parser("plan")
    plan.add_argument("--model", required=True, choices=tuple(PROFILE_KEYS))
    plan.add_argument("--model-path", required=True)
    plan.add_argument("--tokenizer", required=True)
    plan.add_argument("--served-model-name", required=True)
    plan.add_argument("--host", default="127.0.0.1")
    plan.add_argument("--port", required=True, type=int)
    plan.add_argument("--gpu-uuid", required=True)
    plan.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "validate-config":
        result = validate_agent_config(args.model, root=args.root)
    else:
        result = build_role_service_plan(
            args.model, model_path=args.model_path, tokenizer_path=args.tokenizer,
            served_model_name=args.served_model_name, host=args.host, port=args.port,
            gpu_uuid=args.gpu_uuid, root=args.root)
        if args.out:
            write(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
