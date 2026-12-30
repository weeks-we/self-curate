#!/usr/bin/env python3
"""Two-card probe/preflight for the explicit dual4090 LoRA profile.

This script never writes into the formal V3 run directory and never downloads
assets.  Every vLLM/torch child receives exactly one explicit physical GPU UUID
through its own CUDA_VISIBLE_DEVICES; the coordinator stays CUDA-free.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT_CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_CODE / "src"))

# The probe coordinator (except the explicit train-step child launched with its
# own single UUID) is CUDA-free before any import can touch CUDA libraries.
if "_train-step-child" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

from self_curate.experiments.ordinary.common import digest, read, sha, write
from self_curate.experiments.ordinary.device_env import (
    assert_single_gpu_child, child_env, process_group_pids,
    sanitize_ray_env_inplace, terminate_process_group,
)
from self_curate.experiments.ordinary.framework_lab24 import (
    DEFAULT_SERVING as LAB24_SERVING, Lab24Error, check_port_free, validate_bf16_model,
)
from self_curate.experiments.ordinary.framework_dual4090 import (
    DEFAULT_SERVING, Dual4090Error, Dual4090StageManager, PROFILE,
    _DualNvmlSampler, _validate_device_pair, _looks_like_oom, cpu_memory_snapshot,
    device_snapshot, dual4090_missing, resolved_bundle_settings,
    run_nice_worker, validate_config,
)


def _wait_card_idle(uuid_value, timeout=120.0):
    deadline = time.monotonic() + float(timeout)
    snapshot = device_snapshot(uuid_value, None)
    while snapshot.get("processes") and time.monotonic() < deadline:
        time.sleep(0.5)
        snapshot = device_snapshot(uuid_value, None)
    return snapshot


def _process_gpu_mapping(uuid_value, owned_pids, *, label=None):
    snapshot = device_snapshot(uuid_value, None)
    owned = {int(pid) for pid in owned_pids}
    mapped = []
    foreign = []
    for item in snapshot.get("processes") or []:
        pid = int(item.get("pid", 0) or 0)
        row = {"pid": pid, "in_owned_process_group": pid in owned,
               "used_gpu_memory_bytes": item.get("used_gpu_memory_bytes")}
        mapped.append(row)
        if pid not in owned:
            foreign.append(pid)
    return {
        "label": label,
        "gpu_uuid": uuid_value,
        "device_name": snapshot.get("device_name"),
        "processes": mapped,
        "owned_process_group_pids": sorted(owned),
        "all_processes_owned": not foreign,
        "foreign_pids": foreign,
        "memory_free_bytes": snapshot.get("memory_free_bytes"),
    }


def _assert_only_assigned(role_map, compute_map):
    if not role_map["processes"] or not role_map["all_processes_owned"]:
        raise Dual4090Error("Role probe process mapping is missing or has foreign processes",
                            mapping=role_map)
    if (role_map["gpu_uuid"] != compute_map["gpu_uuid"] and compute_map["processes"]):
        raise Dual4090Error("Compute card unexpectedly occupied during role probe",
                            mapping=compute_map)


def _fresh_dir(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise Dual4090Error("Probe directory must be fresh and separate from formal state",
                            path=str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _existing_probe_dir(path):
    path = Path(path)
    if not path.is_dir():
        raise Dual4090Error("Probe directory is missing; run preflight first",
                            path=str(path))
    return path


def _load_bundle(path):
    bundle = read(path)
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle.get("config"))
    validate_config(config)
    serving, low_memory = resolved_bundle_settings(bundle)
    hardware = config.get("hardware") or bundle.get("hardware") or {}
    role, compute = _validate_device_pair(hardware)
    if bundle.get("hardware") and (
            bundle["hardware"].get("role_gpu_uuid") != role
            or bundle["hardware"].get("compute_gpu_uuid") != compute):
        raise Dual4090Error("Bundle/config GPU UUIDs differ")
    return bundle, config, serving, low_memory, role, compute


def _model_ref(bundle, adapter_path=None, adapter_hash=None):
    from self_curate.contracts import ModelRef
    from self_curate.preparation.ordinary_tokenization import renderer
    from self_curate.training.artifacts import checkpoint_fingerprint
    from transformers import AutoTokenizer
    config = bundle.get("config") if isinstance(bundle.get("config"), dict) else read(bundle["config"])
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"], local_files_only=True)
    base = Path(bundle["model_path"])
    base_fp = checkpoint_fingerprint(base)[0]
    adapter = Path(adapter_path or bundle["initial_adapter"])
    adapter_fp = checkpoint_fingerprint(adapter)[0]
    if adapter_hash and str(adapter_hash) != adapter_fp:
        raise Dual4090Error("Adapter hash differs from actual adapter fingerprint",
                            expected=adapter_hash, actual=adapter_fp)
    return ModelRef(
        base_model_id=bundle.get("model_id") or config.get("model") or "qwen3_4b",
        revision=bundle.get("revision") or "server",
        weights_hash=base_fp,
        tokenizer=renderer(tokenizer).identity,
        parameterization="lora",
        adapter_hash=adapter_fp,
    ), tokenizer, adapter_fp, base_fp


def _preflight_checks(bundle, config, serving, role, compute):
    missing = []
    if not bundle.get("model_path") or not (Path(bundle["model_path"]) / "config.json").is_file():
        missing.append("model_path/config.json")
    if not bundle.get("tokenizer") or not (Path(bundle["tokenizer"]) / "tokenizer.json").is_file():
        missing.append("tokenizer/tokenizer.json")
    if not bundle.get("pool") or not (Path(bundle["pool"]) / "pool.jsonl").is_file():
        missing.append("pool/pool.jsonl")
    if not bundle.get("bindings") or not Path(bundle["bindings"]).is_file():
        missing.append("bindings")
    if not bundle.get("program") or not Path(bundle["program"]).is_file():
        missing.append("program")
    if not bundle.get("if_dev_rows") or not Path(bundle["if_dev_rows"]).is_file():
        missing.append("if_dev_rows")
    else:
        rows = [json.loads(line) for line in Path(bundle["if_dev_rows"]).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            missing.append("if_dev_rows:empty")
    assets = bundle.get("assets") or {}
    modules = []
    if bundle.get("dev_evaluator_module", "builtin_if") == "builtin_if":
        modules += [bundle.get("if_generator_module"), bundle.get("if_checker_module")]
    else:
        modules.append(bundle.get("dev_evaluator_module"))
    modules += [bundle.get("refresh_module"),
                bundle.get("nice_evaluator_module")]
    import importlib.util
    for name in modules:
        if not name:
            missing.append("module:missing")
            continue
        text = str(name)
        if text.endswith(".py") or "/" in text or "\\" in text:
            if not Path(text).is_file():
                missing.append("module_file:" + text)
        else:
            try:
                available = importlib.util.find_spec(text) is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                available = False
            if not available:
                missing.append("module_import:" + text)
    if os.environ.get("FRAMEWORK_NICE_MODULE"):
        try:
            available = importlib.util.find_spec(
                os.environ["FRAMEWORK_NICE_MODULE"]) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            available = False
        if not available:
            missing.append("FRAMEWORK_NICE_MODULE")
    if not os.environ.get("FRAMEWORK_IF_CHECKER_MODULE") and bundle.get(
            "dev_evaluator_module") == "builtin_if":
        # builtin_if delegates checker import through framework_production_site
        checker = bundle.get("if_checker_module")
        if checker and checker not in (
                "self_curate.experiments.ordinary.framework_production_site",):
            pass
        else:
            missing.append("FRAMEWORK_IF_CHECKER_MODULE:real_checker")
    scoring = bundle.get("scoring_assets") or {}
    if not scoring or not scoring.get("adam_receipt") or not Path(
            scoring.get("adam_receipt")).is_file():
        missing.append("scoring_assets.adam_receipt")
    if bundle.get("role_identity_check") and str(bundle["role_identity_check"]).endswith(
            "default_identity_check") and not bundle.get("test_profile"):
        missing.append("role_identity_check:requires_real_endpoint_probe")
    prompts = ROOT_CODE / "configs" / "ordinary" / "prompts"
    for name in ("role_manuals.json", "prompts.lock.json"):
        if not (prompts / name).is_file():
            missing.append("prompt_template:" + name)
    if serving.get("tool_parser") != "hermes":
        missing.append("tool_parser")
    return sorted(set(missing))


def preflight(args):
    probe = _fresh_dir(args.probe_dir)
    bundle, config, serving, low_memory, role, compute = _load_bundle(args.bundle)
    missing = _preflight_checks(bundle, config, serving, role, compute)
    if args.role_gpu_uuid and args.role_gpu_uuid != role:
        raise Dual4090Error("CLI role GPU UUID differs from bundle/config", uuid=args.role_gpu_uuid)
    if args.compute_gpu_uuid and args.compute_gpu_uuid != compute:
        raise Dual4090Error("CLI compute GPU UUID differs from bundle/config", uuid=args.compute_gpu_uuid)
    device_role = device_snapshot(role, None)
    device_compute = device_snapshot(compute, None)
    for label, dev in (("role", device_role), ("compute", device_compute)):
        if dev["memory_total_bytes"] < (24 - 1) * 1024 ** 3:
            raise Dual4090Error("GPU smaller than 24GB profile",
                                service=label, device=dev)
        if dev["processes"]:
            raise Dual4090Error("GPU is not idle at probe preflight",
                                service=label, processes=dev["processes"])
        if dev["memory_free_bytes"] < float(serving["required_free_gpu_gb"]) * 1024 ** 3:
            raise Dual4090Error("Insufficient free GPU memory for probe",
                                service=label, free_bytes=dev["memory_free_bytes"])
    check_port_free(int(serving["port"]), serving.get("host", "127.0.0.1"))
    check_port_free(int(serving["compute_port"]), serving.get("host", "127.0.0.1"))
    model_check = validate_bf16_model(bundle["model_path"])
    from self_curate.experiments.ordinary.v3_production import preflight_server_v3_bundle
    provisional = bool(getattr(args, "provisional_bindings", False))
    bundle_preflight = preflight_server_v3_bundle(
        args.bundle, output=probe / "bundle-preflight",
        require_smoke=not provisional)
    missing = sorted(set(missing) | set(bundle_preflight.get("missing") or []))
    pending = sorted(set(bundle_preflight.get("pending_before_formal") or []))
    components = {
        "role_shared_vllm": {"gpu_uuid": role, "device_name": device_role.get("device_name"),
                             "total_bytes": device_role["memory_total_bytes"],
                             "port": int(serving["port"])},
        "compute_dev_benchmark_vllm": {"gpu_uuid": compute,
                                        "device_name": device_compute.get("device_name"),
                                        "total_bytes": device_compute["memory_total_bytes"],
                                        "port": int(serving["compute_port"])},
        "signal_refresh": {"gpu_uuid": compute, "device_name": device_compute.get("device_name")},
        "nice": {"gpu_uuid": compute, "device_name": device_compute.get("device_name")},
        "outer_lora_training": {"gpu_uuid": compute, "device_name": device_compute.get("device_name")},
        "nvml_and_leases": {"gpus": [role, compute]},
    }
    body = {
        "schema": "framework-lora-dual4090-probe-preflight-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": PROFILE, "probe_dir": str(probe.resolve()),
        "bundle": str(Path(args.bundle).resolve()),
        "role_gpu_uuid": role, "compute_gpu_uuid": compute,
        "devices": {"role": device_role, "compute": device_compute},
        "ports": {"role": int(serving["port"]),
                  "compute": int(serving["compute_port"]), "distinct": True},
        "model_check": model_check, "serving": serving, "low_memory": low_memory,
        "effective_serving": {
            key: serving[key] for key in (
                "dtype", "max_num_seqs", "gpu_memory_utilization", "max_model_len",
                "max_num_batched_tokens", "max_lora_rank", "enable_chunked_prefill",
                "tool_parser", "context_output_reserve", "context_margin")},
        "components": components,
        "missing_assets": missing,
        "pending_before_formal": pending,
        "provisional_bindings": provisional,
        "monitored_gpu_uuids": [role, compute],
        "parent_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "status": ("ok_for_probes" if not missing and pending else
                   "ok" if not missing else "blocked"),
    }
    write(probe / "preflight.json", body)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    if missing:
        raise Dual4090Error("Probe preflight is blocked by explicit missing assets",
                            missing=missing)
    return 0


def _start_service(bundle, config, serving, *, role, port, gpu_uuid, adapter, probe, label,
                   adapter_hash=None):
    from self_curate.training.artifacts import checkpoint_fingerprint
    from self_curate.experiments.ordinary.framework_dual4090 import serving_config
    adapter = Path(adapter).resolve()
    adapter_fp = checkpoint_fingerprint(adapter)[0] if adapter.exists() else None
    if adapter_hash and adapter_fp and str(adapter_hash) != adapter_fp:
        raise Dual4090Error("Adapter fingerprint differs from expected",
                            expected=adapter_hash, actual=adapter_fp)
    model_id = bundle.get("role_model_id") or bundle.get("model_id") or "lora-role"
    served_model = model_id + "-base"
    log = probe / f"{label}-vllm.log"
    if log.exists():
        raise Dual4090Error("Probe service log already exists; use a fresh probe dir",
                            path=str(log))
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(bundle["model_path"]),
        "--dtype", str(serving["dtype"]),
        "--served-model-name", served_model,
        "--host", str(serving.get("host", "127.0.0.1")),
        "--port", str(int(port)),
        "--tensor-parallel-size", "1",
        "--max-model-len", str(int(serving["max_model_len"])),
        "--max-num-seqs", str(int(serving["max_num_seqs"])),
        "--gpu-memory-utilization", str(float(serving["gpu_memory_utilization"])),
        "--max-num-batched-tokens", str(int(serving["max_num_batched_tokens"])),
    ]
    if serving.get("enable_tool_calling", True):
        parser = serving.get("tool_parser")
        if not isinstance(parser, str) or not parser.strip():
            raise ValueError("Dual probe requires explicit serving tool_parser")
        command += ["--enable-auto-tool-choice", "--tool-call-parser", str(parser)]
    if serving.get("enable_chunked_prefill", True):
        command += ["--enable-chunked-prefill"]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", str(serving.get("max_lora_rank", 16)),
                    "--lora-modules", f"{model_id}={adapter}"]
    env = child_env(
        gpu_uuid,
        ray_tmpdir=probe / f"{label}-ray-tmp",
        extra={
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
        },
    )
    stream = log.open("a", encoding="utf-8")
    process = subprocess.Popen(command, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
    body = {
        "schema": "framework-lora-dual4090-probe-service-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_test": False, "synthetic": False,
        "service": label, "role": role,
        "gpu_uuid": gpu_uuid, "cuda_visible_devices": gpu_uuid,
        "port": int(port), "model_id": model_id, "served_model_name": served_model,
        "adapter": str(adapter) if adapter else None,
        "adapter_fingerprint": adapter_fp,
        "effective_serving": {k: serving[k] for k in (
            "dtype", "max_num_seqs", "gpu_memory_utilization", "max_model_len",
            "max_num_batched_tokens", "max_lora_rank", "enable_chunked_prefill",
            "enable_tool_calling", "tool_parser", "context_output_reserve",
            "context_margin")},
        "command": command, "pid": process.pid, "log": str(log.resolve()),
    }
    deadline = time.monotonic() + 900
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise Dual4090Error("Probe vLLM service exited before health check",
                                    service=label, exit_code=process.returncode,
                                    log=str(log))
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{int(port)}/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise Dual4090Error("Probe vLLM health timeout", service=label, port=int(port))
        with urllib.request.urlopen(
                f"http://127.0.0.1:{int(port)}/v1/models", timeout=15) as response:
            models = json.loads(response.read().decode("utf-8"))
        body["models"] = models
        values = [int(row.get("max_model_len")) for row in (models.get("data") or [])
                  if isinstance(row, dict) and row.get("max_model_len") is not None]
        if not values or min(values) < 32768:
            raise Dual4090Error("Probe vLLM did not expose 32K max_model_len",
                                service=label, models=models)
    except (Exception, KeyboardInterrupt):
        _stop_process(process, stream)
        raise
    write(probe / f"{label}-service.json", body)
    return process, stream, body


def _stop_process(process, stream):
    ok = terminate_process_group(process)
    try:
        stream.close()
    except Exception:
        pass
    return ok


def _chat(port, payload, timeout=180):
    request = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", errors="replace")[:1500]}


def _role_tasks_and_payload(bundle, tokenizer, serving):
    """Choose a complete real dev row fitting near-max legal context budget."""
    dev = bundle.get("if_dev_rows")
    rows = []
    if dev and Path(dev).is_file():
        rows = [json.loads(line) for line in Path(dev).read_text(
            encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise Dual4090Error("Probe needs real development rows for role request",
                            path=dev)
    tools = [{
        "type": "function",
        "function": {
            "name": "probe_lookup",
            "description": "Return the probe value for one key.",
            "parameters": {"type": "object",
                           "properties": {"key": {"type": "string"}},
                           "required": ["key"]},
        },
    }]
    max_len = int(serving["max_model_len"])
    reserve = int(serving["context_output_reserve"])
    margin = int(serving["context_margin"])
    best = None
    for row in rows:
        messages = list(row.get("messages") or ())
        if messages and messages[-1]["role"] == "assistant":
            messages.pop()
        if not messages:
            instruction = row.get("instruction") or row.get("prompt")
            if not instruction:
                continue
            messages = [{"role": "user", "content": str(instruction)}]
        if messages[-1]["role"] != "user":
            raise Dual4090Error("Expected a user turn for dev generation")
        payload = {
            "model": bundle.get("role_model_id") or bundle.get("model_id") or "lora-role",
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": min(512, max(64, reserve)),
        }
        try:
            encoded = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if hasattr(encoded, "keys"):
                encoded = encoded["input_ids"]
            prompt_tokens = len(encoded)
        except Exception:
            prompt_tokens = len(tokenizer.encode(
                json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False),
                add_special_tokens=False))
        total = prompt_tokens + reserve + margin
        if total <= max_len and (best is None or prompt_tokens > best[0]):
            best = (prompt_tokens, payload, total, row.get("id"))
    if best is None:
        raise Dual4090Error("No complete dev row fits legal 32K context budget",
                            max_model_len=max_len, reserve=reserve, margin=margin)
    prompt_tokens, payload, total, row_id = best
    if total > max_len:
        raise Dual4090Error("Probe request budget exceeds 32K",
                            total=total, max_model_len=max_len)
    return payload, {"prompt_tokens": prompt_tokens, "output_reserve": reserve,
                     "context_margin": margin, "sum_with_reserve_margin": total,
                     "max_model_len": max_len, "source_row_id": row_id,
                     "tools": len(tools)}


def _lookup_request(payload):
    return {**payload, "tool_choice": "auto", "messages": [
        {"role": "system", "content": "You retrieve live values using probe_lookup. "
         "Always call the tool before answering. Return only the exact value from the tool."},
        {"role": "user", "content": 'Call probe_lookup with key "ready". '
         'Reply with only the 12 hexadecimal characters returned by the tool. '
         'No sentence, label, quotes, punctuation or Markdown.'},
    ]}


def _tool_roundtrip(port, payload, role_info, receipt, timeout=180):
    status, body = _chat(port, payload, timeout=timeout)
    receipt["first_status"] = status
    receipt["first_response_keys"] = list(body.keys()) if isinstance(body, dict) else None
    choices = body.get("choices") if isinstance(body, dict) else None
    message = choices[0].get("message") if choices else None
    tool_calls = (message or {}).get("tool_calls") or []
    receipt["tool_call_seen"] = bool(tool_calls)
    if status != 200 or not message:
        raise Dual4090Error("Role lookup request failed",
                            status=status, body=str(body)[:1500])
    if len(tool_calls) != 1:
        text = message.get("content") or ""
        raise Dual4090Error("Expected one automatic tool call", stage="call",
                            finish_reason=choices[0].get("finish_reason"), count=len(tool_calls),
                            content_chars=len(text), raw_tool_tag="<tool_call>" in text)
    call = tool_calls[0]
    fn = call.get("function") or {}
    try:
        arguments = json.loads(fn.get("arguments", ""))
    except (TypeError, ValueError):
        arguments = None
    if (choices[0].get("finish_reason") == "length" or not call.get("id")
            or fn.get("name") != "probe_lookup" or arguments != {"key": "ready"}):
        raise Dual4090Error("Invalid probe_lookup call", stage="arguments",
                            name=fn.get("name"), has_id=bool(call.get("id")),
                            valid_arguments=arguments == {"key": "ready"})
    receipt["arguments_verified"] = True
    nonce = secrets.token_hex(6)
    second = {
        "model": payload["model"],
        "messages": list(payload["messages"]) + [
            {"role": "assistant", "content": message.get("content") or "",
             "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": call["id"], "content": nonce},
        ],
        "tools": payload["tools"],
        "tool_choice": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": int(payload["max_tokens"]),
    }
    status2, body2 = _chat(port, second, timeout=timeout)
    receipt["tool_result_status"] = status2
    if status2 != 200:
        raise Dual4090Error("Role tool-result round trip failed",
                            status=status2, body=str(body2)[:1500])
    final = (body2.get("choices") or [{}])[0]
    answer = final.get("message") or {}
    content = (answer.get("content") or "").strip()
    stopped = final.get("finish_reason") == "stop" and not answer.get("tool_calls")
    receipt["tool_result_seen"] = bool(stopped and nonce in content)
    receipt["exact_echo"] = bool(stopped and content == nonce)
    receipt["reply_shape"] = content.replace(nonce, "<nonce>")[:120]
    if not receipt["exact_echo"]:
        stage = "format" if receipt["tool_result_seen"] else "return"
        raise Dual4090Error("Tool reply failed exact echo validation", stage=stage,
                            reply_shape=receipt["reply_shape"],
                            finish_reason=final.get("finish_reason"),
                            content_chars=len(content), contains_nonce=nonce in content,
                            completion_tokens=(body2.get("usage") or {}).get("completion_tokens"),
                            repeated_call=bool(answer.get("tool_calls")))
    receipt["role"] = role_info
    return receipt


def role_service(args):
    probe = _existing_probe_dir(args.probe_dir)
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise Dual4090Error("Run preflight first and pass --preflight-receipt",
                            path=args.preflight_receipt)
    adapter = args.adapter or bundle.get("initial_adapter")
    _, tokenizer, adapter_fp, _ = _model_ref(bundle, adapter, args.adapter_hash)
    payload, budget = _role_tasks_and_payload(bundle, tokenizer, serving)
    payload["model"] = bundle.get("role_model_id") or "lora-role"
    sampler = _DualNvmlSampler(None, role_uuid, compute_uuid, 0.5)
    sampler.start()
    process = stream = None
    try:
        process, stream, service_body = _start_service(
            bundle, config, serving, role=True, port=int(serving["port"]),
            gpu_uuid=role_uuid, adapter=adapter, probe=probe, label="role",
            adapter_hash=args.adapter_hash)
        owned_pids = process_group_pids(process)
        role_map = _process_gpu_mapping(role_uuid, owned_pids, label="role")
        compute_map = _process_gpu_mapping(compute_uuid, owned_pids, label="compute")
        _assert_only_assigned(role_map, compute_map)
        receipt = {
            "schema": "framework-lora-dual4090-role-probe-v1",
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "proxy_test": False, "synthetic": False,
            "service": "role", "gpu_uuid": role_uuid,
            "adapter": str(Path(adapter).resolve()),
            "adapter_fingerprint": adapter_fp,
            "budget": budget,
            "effective_serving": service_body["effective_serving"],
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "process_gpu_mapping": {
                "role": role_map,
                "compute": compute_map,
                "owned_process_group_pids": owned_pids,
                "foreign_processes_absent_on_assigned_cards": True,
                "note": "Only the two assigned GPU UUIDs were queried; no other GPU was monitored.",
            },
        }
        port = int(serving["port"])
        receipt["tool_scope"] = "standalone_auto_lookup"
        status, body = _chat(port, {**payload, "tool_choice": "none"}, timeout=300)
        choice = ((body.get("choices") or [{}])[0] if isinstance(body, dict) else {})
        message = choice.get("message") or {}
        context = {"status": status, "finish_reason": choice.get("finish_reason"),
                   "budget": budget, "usage": body.get("usage") if isinstance(body, dict) else None,
                   "has_text": bool((message.get("content") or "").strip())}
        receipt["dev_generation"] = context
        write(probe / "role-dev-generation.json", context)
        try:
            _tool_roundtrip(port, _lookup_request(payload), "role", receipt, timeout=300)
        finally:
            write(probe / "role-lookup.json", {k: receipt[k] for k in (
                "tool_scope", "first_status", "tool_call_seen", "arguments_verified",
                "tool_result_status", "tool_result_seen", "exact_echo", "reply_shape") if k in receipt})
        if status != 200 or not context["has_text"] or message.get("tool_calls"):
            raise Dual4090Error("Role dev generation failed", stage="dev", status=status)
        receipt["context_budget_ok"] = budget["sum_with_reserve_margin"] <= budget["max_model_len"]
        if not receipt["context_budget_ok"]:
            raise Dual4090Error("Role probe context budget exceeded 32K", budget=budget)
        owned_pids = process_group_pids(process)
        receipt["process_gpu_mapping_before_stop"] = {
            "role": _process_gpu_mapping(role_uuid, owned_pids, label="role"),
            "compute": _process_gpu_mapping(compute_uuid, owned_pids, label="compute"),
        }
        write(probe / "role-roundtrip.json", receipt)
    finally:
        cleaned = True
        if process is not None:
            cleaned = _stop_process(process, stream) and cleaned
        role_after = _wait_card_idle(role_uuid)
        compute_after = _wait_card_idle(compute_uuid)
        cleaned = (bool(process is None or process.poll() is not None)
                   and not role_after.get("processes")
                   and not compute_after.get("processes") and cleaned)
        sampler.stop()
        write(probe / "role-sampling.json", {
            "schema": "framework-lora-dual4090-probe-sampling-v1",
            "stage": "role-service",
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "sampling": sampler.summary(),
            "cpu_memory": cpu_memory_snapshot(),
            "nvml_after": role_after,
            "nvml_compute_after": compute_after,
            "process_gpu_mapping_after_stop": {
                "role": _process_gpu_mapping(role_uuid, [], label="role"),
                "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
            },
            "cleanup_verified": cleaned,
        })
    if not cleaned:
        raise Dual4090Error("Role probe cleanup left assigned GPU processes/threads")
    print(json.dumps({k: v for k, v in receipt.items() if k != "effective_serving"},
                     ensure_ascii=False, indent=2))
    return 0


def compute_dev(args):
    probe = _existing_probe_dir(args.probe_dir)
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise Dual4090Error("Run preflight first and pass --preflight-receipt",
                            path=args.preflight_receipt)
    adapter = args.adapter or bundle.get("initial_adapter")
    second = args.second_adapter
    _, tokenizer, adapter_fp, _ = _model_ref(bundle, adapter, args.adapter_hash)
    second_fp = None
    if second:
        _, _, second_fp, _ = _model_ref(bundle, second, args.second_adapter_hash)
    payload, budget = _role_tasks_and_payload(bundle, tokenizer, serving)
    model_id = bundle.get("role_model_id") or "lora-role"
    payload["model"] = model_id
    # dev request: use complete user message without forcing a tool result loop
    payload["tool_choice"] = "auto"
    sampler = _DualNvmlSampler(None, role_uuid, compute_uuid, 0.5)
    sampler.start()
    process = stream = None
    result = {
        "schema": "framework-lora-dual4090-compute-dev-probe-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_test": False, "synthetic": False,
        "service": "compute_dev", "gpu_uuid": compute_uuid,
        "adapter": str(Path(adapter).resolve()),
        "adapter_fingerprint": adapter_fp,
        "budget": budget,
    }
    try:
        process, stream, body = _start_service(
            bundle, config, serving, role=False, port=int(serving["compute_port"]),
            gpu_uuid=compute_uuid, adapter=adapter, probe=probe, label="compute",
            adapter_hash=args.adapter_hash)
        owned_pids = process_group_pids(process)
        role_map = _process_gpu_mapping(role_uuid, owned_pids, label="role")
        compute_map = _process_gpu_mapping(compute_uuid, owned_pids, label="compute")
        if (not compute_map["processes"] or not compute_map["all_processes_owned"]
                or (role_uuid != compute_uuid and role_map["processes"])):
            raise Dual4090Error("Compute dev probe process mapping is not isolated to compute card",
                                role=role_map, compute=compute_map)
        result["monitored_gpu_uuids"] = [role_uuid, compute_uuid]
        result["process_gpu_mapping"] = {
            "role": role_map,
            "compute": compute_map,
            "owned_process_group_pids": owned_pids,
            "foreign_processes_absent_on_assigned_cards": True,
            "note": "Only the two assigned GPU UUIDs were queried; no other GPU was monitored.",
        }
        result["effective_serving"] = body["effective_serving"]
        status, response = _chat(int(serving["compute_port"]), payload, timeout=300)
        result["first_status"] = status
        if status != 200:
            raise Dual4090Error("Compute dev probe request failed", status=status,
                                body=str(response)[:1500])
        if second:
            from self_curate.training.artifacts import checkpoint_fingerprint
            before = checkpoint_fingerprint(Path(adapter))[0]
            for path, request_body in (
                    (f"/v1/unload_lora_adapter", {"lora_name": model_id}),
                    (f"/v1/load_lora_adapter",
                     {"lora_name": model_id, "lora_path": str(Path(second).resolve())})):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{int(serving['compute_port'])}{path}",
                    data=json.dumps(request_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=180) as response_obj:
                    result[path.rsplit("/", 1)[-1] + "_status"] = response_obj.status
            after = checkpoint_fingerprint(Path(second))[0]
            result["second_adapter"] = str(Path(second).resolve())
            result["second_adapter_fingerprint"] = after
            if after != second_fp:
                raise Dual4090Error("Second adapter bytes changed during switch",
                                    expected=second_fp, actual=after)
            result["initial_adapter_fingerprint_unchanged"] = (
                checkpoint_fingerprint(Path(adapter))[0] == adapter_fp == before)
            status2, response2 = _chat(int(serving["compute_port"]), payload, timeout=300)
            result["second_status"] = status2
            if status2 != 200:
                raise Dual4090Error("Compute dev request failed after adapter switch",
                                    status=status2, body=str(response2)[:1500])
        else:
            # Same-adapter unload/load protocol verification; no bytes are invented.
            for path, request_body in (
                    (f"/v1/unload_lora_adapter", {"lora_name": model_id}),
                    (f"/v1/load_lora_adapter",
                     {"lora_name": model_id, "lora_path": str(Path(adapter).resolve())})):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{int(serving['compute_port'])}{path}",
                    data=json.dumps(request_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=180) as response_obj:
                    result[path.rsplit("/", 1)[-1] + "_status"] = response_obj.status
            result["second_adapter"] = None
            result["switch_note"] = ("Same adapter reload contract verified; pass "
                                     "--second-adapter for a real distinct adapter switch")
        with urllib.request.urlopen(
                f"http://127.0.0.1:{int(serving['compute_port'])}/v1/models",
                timeout=15) as response_obj:
            result["models_after_switch"] = json.loads(response_obj.read().decode("utf-8"))
        with urllib.request.urlopen(
                f"http://127.0.0.1:{int(serving['compute_port'])}/health",
                timeout=15) as response_obj:
            result["health_after_switch"] = response_obj.status
        result["pids"] = [process.pid]
        write(probe / "compute-dev.json", result)
    finally:
        pids = process_group_pids(process) if process is not None else []
        cleaned = True
        if process is not None:
            cleaned = _stop_process(process, stream) and cleaned
        role_after = _wait_card_idle(role_uuid)
        compute_after = _wait_card_idle(compute_uuid)
        cleaned = (cleaned and not role_after.get("processes")
                   and not compute_after.get("processes")
                   and (process is None or process.poll() is not None))
        sampler.stop()
        result["owned_pids"] = pids
        result["service_stopped"] = (process.poll() is not None) if process is not None else True
        result["process_gpu_mapping_after_stop"] = {
            "role": _process_gpu_mapping(role_uuid, [], label="role"),
            "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
        }
        result["cleanup_verified"] = cleaned
        write(probe / "compute-sampling.json", {
            "schema": "framework-lora-dual4090-probe-sampling-v1",
            "stage": "compute-dev",
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "sampling": sampler.summary(),
            "cpu_memory": cpu_memory_snapshot(),
            "nvml_after": compute_after,
            "nvml_role_after": role_after,
            "cleanup_verified": cleaned,
        })
    if not cleaned:
        raise Dual4090Error("Compute dev probe cleanup left assigned GPU processes/threads")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _train_step_child(args):
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    expected = assert_single_gpu_child(compute_uuid)
    sanitize_ray_env_inplace(tmpdir=Path(args.output).parent / "train-step-child-ray-tmp")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import PeftModel
    from self_curate.training.artifacts import checkpoint_fingerprint
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"], local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    from self_curate.training.ordinary import encode_example
    dev_ids = {json.loads(line)["id"] for line in Path(bundle["if_dev_rows"]).read_text(
        encoding="utf-8").splitlines() if line.strip()}
    encoded = None
    with (Path(bundle["pool"]) / "pool.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in dev_ids:
                raise Dual4090Error("Development row in probe training pool")
            try:
                encoded = encode_example(row, tokenizer, 2048, last_assistant_only=True)
                break
            except ValueError:
                continue
    if encoded is None:
        raise Dual4090Error("No <=2048 probe training row with valid supervision")
    ids = list(encoded["input_ids"])
    labels = list(encoded["labels"])
    if len(ids) > 2048:
        raise Dual4090Error("Probe training row exceeds 2048", tokens=len(ids))
    pad_id = tokenizer.pad_token_id
    input_ids = torch.tensor([ids + [pad_id] * (2048 - len(ids))], device="cuda:0")
    label_tensor = torch.tensor([labels + [-100] * (2048 - len(labels))],
                                device="cuda:0")
    set_seed(42)
    base_before = checkpoint_fingerprint(Path(bundle["model_path"]))[0]
    model = AutoModelForCausalLM.from_pretrained(bundle["model_path"],
                                                  local_files_only=True,
                                                  dtype=torch.bfloat16)
    model.config.use_cache = False
    adapter = Path(args.adapter or bundle["initial_adapter"]).resolve()
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True,
                                      local_files_only=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if not model.is_gradient_checkpointing or not model.get_base_model().training:
        raise Dual4090Error("Training mode or gradient checkpointing inactive")
    model.to("cuda:0")
    for p in model.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    def memory(stage):
        print(json.dumps({"stage": stage, "allocated": torch.cuda.memory_allocated(),
                          "reserved": torch.cuda.memory_reserved(),
                          "peak": torch.cuda.max_memory_allocated()}), flush=True)

    print("base dtype", model.get_input_embeddings().weight.dtype,
          "training", model.training, "gradient_checkpointing", model.is_gradient_checkpointing,
          "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    torch.cuda.reset_peak_memory_stats()
    memory("before_forward")
    started = time.monotonic()
    loss = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                 labels=label_tensor).loss
    if not torch.isfinite(loss):
        raise Dual4090Error("Nonfinite probe training loss")
    memory("before_backward")
    loss.backward()
    memory("after_backward")
    grad_names = [n for n, p in model.named_parameters()
                  if p.requires_grad and p.grad is not None]
    if not grad_names:
        raise Dual4090Error("Probe forward/backward produced no LoRA gradients")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=5e-6)
    optimizer.step()
    torch.cuda.synchronize()
    memory("after_step")
    body = {
        "schema": "framework-lora-dual4090-probe-train-step-v1",
        "proxy_test": False, "synthetic": False,
        "gpu_uuid": compute_uuid, "cuda_visible_devices": expected,
        "max_length": 2048, "input_tokens": len(ids), "gradient_checkpointing": True,
        "loss": float(loss.detach()), "optimizer_step": 1,
        "lora_gradient_parameters": len(grad_names),
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        "base_fingerprint_before": base_before,
        "base_fingerprint_after": checkpoint_fingerprint(Path(bundle["model_path"]))[0],
        "adapter": str(adapter),
        "adapter_fingerprint_before": checkpoint_fingerprint(adapter)[0],
        "wall_seconds": time.monotonic() - started,
    }
    if body["base_fingerprint_before"] != body["base_fingerprint_after"]:
        raise Dual4090Error("Frozen base bytes changed in probe train-step")
    body["cpu_memory"] = cpu_memory_snapshot()
    write(args.output, body)
    del optimizer, model, input_ids, label_tensor
    torch.cuda.empty_cache()
    return 0


def train_step(args):
    probe = _existing_probe_dir(args.probe_dir)
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise Dual4090Error("Run preflight first and pass --preflight-receipt",
                            path=args.preflight_receipt)
    output = probe / "train-step.json"
    env = child_env(
        compute_uuid,
        ray_tmpdir=probe / "train-step-ray-tmp",
        extra={
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        },
    )
    sampler = _DualNvmlSampler(None, role_uuid, compute_uuid, 0.5)
    sampler.start()
    command = [sys.executable, str(Path(__file__).resolve()), "_train-step-child",
               "--bundle", str(Path(args.bundle).resolve()),
               "--probe-dir", str(probe / "child"),
               "--output", str(output)]
    if args.adapter:
        command += ["--adapter", args.adapter]
    log = probe / "train-step.log"
    rc = None
    process = None
    ownership = {}
    body = None
    try:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT,
                                       start_new_session=os.name != "nt")
            ownership = {
                "launcher_pid": int(process.pid),
                "owned_process_pids": process_group_pids(process),
                "assigned_gpu_uuid": compute_uuid,
                "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
            }
            rc = process.wait()
        if rc != 0:
            raise Dual4090Error("Probe train-step child failed", returncode=rc,
                                log=str(log))
        body = read(output)
        body["monitored_gpu_uuids"] = [role_uuid, compute_uuid]
        body["child_ownership"] = ownership
        body["nvml_sampling"] = sampler.stop()
        compute_after = _wait_card_idle(compute_uuid)
        role_after = _wait_card_idle(role_uuid)
        body["nvml_after_compute"] = compute_after
        body["nvml_after_role"] = role_after
        body["process_gpu_mapping"] = {
            "role": _process_gpu_mapping(role_uuid, [], label="role"),
            "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
            "observer": ownership,
            "observed_pids": {
                "role": body["nvml_sampling"].get("role", {}).get("observed_pids", []),
                "compute": body["nvml_sampling"].get("compute", {}).get("observed_pids", []),
            },
            "note": "Only assigned role/compute UUIDs were sampled; no other GPU was queried.",
        }
        if compute_after["processes"] or role_after["processes"]:
            raise Dual4090Error("Probe train-step left processes on assigned cards",
                                compute=compute_after["processes"],
                                role=role_after["processes"])
        body["cleanup_verified"] = True
        write(output, body)
    finally:
        cleaned = True
        if process is not None and process.poll() is None:
            cleaned = terminate_process_group(process)
        if process is not None:
            compute_after = _wait_card_idle(compute_uuid)
            role_after = _wait_card_idle(role_uuid)
            cleaned = (cleaned and not compute_after.get("processes")
                       and not role_after.get("processes")
                       and process.poll() is not None)
        sampler.stop()
        if not cleaned:
            write(probe / "train-step-cleanup-failed.json", {
                "schema": "framework-lora-dual4090-probe-cleanup-v1",
                "stage": "train-step", "cleanup_verified": False,
                "compute": device_snapshot(compute_uuid, None),
                "role": device_snapshot(role_uuid, None),
            })
    if not cleaned:
        raise Dual4090Error("Probe train-step cleanup failed")
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def nice_contract(args):
    probe = (Path(args.probe_dir) if Path(args.probe_dir).is_dir()
             else _fresh_dir(args.probe_dir))
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if args.state:
        state = read(args.state)
        current = state.get("current_model") or {}
        ref_dict = current.get("model_ref") or current
        from self_curate.contracts.parsing import model_ref as parse_model_ref
        ref = parse_model_ref(ref_dict)
        adapter = current.get("adapter") or current.get("base_path")
    else:
        ref, _, adapter_fp, _ = _model_ref(bundle, args.adapter or bundle.get("initial_adapter"),
                                           args.adapter_hash)
        adapter = args.adapter or bundle.get("initial_adapter")
    module_name = os.environ.get("FRAMEWORK_NICE_MODULE")
    if not module_name or module_name == (
            "self_curate.experiments.ordinary.framework_production_site"):
        module_name = (bundle.get("nice_evaluator_module")
                       if bundle.get("nice_evaluator_module") not in
                       (None, "self_curate.experiments.ordinary.framework_production_site")
                       else "self_curate.experiments.ordinary.framework_nice_evaluator")
    scoring = bundle.get("scoring_assets") or {}
    missing = []
    if not module_name:
        missing.append("FRAMEWORK_NICE_MODULE")
    if not scoring or not scoring.get("adam_receipt"):
        missing.append("scoring_assets(real named Adam asset)")
    if missing:
        raise Dual4090Error("One-NICE probe is blocked by explicit missing assets",
                            missing=missing)
    from self_curate.experiments.ordinary.framework_adapters import (
        load_scoring_asset, validate_scoring_asset,
    )
    if scoring.get("schema") == "framework-scoring-adam-asset-v1":
        asset = validate_scoring_asset(
            scoring, expected_model_ref=ref,
            expected_adapter_hash=getattr(ref, "adapter_hash", None))
    else:
        asset = load_scoring_asset(
            scoring["adam_receipt"], expected_model_ref=ref,
            expected_adapter_hash=getattr(ref, "adapter_hash", None))
    # Verify module import and build in a compute-card child with the real env.
    import importlib.util
    module_spec = importlib.util.find_spec(module_name)
    if module_spec is None:
        raise Dual4090Error("NICE module is not importable", module=module_name)
    # Verify build_nice_evaluator exists in a compute-card child only; importing
    # the module in the CUDA-free coordinator is avoided by checking source AST.
    try:
        source_path = module_spec.origin
        if source_path and Path(source_path).is_file():
            import ast
            tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
            names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            if "build_nice_evaluator" not in names:
                raise Dual4090Error("NICE module lacks build_nice_evaluator", module=module_name)
    except SyntaxError:
        pass
    body = {
        "schema": "framework-lora-dual4090-probe-nice-contract-v1",
        "proxy_test": False, "synthetic": False,
        "module": module_name, "scoring_asset_identity": asset.get("asset_identity"),
        "accepted_model_ref": ref.to_dict(),
        "accepted_adapter": str(Path(adapter).resolve()) if adapter else None,
        "adam_identity": asset.get("adam_identity"),
        "adam_model_identity": (asset.get("scoring_model_ref") or {}).get("adam_model_identity"),
        "role_model_matches_scoring_asset": (
            (asset.get("scoring_model_ref") or {}).get("adam_model_identity")
            == ref.model_hash
            and (asset.get("scoring_model_ref") or {}).get("adapter_hash")
            == getattr(ref, "adapter_hash", None)),
        "gpu_mapping": {
            "role_service": role_uuid,
            "nice_scoring": compute_uuid,
        },
        "note": ("NICE model/asset identity verified against accepted ModelRef; real "
                 "complete NICE scoring still runs through the site NICE interface/"
                 "main chain. No score or zero moment is fabricated here."),
    }
    if not body["role_model_matches_scoring_asset"]:
        raise Dual4090Error("NICE scoring asset does not bind the accepted role model",
                            expected_model_hash=ref.model_hash,
                            expected_adapter_hash=getattr(ref, "adapter_hash", None),
                            asset=asset.get("scoring_model_ref"))
    write(probe / "nice-contract.json", body)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def nice_score(args):
    """Run a real NICE evaluator call in a compute-card child when real request/batch are supplied."""
    probe = _existing_probe_dir(args.probe_dir)
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise Dual4090Error("Run preflight first and pass --preflight-receipt",
                            path=args.preflight_receipt)
    if not args.input_pickle or not Path(args.input_pickle).is_file():
        raise Dual4090Error(
            "Real NICE scoring probe needs --input-pickle with real request/batch/model_ref/main_skills; "
            "no synthetic score is fabricated", missing=["input_pickle"])
    input_data = pickle.loads(Path(args.input_pickle).read_bytes())
    if not isinstance(input_data, dict) or "request" not in input_data or "batch" not in input_data:
        raise Dual4090Error("NICE input pickle must contain request and batch")
    from self_curate.contracts.parsing import model_ref as parse_model_ref
    ref_dict = input_data.get("model_ref")
    if not isinstance(ref_dict, dict):
        raise Dual4090Error("NICE input pickle needs a canonical model_ref dict")
    ref = parse_model_ref(ref_dict)
    scoring = bundle.get("scoring_assets") or {}
    from self_curate.experiments.ordinary.framework_adapters import (
        load_scoring_asset, validate_scoring_asset,
    )
    if isinstance(scoring, dict) and scoring.get("schema") == "framework-scoring-adam-asset-v1":
        validate_scoring_asset(scoring, expected_model_ref=ref,
                               expected_adapter_hash=getattr(ref, "adapter_hash", None))
    else:
        load_scoring_asset(scoring.get("adam_receipt"), expected_model_ref=ref,
                           expected_adapter_hash=getattr(ref, "adapter_hash", None))
    output_dir = probe / "nice-worker-output"
    payload = {"bundle": bundle, "output": str(output_dir), "kwargs": input_data}
    job_dir = probe / "nice-child"
    job_dir.mkdir(parents=True, exist_ok=True)
    payload_file = job_dir / "payload.pkl"
    result_file = job_dir / "result.pkl"
    job_file = job_dir / "job.json"
    with payload_file.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    write(job_file, {
        "schema": "framework-lora-dual4090-worker-job-v1",
        "module": "self_curate.experiments.ordinary.framework_dual4090",
        "function": "run_nice_worker",
        "payload_file": str(payload_file), "result_file": str(result_file),
        "expected_gpu_uuid": compute_uuid, "stage": "nice-score",
    })
    env = child_env(
        compute_uuid,
        ray_tmpdir=probe / "nice-score-ray-tmp",
        extra={
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT_CODE / "src")]
                + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
        },
    )
    sampler = _DualNvmlSampler(None, role_uuid, compute_uuid, 0.5)
    sampler.start()
    log = probe / "nice-score-child.log"
    process = None
    ownership = {}
    try:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                [sys.executable, "-m", "self_curate.experiments.ordinary.dual_worker",
                 "--job", str(job_file)], env=env, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
            ownership = {
                "launcher_pid": int(process.pid),
                "owned_process_pids": process_group_pids(process),
                "assigned_gpu_uuid": compute_uuid,
                "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
            }
            rc = process.wait()
        if rc != 0 or not result_file.is_file():
            raise Dual4090Error("Real NICE compute child failed", returncode=rc,
                                log=str(log))
        envelope = pickle.load(result_file.open("rb"))
        if envelope.get("status") != "ok":
            raise Dual4090Error("Real NICE compute child returned error",
                                error=envelope.get("error"), log=str(log))
        report = envelope.get("result")
        if not isinstance(report, dict):
            raise Dual4090Error("Real NICE evaluator returned no report object")
        batch = input_data.get("batch")
        batch_id = batch.get("batch_id") if isinstance(batch, dict) else getattr(batch, "batch_id", None)
        if batch_id is not None and report.get("batch_id") != batch_id:
            raise Dual4090Error("NICE report batch_id differs from supplied request batch",
                                expected=batch_id, actual=report.get("batch_id"))
        body = {
            "schema": "framework-lora-dual4090-probe-nice-score-v1",
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "proxy_test": False, "synthetic": False,
            "gpu_uuid": compute_uuid, "cuda_visible_devices": compute_uuid,
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "accepted_model_ref": ref.to_dict(),
            "report": report,
            "torch_peaks": {
                "allocated_peak_bytes": envelope.get("torch_peak_allocated_bytes"),
                "reserved_peak_bytes": envelope.get("torch_peak_reserved_bytes"),
            },
            "child_env_gpu": envelope.get("actual_cuda_visible_devices"),
            "child_ownership": ownership,
        }
        if body["child_env_gpu"] != compute_uuid:
            raise Dual4090DeviceError("NICE child ran on wrong GPU",
                                      expected=compute_uuid, actual=body["child_env_gpu"])
        write(probe / "nice-score.json", body)
    finally:
        cleaned = True
        if process is not None and process.poll() is None:
            cleaned = terminate_process_group(process)
        if process is not None:
            compute_after = _wait_card_idle(compute_uuid)
            role_after = _wait_card_idle(role_uuid)
            cleaned = (cleaned and not compute_after.get("processes")
                       and not role_after.get("processes")
                       and process.poll() is not None)
        else:
            compute_after = _wait_card_idle(compute_uuid)
            role_after = _wait_card_idle(role_uuid)
        sampler.stop()
        write(probe / "nice-score-sampling.json", {
            "schema": "framework-lora-dual4090-probe-sampling-v1",
            "stage": "nice-score",
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "sampling": sampler.summary(),
            "cpu_memory": cpu_memory_snapshot(),
            "nvml_after_compute": compute_after,
            "nvml_after_role": role_after,
            "process_gpu_mapping_after_stop": {
                "role": _process_gpu_mapping(role_uuid, [], label="role"),
                "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
            },
            "cleanup_verified": cleaned,
        })
        if "body" in locals():
            body["process_gpu_mapping"] = {
                "role": _process_gpu_mapping(role_uuid, [], label="role"),
                "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
                "observer": ownership,
                "observed_pids": {
                    "role": sampler.summary().get("role", {}).get("observed_pids", []),
                    "compute": sampler.summary().get("compute", {}).get("observed_pids", []),
                },
                "note": "Only assigned role/compute UUIDs were queried; no other GPU was monitored.",
            }
            write(probe / "nice-score.json", body)
    if not cleaned:
        raise Dual4090Error("NICE probe cleanup failed")
    print(json.dumps({k: v for k, v in body.items() if k != "report"}, ensure_ascii=False,
                     indent=2))
    return 0


def serial_handoff(args, probe, gpu_uuid):
    """Verify role -> compute -> role with release checks between real services."""
    from types import SimpleNamespace
    phases = []
    for label, function, receipt_name, sample_name in (
            ("role-before", role_service, "role-roundtrip.json", "role-sampling.json"),
            ("compute", compute_dev, "compute-dev.json", "compute-sampling.json"),
            ("role-after", role_service, "role-roundtrip.json", "role-sampling.json")):
        directory = probe / label
        directory.mkdir()
        child = SimpleNamespace(**vars(args))
        child.probe_dir = str(directory)
        child.adapter_hash = getattr(args, "adapter_hash", None)
        child.second_adapter = None
        child.second_adapter_hash = None
        if function(child) != 0:
            raise Dual4090Error("Serial handoff phase failed", phase=label)
        sample = json.loads((directory / sample_name).read_text(encoding="utf8"))
        if sample.get("cleanup_verified") is not True:
            raise Dual4090Error("Serial handoff did not release the GPU", phase=label)
        receipt = json.loads((directory / receipt_name).read_text(encoding="utf8"))
        if label.startswith("role"):
            success = (receipt.get("first_status") == 200 and receipt.get("tool_result_status") == 200
                       and receipt.get("arguments_verified") is True and receipt.get("exact_echo") is True)
        else:
            success = receipt.get("first_status") == 200 and receipt.get("health_after_switch") == 200
        phases.append({"phase": label, "receipt": str(directory / receipt_name),
                       "cleanup_verified": True, "request_ok": success})
    body = {"schema": "framework-lora-serial-handoff-v1", "gpu_uuid": gpu_uuid,
            "phases": phases, "passed": all(p["request_ok"] for p in phases)}
    write(probe / "two-card-handoff.json", body)
    if not body["passed"]:
        raise Dual4090Error("Serial handoff requests failed", phases=phases)
    return 0


def two_card_handoff(args):
    """Both services resident simultaneously, then release compute only."""
    probe = _existing_probe_dir(args.probe_dir)
    bundle, config, serving, low_memory, role_uuid, compute_uuid = _load_bundle(args.bundle)
    if role_uuid == compute_uuid:
        return serial_handoff(args, probe, role_uuid)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise Dual4090Error("Run preflight first and pass --preflight-receipt",
                            path=args.preflight_receipt)
    adapter = args.adapter or bundle.get("initial_adapter")
    _, tokenizer, adapter_fp, _ = _model_ref(bundle, adapter)
    payload, budget = _role_tasks_and_payload(bundle, tokenizer, serving)
    model_id = bundle.get("role_model_id") or "lora-role"
    payload["model"] = model_id
    sampler = _DualNvmlSampler(None, role_uuid, compute_uuid, 0.5)
    sampler.start()
    role_process = role_stream = None
    compute_process = compute_stream = None
    body = {
        "schema": "framework-lora-dual4090-probe-two-card-handoff-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_test": False, "synthetic": False,
        "budget": budget,
        "role_gpu_uuid": role_uuid, "compute_gpu_uuid": compute_uuid,
    }
    try:
        role_process, role_stream, role_body = _start_service(
            bundle, config, serving, role=True, port=int(serving["port"]),
            gpu_uuid=role_uuid, adapter=adapter, probe=probe, label="handoff-role")
        compute_process, compute_stream, compute_body = _start_service(
            bundle, config, serving, role=False, port=int(serving["compute_port"]),
            gpu_uuid=compute_uuid, adapter=adapter, probe=probe, label="handoff-compute")
        role_snap = device_snapshot(role_uuid, None)
        compute_snap = device_snapshot(compute_uuid, None)
        role_owned = process_group_pids(role_process)
        compute_owned = process_group_pids(compute_process)
        role_map = _process_gpu_mapping(role_uuid, role_owned, label="role")
        compute_map = _process_gpu_mapping(compute_uuid, compute_owned, label="compute")
        role_pids = [p["pid"] for p in role_snap["processes"]]
        compute_pids = [p["pid"] for p in compute_snap["processes"]]
        if not role_pids or not compute_pids:
            raise Dual4090Error("Both services are not resident on the GPUs",
                                role_pids=role_pids, compute_pids=compute_pids,
                                role_launcher_pid=role_process.pid,
                                compute_launcher_pid=compute_process.pid)
        if set(role_pids) & set(compute_pids):
            raise Dual4090Error("Role/compute services overlap on one GPU",
                                role_pids=role_pids, compute_pids=compute_pids)
        if (not role_map["all_processes_owned"] or not compute_map["all_processes_owned"]
                or not role_map["processes"] or not compute_map["processes"]):
            raise Dual4090Error("Foreign GPU process detected while both services resident",
                                role_mapping=role_map, compute_mapping=compute_map)
        body["both_resident"] = {
            "role_launcher_pid": role_process.pid,
            "compute_launcher_pid": compute_process.pid,
            "role_nvml_pids": role_pids, "compute_nvml_pids": compute_pids,
            "role_launcher_in_nvml": role_process.pid in role_pids,
            "compute_launcher_in_nvml": compute_process.pid in compute_pids,
            "role_nvml": role_snap, "compute_nvml": compute_snap,
            "role_effective": role_body["effective_serving"],
            "compute_effective": compute_body["effective_serving"],
            "monitored_gpu_uuids": [role_uuid, compute_uuid],
            "process_gpu_mapping": {
                "role": role_map,
                "compute": compute_map,
                "owned_role_process_pids": role_owned,
                "owned_compute_process_pids": compute_owned,
                "no_overlap": not bool(set(role_owned) & set(compute_owned)),
                "foreign_processes_absent": True,
                "note": "Actual NVML processes mapped only on the two assigned UUIDs.",
            },
        }
        status_role, _ = _chat(int(serving["port"]), payload, timeout=300)
        status_compute, _ = _chat(int(serving["compute_port"]), payload, timeout=300)
        body["requests_while_both_resident"] = {
            "role_status": status_role, "compute_status": status_compute}
        if status_role != 200 or status_compute != 200:
            raise Dual4090Error("Two-card request failed while both services resident",
                                status_role=status_role, status_compute=status_compute)
        # Release only the compute service, then confirm compute VRAM drop or
        # idle state while the role service remains alive.
        _stop_process(compute_process, compute_stream)
        compute_process = None
        deadline = time.monotonic() + 120
        release = None
        while time.monotonic() < deadline:
            release = device_snapshot(compute_uuid, None)
            if not release["processes"]:
                break
            time.sleep(0.5)
        if release is None or release["processes"]:
            raise Dual4090Error("Compute service did not release compute GPU",
                                nvml=release)
        with urllib.request.urlopen(
                f"http://127.0.0.1:{int(serving['port'])}/health", timeout=5) as response:
            role_health = response.status
        body["after_compute_release"] = {
            "compute_nvml": release,
            "role_health": role_health,
            "role_process_alive": role_process.poll() is None,
            "process_gpu_mapping": {
                "role": _process_gpu_mapping(role_uuid, role_owned, label="role"),
                "compute": _process_gpu_mapping(compute_uuid, role_owned, label="compute"),
                "note": "Compute card released and idle while role service remains own-process resident.",
            },
        }
        if role_process.poll() is not None or role_health != 200:
            raise Dual4090Error("Role service did not stay resident after compute release")
        status_after, _ = _chat(int(serving["port"]), payload, timeout=300)
        body["role_request_after_compute_release_status"] = status_after
        if status_after != 200:
            raise Dual4090Error("Role request failed after compute release",
                                status=status_after)
    finally:
        cleanup_ok = True
        if compute_process is not None:
            cleanup_ok = _stop_process(compute_process, compute_stream) and cleanup_ok
        if role_process is not None:
            cleanup_ok = _stop_process(role_process, role_stream) and cleanup_ok
        role_final = _wait_card_idle(role_uuid)
        compute_final = _wait_card_idle(compute_uuid)
        both_idle = not role_final.get("processes") and not compute_final.get("processes")
        cleanup_ok = (cleanup_ok and both_idle
                      and (role_process is None or role_process.poll() is not None)
                      and (compute_process is None or compute_process.poll() is not None))
        sampler.stop()
        body["monitored_gpu_uuids"] = [role_uuid, compute_uuid]
        body["sampling"] = sampler.summary()
        body["nvml_after_all_stopped"] = {
            "role": role_final,
            "compute": compute_final,
        }
        body["process_gpu_mapping_after_stop"] = {
            "role": _process_gpu_mapping(role_uuid, [], label="role"),
            "compute": _process_gpu_mapping(compute_uuid, [], label="compute"),
        }
        body["cleanup"] = {
            "owned_processes_terminated": cleanup_ok,
            "both_cards_idle": both_idle,
            "monitor_thread_stopped": bool(sampler.summary().get("monitor_thread_stopped")),
            "note": "Only this probe's owned process groups were terminated; no other GPU queried.",
        }
        body["cpu_memory"] = cpu_memory_snapshot()
        write(probe / "two-card-handoff.json", body)
    if not cleanup_ok:
        raise Dual4090Error("Two-card handoff probe cleanup failed; inspect two-card-handoff.json")
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="dual4090 LoRA probe")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--role-gpu-uuid")
    p.add_argument("--compute-gpu-uuid")
    p.add_argument("--provisional-bindings", action="store_true",
                   help="Bootstrap probe preflight: pending real smoke receipt is "
                        "recorded separately; formal execution stays blocked.")
    p.set_defaults(func=preflight)
    p = sub.add_parser("role-service")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--preflight-receipt", required=True)
    p.add_argument("--adapter")
    p.add_argument("--adapter-hash")
    p.set_defaults(func=role_service)
    p = sub.add_parser("compute-dev")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--preflight-receipt", required=True)
    p.add_argument("--adapter")
    p.add_argument("--adapter-hash")
    p.add_argument("--second-adapter")
    p.add_argument("--second-adapter-hash")
    p.set_defaults(func=compute_dev)
    p = sub.add_parser("train-step")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--preflight-receipt", required=True)
    p.add_argument("--adapter")
    p.set_defaults(func=train_step)
    p = sub.add_parser("nice-contract")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--adapter")
    p.add_argument("--adapter-hash")
    p.add_argument("--state")
    p.set_defaults(func=nice_contract)
    p = sub.add_parser("nice-score")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--preflight-receipt", required=True)
    p.add_argument("--input-pickle", required=True)
    p.set_defaults(func=nice_score)
    p = sub.add_parser("two-card-handoff")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--preflight-receipt", required=True)
    p.add_argument("--adapter")
    p.set_defaults(func=two_card_handoff)
    p = sub.add_parser("_train-step-child")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--adapter")
    p.set_defaults(func=_train_step_child)
    args = parser.parse_args(argv)
    try:
        if args.command != "_train-step-child" and read(args.bundle).get("hardware_only"):
            if args.command not in {"train-step", "role-service", "compute-dev", "two-card-handoff"}:
                raise Dual4090Error("Hardware diagnostics cannot authorize formal or NICE probes")
            receipt = read(args.preflight_receipt)
            _, _, _, _, role, compute = _load_bundle(args.bundle)
            if (receipt.get("scope") != "hardware_only" or receipt.get("formal") is not False
                    or receipt.get("input_sha") != sha(args.bundle)
                    or receipt.get("devices") != [role, compute]):
                raise Dual4090Error("Hardware-only receipt mismatch")
            args.adapter_hash = receipt["adapter_hash"]
        return args.func(args)
    except Lab24Error as exc:
        print(json.dumps({"status": "blocked", "error": str(exc),
                          "details": getattr(exc, "details", {})},
                         ensure_ascii=False, default=str), file=sys.stderr)
        return 2
    except Exception as exc:
        if args.command == "_train-step-child":
            import traceback
            traceback.print_exc()
        print(json.dumps({"status": "error", "error_type": type(exc).__name__,
                          "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
