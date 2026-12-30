#!/usr/bin/env python3
"""Lightweight single-GPU probe/preflight for the lab24 LoRA framework profile.

This script never writes into the formal run directory.  The probe directory is
explicit and must be fresh.  It provides:
  preflight      config/bundle/BF16/UUID/port/free-GPU/longest-request checks
  service        minimal owned vLLM service start + 32K tool-call round trip
  reload         unload/load adapter through the same owned service and verify
  train-step     one real 2048-token LoRA forward/backward/optimizer step
  nice-contract  verify the required external NICE module/Adam contract (does
                 not fabricate scores or zero moments)

Real model, GPU, checker/NICE/Adam assets are still required on the server.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_CODE / "src"))

from self_curate.experiments.ordinary.common import digest, read, sha, write
from self_curate.experiments.ordinary.device_env import (
    child_env, sanitize_ray_env_inplace,
)
from self_curate.experiments.ordinary.framework_lab24 import (
    DEFAULT_LOW_MEMORY, DEFAULT_SERVING, PROFILE, Lab24Error, Lab24StageManager,
    check_port_free, resolved_bundle_settings, validate_bf16_model, validate_config,
)


def _fresh_dir(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise Lab24Error("Probe directory must be fresh and separate from formal state",
                         path=str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_bundle(path):
    bundle = read(path)
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle["config"])
    validate_config(config)
    serving, low_memory = resolved_bundle_settings(bundle)
    return bundle, config, serving, low_memory


def _gpu_uuid_from_config(config, override=None):
    if override:
        if not override.startswith("GPU-"):
            raise Lab24Error("Explicit GPU UUID must start with GPU-", gpu_uuid=override)
        return override
    values = list((config.get("hardware") or {}).get("gpu_uuids") or [])
    if len(values) != 1:
        raise Lab24Error("Exactly one explicit GPU UUID is required",
                         gpu_uuids=values)
    return values[0]


def preflight(args):
    probe = _fresh_dir(args.probe_dir)
    bundle, config, serving, low_memory = _load_bundle(args.bundle)
    if serving["max_num_seqs"] != 1 or int(serving["max_model_len"]) != 32768:
        raise Lab24Error("lab24 probe requires max_num_seqs=1 and max_model_len=32768")
    if config.get("training", {}).get("gradient_checkpointing") is not True:
        raise Lab24Error("lab24 trainer config lacks gradient_checkpointing=true")
    uuid = _gpu_uuid_from_config(config, args.gpu_uuid)
    for field in ("model_path", "tokenizer", "initial_adapter"):
        if not bundle.get(field) or not Path(str(bundle[field])).exists():
            raise Lab24Error("Probe preflight is missing a required bundle asset",
                             field=field, value=bundle.get(field))
    if not str(bundle.get("role_endpoint") or "").startswith(("http://", "https://")):
        raise Lab24Error("Probe preflight is missing an HTTP role_endpoint",
                         value=bundle.get("role_endpoint"))
    model_check = validate_bf16_model(bundle["model_path"])
    port = int(args.port or serving["port"])
    check_port_free(port, serving.get("host", "127.0.0.1"))
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(uuid.encode())
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        try:
            procs = [int(getattr(p, "pid", 0)) for p in
                     nv.nvmlDeviceGetComputeRunningProcesses(handle)]
        except Exception:
            procs = []
    finally:
        nv.nvmlShutdown()
    if mem.total < (24 - 1) * 1024**3:
        raise Lab24Error("GPU is smaller than the 24GB lab profile",
                         total_bytes=mem.total, gpu_uuid=uuid)
    if procs:
        raise Lab24Error("GPU is not idle at probe start", gpu_uuid=uuid, pids=procs)
    if mem.free < float(serving["required_free_gpu_gb"]) * 1024**3:
        raise Lab24Error("Insufficient free GPU memory for lab24 probe",
                         free_bytes=mem.free, gpu_uuid=uuid)
    body = {
        "schema": "framework-lora-lab24-probe-preflight-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": PROFILE, "probe_dir": str(probe.resolve()),
        "bundle": str(Path(args.bundle).resolve()),
        "gpu_uuid": uuid, "port": port,
        "model_check": model_check, "serving": serving,
        "low_memory": low_memory,
        "memory_total_bytes": int(mem.total), "memory_free_bytes": int(mem.free),
    }
    write(probe / "preflight.json", body)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def _start_service(bundle, config, serving, uuid, port, probe):
    """Start one owned vLLM process using exactly the lab24 serving flags."""
    import subprocess
    model_id = bundle.get("role_model_id") or bundle.get("model_id") or "lora-role"
    adapter = bundle.get("initial_adapter")
    log = probe / "vllm-service.log"
    if log.exists():
        raise Lab24Error("Probe service log already exists; use a fresh probe dir",
                         path=str(log))
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(bundle["model_path"]),
        "--dtype", str(serving["dtype"]),
        "--served-model-name", str(model_id),
        "--host", str(serving.get("host", "127.0.0.1")),
        "--port", str(port),
        "--tensor-parallel-size", "1",
        "--max-model-len", str(serving["max_model_len"]),
        "--max-num-seqs", str(serving["max_num_seqs"]),
        "--gpu-memory-utilization", str(serving["gpu_memory_utilization"]),
        "--max-num-batched-tokens", str(serving["max_num_batched_tokens"]),
    ]
    if serving.get("enable_tool_calling", True):
        parser = serving.get("tool_parser")
        if not isinstance(parser, str) or not parser.strip():
            raise ValueError("Probe requires explicit serving tool_parser")
        command += ["--enable-auto-tool-choice", "--tool-call-parser", str(parser)]
    if serving.get("enable_chunked_prefill", True):
        command += ["--enable-chunked-prefill"]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", str(serving.get("max_lora_rank", 16)),
                    "--lora-modules", f"{model_id}={adapter}"]
    env = child_env(
        uuid,
        ray_tmpdir=probe / "vllm-ray-tmp",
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
        "schema": "framework-lora-lab24-probe-service-v1",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_test": True, "synthetic": False,
        "command": command, "pid": process.pid, "port": port,
        "model_id": model_id, "adapter": adapter,
        "adapter_fingerprint": None,
        "serving": serving, "log": str(log.resolve()),
    }
    if adapter:
        from self_curate.training.artifacts import checkpoint_fingerprint
        body["adapter_fingerprint"] = checkpoint_fingerprint(Path(adapter))[0]
    deadline = time.monotonic() + 600
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise Lab24Error("Probe vLLM service exited before health check",
                                 exit_code=process.returncode, log=str(log))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise Lab24Error("Probe vLLM health timeout", port=port)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as response:
            models = json.loads(response.read().decode("utf-8"))
        body["models"] = models
        max_lens = [int(row.get("max_model_len")) for row in (models.get("data") or [])
                    if isinstance(row, dict) and row.get("max_model_len") is not None]
        if not max_lens or min(max_lens) < 32768:
            raise Lab24Error("Probe vLLM did not expose 32K max_model_len",
                             models=models)
    except Exception:
        _stop_process(process, stream)
        raise
    write(probe / "service.json", body)
    return process, stream, body


def _stop_process(process, stream):
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except Exception:
                process.kill()
                process.wait(timeout=10)
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _chat(port, payload, timeout=120):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", errors="replace")[:1000]}


def _long_prompt(bundle, config, serving):
    """Build a real near-context request from the frozen development rows."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"], local_files_only=True)
    texts = []
    dev = bundle.get("if_dev_rows")
    if dev and Path(dev).is_file():
        for line in Path(dev).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                texts.append(row.get("instruction") or json.dumps(row.get("messages") or "", ensure_ascii=False))
    if not texts and bundle.get("pool"):
        for line in (Path(bundle["pool"]) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                texts.append(row.get("instruction") or row.get("prompt") or
                             json.dumps(row.get("messages") or row, ensure_ascii=False))
    if not texts:
        raise Lab24Error("Long-context probe needs real dev/pool rows")
    longest = max(texts, key=lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    tokens = tokenizer.encode(longest, add_special_tokens=False)
    limit = int(serving["max_model_len"]) - int(serving["context_output_reserve"])
    if len(tokens) > limit:
        raise Lab24Error("Probe long request exceeds 32K minus output reserve",
                         tokens=len(tokens), limit=limit)
    return longest, len(tokens)


def service(args):
    probe = Path(args.probe_dir)
    if not probe.is_dir():
        raise Lab24Error("Run probe preflight first in the same fresh directory",
                         probe_dir=str(probe))
    bundle, config, serving, low_memory = _load_bundle(args.bundle)
    uuid = _gpu_uuid_from_config(config, args.gpu_uuid)
    port = int(args.port or serving["port"])
    check_port_free(port, serving.get("host", "127.0.0.1"))
    if args.preflight_receipt and not Path(args.preflight_receipt).is_file():
        raise Lab24Error("Probe preflight receipt is missing",
                         path=args.preflight_receipt)
    text, input_tokens = _long_prompt(bundle, config, serving)
    process, stream, service_body = _start_service(bundle, config, serving, uuid, port, probe)
    receipt = {"schema": "framework-lora-lab24-probe-service-roundtrip-v1",
               "proxy_test": True, "synthetic": False,
               "model_id": service_body["model_id"],
               "input_tokens": input_tokens,
               "context_limit": serving["max_model_len"],
               "output_reserve": serving["context_output_reserve"]}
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
    try:
        payload = {
            "model": service_body["model_id"],
            "messages": [
                {"role": "system", "content": "Use the supplied tool exactly once for key 'probe-42', then answer."},
                {"role": "user", "content": text},
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 512,
        }
        status, body = _chat(port, payload)
        receipt["first_status"] = status
        receipt["first_response"] = body
        choices = body.get("choices") if isinstance(body, dict) else None
        message = choices[0].get("message") if choices else None
        tool_calls = (message or {}).get("tool_calls") or []
        receipt["tool_call_seen"] = bool(tool_calls)
        if status != 200 or not message:
            raise Lab24Error("Long-context role tool request failed", status=status,
                             response=body)
        if tool_calls:
            second = {
                "model": service_body["model_id"],
                "messages": [
                    {"role": "system", "content": "Use the supplied tool exactly once for key 'probe-42', then answer."},
                    {"role": "user", "content": "Tool result: probe-42=ok. Give the final answer."},
                    {"role": "assistant", "content": message.get("content") or "",
                     "tool_calls": tool_calls},
                    {"role": "tool", "tool_call_id": tool_calls[0].get("id", "probe"),
                     "content": "ok"},
                ],
                "tools": tools, "temperature": 0, "max_tokens": 128,
            }
            status2, body2 = _chat(port, second)
            receipt["tool_result_status"] = status2
            receipt["tool_result_response"] = body2
            if status2 != 200:
                raise Lab24Error("Role tool-result round trip failed", status=status2,
                                 response=body2)
            receipt["tool_result_seen"] = bool(
                ((body2.get("choices") or [{}])[0].get("message") or {}).get("content"))
        else:
            receipt["tool_result_seen"] = False
    finally:
        pids = [process.pid]
        _stop_process(process, stream)
        receipt["owned_pids"] = pids
        receipt["service_stopped"] = process.poll() is not None
        write(probe / "service-roundtrip.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("first_response", "tool_result_response")},
                     ensure_ascii=False, indent=2))
    return 0


def reload_probe(args):
    probe = Path(args.probe_dir)
    if not probe.is_dir():
        raise Lab24Error("Run probe preflight first in the same fresh directory",
                         probe_dir=str(probe))
    bundle, config, serving, low_memory = _load_bundle(args.bundle)
    uuid = _gpu_uuid_from_config(config, args.gpu_uuid)
    port = int(args.port or serving["port"])
    check_port_free(port, serving.get("host", "127.0.0.1"))
    process, stream, service_body = _start_service(bundle, config, serving, uuid, port, probe)
    adapter = bundle.get("initial_adapter")
    if not adapter:
        _stop_process(process, stream)
        raise Lab24Error("Adapter reload probe requires initial_adapter")
    from self_curate.training.artifacts import checkpoint_fingerprint
    before = checkpoint_fingerprint(Path(adapter))[0]
    model_id = service_body["model_id"]
    result = {"schema": "framework-lora-lab24-probe-reload-v1",
              "proxy_test": True, "synthetic": False,
              "adapter": adapter, "adapter_fingerprint_before": before,
              "model_id": model_id}
    try:
        for url, body in (
            (f"http://127.0.0.1:{port}/v1/unload_lora_adapter", {"lora_name": model_id}),
            (f"http://127.0.0.1:{port}/v1/load_lora_adapter",
             {"lora_name": model_id, "lora_path": adapter}),
        ):
            request = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    result[url.rsplit("/", 1)[-1] + "_status"] = response.status
            except urllib.error.HTTPError as exc:
                raise Lab24Error("Adapter reload endpoint failed", url=url,
                                 status=exc.code,
                                 body=exc.read().decode("utf-8", errors="replace")[:500]) from exc
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as response:
            result["models_after_reload"] = json.loads(response.read().decode("utf-8"))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
            result["health_after_reload"] = response.status
        after = checkpoint_fingerprint(Path(adapter))[0]
        result["adapter_fingerprint_after"] = after
        if after != before:
            raise Lab24Error("Adapter bytes changed during reload probe",
                             before=before, after=after)
    finally:
        _stop_process(process, stream)
        result["service_stopped"] = process.poll() is not None
        write(probe / "reload.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def train_step(args):
    probe = _fresh_dir(args.probe_dir)
    bundle, config, serving, low_memory = _load_bundle(args.bundle)
    uuid = _gpu_uuid_from_config(config, args.gpu_uuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    sanitize_ray_env_inplace(tmpdir=probe / "train-step-ray-tmp")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import PeftModel, LoraConfig, get_peft_model
    from self_curate.training.artifacts import checkpoint_fingerprint
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"], local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    from self_curate.training.ordinary import encode_example
    encoded = None
    for line in (Path(bundle["pool"]) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        candidate = json.loads(line)
        try:
            attempt = encode_example(candidate, tokenizer, int(config["lora"]["max_length"]),
                                     last_assistant_only=True)
        except Exception:
            continue
        encoded = attempt
        break
    if encoded is None:
        raise Lab24Error("No <=2048 probe training row with valid supervision")
    ids = list(encoded["input_ids"])
    target_labels = list(encoded["labels"])
    length = len(ids)
    if length > 2048:
        raise Lab24Error("Probe training row exceeds 2048", tokens=length)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.tensor([ids + [pad_id] * (2048 - len(ids))], device="cuda:0")
    labels = torch.tensor([target_labels + [-100] * (2048 - len(target_labels))],
                          device="cuda:0")
    set_seed(42)
    model = AutoModelForCausalLM.from_pretrained(bundle["model_path"],
                                                 local_files_only=True,
                                                 torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    adapter = bundle["initial_adapter"]
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True,
                                          local_files_only=True)
    else:
        raise Lab24Error("lab24 probe requires an initial LoRA adapter")
    model.to("cuda:0")
    for p in model.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    loss = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                 labels=labels).loss
    if not torch.isfinite(loss):
        raise Lab24Error("Nonfinite probe training loss")
    loss.backward()
    grad_names = [n for n, p in model.named_parameters()
                  if p.requires_grad and p.grad is not None]
    if not grad_names:
        raise Lab24Error("Probe forward/backward produced no LoRA gradients")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6)
    optimizer.step()
    peak = int(torch.cuda.max_memory_allocated())
    body = {
        "schema": "framework-lora-lab24-probe-train-step-v1",
        "proxy_test": True, "synthetic": False,
        "max_length": 2048, "input_tokens": length,
        "gradient_checkpointing": True, "loss": float(loss.detach()),
        "optimizer_step": 1, "lora_gradient_parameters": len(grad_names),
        "gpu_peak_allocated_bytes": peak,
        "base_fingerprint": checkpoint_fingerprint(Path(bundle["model_path"]))[0],
    }
    del optimizer, model, input_ids, labels
    torch.cuda.empty_cache()
    write(probe / "train-step.json", body)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def nice_contract(args):
    probe = _fresh_dir(args.probe_dir)
    bundle, config, serving, low_memory = _load_bundle(args.bundle)
    module_name = os.environ.get("FRAMEWORK_NICE_MODULE")
    scoring = bundle.get("scoring_assets") or {}
    missing = []
    if not module_name:
        missing.append("FRAMEWORK_NICE_MODULE")
    if not scoring.get("scoring_model_ref") or not scoring.get("adam_identity") or \
            not scoring.get("coordinates") or not scoring.get("adam_receipt"):
        missing.append("scoring_assets(real named Adam asset)")
    if missing:
        raise Lab24Error("One-NICE probe is blocked by explicit missing assets",
                         missing=missing,
                         note="Use exp003_bundle import-scoring-asset with a real warmup Adam receipt; never use zero moments")
    from self_curate.experiments.ordinary.framework_adapters import load_scoring_asset
    asset = load_scoring_asset(scoring["adam_receipt"])
    module = __import__(module_name, fromlist=["build_nice_evaluator"])
    if not hasattr(module, "build_nice_evaluator"):
        raise Lab24Error("NICE module lacks build_nice_evaluator", module=module_name)
    body = {
        "schema": "framework-lora-lab24-probe-nice-contract-v1",
        "proxy_test": True, "synthetic": False,
        "module": module_name, "scoring_asset_identity": asset.get("asset_identity"),
        "adam_identity": asset.get("adam_identity"),
        "note": "Module/asset contract checked; run the server one-NICE probe through the bounded evaluator interface with the real asset and GPU stage ownership. No score or zero moment is invented.",
    }
    write(probe / "nice-contract.json", body)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="lab24 single-GPU LoRA probe")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--gpu-uuid")
    p.add_argument("--port", type=int)
    p.set_defaults(func=preflight)
    p = sub.add_parser("service")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--gpu-uuid")
    p.add_argument("--port", type=int)
    p.add_argument("--preflight-receipt")
    p.set_defaults(func=service)
    p = sub.add_parser("reload")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--gpu-uuid")
    p.add_argument("--port", type=int)
    p.set_defaults(func=reload_probe)
    p = sub.add_parser("train-step")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--gpu-uuid")
    p.set_defaults(func=train_step)
    p = sub.add_parser("nice-contract")
    p.add_argument("--bundle", required=True)
    p.add_argument("--probe-dir", required=True)
    p.set_defaults(func=nice_contract)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Lab24Error as exc:
        print(json.dumps({"status": "blocked", "error": str(exc),
                          "details": exc.details}, ensure_ascii=False),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
