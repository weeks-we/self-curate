"""Low-memory Linux single-GPU 24GB profile for the Qwen3-4B LoRA framework.

The lab24 profile keeps the full skill-conditioned protocol unchanged: full
three-role workflow, M=1 NICE, structured round history, 32K role context,
Initial/Final and all three IF benchmarks.  This module only owns the explicit
low-memory runtime contract: config validation, BF16/free-GPU/port checks,
serial stage execution, one owned vLLM service with runtime LoRA switching,
NVML stage telemetry and explicit release receipts.  No model is downloaded,
no synthetic fallback is introduced, and only services started by this runtime
are stopped.
"""
from __future__ import annotations

import gc
import gzip
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .common import digest, read, sha, write

PROFILE = "framework_lora_lab24"
SCHEMA = "ordinary-framework-lora-smoke-v1"
MODEL_KEY = "qwen3_4b"
MODEL_REPO = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
GIB = 1024 ** 3
DEFAULT_SERVING = {
    "backend": "vllm",
    "dtype": "bfloat16",
    "max_num_seqs": 1,
    "gpu_memory_utilization": 0.82,
    "max_model_len": 32768,
    "max_num_batched_tokens": 4096,
    "max_lora_rank": 16,
    "enable_chunked_prefill": True,
    "enable_tool_calling": True,
    "tool_parser": "hermes",
    "host": "127.0.0.1",
    "port": 8101,
    "context_output_reserve": 2048,
    "context_margin": 64,
    "require_free_gpu": True,
    "require_bf16": True,
    "required_free_gpu_gb": 20.0,
    "require_served_capacity_check": True,
    "require_longest_request_check": True,
}
DEFAULT_LOW_MEMORY = {
    "enabled": True,
    "serial_stages": True,
    "release_between_stages": True,
    "owned_services_only": True,
    "stage_nvml_telemetry": True,
    "forward_batch_size": 1,
    "cpu_readonly_adam": True,
    "cpu_gradient_cache": True,
    "cpu_projection": True,
    "release_memory_tolerance_gb": 1.0,
}


class Lab24Error(RuntimeError):
    """Explicit low-memory runtime refusal/failure with structured details."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class Lab24ResourceError(Lab24Error):
    """The stage could not fit; carries stage, observed memory and adjustments."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _find_gzip_payload(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return read(path)


def _model_meta(config):
    model = config.get("model")
    if isinstance(model, dict):
        return model
    meta = config.get("model_metadata") or {}
    if isinstance(meta, dict):
        return meta
    return {}


def validate_config(config, *, require_revision=True):
    """Validate the explicit lab24 profile without touching model/GPU assets."""
    if not isinstance(config, dict):
        raise Lab24Error("lab24 config must be an object")
    if config.get("schema") != SCHEMA:
        raise Lab24Error("lab24 config must reuse the LoRA framework schema",
                         schema=config.get("schema"))
    if config.get("profile") != PROFILE:
        raise Lab24Error("Unexpected profile for lab24 config", profile=config.get("profile"))
    meta = _model_meta(config)
    if isinstance(config.get("model"), dict):
        key = config.get("model_key") or MODEL_KEY
        if key != MODEL_KEY:
            raise Lab24Error("lab24 is explicit for qwen3_4b only", model_key=key)
        if meta.get("hf") != MODEL_REPO:
            raise Lab24Error("lab24 requires the pinned Qwen/Qwen3-4B model",
                             hf=meta.get("hf"))
        if require_revision and meta.get("revision") != MODEL_REVISION:
            raise Lab24Error("lab24 requires the original Qwen3-4B revision",
                             revision=meta.get("revision"))
    else:
        if config.get("model") != MODEL_KEY:
            raise Lab24Error("lab24 is explicit for qwen3_4b only",
                             model=config.get("model"))
        if meta.get("hf") not in (None, MODEL_REPO):
            raise Lab24Error("lab24 model metadata differs from Qwen/Qwen3-4B",
                             hf=meta.get("hf"))
        if require_revision and meta.get("revision") not in (None, MODEL_REVISION):
            raise Lab24Error("lab24 model metadata revision differs from Qwen3-4B",
                             revision=meta.get("revision"))
    if meta.get("family") not in (None, "qwen3") or meta.get("thinking") not in (None, False):
        raise Lab24Error("lab24 requires qwen3 non-thinking metadata")
    lora = config.get("lora") or {}
    expected_lora = {
        "parameterization": "lora", "base_frozen": True,
        "rank": 8, "alpha": 16, "dropout": 0.0, "bias": "none",
        "world_size": 1, "micro_batch_size": 1,
        "gradient_accumulation_steps": 32, "global_batch_size": 32,
        "max_length": 2048, "agent_context_tokens": 32768,
        "agent_context_tokens_max": 32768,
    }
    for key, expected in expected_lora.items():
        if lora.get(key) != expected:
            raise Lab24Error("lab24 LoRA/profile field changed: " + key,
                             expected=expected, actual=lora.get(key))
    if list(lora.get("target_modules") or ()) != [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"]:
        raise Lab24Error("lab24 LoRA target_modules differ from the frozen LoRA profile")
    training = config.get("training") or {}
    if training.get("bf16") is not True or training.get("forward_dtype") != "bfloat16":
        raise Lab24Error("lab24 requires explicit BF16 forward")
    if training.get("master_parameter_dtype") not in ("float32",):
        raise Lab24Error("lab24 requires FP32 master parameters for LoRA")
    if training.get("gradient_checkpointing") is not True:
        raise Lab24Error("lab24 requires explicit training.gradient_checkpointing=true")
    if training.get("supervision_policy") != "last_assistant_only_v1":
        raise Lab24Error("lab24 supervision policy differs")
    if (config.get("terminal_policy") or config.get("quantization") or
            training.get("quantization") or lora.get("quantization")):
        raise Lab24Error("lab24 forbids quantization")
    resources = config.get("resources") or {}
    if resources.get("gpus") != 1 or resources.get("gpu_memory_gb") != 24:
        raise Lab24Error("lab24 requires resources.gpus=1 and gpu_memory_gb=24",
                         resources=resources)
    if (config.get("inner_mode") != "nice" or
            int(config.get("nice_rollouts", 0)) != 1 or
            int(config.get("dev_per_skill", 0)) != 20 or
            int(config.get("dev_count", 0)) != 20 or
            int(lora.get("rounds", 0)) != 3 or
            int(lora.get("inner_attempts_per_round", 0)) != 5 or
            lora.get("pool_fraction") != 0.1 or
            lora.get("round_budgets") is not None):
        raise Lab24Error("lab24 must preserve rounds/attempts/10% quota/M=1/dev=20")
    if config.get("acceptance") != "accept_completed":
        raise Lab24Error("lab24 acceptance must remain accept_completed")
    if list(config.get("context_limits") or ()) != [8192, 16384, 32768]:
        raise Lab24Error("lab24 context limits must remain 8192/16384/32768")
    if int(config.get("agent_context_tokens", lora.get("agent_context_tokens", 0))) != 32768 or \
            int(config.get("agent_context_tokens_max", lora.get("agent_context_tokens_max", 0))) != 32768:
        raise Lab24Error("lab24 must preserve the 32K agent context")
    serving = {**DEFAULT_SERVING, **dict(config.get("serving") or {})}
    for key in ("backend", "dtype", "max_num_seqs", "gpu_memory_utilization",
                "max_model_len", "max_num_batched_tokens", "max_lora_rank",
                "host", "port", "tool_parser", "context_output_reserve",
                "context_margin", "required_free_gpu_gb", "require_free_gpu",
                "require_bf16", "require_served_capacity_check",
                "require_longest_request_check"):
        if key not in serving:
            raise Lab24Error("lab24 serving setting missing: " + key)
    if serving["backend"] != "vllm" or serving["dtype"] != "bfloat16":
        raise Lab24Error("lab24 serving requires BF16 vLLM")
    if serving["tool_parser"] != "hermes":
        raise Lab24Error("lab24 requires the frozen Qwen3-4B tool_parser=hermes",
                         tool_parser=serving["tool_parser"])
    if serving["max_num_seqs"] != 1:
        raise Lab24Error("lab24 role serving requires max_num_seqs=1",
                         max_num_seqs=serving["max_num_seqs"])
    if not 0 < float(serving["gpu_memory_utilization"]) < 1:
        raise Lab24Error("lab24 gpu_memory_utilization must be in (0,1)")
    if int(serving["max_model_len"]) != 32768:
        raise Lab24Error("lab24 must keep the 32K serving context",
                         max_model_len=serving["max_model_len"])
    if int(serving["max_num_batched_tokens"]) < 1:
        raise Lab24Error("lab24 max_num_batched_tokens must be positive")
    if int(serving["max_lora_rank"]) < 8:
        raise Lab24Error("lab24 max_lora_rank must cover rank 8")
    if not (0 < int(serving["port"]) < 65536):
        raise Lab24Error("lab24 serving port is invalid", port=serving["port"])
    reserve = int(serving["context_output_reserve"])
    if reserve <= 0 or reserve >= int(serving["max_model_len"]):
        raise Lab24Error("lab24 output reserve is outside the 32K context")
    if not serving["require_free_gpu"] or not serving["require_bf16"]:
        raise Lab24Error("lab24 must require free GPU and BF16 checks")
    if float(serving["required_free_gpu_gb"]) <= 0:
        raise Lab24Error("lab24 required_free_gpu_gb must be positive")
    low_memory = {**DEFAULT_LOW_MEMORY, **dict(config.get("low_memory") or {})}
    required_low = {
        "enabled": True, "serial_stages": True, "release_between_stages": True,
        "owned_services_only": True, "stage_nvml_telemetry": True,
        "forward_batch_size": 1, "cpu_readonly_adam": True,
        "cpu_gradient_cache": True, "cpu_projection": True,
    }
    for key, expected in required_low.items():
        if low_memory.get(key) != expected:
            raise Lab24Error("lab24 low_memory field changed: " + key,
                             expected=expected, actual=low_memory.get(key))
    return {"serving": serving, "low_memory": low_memory}


def resolved_bundle_settings(bundle):
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle.get("config") or {})
    checked = validate_config(config, require_revision=False)
    serving = {**checked["serving"], **dict(bundle.get("serving") or {})}
    low_memory = {**checked["low_memory"], **dict(bundle.get("low_memory") or {})}
    return serving, low_memory


def lab24_missing(bundle):
    """Preflight gaps for the lab24 profile; no GPU/model loading here."""
    gaps = []
    try:
        config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle.get("config") or {})
        validate_config(config)
    except Exception as exc:
        gaps.append("lab24_config_invalid:" + type(exc).__name__)
    if not isinstance(bundle.get("serving"), dict) or not bundle.get("serving"):
        gaps.append("serving")
    if not isinstance(bundle.get("low_memory"), dict) or not bundle.get("low_memory"):
        gaps.append("low_memory")
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle.get("config") or {})
    training = config.get("training") or {}
    if training.get("gradient_checkpointing") is not True:
        gaps.append("training.gradient_checkpointing")
    if (config.get("model") == MODEL_KEY and
            (config.get("model_metadata") or {}).get("revision") not in (None, MODEL_REVISION)):
        gaps.append("model.revision")
    if (bundle.get("parameterization") != "lora" or
            int(bundle.get("nice_rollouts", 0)) != 1 or
            int(bundle.get("dev_per_skill", 0)) != 20 or
            int(bundle.get("context_tokens", 0)) != 32768 or
            int(bundle.get("context_tokens_max", 0)) != 32768):
        gaps.append("lab24_bundle_protocol")
    return sorted(set(gaps))


def serving_config(bundle, config, serving, gpu_uuid):
    model_key = config.get("model") if isinstance(config.get("model"), str) else MODEL_KEY
    role_id = str(bundle.get("role_model_id") or bundle.get("model_id") or "lora-role")
    return {
        "model": model_key,
        "hardware": {"gpu_uuids": [gpu_uuid]},
        "evaluation": {
            "replicas": 1,
            "tensor_parallel_size": 1,
            "served_model_name": role_id + "-base",
            "lora_module_name": role_id,
            "max_model_len": int(serving["max_model_len"]),
            "max_num_seqs_per_replica": int(serving["max_num_seqs"]),
            "gpu_memory_utilization": float(serving["gpu_memory_utilization"]),
            "max_num_batched_tokens": int(serving["max_num_batched_tokens"]),
            "enable_tool_calling": bool(serving.get("enable_tool_calling", True)),
            "enable_chunked_prefill": bool(serving.get("enable_chunked_prefill", True)),
            "tool_parser": serving.get("tool_parser"),
            "runtime_lora_switching": True,
            "max_lora_rank": int(serving.get("max_lora_rank", 16)),
        },
    }


def check_port_free(port, host="127.0.0.1"):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, int(port)))
        return True
    except OSError as exc:
        raise Lab24Error("Requested role/service port is not free",
                         port=int(port), host=host, error=str(exc)) from exc
    finally:
        sock.close()


def validate_bf16_model(model_path):
    if not model_path:
        raise Lab24Error("Model path is missing for lab24 BF16 check",
                         missing="model_path")
    model_path = Path(model_path)
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        raise Lab24Error("Model config.json is missing", model_path=str(model_path))
    body = read(cfg_path)
    if body.get("quantization_config"):
        raise Lab24Error("Quantized model weights are forbidden for lab24",
                         model_path=str(model_path), quantization=body.get("quantization_config"))
    dtype = body.get("torch_dtype") or body.get("dtype")
    if dtype is not None and str(dtype) not in ("bfloat16", "bf16", "float32"):
        raise Lab24Error("Base model is not a BF16/FP32 frozen base",
                         model_path=str(model_path), dtype=str(dtype))
    if str(body.get("model_type", "")).lower().startswith(("gptq", "awq")):
        raise Lab24Error("Quantized model_type is forbidden for lab24")
    return {"model_path": str(model_path.resolve()), "torch_dtype": dtype,
            "quantization_config": body.get("quantization_config")}


def _nvml_snapshot(nvml_module, uuid):
    nv = nvml_module
    if nv is None:
        import pynvml as nv
    nv.nvmlInit()
    try:
        handles = nv.nvmlDeviceGetHandleByUUID(uuid.encode() if isinstance(uuid, str) else uuid)
        handle = handles
        memory = nv.nvmlDeviceGetMemoryInfo(handle)
        processes = []
        try:
            rows = nv.nvmlDeviceGetComputeRunningProcesses(handle)
        except Exception:
            rows = []
        for row in rows:
            processes.append({
                "pid": int(getattr(row, "pid", row.get("pid") if isinstance(row, dict) else 0)),
                "used_gpu_memory_bytes": int(getattr(row, "usedGpuMemory", 0) or 0)
                if not isinstance(row, dict) else int(row.get("used_gpu_memory_bytes", row.get("usedGpuMemory", 0)) or 0),
            })
        return {
            "gpu_uuid": uuid,
            "memory_total_bytes": int(memory.total),
            "memory_used_bytes": int(memory.used),
            "memory_free_bytes": int(memory.free),
            "processes": processes,
        }
    finally:
        nv.nvmlShutdown()


class _NvmlSampler:
    def __init__(self, nvml_module, uuid, interval=0.5):
        self.nvml_module, self.uuid, self.interval = nvml_module, uuid, float(interval)
        self.samples = []
        self.errors = []
        self._stop = threading.Event()
        self._thread = None

    def sample(self):
        try:
            value = _nvml_snapshot(self.nvml_module, self.uuid)
            self.samples.append(value)
            return value
        except Exception as exc:
            self.errors.append(type(exc).__name__ + ": " + str(exc))
            return None

    def start(self):
        self.sample()
        self._thread = threading.Thread(target=self._run, name="lab24-nvml", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        final = self.sample()
        return final

    def summary(self):
        if not self.samples:
            return {"samples": 0, "errors": list(self.errors)}
        used = [item["memory_used_bytes"] for item in self.samples]
        free = [item["memory_free_bytes"] for item in self.samples]
        peak = self.samples[max(range(len(self.samples)),
                                 key=lambda i: self.samples[i]["memory_used_bytes"])]
        return {
            "samples": len(self.samples),
            "peak_memory_used_bytes": max(used),
            "min_memory_free_bytes": min(free),
            "peak_sample": peak,
            "errors": list(self.errors),
            "first": self.samples[0],
            "last": self.samples[-1],
        }


def _torch_empty_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def _as_model_ref(value):
    from self_curate.contracts import ModelRef
    from self_curate.contracts.parsing import model_ref as parse_model_ref
    if isinstance(value, ModelRef):
        return value
    if isinstance(value, dict):
        if value.get("schema_version") and value.get("base_model_id"):
            return parse_model_ref(value)
        if isinstance(value.get("model_ref"), dict):
            return parse_model_ref(value["model_ref"])
    raise Lab24Error("Expected a canonical ModelRef for lab24 service switching")


class Lab24StageManager:
    """Serial GPU stage owner for the 24GB lab profile.

    Only the vLLM process group started by this manager through the injected
    service backend is ever stopped.  Unknown GPU processes are never killed;
    they produce an explicit stage refusal with observed memory/process data.
    """

    def __init__(self, *, bundle, config, backend, store, output,
                 initial_model, model_ref, nvml_module=None, service_backend=None,
                 telemetry_interval=0.5, release_timeout=60.0):
        self.bundle = bundle
        self.config = config
        self.backend = backend
        self.service_backend = service_backend or backend
        self.store = store
        self.output = Path(output)
        self.root = self.output / "lab24"
        self.root.mkdir(parents=True, exist_ok=True)
        self.telemetry_interval = float(telemetry_interval)
        self.release_timeout = float(release_timeout)
        checked = validate_config(
            {**config, "model": config.get("model")} if not isinstance(config.get("model"), dict)
            else config,
            require_revision=False)
        self.serving = {**checked["serving"], **dict(bundle.get("serving") or {})}
        self.low_memory = {**checked["low_memory"], **dict(bundle.get("low_memory") or {})}
        hardware = config.get("hardware") or {}
        uuids = list(hardware.get("gpu_uuids") or [])
        if not uuids and not bundle.get("test_profile"):
            raise Lab24Error("lab24 requires an explicit single GPU UUID",
                             missing="hardware.gpu_uuids")
        self.gpu_uuid = uuids[0] if uuids else None
        if uuids and (len(uuids) != 1 or not str(uuids[0]).startswith("GPU-")):
            raise Lab24Error("lab24 requires exactly one explicit GPU UUID", gpu_uuids=uuids)
        self.port = int(self.serving.get("port", 8101))
        self.endpoint = f"http://127.0.0.1:{self.port}/v1"
        self.model_id = bundle.get("role_model_id") or bundle.get("model_id") or "lora-role"
        self.nvml_module = nvml_module
        self._registered = {}
        self._served_ref = None
        self._service_owned = False
        self._active_stage = None
        self._lock = threading.RLock()
        self.initial_ref = model_ref
        self._register_initial(initial_model, model_ref)
        self.service_receipt_path = self.root / "service-receipt.json"
        if hasattr(self.service_backend, "port_base"):
            self.service_backend.port_base = self.port

    def _event(self, name, **fields):
        path = self.root / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, "time_utc": _now(), **fields},
                                    ensure_ascii=False, sort_keys=True) + "\n")

    def _register_initial(self, initial_model, model_ref):
        if not isinstance(model_ref, object):
            raise Lab24Error("Missing initial model reference")
        ref = model_ref
        value = {
            "identity": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": initial_model.get("base_path"),
            "adapter": self.bundle.get("initial_adapter") if ref.parameterization == "lora" else None,
            "adapter_hash": ref.adapter_hash,
            "parameterization": ref.parameterization,
            "model_ref": ref.to_dict() if hasattr(ref, "to_dict") else ref,
        }
        if ref.parameterization == "lora":
            adapter = value.get("adapter")
            if not adapter or not Path(adapter).is_dir():
                raise Lab24Error("Initial LoRA adapter path is missing for lab24",
                                 path=adapter)
            value["adapter_fingerprint"] = __import__(
                "self_curate.training.artifacts", fromlist=["checkpoint_fingerprint"]
            ).checkpoint_fingerprint(Path(adapter))[0]
        self._store_record(value, [ref.model_hash, ref.adapter_hash])

    def _store_record(self, value, keys=None):
        record = {
            "identity": value.get("identity") or value.get("model_hash"),
            "base_identity": value.get("base_identity") or value.get("weights_hash"),
            "base_path": str(Path(value.get("base_path")).resolve()) if value.get("base_path") else None,
            "adapter": str(Path(value.get("adapter")).resolve()) if value.get("adapter") else None,
            "adapter_hash": value.get("adapter_hash"),
            "adapter_fingerprint": value.get("adapter_fingerprint"),
            "parameterization": value.get("parameterization") or self.config.get("parameterization", "lora"),
            "model_ref": value.get("model_ref"),
        }
        keys = set(str(item) for item in (keys or []) if item)
        for item in (value.get("identity"), value.get("adapter_hash"),
                     value.get("model_hash"), value.get("adapter_fingerprint")):
            if item:
                keys.add(str(item))
        for key in keys:
            self._registered[key] = record
        return record

    def register_model(self, trained_or_model):
        """Register a verified trainer result so later roles/NICE can reload it."""
        if not isinstance(trained_or_model, dict):
            raise Lab24Error("Trainer result must be a dict")
        value = trained_or_model.get("model_ref") if isinstance(
            trained_or_model.get("model_ref"), dict) else trained_or_model
        # BackendTrainer returns model_ref flat; V3 wraps it with model_hash too.
        keys = [trained_or_model.get(k) for k in ("model_hash", "identity", "adapter_hash")]
        keys += [value.get(k) for k in ("model_hash", "identity", "adapter_hash")]
        parameterization = value.get("parameterization") or (
            "lora" if self.config.get("training", {}).get("parameterization") == "lora" else "full")
        base_path = value.get("base_path")
        adapter = value.get("adapter")
        if parameterization == "lora":
            if not adapter:
                raise Lab24Error("Trained LoRA result lacks adapter path",
                                 identity=value.get("identity"))
            from self_curate.training.artifacts import checkpoint_fingerprint
            actual_fp = checkpoint_fingerprint(Path(adapter))[0]
            stored_hash = value.get("adapter_hash") or value.get("identity")
            # BackendTrainer's composite identity is retained as key; verify the
            # actual adapter bytes are recorded separately.
            value = {**value, "adapter_fingerprint": actual_fp}
        if parameterization == "lora":
            from self_curate.contracts import ModelRef
            try:
                derived = ModelRef(
                    base_model_id=self.initial_ref.base_model_id,
                    revision=self.initial_ref.revision,
                    weights_hash=value.get("base_identity") or value.get("weights_hash")
                    or self.initial_ref.weights_hash,
                    tokenizer=self.initial_ref.tokenizer,
                    parameterization="lora",
                    adapter_hash=value.get("adapter_hash") or value.get("identity"),
                )
                keys.append(derived.model_hash)
            except Exception:
                pass
        record = self._store_record({
            **value, "parameterization": parameterization,
            "identity": value.get("identity") or trained_or_model.get("model_hash"),
            "base_identity": value.get("base_identity") or value.get("weights_hash"),
            "adapter_hash": value.get("adapter_hash") or value.get("identity"),
            "base_path": base_path, "adapter": adapter,
        }, keys)
        if hasattr(self.store, "register_reference"):
            self.store.register_reference(value)
        self._event("model_registered", identity=record["identity"],
                    adapter=record["adapter"], adapter_fingerprint=record["adapter_fingerprint"])
        return record

    def register_accepted_record(self, record):
        """Register a runtime-normalized accepted adapter record for serving/NICE."""
        if not isinstance(record, dict) or not record.get("adapter"):
            raise Lab24Error("Accepted adapter record lacks adapter path")
        from self_curate.training.artifacts import checkpoint_fingerprint
        path = Path(record["adapter"])
        if not path.is_dir():
            raise Lab24Error("Accepted adapter directory is missing", path=str(path))
        fingerprint = checkpoint_fingerprint(path)[0]
        expected = record.get("adapter_hash") or record.get("adapter_fingerprint")
        if expected and fingerprint != expected:
            raise Lab24Error("Accepted adapter bytes differ from adapter_hash",
                             path=str(path))
        value = {
            **record,
            "identity": record.get("identity") or record.get("model_hash"),
            "adapter": str(path.resolve()),
            "adapter_fingerprint": fingerprint,
            "parameterization": record.get("parameterization", "lora"),
        }
        stored = self._store_record(value, [
            record.get("identity"), record.get("model_hash"),
            record.get("adapter_hash"), fingerprint])
        if hasattr(self.store, "register_reference"):
            self.store.register_reference(value)
        self._event("model_registered", identity=stored["identity"],
                    adapter=stored["adapter"], adapter_fingerprint=fingerprint)
        return stored

    def _resolve(self, model_ref):
        ref = _as_model_ref(model_ref)
        record = (self._registered.get(str(ref.model_hash)) or
                  self._registered.get(str(ref.adapter_hash)))
        if record is None:
            raise Lab24Error("No verified local model/adapter path for lab24 serving",
                             model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
        if ref.parameterization == "lora":
            if record.get("adapter") is None:
                raise Lab24Error("LoRA reference has no registered adapter path",
                                 model_hash=ref.model_hash)
        return ref, record

    def _serve_model(self, ref, record):
        return {
            "identity": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": record["base_path"],
            "adapter": record.get("adapter") if ref.parameterization == "lora" else None,
            "adapter_hash": record.get("adapter_fingerprint") or ref.adapter_hash,
            "parameterization": ref.parameterization,
        }

    def _verify_served_identity(self, ref, record):
        backend = self.service_backend
        served = getattr(backend, "serving", None)
        if served != ref.model_hash:
            raise Lab24Error("Role service identity does not match requested ModelRef",
                             expected=ref.model_hash, served=served)
        if ref.parameterization == "lora":
            adapter = record.get("adapter")
            served_adapter = getattr(backend, "serving_adapter", None)
            if not served_adapter or Path(served_adapter).resolve() != Path(adapter).resolve():
                raise Lab24Error("Role service serves another adapter after switch",
                                 expected=adapter, served=served_adapter)
            if record.get("adapter_fingerprint"):
                from self_curate.training.artifacts import checkpoint_fingerprint
                actual = checkpoint_fingerprint(Path(adapter))[0]
                if actual != record["adapter_fingerprint"]:
                    raise Lab24Error("Served adapter file identity changed after switch",
                                     adapter=adapter, expected=record["adapter_fingerprint"],
                                     actual=actual)
        return True

    def _query_served_capacity(self):
        import urllib.request
        url = f"http://127.0.0.1:{self.port}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            if self.bundle.get("test_profile"):
                return {"max_model_len": self.serving["max_model_len"],
                        "source": "test_profile_no_http", "error": str(exc)}
            raise Lab24Error("Cannot query served model capacity", url=url,
                             error=str(exc)) from exc
        rows = body.get("data") or []
        values = [int(row.get("max_model_len")) for row in rows
                  if isinstance(row, dict) and row.get("max_model_len") is not None]
        if not values:
            if self.bundle.get("test_profile"):
                return {"max_model_len": self.serving["max_model_len"],
                        "source": "test_profile_no_capacity_field"}
            raise Lab24Error("Served /v1/models response lacks max_model_len", url=url)
        return {"max_model_len": min(values), "models": [row.get("id") for row in rows],
                "source": url}

    def _longest_request_check(self):
        serving = self.serving
        max_model_len = int(serving["max_model_len"])
        reserve = int(serving["context_output_reserve"])
        if max_model_len < 32768:
            raise Lab24Error("Serving context is shorter than 32K",
                             max_model_len=max_model_len)
        tokenizer_path = self.bundle.get("tokenizer")
        longest = None
        source = "unavailable"
        if tokenizer_path and (Path(tokenizer_path) / "tokenizer.json").is_file():
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_path,
                                                          local_files_only=True)
                texts = []
                dev = self.bundle.get("if_dev_rows")
                if dev and Path(dev).is_file():
                    for line in Path(dev).read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            row = json.loads(line)
                            texts.append(json.dumps(row.get("messages") or row.get("instruction") or "",
                                                    ensure_ascii=False))
                if not texts and self.bundle.get("pool"):
                    for line in (Path(self.bundle["pool"]) / "pool.jsonl").read_text(
                            encoding="utf-8").splitlines():
                        if line.strip():
                            row = json.loads(line)
                            texts.append(json.dumps(row.get("messages") or row,
                                                    ensure_ascii=False))
                if texts:
                    longest = max(len(tokenizer.encode(text, add_special_tokens=False))
                                  for text in texts)
                    source = str(tokenizer_path)
            except Exception as exc:
                if not self.bundle.get("test_profile"):
                    raise Lab24Error("Cannot verify longest request token length",
                                     error=str(exc), tokenizer=tokenizer_path) from exc
        if longest is not None and longest + reserve > max_model_len:
            raise Lab24Error("Longest request plus output reserve exceeds 32K context",
                             longest_request_tokens=longest,
                             output_reserve=reserve, max_model_len=max_model_len)
        if longest is None and not self.bundle.get("test_profile"):
            raise Lab24Error("Longest request token check requires a real tokenizer",
                             tokenizer=tokenizer_path)
        return {"max_model_len": max_model_len, "output_reserve": reserve,
                "longest_request_tokens": longest,
                "longest_plus_reserve": (None if longest is None else longest + reserve),
                "headroom_tokens": (None if longest is None else max_model_len - longest - reserve),
                "source": source}

    def validate_startup(self):
        """Check UUID, BF16, free GPU memory, port and 32K capacity before launch."""
        if self.bundle.get("test_profile"):
            return {"status": "skipped_test_profile"}
        if not self.gpu_uuid:
            raise Lab24Error("Explicit single GPU UUID is required")
        bf16 = validate_bf16_model(self.bundle["model_path"])
        check_port_free(self.port, self.serving.get("host", "127.0.0.1"))
        snap = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
        required_total = float(self.config.get("resources", {}).get("gpu_memory_gb", 24))
        tolerance = 1.0
        if snap["memory_total_bytes"] < (required_total - tolerance) * GIB:
            raise Lab24ResourceError(
                "GPU memory is smaller than the lab24 24GB profile",
                failure_stage="startup_gpu_memory", gpu_uuid=self.gpu_uuid,
                memory_total_bytes=snap["memory_total_bytes"],
                required_gpu_memory_gb=required_total,
                required_adjustment="Use a >=24GiB GPU or an explicitly approved other profile")
        required_free = float(self.serving["required_free_gpu_gb"]) * GIB
        if snap["memory_free_bytes"] < required_free:
            raise Lab24ResourceError(
                "Insufficient free GPU memory for lab24 startup",
                failure_stage="startup_free_memory", gpu_uuid=self.gpu_uuid,
                memory_free_bytes=snap["memory_free_bytes"],
                required_free_gpu_gb=float(self.serving["required_free_gpu_gb"]),
                processes=snap["processes"],
                required_adjustment="Wait for owned/other jobs to release the GPU; never kill unknown processes")
        if snap["processes"]:
            raise Lab24ResourceError(
                "Authorized GPU already has compute processes at lab24 startup",
                failure_stage="startup_gpu_busy", gpu_uuid=self.gpu_uuid,
                processes=snap["processes"],
                required_adjustment="Use an idle GPU owned by this job; do not disturb other users")
        longest = self._longest_request_check()
        receipt = {
            "schema": "framework-lora-lab24-startup-v1",
            "status": "ok", "time_utc": _now(),
            "profile": PROFILE, "gpu_uuid": self.gpu_uuid,
            "gpu_bf16": bf16,
            "port": self.port, "port_free": True,
            "nvml_before": snap,
            "serving": self.serving, "low_memory": self.low_memory,
            "longest_request": longest,
            "owned_service_only": True,
        }
        write(self.root / "startup-receipt.json", receipt)
        self._event("startup_validated", gpu_uuid=self.gpu_uuid, port=self.port,
                    free_bytes=snap["memory_free_bytes"],
                    required_free_gb=self.serving["required_free_gpu_gb"])
        return receipt

    def _wait_release(self, stage, *, require_no_processes=True):
        deadline = time.monotonic() + self.release_timeout
        last = None
        while True:
            try:
                last = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
            except Exception as exc:
                raise Lab24Error("NVML release check failed", failure_stage=stage,
                                 error=str(exc)) from exc
            processes = last.get("processes") or []
            free_gb = last["memory_free_bytes"] / GIB
            target = float(self.serving.get("required_free_gpu_gb", 0.0))
            if (not require_no_processes or not processes) and free_gb >= target:
                return last
            if time.monotonic() >= deadline:
                raise Lab24ResourceError(
                    "GPU did not release after staged service stop",
                    failure_stage=stage, gpu_uuid=self.gpu_uuid,
                    nvml=last, processes=processes,
                    required_free_gpu_gb=target,
                    required_adjustment="Stop only this job's owned service/worker; unknown processes block the stage and must be handled by their owner")
            time.sleep(0.25)

    def stop_service(self, reason="stage_switch"):
        backend = self.service_backend
        owned = self._service_owned or bool(getattr(backend, "processes", None))
        pids_before = []
        for process in getattr(backend, "processes", []) or []:
            pids_before.append(int(getattr(process, "pid", 0) or 0))
        if getattr(backend, "serving", None) is not None or pids_before:
            # Backend.stop only terminates processes this backend started.
            stop = getattr(backend, "stop", None)
            if not callable(stop):
                raise Lab24Error("Owned service backend cannot stop its processes",
                                 reason=reason)
            stop()
        receipts = []
        for process in list(getattr(backend, "processes", []) or []):
            if getattr(process, "poll", lambda: 0)() is None:
                receipts.append({"pid": getattr(process, "pid", None)})
        if getattr(backend, "serving", None) is not None:
            raise Lab24Error("Owned service failed to clear serving state", reason=reason)
        if owned and self.gpu_uuid:
            after = self._wait_release(reason, require_no_processes=True)
        elif self.gpu_uuid:
            after = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
        else:
            after = None
        if self._service_owned or pids_before:
            stop_body = {
                "schema": "framework-lora-lab24-service-stop-v1",
                "time_utc": _now(), "reason": reason,
                "owned_pids": pids_before, "still_running": receipts,
                "nvml_after": after,
                "only_owned_service_stopped": True,
            }
            write(self.root / "service-stop.json", stop_body)
        self._service_owned = False
        self._served_ref = None
        self._event("service_stopped", reason=reason, pids=pids_before,
                    nvml_after=after)
        return after

    def ensure_service(self, model_ref, *, reason="role"):
        ref, record = self._resolve(model_ref)
        backend = self.service_backend
        if (getattr(backend, "serving", None) == ref.model_hash and
                (ref.parameterization != "lora" or
                 (getattr(backend, "serving_adapter", None) and
                  Path(backend.serving_adapter).resolve() == Path(record["adapter"]).resolve()))):
            self._verify_served_identity(ref, record)
            return record
        cfg = serving_config(self.bundle, self.config, self.serving, self.gpu_uuid or "GPU-TEST")
        serve_model = self._serve_model(ref, record)
        same_base_switch = bool(
            getattr(backend, "processes", None)
            and self._service_owned
            and getattr(backend, "serving_base", None) == ref.weights_hash
            and cfg["evaluation"].get("runtime_lora_switching"))
        if self._service_owned and not same_base_switch:
            self.stop_service("before_reservice")
        if self.gpu_uuid:
            # Verify no unknown process owns the GPU before starting/switching service.
            before = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
            owned_pids = {int(getattr(p, "pid", 0) or 0)
                          for p in (getattr(backend, "processes", []) or [])} if same_base_switch else set()
            foreign = [item for item in before.get("processes", [])
                       if int(item.get("pid", 0)) not in owned_pids]
            if foreign:
                raise Lab24ResourceError(
                    "GPU is busy before starting owned role service",
                    failure_stage="service_start_busy",
                    nvml=before, processes=foreign,
                    required_adjustment="Release the currently owned stage/service first; unknown processes must not be killed")
        if hasattr(backend, "port_base"):
            backend.port_base = self.port
        write(self.root / "service-start-request.json", {
            "schema": "framework-lora-lab24-service-start-v1",
            "time_utc": _now(), "reason": reason,
            "model_identity": ref.model_hash,
            "adapter": record.get("adapter"),
            "adapter_hash": record.get("adapter_hash"),
            "adapter_fingerprint": record.get("adapter_fingerprint"),
            "serving_config": cfg,
            "command_contract": {
                "dtype": self.serving["dtype"],
                "max_num_seqs": self.serving["max_num_seqs"],
                "gpu_memory_utilization": self.serving["gpu_memory_utilization"],
                "max_model_len": self.serving["max_model_len"],
                "max_num_batched_tokens": self.serving["max_num_batched_tokens"],
                "port": self.port,
            },
        })
        try:
            backend.serve(serve_model, cfg, self.root)
        except Exception as exc:
            self._event("service_start_failed", reason=reason, error=type(exc).__name__,
                        message=str(exc))
            memory = None
            try:
                if self.gpu_uuid:
                    memory = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
            except Exception:
                pass
            raise Lab24ResourceError(
                "Role/dev service failed to start on the 24GB profile",
                failure_stage="service_start", reason=reason,
                error_type=type(exc).__name__, error=str(exc),
                nvml=memory,
                serving=self.serving,
                required_adjustment="Lower serving.gpu_memory_utilization or serving.max_num_batched_tokens; keep max_num_seqs=1, max_model_len=32768 and 2048 training length; use a larger GPU if the stage still OOMs") from exc
        self._service_owned = True
        self._served_ref = ref
        self._verify_served_identity(ref, record)
        if self.serving.get("require_served_capacity_check"):
            capacity = self._query_served_capacity()
            if int(capacity.get("max_model_len", 0)) < int(self.serving["max_model_len"]):
                self.stop_service("capacity_check_failed")
                raise Lab24ResourceError(
                    "Served context capacity is below 32K",
                    failure_stage="service_capacity", capacity=capacity,
                    required_adjustment="Start the role service with max_model_len=32768; do not shorten context")
            if not (self.root / "service-capacity.json").is_file():
                write(self.root / "service-capacity.json", {
                    "schema": "framework-lora-lab24-capacity-v1",
                    "time_utc": _now(), "capacity": capacity,
                    "longest_request": self._longest_request_check(),
                })
        pids = [int(getattr(p, "pid", 0) or 0)
                for p in (getattr(backend, "processes", []) or [])]
        receipt = {
            "schema": "framework-lora-lab24-service-v1",
            "time_utc": _now(), "owned": True,
            "reason": reason, "endpoint": self.endpoint,
            "model_id": self.model_id,
            "model_identity": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": record["base_path"],
            "adapter": record.get("adapter"),
            "adapter_fingerprint": record.get("adapter_fingerprint"),
            "pids": pids, "port": self.port,
            "serving_config": cfg,
        }
        write(self.service_receipt_path, receipt)
        self._event("service_started", reason=reason, identity=ref.model_hash,
                    adapter=record.get("adapter"), pids=pids, port=self.port)
        return record

    def identity_check(self, model_ref, model_id):
        """Callable bound into SmolSharedRoleClient; verifies current adapter."""
        if str(model_id) != str(self.model_id):
            return False
        try:
            ref, record = self._resolve(model_ref)
            self.ensure_service(model_ref, reason="role_identity_check")
            return bool(self._verify_served_identity(ref, record))
        except Exception:
            return False

    def _suggestion(self, stage, nvml):
        text = ("Keep max_num_seqs=1 and max_model_len=32768; do not truncate "
                "context, change M, or switch to a fixture. ")
        if stage.startswith("service") or stage == "role" or stage == "dev":
            text += ("Lower serving.gpu_memory_utilization or "
                     "serving.max_num_batched_tokens, then retry in a fresh probe/stage.")
        else:
            text += ("Ensure the owned role service is stopped before this stage; "
                     "if it still OOMs after release, 24GB is insufficient for this "
                     "stage and a larger GPU or approved lower-memory profile is required.")
        if nvml:
            text += " Observed free=%.3f GiB/used=%.3f GiB." % (
                nvml.get("memory_free_bytes", 0) / GIB,
                nvml.get("memory_used_bytes", 0) / GIB)
        return text

    def _write_failure(self, stage, exc, before, samples, peak):
        nvml = peak.get("peak_sample") if isinstance(peak, dict) else None
        details = getattr(exc, "details", {}) if isinstance(exc, Lab24Error) else {}
        failure_stage = details.get("failure_stage") or stage
        observed = details.get("nvml") or details.get("observed") or nvml
        adjustment = details.get("required_adjustment") or self._suggestion(
            str(failure_stage), observed or before)
        body = {
            "schema": "framework-lora-lab24-stage-failure-v1",
            "time_utc": _now(), "failure_stage": failure_stage,
            "stage": stage,
            "error_type": type(exc).__name__, "error": str(exc),
            "details": details,
            "gpu_uuid": self.gpu_uuid,
            "nvml_before": before,
            "sampling": peak,
            "observed": observed,
            "required_adjustment": adjustment,
        }
        write(self.root / "stages" / f"{stage}.failure.json", body)
        self._event("stage_failed", stage=stage, failure_stage=failure_stage,
                    error_type=type(exc).__name__, error=str(exc),
                    required_adjustment=adjustment)
        return body

    @contextmanager
    def stage(self, name, *, uses_service=False, model_ref=None,
              local_gpu=False, release_after=False):
        """Run exactly one serial stage and record NVML peak/release evidence."""
        if self._active_stage is not None:
            raise Lab24Error("lab24 serial stage overlap refused",
                             active=self._active_stage, requested=name)
        with self._lock:
            if self._active_stage is not None:
                raise Lab24Error("lab24 serial stage overlap refused",
                                 active=self._active_stage, requested=name)
            self._active_stage = name
            before = None
            if self.gpu_uuid and self.nvml_module is not False:
                try:
                    before = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
                except Exception as exc:
                    self._active_stage = None
                    raise Lab24Error("NVML unavailable for lab24 stage telemetry",
                                     failure_stage=name, error=str(exc)) from exc
            sampler = (_NvmlSampler(self.nvml_module, self.gpu_uuid,
                                    max(0.05, self.telemetry_interval))
                       if self.gpu_uuid and self.nvml_module is not False else None)
            started = time.monotonic()
            if sampler is not None:
                sampler.start()
            self._event("stage_start", stage=name, uses_service=uses_service,
                        local_gpu=local_gpu, model_ref=_safe_ref_hash(model_ref))
            try:
                if local_gpu:
                    self.stop_service("before:" + name)
                    if self.gpu_uuid and self.nvml_module is not False:
                        idle = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
                        if idle.get("processes"):
                            raise Lab24ResourceError(
                                "GPU has unknown processes before serial local stage",
                                failure_stage=name, nvml=idle,
                                processes=idle["processes"],
                                required_adjustment="Only this job's owned service may run; release it before the local stage and never kill unknown processes")
                if uses_service and model_ref is not None:
                    self.ensure_service(model_ref, reason=name)
                yield self
            except Exception as exc:
                peak = sampler.summary() if sampler is not None else None
                if sampler is not None:
                    sampler.stop()
                failure = self._write_failure(name, exc, before, None, peak)
                if isinstance(exc, Lab24ResourceError):
                    raise
                if "out of memory" in str(exc).lower() or isinstance(exc, MemoryError):
                    raise Lab24ResourceError(
                        "Stage ran out of memory on the 24GB profile",
                        **failure) from exc
                raise
            finally:
                if sampler is not None:
                    sampler.stop()
                peak = sampler.summary() if sampler is not None else None
                if release_after:
                    _torch_empty_cache()
                    try:
                        self._wait_release("after:" + name,
                                           require_no_processes=True)
                    except Exception as release_exc:
                        if self.gpu_uuid and self.nvml_module is not False:
                            self._write_failure(name + ":release", release_exc,
                                                before, None, peak)
                        raise
                if self.gpu_uuid and self.nvml_module is not False:
                    try:
                        after = _nvml_snapshot(self.nvml_module, self.gpu_uuid)
                    except Exception:
                        after = None
                else:
                    after = None
                body = {
                    "schema": "framework-lora-lab24-stage-v1",
                    "stage": name, "time_utc": _now(),
                    "started_unix": started, "wall_seconds": time.monotonic() - started,
                    "gpu_uuid": self.gpu_uuid,
                    "uses_service": bool(uses_service),
                    "local_gpu": bool(local_gpu),
                    "release_after": bool(release_after),
                    "model_ref": _safe_ref_hash(model_ref),
                    "nvml_before": before, "sampling": peak,
                    "nvml_after": after,
                    "service_running": bool(getattr(self.service_backend, "serving", None)),
                    "service_pids": [int(getattr(p, "pid", 0) or 0)
                                     for p in (getattr(self.service_backend, "processes", []) or [])],
                    "low_memory": self.low_memory,
                }
                if release_after:
                    body["release_verified"] = True
                    body["released_services_only_owned"] = True
                write(self.root / "stages" / f"{name}.json", body)
                self._event("stage_end", stage=name,
                            wall_seconds=body["wall_seconds"],
                            peak_used_bytes=(peak or {}).get("peak_memory_used_bytes"),
                            service_running=body["service_running"])
                self._active_stage = None

    def run_scoring_calibration(self, request):
        """Run the approved calibration in an isolated child under a serial stage."""
        from .framework_scoring_assets import (
            CALIBRATION_RUN_REQUEST_SCHEMA, CALIBRATION_WORKER_SCHEMA,
        )
        from .device_env import restricted_child_env
        import subprocess
        import sys
        import uuid
        if not isinstance(request, dict) or request.get("schema") != CALIBRATION_RUN_REQUEST_SCHEMA:
            raise Lab24Error("Unsupported scoring calibration run request")
        ref, record = self._resolve(request.get("model_ref"))
        if ref.parameterization != "lora" or not ref.adapter_hash:
            raise Lab24Error("Scoring calibration requires a LoRA accepted model")
        from self_curate.training.artifacts import checkpoint_fingerprint
        adapter = record.get("adapter")
        if not adapter or not Path(adapter).is_dir() or \
                checkpoint_fingerprint(Path(adapter))[0] != ref.adapter_hash:
            raise Lab24Error("Registered accepted adapter does not match ModelRef",
                             model_hash=ref.model_hash, adapter=adapter)
        gpu = self.gpu_uuid
        if not isinstance(gpu, str) or not gpu.startswith("GPU-"):
            raise Lab24Error("Scoring calibration worker needs one explicit GPU UUID")
        job = dict(request["job"])
        job["expected_gpu_uuid"] = gpu
        job["test_profile"] = bool(request.get("test_profile"))
        job["allow_cpu_test"] = bool(request.get("allow_cpu_test"))
        job["test_device"] = ("cpu" if request.get("requested_device") == "cpu"
                              and job["test_profile"] and job["allow_cpu_test"]
                              else "cuda:0")
        work_dir = self.root / "workers" / ("scoring-calibration-" + uuid.uuid4().hex[:8])
        work_dir.mkdir(parents=True, exist_ok=True)
        job_path = work_dir / "job.json"
        log_path = work_dir / "worker.log"
        result_path = Path(job["result_path"])
        write(job_path, job)
        stage_name = "scoring_calibration"
        src_root = str(Path(__file__).resolve().parents[3])
        existing_path = os.environ.get("PYTHONPATH") or ""
        env = restricted_child_env(
            gpu, ray_tmpdir=work_dir / "ray-tmp",
            extra={
                "PYTHONPATH": os.pathsep.join(
                    [src_root] + ([existing_path] if existing_path else [])),
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "PYTHONIOENCODING": "utf-8",
            })
        ownership = {}
        with self.stage(stage_name, local_gpu=True, release_after=True,
                        model_ref=ref):
            with log_path.open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m",
                     "self_curate.experiments.ordinary.framework_scoring_adam",
                     "--job", str(job_path)],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                    cwd=os.getcwd(), start_new_session=os.name != "nt")
                from .device_env import process_group_pids
                ownership = {"launcher_pid": int(process.pid),
                             "owned_process_pids": process_group_pids(process),
                             "assigned_gpu_uuid": gpu,
                             "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"]}
                try:
                    returncode = process.wait(timeout=3600)
                except BaseException:
                    from .device_env import terminate_process_group
                    terminate_process_group(process)
                    raise
            if returncode != 0:
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                except Exception:
                    pass
                raise Lab24Error("Scoring calibration worker failed",
                                 stage=stage_name, returncode=returncode,
                                 log=str(log_path), tail=tail)
            if not result_path.is_file():
                raise Lab24Error("Scoring calibration worker produced no result",
                                 stage=stage_name, log=str(log_path))
            worker_result = read(result_path)
            if worker_result.get("model_hash") != ref.model_hash or \
                    worker_result.get("adapter_hash") != ref.adapter_hash:
                raise Lab24Error("Scoring calibration worker result belongs to another model")
        stage_receipt_path = self.root / "stages" / f"{stage_name}.json"
        stage_receipt = read(stage_receipt_path)
        nvml_after = stage_receipt.get("nvml_after")
        cleanup_verified = bool(
            stage_receipt.get("release_verified") is True
            and stage_receipt.get("service_running") is False
            and (nvml_after is None or not nvml_after.get("processes")))
        if not cleanup_verified:
            raise Lab24Error("Scoring calibration stage cleanup was not verified",
                             stage_receipt=str(stage_receipt_path))
        actual_visible = worker_result.get("actual_cuda_visible_devices",
                                           env.get("CUDA_VISIBLE_DEVICES"))
        if actual_visible != gpu:
            raise Lab24Error("Scoring calibration child GPU UUID mismatch",
                             expected=gpu, actual=actual_visible)
        return {
            "worker": {
                "schema": CALIBRATION_WORKER_SCHEMA,
                "gateway": "lab24_managed_stage",
                "expected_gpu_uuid": gpu,
                "authorized_gpu_uuid": gpu,
                "actual_cuda_visible_devices": actual_visible,
                "pid": int(worker_result.get("worker_pid") or ownership["launcher_pid"]),
                "child_ownership": ownership,
                "environment_keys": sorted(env),
                "cleanup_verified": cleanup_verified,
                "stage_receipt": str(stage_receipt_path.resolve()),
                "stage_release_verified": bool(stage_receipt.get("release_verified")),
                "worker_log": str(log_path.resolve()),
                "worker_dir": str(work_dir.resolve()),
                "job_path": str(job_path.resolve()),
                "worker_entry": "framework_scoring_adam.worker_main",
                "model_hash": ref.model_hash,
                "adapter_hash": ref.adapter_hash,
                "device": worker_result.get("device"),
                "result_file": str(result_path.resolve()),
            }
        }

    def close(self):
        """Stop only the owned service at process exit."""
        self.stop_service("manager_close")


def _safe_ref_hash(value):
    if value is None:
        return None
    if hasattr(value, "model_hash"):
        return value.model_hash
    if isinstance(value, dict):
        return value.get("model_hash") or value.get("identity") or digest(value)
    return str(value)


def attach_lab24_site(site, *, bundle, config, backend, store, output,
                      initial_model, model_ref, nvml_module=None,
                      service_backend=None):
    """Wrap the existing site components with serial stage/service ownership."""
    manager = Lab24StageManager(bundle=bundle, config=config, backend=backend,
                                store=store, output=output,
                                initial_model=initial_model, model_ref=model_ref,
                                nvml_module=nvml_module,
                                service_backend=service_backend)
    if not bundle.get("test_profile"):
        manager.validate_startup()
    original_role_factory = site["role_client_factory"]
    original_dev = site["dev_evaluator"]
    original_refresh = site["refresh"]
    original_trainer = site["trainer"]
    original_nice = site.get("nice_evaluator")

    class RoleClientProxy:
        def __init__(self, inner, model_ref):
            self._inner = inner
            self._model_ref = model_ref
            self.endpoint = manager.endpoint
            self.model_id = manager.model_id
            if hasattr(inner, "endpoint"):
                inner.endpoint = manager.endpoint
            if hasattr(inner, "model_id"):
                inner.model_id = manager.model_id
            if hasattr(inner, "identity_check"):
                inner.identity_check = manager.identity_check
            self.identity_check = manager.identity_check

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __setattr__(self, name, value):
            if name in ("_inner", "_model_ref", "endpoint", "model_id", "identity_check"):
                object.__setattr__(self, name, value)
                return
            object.__setattr__(self, name, value)

        def generate_json(self, **kwargs):
            stage = "role_" + str(kwargs.get("role", "unknown"))
            with manager.stage(stage, uses_service=True, model_ref=self._model_ref):
                return self._inner.generate_json(**kwargs)

    def role_client_factory(model_ref_value, tools_by_role):
        client = original_role_factory(model_ref_value, tools_by_role)
        return RoleClientProxy(client, model_ref_value)

    class DevProxy:
        synthetic = False
        backend = "real"
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def evaluate(self, **kwargs):
            model_ref_value = kwargs.get("model_ref")
            old_endpoint = os.environ.get("FRAMEWORK_DEV_ENDPOINT")
            old_model = os.environ.get("FRAMEWORK_DEV_MODEL_ID")
            with manager.stage("dev", uses_service=True, model_ref=model_ref_value):
                os.environ["FRAMEWORK_DEV_ENDPOINT"] = manager.endpoint
                os.environ["FRAMEWORK_DEV_MODEL_ID"] = manager.model_id
                try:
                    return self._inner.evaluate(**kwargs)
                finally:
                    if old_endpoint is None:
                        os.environ.pop("FRAMEWORK_DEV_ENDPOINT", None)
                    else:
                        os.environ["FRAMEWORK_DEV_ENDPOINT"] = old_endpoint
                    if old_model is None:
                        os.environ.pop("FRAMEWORK_DEV_MODEL_ID", None)
                    else:
                        os.environ["FRAMEWORK_DEV_MODEL_ID"] = old_model

    class RefreshProxy:
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def __setattr__(self, name, value):
            if name == "_inner":
                object.__setattr__(self, name, value)
            else:
                setattr(self._inner, name, value)
        def __call__(self, **kwargs):
            model_ref_value = kwargs.get("model_ref")
            with manager.stage("refresh", local_gpu=True,
                               release_after=True, model_ref=model_ref_value):
                return self._inner(**kwargs)

    class NiceProxy:
        synthetic = False
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def _sync_adapter_records(self):
            records = list(manager._registered.values())
            if hasattr(self._inner, "adapter_records"):
                existing = list(self._inner.adapter_records or ())
                for record in records:
                    if record not in existing:
                        existing.append(record)
                self._inner.adapter_records = existing
        def register_adapter_record(self, record):
            self._sync_adapter_records()
            if hasattr(self._inner, "register_adapter_record"):
                return self._inner.register_adapter_record(record)
            return record
        def __call__(self, **kwargs):
            model_ref_value = kwargs.get("model_ref")
            with manager.stage("nice", local_gpu=True,
                               release_after=True, model_ref=model_ref_value):
                self._sync_adapter_records()
                return self._inner(**kwargs)

    class TrainerProxy:
        synthetic = False
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def __call__(self, **kwargs):
            with manager.stage("train", local_gpu=True, release_after=True,
                               model_ref=kwargs.get("model_ref")):
                result = self._inner(**kwargs)
                manager.register_model(result)
                return result

    site = dict(site)
    site["role_client_factory"] = role_client_factory
    site["dev_evaluator"] = DevProxy(original_dev)
    site["refresh"] = RefreshProxy(original_refresh)
    site["trainer"] = TrainerProxy(original_trainer)
    if original_nice is not None:
        site["nice_evaluator"] = NiceProxy(original_nice)
    site["lab24_manager"] = manager
    site["scoring_calibration_runner"] = manager.run_scoring_calibration
    site["scoring_calibration"] = bundle.get("scoring_calibration")
    site["identity_check"] = manager.identity_check
    site["endpoint"] = manager.endpoint
    site["model_id"] = manager.model_id
    return site
