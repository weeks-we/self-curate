"""Dual-GPU (two 24GB cards) Qwen3-4B LoRA framework runtime.

The parent stays CUDA-free. Services and scoring workers see one UUID each.
Optional DDP LoRA uses the two leased UUIDs with one local rank per device.
GPU UUIDs, NVML device names/total memory, leases, ports,
directories, per-card NVML peaks, child Torch peaks, CPU memory and explicit
release receipts are recorded.  Only processes started by this runtime are
stopped.
"""
from __future__ import annotations

import copy
import gc
import importlib
import importlib.util
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .common import digest, read, sha, write
from .gpu_ownership import adaptive, blocking, serving_fraction, MIN_FREE
from .device_env import (
    child_env, process_group_pids, sanitize_ray_env_inplace,
    terminate_process_group,
)
from .framework_lab24 import (
    GIB, Lab24Error, Lab24ResourceError, MODEL_KEY, MODEL_REPO, MODEL_REVISION,
    SCHEMA, _as_model_ref, _model_meta, check_port_free, validate_bf16_model,
    validate_config as validate_lab24, DEFAULT_LOW_MEMORY,
)

PROFILE = "framework_lora_dual4090"
BUNDLE_PROFILE_KEY = "lora_dual4090"
DEFAULT_SERVING = {
    "backend": "vllm",
    "dtype": "bfloat16",
    "max_num_seqs": 1,
    "gpu_memory_utilization": 0.75,
    "max_model_len": 32768,
    "max_num_batched_tokens": 2048,
    "max_lora_rank": 16,
    "enable_chunked_prefill": True,
    "enable_tool_calling": True,
    "tool_parser": "hermes",
    "host": "127.0.0.1",
    "port": 8101,
    "compute_port": 8102,
    "context_output_reserve": 2048,
    "context_margin": 64,
    "require_free_gpu": True,
    "require_bf16": True,
    "required_free_gpu_gb": 20.0,
    "require_served_capacity_check": True,
    "require_longest_request_check": True,
}


class Dual4090Error(Lab24Error):
    """Explicit dual-4090 runtime refusal/failure with structured details."""


class Dual4090ResourceError(Lab24ResourceError):
    """Dual-card resource/OOM/ownership failure with both-card diagnostics."""


class Dual4090DeviceError(Dual4090Error):
    """Wrong/duplicate/invalid physical GPU mapping refusal."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _validate_device_pair(hardware, *, allow_missing=False):
    hardware = dict(hardware or {})
    role = hardware.get("role_gpu_uuid")
    compute = hardware.get("compute_gpu_uuid")
    if allow_missing and role is None and compute is None:
        return None, None
    if not role or not compute:
        raise Dual4090DeviceError(
            "Dual4090 requires explicit distinct role_gpu_uuid and compute_gpu_uuid",
            role_gpu_uuid=role, compute_gpu_uuid=compute)
    for label, value in (("role_gpu_uuid", role), ("compute_gpu_uuid", compute)):
        if not isinstance(value, str) or not value.startswith("GPU-"):
            raise Dual4090DeviceError("GPU UUID must start with GPU-",
                                      field=label, value=value)
    serial = os.environ.get("DUAL4090_SERIAL_UUID", "").strip()
    if serial and (role != serial or compute != serial):
        raise Dual4090DeviceError("Serial GPU must match both explicitly assigned UUIDs",
                                  serial_gpu_uuid=serial, role_gpu_uuid=role,
                                  compute_gpu_uuid=compute)
    if role == compute and not serial:
        raise Dual4090DeviceError("role_gpu_uuid and compute_gpu_uuid must differ",
                                  role_gpu_uuid=role, compute_gpu_uuid=compute)
    return role, compute


def validate_config(config, *, require_revision=True):
    """Validate the explicit dual-4090 profile without touching GPU/model assets."""
    if not isinstance(config, dict):
        raise Dual4090Error("dual4090 config must be an object")
    if config.get("profile") != PROFILE:
        raise Dual4090Error("Unexpected profile for dual4090 config",
                            profile=config.get("profile"))
    # Reuse the complete shared protocol/LoRA/training/low-memory validation by
    # validating a lab24-shaped copy, then enforce the dual-only additions here.
    adapted = copy.deepcopy(config)
    adapted["profile"] = "framework_lora_lab24"
    resources = dict(config.get("resources") or {})
    if resources.get("gpus") != 2 or resources.get("gpu_memory_gb") != 24:
        raise Dual4090Error("dual4090 requires resources.gpus=2 and gpu_memory_gb=24",
                            resources=resources)
    adapted["resources"] = {**resources, "gpus": 1}
    serving_input = {**DEFAULT_SERVING, **dict(config.get("serving") or {})}
    adapted["serving"] = serving_input
    adapted["low_memory"] = {**DEFAULT_LOW_MEMORY, **dict(config.get("low_memory") or {})}
    try:
        checked = validate_lab24(adapted, require_revision=require_revision)
    except Lab24Error as exc:
        raise Dual4090Error(str(exc), **getattr(exc, "details", {})) from exc
    serving = {**DEFAULT_SERVING, **dict(checked.get("serving") or {})}
    serving["compute_port"] = serving_input.get("compute_port", 8102)
    port = int(serving["port"])
    compute_port = int(serving["compute_port"])
    if not (0 < compute_port < 65536):
        raise Dual4090Error("dual4090 compute_port is invalid", compute_port=compute_port)
    if port == compute_port:
        raise Dual4090Error("role and compute service ports must differ",
                            port=port, compute_port=compute_port)
    if serving.get("enable_chunked_prefill") is not True:
        raise Dual4090Error("dual4090 requires enable_chunked_prefill=true")
    if serving.get("enable_tool_calling") is not True:
        raise Dual4090Error("dual4090 requires enable_tool_calling=true")
    if not isinstance(serving.get("tool_parser"), str) or not serving["tool_parser"].strip():
        raise Dual4090Error("dual4090 requires an explicit tool_parser")
    if serving["tool_parser"] != "hermes":
        raise Dual4090Error("dual4090 requires the frozen Qwen3 tool_parser=hermes",
                            tool_parser=serving["tool_parser"])
    if config.get("hardware"):
        _validate_device_pair(config.get("hardware"), allow_missing=True)
    return {"serving": serving, "low_memory": checked["low_memory"]}


def resolved_bundle_settings(bundle):
    config = read(bundle["config"]) if isinstance(bundle.get("config"), str) else dict(bundle.get("config") or {})
    checked = validate_config(config, require_revision=False)
    serving = {**checked["serving"], **dict(bundle.get("serving") or {})}
    serving["compute_port"] = (bundle.get("serving") or {}).get(
        "compute_port", serving.get("compute_port", 8102))
    low_memory = {**checked["low_memory"], **dict(bundle.get("low_memory") or {})}
    if int(serving["port"]) == int(serving["compute_port"]):
        raise Dual4090Error("role and compute bundle ports must differ",
                            port=serving["port"], compute_port=serving["compute_port"])
    return serving, low_memory


def dual4090_missing(bundle):
    """Preflight gaps for the dual profile; never loads model/GPU/CUDA."""
    gaps = []
    config = None
    try:
        config = (read(bundle["config"]) if isinstance(bundle.get("config"), str)
                  else dict(bundle.get("config") or {}))
        checked = validate_config(config)
    except Exception as exc:
        gaps.append("dual4090_config_invalid:" + type(exc).__name__)
        checked = None
    if not isinstance(bundle.get("serving"), dict) or not bundle.get("serving"):
        gaps.append("serving")
    if not isinstance(bundle.get("low_memory"), dict) or not bundle.get("low_memory"):
        gaps.append("low_memory")
    if config is not None:
        try:
            role, compute = _validate_device_pair(config.get("hardware"))
            if not str(bundle.get("hardware", {}).get("role_gpu_uuid", role)).startswith("GPU-"):
                gaps.append("hardware.role_gpu_uuid")
            if not str(bundle.get("hardware", {}).get("compute_gpu_uuid", compute)).startswith("GPU-"):
                gaps.append("hardware.compute_gpu_uuid")
            if bundle.get("hardware") and (
                    bundle["hardware"].get("role_gpu_uuid") != role
                    or bundle["hardware"].get("compute_gpu_uuid") != compute):
                gaps.append("hardware.uuid_mismatch")
        except Exception as exc:
            gaps.append("hardware.uuid_pair:" + type(exc).__name__)
        try:
            serving, low_memory = resolved_bundle_settings(bundle)
            if int(serving["max_num_seqs"]) != 1:
                gaps.append("serving.max_num_seqs")
            if int(serving["max_model_len"]) != 32768:
                gaps.append("serving.max_model_len")
            if serving.get("enable_chunked_prefill") is not True:
                gaps.append("serving.enable_chunked_prefill")
            if serving.get("tool_parser") != "hermes":
                gaps.append("serving.tool_parser")
            if int(serving["port"]) == int(serving["compute_port"]):
                gaps.append("serving.compute_port")
            if not bundle.get("test_profile"):
                try:
                    check_port_free(int(serving["port"]), serving.get("host", "127.0.0.1"))
                    check_port_free(int(serving["compute_port"]), serving.get("host", "127.0.0.1"))
                except Exception:
                    gaps.append("serving.ports:busy_or_invalid")
        except Exception as exc:
            gaps.append("dual4090_bundle_settings:" + type(exc).__name__)
        training = config.get("training") or {}
        if training.get("gradient_checkpointing") is not True:
            gaps.append("training.gradient_checkpointing")
        if (config.get("inner_mode") != "nice" or
                int(config.get("nice_rollouts", 0)) != 1 or
                int(config.get("dev_per_skill", 0)) != 20 or
                int(config.get("dev_count", 0)) != 20):
            gaps.append("dual4090_protocol")
    if (bundle.get("parameterization") != "lora" or
            int(bundle.get("nice_rollouts", 0)) != 1 or
            int(bundle.get("dev_per_skill", 0)) != 20 or
            int(bundle.get("context_tokens", 0)) != 32768 or
            int(bundle.get("context_tokens_max", 0)) != 32768 or
            int(bundle.get("nice_rollouts", 0)) != 1):
        gaps.append("dual4090_bundle_protocol")
    try:
        prompts = Path("configs/ordinary/prompts")
        if not prompts.is_dir() or not (prompts / "role_manuals.json").is_file():
            gaps.append("prompts:missing_template")
    except Exception:
        gaps.append("prompts:check_failed")
    dev = bundle.get("if_dev_rows")
    if dev:
        try:
            path = Path(dev)
            if not path.is_file() or not any(line.strip() for line in
                                             path.read_text(encoding="utf-8").splitlines()):
                gaps.append("if_dev_rows:empty_or_missing")
        except Exception:
            gaps.append("if_dev_rows:unreadable")
    return sorted(set(gaps))


def serving_config(bundle, config, serving, gpu_uuid, *, port, device_role):
    """Explicit single-card vLLM serving config for role or compute service."""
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
            "tool_parser": serving.get("tool_parser", "hermes"),
            "runtime_lora_switching": True,
            "max_lora_rank": int(serving.get("max_lora_rank", 16)),
            "device_role": device_role,
            "port": int(port),
            "context_output_reserve": int(serving.get("context_output_reserve", 2048)),
            "context_margin": int(serving.get("context_margin", 64)),
        },
    }


def _decode_name(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _snapshot_with_nvml(nv, uuid_value):
    handle = nv.nvmlDeviceGetHandleByUUID(
        uuid_value.encode() if isinstance(uuid_value, str) else uuid_value)
    memory = nv.nvmlDeviceGetMemoryInfo(handle)
    try:
        name = _decode_name(nv.nvmlDeviceGetName(handle))
    except Exception:
        name = None
    processes = []
    try:
        rows = nv.nvmlDeviceGetComputeRunningProcesses(handle)
    except Exception:
        if adaptive(uuid_value):
            raise
        rows = []
    for row in rows:
        if isinstance(row, dict):
            pid = int(row.get("pid", 0))
            used = int(row.get("used_gpu_memory_bytes", row.get("usedGpuMemory", 0)) or 0)
        else:
            pid = int(getattr(row, "pid", 0) or 0)
            used = int(getattr(row, "usedGpuMemory", 0) or 0)
        processes.append({"pid": pid, "used_gpu_memory_bytes": used})
    return {
        "gpu_uuid": uuid_value,
        "device_name": name,
        "memory_total_bytes": int(memory.total),
        "memory_used_bytes": int(memory.used),
        "memory_free_bytes": int(memory.free),
        "processes": processes,
    }


def device_snapshot(uuid_value, nvml_module=None):
    nv = nvml_module
    if nv is None:
        import pynvml as nv
    nv.nvmlInit()
    try:
        return _snapshot_with_nvml(nv, uuid_value)
    finally:
        nv.nvmlShutdown()


def _wait_adaptive_capacity(uuid, nvml, stage, *, required=0, ceiling=1.0):
    """Wait before allocating, never interrupt a running worker or change its model."""
    seconds = int(os.environ.get("DUAL4090_MEMORY_WAIT_SECONDS", "1800"))
    if seconds < 0:
        raise ValueError("DUAL4090_MEMORY_WAIT_SECONDS must be nonnegative")
    start = report = time.monotonic()
    while True:
        snap = device_snapshot(uuid, nvml)
        free, total = snap["memory_free_bytes"], snap["memory_total_bytes"]
        if blocking(uuid, snap["processes"]):
            raise Dual4090ResourceError("Unverified or same-user GPU process before " + stage, nvml=snap)
        enough = free >= MIN_FREE
        if required:
            blocks = (required + 2047) // 2048
            need = 8.9 + blocks * 4.5 / 16
            if total < MIN_FREE or serving_fraction(total, total, ceiling) * total / GIB < need:
                raise Dual4090ResourceError("Configured GPU budget cannot fit required context", nvml=snap)
            enough = enough and serving_fraction(free, total, ceiling) * total / GIB >= need
        if enough:
            return snap
        now = time.monotonic()
        if now >= start + seconds:
            raise Dual4090ResourceError(
                f"GPU capacity wait expired at {stage}: free={free/GIB:.2f} GiB, "
                f"wait={seconds}s, required_context={required}", nvml=snap)
        if now >= report:
            print(f"[GPU] waiting {stage} free={free/GIB:.2f} GiB elapsed={now-start:.0f}s", flush=True)
            report = now + 60
        time.sleep(min(5, start + seconds - now))


class _DualNvmlSampler:
    """One sampler thread records both cards for a stage without CUDA."""

    def __init__(self, nvml_module, role_uuid, compute_uuid, interval=0.5):
        self.nvml_module = nvml_module
        self.uuids = {"role": role_uuid, "compute": compute_uuid}
        self.queried_gpu_uuids = list(dict.fromkeys((role_uuid, compute_uuid)))
        self.interval = float(interval)
        self.samples = {key: [] for key in self.uuids}
        self._sharing = {}
        self.errors = []
        self._stop = threading.Event()
        self._thread = None
        self._thread_stopped = True

    def sample(self):
        try:
            nv = self.nvml_module
            if nv is None:
                import pynvml as nv
            nv.nvmlInit()
            try:
                snapshots = {u: _snapshot_with_nvml(nv, u) for u in self.queried_gpu_uuids}
                result = {label: snapshots[u] for label, u in self.uuids.items()}
            finally:
                nv.nvmlShutdown()
            for label, item in result.items():
                self.samples[label].append(item)
            for uuid, item in snapshots.items():
                if adaptive(uuid):
                    rows = item["processes"]
                    shared = len(rows) - len(blocking(uuid, rows))
                    if self._sharing.get(uuid, 0) != shared:
                        print(f"[GPU] other-user processes={shared} "
                              f"free={item['memory_free_bytes']/GIB:.2f} GiB", flush=True)
                    self._sharing[uuid] = shared
            return result
        except Exception as exc:
            self.errors.append(type(exc).__name__ + ": " + str(exc))
            return None

    def start(self):
        self.sample()
        self._thread = threading.Thread(target=self._run,
                                        name="dual4090-nvml", daemon=True)
        self._thread_stopped = False
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread_stopped = not self._thread.is_alive()
            if not self._thread_stopped:
                self.errors.append("monitor thread did not stop within 10s")
        self.sample()
        return self.summary()

    def summary(self):
        result = {
            "queried_gpu_uuids": list(self.queried_gpu_uuids),
            "monitor_thread_stopped": bool(self._thread_stopped),
        }
        cards = {}
        for label, rows in self.samples.items():
            if not rows:
                cards[label] = {"samples": 0, "errors": list(self.errors),
                                "gpu_uuid": self.uuids[label],
                                "queried_gpu_uuid": self.uuids[label]}
                result[label] = cards[label]
                continue
            used = [item["memory_used_bytes"] for item in rows]
            free = [item["memory_free_bytes"] for item in rows]
            peak = rows[max(range(len(rows)),
                            key=lambda i: rows[i]["memory_used_bytes"])]
            observed_pids = sorted({
                int(proc.get("pid", 0) or 0)
                for item in rows for proc in (item.get("processes") or [])
                if int(proc.get("pid", 0) or 0) > 0
            })
            cards[label] = {
                "gpu_uuid": self.uuids[label],
                "queried_gpu_uuid": self.uuids[label],
                "samples": len(rows),
                "peak_memory_used_bytes": max(used),
                "min_memory_free_bytes": min(free),
                "observed_pids": observed_pids,
                "peak_sample": peak,
                "first": rows[0],
                "last": rows[-1],
                "errors": list(self.errors),
            }
            result[label] = cards[label]
        result["cards"] = cards
        return result


def cpu_memory_snapshot():
    """Best-effort CPU RSS/peak record; never substitutes for VRAM evidence."""
    result = {"platform": platform.system(), "rss_bytes": None, "peak_rss_bytes": None}
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            values = {}
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    name, _, rest = line.partition(":")
                    values[name] = int(rest.strip().split()[0]) * 1024
            result["rss_bytes"] = values.get("VmRSS")
            result["peak_rss_bytes"] = values.get("VmHWM")
            return result
    except Exception:
        pass
    try:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF)
        result["peak_rss_bytes"] = int(raw.ru_maxrss) * (1024 if os.name != "nt" else 1)
    except Exception:
        pass
    return result


def _looks_like_oom(exc):
    text = (str(exc) + " " + repr(exc)).lower()
    return ("out of memory" in text or "cuda oom" in text or " oom" in text
            or "outofmemory" in text)


def _get_module(spec):
    path = Path(spec)
    if path.is_file():
        name = "_self_curate_dual_" + digest({"path": str(path.resolve())})[:12]
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        return module
    return importlib.import_module(spec)


def _torch_peak_snapshot():
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "torch_cuda_available": True,
                "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
                "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
            }
    except Exception as exc:
        return {"torch_cuda_available": None, "torch_error": type(exc).__name__ + ": " + str(exc)}
    return {"torch_cuda_available": False}


def _select_model_paths(manager, payload_records):
    store = None
    return store


class _DualOwnedService:
    """Owned service lifecycle for one assigned GPU and one port/directory."""

    def __init__(self, manager, label, gpu_uuid, port, backend, root):
        self.manager = manager
        self.label = label
        self.gpu_uuid = gpu_uuid
        self.port = int(port)
        self.endpoint = f"http://127.0.0.1:{self.port}/v1"
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self._served_ref = None
        self._owned = False
        self._lock = threading.RLock()
        self._active_requests = 0
        self.effective = copy.deepcopy(manager.serving)
        self.service_receipt_path = self.root / "service-receipt.json"
        self.stop_receipt_path = self.root / "service-stop.json"

    def _event(self, name, **fields):
        self.manager._event(name, service=self.label, gpu_uuid=self.gpu_uuid,
                            port=self.port, **fields)

    def _pids(self):
        return [int(getattr(process, "pid", 0) or 0)
                for process in (getattr(self.backend, "processes", []) or [])]

    def _write_effective_line(self, action, ref, record):
        params = {
            "dtype": self.effective.get("dtype"),
            "max_num_seqs": self.effective.get("max_num_seqs"),
            "gpu_memory_utilization": self.effective.get("gpu_memory_utilization"),
            "max_model_len": self.effective.get("max_model_len"),
            "max_num_batched_tokens": self.effective.get("max_num_batched_tokens"),
            "max_lora_rank": self.effective.get("max_lora_rank"),
            "enable_chunked_prefill": self.effective.get("enable_chunked_prefill"),
            "tool_parser": self.effective.get("tool_parser"),
        }
        line = (f"[双4090服务] {self.label} {action} endpoint={self.endpoint} "
                f"gpu_uuid={self.gpu_uuid} model_hash={ref.model_hash} "
                f"adapter={record.get('adapter')} 生效参数={json.dumps(params, ensure_ascii=False, sort_keys=True)}")
        print(line, flush=True)
        return line

    def _verify_identity(self, ref, record):
        served = getattr(self.backend, "serving", None)
        if served != ref.model_hash:
            raise Dual4090Error("Service identity does not match requested ModelRef",
                                service=self.label, expected=ref.model_hash,
                                served=served)
        if ref.parameterization != "lora":
            raise Dual4090Error("dual4090 profile only serves frozen-base LoRA",
                                parameterization=ref.parameterization)
        adapter = record.get("adapter")
        served_adapter = getattr(self.backend, "serving_adapter", None)
        if not served_adapter or not adapter or symlink_safe_path(served_adapter) != symlink_safe_path(adapter):
            raise Dual4090Error("Service serves another adapter after switch",
                                service=self.label, expected=adapter,
                                served=served_adapter)
        from self_curate.training.artifacts import checkpoint_fingerprint
        actual = checkpoint_fingerprint(Path(adapter))[0]
        expected_fp = record.get("adapter_fingerprint")
        record_adapter_hash = record.get("adapter_hash")
        if not expected_fp or actual != expected_fp:
            raise Dual4090Error("Served adapter file identity changed",
                                service=self.label, adapter=adapter,
                                expected_fingerprint=expected_fp, actual=actual)
        if record_adapter_hash and ref.adapter_hash and str(record_adapter_hash) != str(ref.adapter_hash):
            raise Dual4090Error("Served adapter reference differs from requested ModelRef",
                                service=self.label, record_adapter_hash=record_adapter_hash,
                                ref_adapter_hash=ref.adapter_hash)
        expected_base = record.get("base_identity") or ref.weights_hash
        actual_base = self.manager._base_fingerprint(record.get("base_path"))
        if actual_base != expected_base or actual_base != ref.weights_hash:
            raise Dual4090Error("Frozen base file identity changed",
                                service=self.label, base_path=record.get("base_path"),
                                expected=expected_base, ref_weights_hash=ref.weights_hash,
                                actual=actual_base)
        serving_gpu = getattr(self.backend, "serving_gpu_uuids", None)
        if serving_gpu != [self.gpu_uuid]:
            raise Dual4090DeviceError(
                "Service was launched on the wrong physical GPU",
                service=self.label, expected=[self.gpu_uuid],
                actual=serving_gpu)
        serving_base = getattr(self.backend, "serving_base", None)
        if serving_base is not None and serving_base != ref.weights_hash:
            raise Dual4090Error("Service base identity differs from requested ModelRef",
                                service=self.label, expected=ref.weights_hash,
                                served=serving_base)
        return True

    def _query_served_capacity(self):
        import urllib.request
        if self.manager.bundle.get("test_profile"):
            return {"max_model_len": int(self.effective["max_model_len"]),
                    "models": [self.manager.model_id],
                    "source": "test_profile_no_http"}
        url = f"http://127.0.0.1:{self.port}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise Dual4090Error("Cannot query served model capacity",
                                service=self.label, url=url, error=str(exc)) from exc
        rows = body.get("data") or []
        values = [int(row.get("max_model_len")) for row in rows
                  if isinstance(row, dict) and row.get("max_model_len") is not None]
        if not values:
            raise Dual4090Error("Served /v1/models response lacks max_model_len",
                                service=self.label, url=url)
        return {"max_model_len": min(values), "models": [row.get("id") for row in rows],
                "source": url}

    def _adapt_memory(self, *, retry=False):
        if not adaptive(self.gpu_uuid):
            return
        effective = copy.deepcopy(self.effective if retry else self.manager.serving)
        required = getattr(self.manager, "_longest_plus_reserve", 0) or 0
        snap = _wait_adaptive_capacity(
            self.gpu_uuid, self.manager.nvml_module, self.label,
            required=max(16384, required), ceiling=effective["gpu_memory_utilization"])
        free = snap["memory_free_bytes"]
        util = serving_fraction(free, snap["memory_total_bytes"],
                                effective["gpu_memory_utilization"])
        effective["gpu_memory_utilization"] = util
        # Qwen3-4B BF16, single sequence. Server observed 3.09 GiB KV at
        # 11.74 GiB budget. Allow 8.9 GiB non-KV, round down to whole 2K blocks.
        budget = util * snap["memory_total_bytes"] / GIB
        blocks = int((budget - 8.9) * 16 / 4.5)
        limit = min(int(effective["max_model_len"]), blocks * 2048)
        if limit < max(16384, required):
            raise Dual4090ResourceError(
                f"Insufficient KV capacity for complete requests: limit={limit}, "
                f"need={max(16384, required)}; wait for more free VRAM", nvml=snap)
        effective["max_model_len"] = limit
        if free < 20 * GIB:
            effective["max_num_batched_tokens"] = min(
                int(effective["max_num_batched_tokens"]), 512 if free < 16 * GIB else 1024)
        self.effective = effective
        self._event("adaptive_memory", nvml=snap, effective=self.effective)
        print(f"[GPU] {self.label} free={free/GIB:.2f} GiB vLLM={util:.3f} context={limit}", flush=True)

    def _build_config(self):
        cfg = serving_config(self.manager.bundle, self.manager.config, self.effective,
                             self.gpu_uuid, port=self.port, device_role=self.label)
        if cfg["hardware"]["gpu_uuids"] != [self.gpu_uuid]:
            raise Dual4090DeviceError("Service config has wrong GPU mapping",
                                      service=self.label, cfg=cfg)
        return cfg

    def _write_service_receipt(self, ref, record, cfg, *, reason, switch, extra=None):
        pids = self._pids()
        body = {
            "schema": "framework-lora-dual4090-service-v1",
            "time_utc": _now(), "service": self.label, "owned": True,
            "reason": reason, "switch": switch, "endpoint": self.endpoint,
            "gpu_uuid": self.gpu_uuid, "port": self.port,
            "model_id": self.manager.model_id,
            "model_identity": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": record.get("base_path"),
            "adapter": record.get("adapter"),
            "adapter_hash": ref.adapter_hash,
            "adapter_fingerprint": record.get("adapter_fingerprint"),
            "pids": pids,
            "process_gpu_mapping": {
                "gpu_uuid": self.gpu_uuid,
                "device_name": self.manager.device_info.get(self.label, {}).get("device_name")
                if isinstance(self.manager.device_info, dict) else None,
                "pids": pids,
                "actual_nvml": device_snapshot(self.gpu_uuid, self.manager.nvml_module)
                if self.manager.nvml_module is not False else None,
                "note": "Owned service pids are mapped only to this assigned physical UUID.",
            },
            "serving_config": cfg,
            "effective_serving": copy.deepcopy(self.effective),
            "only_owned_service": True,
        }
        if extra:
            body.update(extra)
        write(self.service_receipt_path, body)
        return body

    def _stop_owned_processes(self, reason):
        pids_before = self._pids()
        serving_before = getattr(self.backend, "serving", None)
        # An idle service owns nothing. The stage checks physical availability
        # separately after local workers exit, including on a shared UUID.
        if (not pids_before and serving_before is None and not self._owned
                and (reason == "manager_close" or reason.startswith("after:"))):
            return None
        if getattr(self.backend, "processes", None) or serving_before is not None:
            stop = getattr(self.backend, "stop", None)
            if not callable(stop):
                raise Dual4090Error("Owned service backend cannot stop its processes",
                                    service=self.label, reason=reason)
            stop()
        if getattr(self.backend, "processes", None) or getattr(self.backend, "serving", None) is not None:
            self.backend.stop()
            raise Dual4090Error("Owned service failed to clear serving state",
                                service=self.label, reason=reason)
        if self.manager.nvml_module is not False and self.manager.bundle.get("hardware"):
            after = self.manager._wait_release(
                self.gpu_uuid, f"{reason}@{self.label}", require_no_processes=True)
        else:
            after = None
        if pids_before or serving_before is not None or self._owned:
            body = {
                "schema": "framework-lora-dual4090-service-stop-v1",
                "time_utc": _now(), "service": self.label,
                "reason": reason, "owned_pids": pids_before,
                "still_running": self._pids(), "nvml_after": after,
                "only_owned_service_stopped": True,
            }
            write(self.stop_receipt_path, body)
            self._event("service_stopped", reason=reason, pids=pids_before,
                        nvml_after=after)
        self._owned = False
        self._served_ref = None
        return after

    def stop(self, reason="stage_switch"):
        with self._lock:
            if (self._active_requests > 0):
                raise Dual4090Error("Cannot switch/stop service with in-flight owned request",
                                    service=self.label, active=self._active_requests)
            return self._stop_owned_processes(reason)

    @contextmanager
    def request_session(self):
        with self._lock:
            self._active_requests += 1
            try:
                yield
            finally:
                self._active_requests -= 1

    def _start_with_config(self, ref, record, cfg, *, reason, switch):
        request_body = {
            "schema": "framework-lora-dual4090-service-start-v1",
            "time_utc": _now(), "service": self.label, "reason": reason,
            "gpu_uuid": self.gpu_uuid, "port": self.port,
            "model_identity": ref.model_hash,
            "adapter": record.get("adapter"),
            "adapter_hash": ref.adapter_hash,
            "adapter_fingerprint": record.get("adapter_fingerprint"),
            "serving_config": cfg,
            "effective_serving": copy.deepcopy(self.effective),
            "command_contract": {
                "dtype": self.effective["dtype"],
                "max_num_seqs": self.effective["max_num_seqs"],
                "gpu_memory_utilization": self.effective["gpu_memory_utilization"],
                "max_model_len": self.effective["max_model_len"],
                "max_num_batched_tokens": self.effective["max_num_batched_tokens"],
                "max_lora_rank": self.effective["max_lora_rank"],
                "enable_chunked_prefill": self.effective["enable_chunked_prefill"],
                "tool_parser": self.effective["tool_parser"],
                "host": self.effective.get("host", "127.0.0.1"),
                "port": self.port,
                "cuda_visible_devices": [self.gpu_uuid],
            },
        }
        write(self.root / "service-start-request.json", request_body)
        # A fresh ServerBackend otherwise defaults to 8000, while the capacity
        # check and dev client both connect to this service's assigned port.
        self.backend.port_base = self.port
        serve_model = self.manager._serve_model(ref, record)
        try:
            self.backend.serve(serve_model, cfg, self.root)
        except Exception as exc:
            self._event("service_start_failed", reason=reason,
                        error_type=type(exc).__name__, error=str(exc),
                        oom=_looks_like_oom(exc))
            raise
        self._owned = True
        self._served_ref = ref
        self._verify_identity(ref, record)
        if self.manager.serving.get("require_served_capacity_check", True):
            capacity = self._query_served_capacity()
            if int(capacity.get("max_model_len", 0)) < int(self.effective["max_model_len"]):
                self._stop_owned_processes("capacity_check_failed")
                raise Dual4090ResourceError(
                    "Served context capacity is below the requested runtime limit",
                    failure_stage="service_capacity", service=self.label,
                    capacity=capacity,
                    required_adjustment="Wait for more free VRAM; never truncate inputs")
            write(self.root / "service-capacity.json", {
                "schema": "framework-lora-dual4090-capacity-v1",
                "time_utc": _now(), "service": self.label,
                "capacity": capacity,
                "longest_request": self.manager._longest_request_check(self.effective),
            })
        self._write_service_receipt(ref, record, cfg, reason=reason, switch=switch)
        self._event("service_started", reason=reason, identity=ref.model_hash,
                    adapter=record.get("adapter"), pids=self._pids(),
                    switch=switch)
        self._write_effective_line("started" if switch != "reload" else "switched",
                                   ref, record)
        return record

    def ensure(self, model_ref, *, reason="role"):
        ref, record = self.manager._resolve(model_ref)
        cfg = self._build_config()
        backend = self.backend
        with self._lock:
            if self._active_requests > 0 and self._served_ref != ref:
                raise Dual4090Error("Cannot switch service with in-flight owned request",
                                    service=self.label, active=self._active_requests)
            serving = getattr(backend, "serving", None)
            served_adapter = getattr(backend, "serving_adapter", None)
            if (serving == ref.model_hash and record.get("adapter") and served_adapter
                    and symlink_safe_path(served_adapter) == symlink_safe_path(record["adapter"])):
                self._verify_identity(ref, record)
                return record
            same_base_switch = bool(
                getattr(backend, "processes", None) and self._owned
                and getattr(backend, "serving_base", None) == ref.weights_hash
                and getattr(backend, "serving_gpu_uuids", None) == [self.gpu_uuid]
                and cfg["evaluation"].get("runtime_lora_switching"))
            if same_base_switch:
                owned_pids = set(self._pids())
                foreign = [item for item in self.manager._gpu_processes(self.gpu_uuid, backend)
                           if int(item.get("pid", 0)) not in owned_pids]
                if foreign:
                    raise Dual4090ResourceError(
                        "Assigned GPU has unknown process before service adapter switch",
                        failure_stage="service_switch_busy", service=self.label,
                        gpu_uuid=self.gpu_uuid, processes=foreign,
                        required_adjustment="Only this owned service may run; never kill unknown processes")
                try:
                    self._start_with_config(ref, record, cfg, reason=reason, switch="reload")
                except Exception as exc:
                    self.manager._record_service_failure(self, ref, exc, "reload")
                    try:
                        self._stop_owned_processes("after_service_reload_failure")
                    except Exception as stop_exc:
                        self._event("cleanup_failure", stage="reload", error=str(stop_exc))
                    raise
                return record
            if self._owned or getattr(backend, "processes", None) or serving is not None:
                self._stop_owned_processes("before_reservice")
            foreign = self.manager._gpu_processes(self.gpu_uuid, backend)
            if foreign:
                raise Dual4090ResourceError(
                    "Assigned GPU is busy before starting owned service",
                    failure_stage="service_start_busy", service=self.label,
                    gpu_uuid=self.gpu_uuid, processes=foreign,
                    required_adjustment="Release the owned stage/service first; never kill unknown processes")
            self._adapt_memory()
            cfg = self._build_config()
            try:
                self._start_with_config(ref, record, cfg, reason=reason, switch="start")
                return record
            except Exception as exc:
                if _looks_like_oom(exc) and self.manager._can_retry_capacity():
                    before = self.manager._both_snapshots()
                    # Ensure no leftover owned process before the single retry.
                    try:
                        self._stop_owned_processes("capacity_retry_prepare")
                    except Exception:
                        pass
                    retry = self.manager._consume_capacity_retry(
                        service=self.label, stage=reason, error=str(exc),
                        before=before, current_effective=copy.deepcopy(self.effective))
                    if retry is not None:
                        self.effective = retry["new_effective"]
                        self._adapt_memory(retry=True)
                        cfg = self._build_config()
                        try:
                            self._start_with_config(ref, record, cfg, reason=reason,
                                                    switch="capacity_retry")
                            return record
                        except Exception as retry_exc:
                            self.manager._record_service_failure(
                                self, ref, retry_exc, "capacity_retry",
                                retry_receipt=str(self.manager.root / "capacity-retry.json"))
                            diagnostics = self.manager._both_snapshots()
                            try:
                                self._stop_owned_processes("after_capacity_retry_failure")
                            except Exception as stop_exc:
                                self._event("cleanup_failure", stage="capacity_retry",
                                            error=str(stop_exc))
                            raise Dual4090ResourceError(
                                f"{self.label} service capacity retry failed: {retry_exc}",
                                failure_stage="service_start_capacity_retry",
                                service=self.label, gpu_uuid=self.gpu_uuid,
                                retry_receipt=str(self.manager.root / "capacity-retry.json"),
                                diagnostics=diagnostics,
                                required_adjustment=(
                                    "Stop; release the owned service; report insufficient 24GB resources. "
                                    "Do not change protocol/data/scoring or auto-restart.")) from retry_exc
                self.manager._record_service_failure(self, ref, exc, "start")
                try:
                    self._stop_owned_processes("after_service_start_failure")
                except Exception as stop_exc:
                    self._event("cleanup_failure", stage="start", error=str(stop_exc))
                if isinstance(exc, Dual4090DeviceError):
                    raise
                if isinstance(exc, Dual4090ResourceError):
                    raise
                raise Dual4090ResourceError(
                    f"{self.label} service startup failed: {exc}",
                    failure_stage="service_start", service=self.label,
                    gpu_uuid=self.gpu_uuid, serving=self.effective,
                    error_type=type(exc).__name__, error=str(exc),
                    diagnostics=self.manager._both_snapshots(),
                    required_adjustment=(
                        "Use a >=24GB idle card per service; keep max_num_seqs=1, "
                        "max_model_len=32768 and frozen protocol; only lower scheduling/"
                        "prefill capacity once with a recorded retry")) from exc


def symlink_safe_path(value):
    try:
        return str(Path(value).resolve())
    except Exception:
        return str(value)


def _resume_device(output, serial, requested):
    if not requested:
        return serial
    import re
    scope = os.environ.get("DUAL4090_DEVICE_RUN")
    if (not serial or not scope or Path(scope).resolve() != Path(output).resolve()
            or not (Path(output) / "v3-state.json").is_file()
            or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", requested)):
        raise Dual4090DeviceError("Device switch requires a bound single-GPU resume and full UUID")
    return requested


class Dual4090StageManager:
    """Owns both physical GPUs, leases, services and serial compute stages."""

    def __init__(self, *, bundle, config, backend, store, output,
                 initial_model, model_ref, nvml_module=None,
                 role_service_backend=None, compute_service_backend=None,
                 telemetry_interval=0.5, release_timeout=60.0,
                 acquire_leases=True):
        self.bundle = bundle
        self.config = config
        self.backend = backend
        self.store = store
        self.output = Path(output)
        self.root = self.output / "dual4090"
        self.stages_dir = self.root / "stages"
        self.workers_dir = self.root / "workers"
        self.role_root = self.root / "role"
        self.compute_root = self.root / "compute"
        for folder in (self.root, self.stages_dir, self.workers_dir,
                       self.role_root, self.compute_root):
            folder.mkdir(parents=True, exist_ok=True)
        checked = validate_config(
            {**config, "model": config.get("model")} if not isinstance(config.get("model"), dict)
            else config, require_revision=False)
        self.serving = {**checked["serving"], **dict(bundle.get("serving") or {})}
        self.serving["compute_port"] = (bundle.get("serving") or {}).get(
            "compute_port", self.serving.get("compute_port", 8102))
        self.low_memory = {**checked["low_memory"], **dict(bundle.get("low_memory") or {})}
        hardware = config.get("hardware") or bundle.get("hardware") or {}
        self.role_gpu_uuid, self.compute_gpu_uuid = _validate_device_pair(hardware)
        if self.bundle.get("hardware") and (
                self.bundle["hardware"].get("role_gpu_uuid") != self.role_gpu_uuid
                or self.bundle["hardware"].get("compute_gpu_uuid") != self.compute_gpu_uuid):
            raise Dual4090DeviceError("Bundle/config GPU UUID mapping differs",
                                      bundle_hardware=self.bundle.get("hardware"),
                                      config_hardware=hardware)
        serial = os.environ.get("DUAL4090_SERIAL_UUID")
        target = _resume_device(self.output, serial, os.environ.get("DUAL4090_RESUME_UUID"))
        self.serial = bool(serial)
        if self.serial:
            if serial != self.role_gpu_uuid:
                raise Dual4090DeviceError("Serial mode requires the frozen role GPU UUID")
            if any(_use_pair(stage) for stage in ("REFRESH", "NICE", "TRAIN")):
                raise Dual4090DeviceError("Serial mode requires all GPU counts set to 1")
            self.role_gpu_uuid = self.compute_gpu_uuid = target
            if target != serial:
                print(f"[GPU] serial resume {serial} -> {target}", flush=True)
        self.physical_cards = {"role": self.role_gpu_uuid}
        if not self.serial:
            self.physical_cards["compute"] = self.compute_gpu_uuid
        self.role_port = int(self.serving.get("port", 8101))
        self.compute_port = int(self.serving.get("compute_port", 8102))
        if self.role_port == self.compute_port:
            raise Dual4090DeviceError("role and compute service ports must differ",
                                      role_port=self.role_port,
                                      compute_port=self.compute_port)
        self.endpoint = f"http://127.0.0.1:{self.role_port}/v1"
        self.compute_endpoint = f"http://127.0.0.1:{self.compute_port}/v1"
        self.model_id = bundle.get("role_model_id") or bundle.get("model_id") or "lora-role"
        self.nvml_module = nvml_module
        self.telemetry_interval = float(telemetry_interval)
        self.release_timeout = float(release_timeout)
        self._registered = {}
        self._base_fingerprints = {}
        self._lock = threading.RLock()
        self._active_stage = None
        self._closed = False
        self._lease_stack = None
        self._lease_started_at = {}
        self._capacity_retry_path = self.root / "capacity-retry.json"
        self.initial_ref = model_ref
        self._register_initial(initial_model, model_ref)
        # Parent must never initialize CUDA and must not expose a mutable card
        # selection; children receive exactly one explicit physical UUID.
        self._previous_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self._cuda_env_changed = True
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        sanitize_ray_env_inplace(tmpdir=self.root / "ray-parent-tmp")
        try:
            import torch
            if torch.cuda.is_initialized():
                raise Dual4090DeviceError(
                    "Parent CUDA was already initialized before dual4090 runtime; "
                    "start dual runs in a fresh CPU-only coordinator process")
        except ImportError:
            pass
        except Exception:
            if self._previous_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = self._previous_cuda_visible
            raise
        if role_service_backend is not None:
            role_backend = role_service_backend
        elif hasattr(backend, "fork_lane"):
            role_backend = backend.fork_lane(0)
        else:
            raise Dual4090DeviceError(
                "Role service needs a separate owned backend (fork_lane or injected role_service_backend)")
        compute_backend = compute_service_backend or backend
        self.role_service_backend = role_backend
        self.compute_service_backend = compute_backend
        self.role_service = _DualOwnedService(self, "role", self.role_gpu_uuid,
                                              self.role_port, role_backend,
                                              self.role_root)
        self.compute_service = _DualOwnedService(self, "compute", self.compute_gpu_uuid,
                                                 self.compute_port, compute_backend,
                                                 self.compute_root)
        self.device_info = {}
        self.hardware_summary = None
        if acquire_leases:
            self._acquire_leases()
        self._closed = False
        import atexit
        atexit.register(self._atexit_close)

    def _atexit_close(self):
        if self._closed:
            return
        try:
            self.close()
        except Exception as exc:
            try:
                print(f"[双4090退出清理] {type(exc).__name__}: {exc}", file=sys.stderr,
                      flush=True)
            except Exception:
                pass

    def _acquire_leases(self):
        from self_curate.training.recovery import lease
        if self._lease_stack is not None:
            return
        stack = ExitStack()
        lease_dir = None
        try:
            bindings_path = self.bundle.get("bindings")
            if bindings_path and Path(bindings_path).is_file():
                bindings = read(bindings_path)
                if bindings.get("run_root"):
                    lease_dir = Path(bindings["run_root"]) / "gpu-leases"
        except Exception:
            lease_dir = None
        if lease_dir is None:
            lease_dir = self.root / "leases"
        try:
            for label, uuid_value in self.physical_cards.items():
                stack.enter_context(
                    lease(lease_dir / (digest({"dual4090_gpu": uuid_value}) + ".lock")))
                self._lease_started_at[label] = time.time()
        except Exception:
            stack.close()
            raise
        self._lease_stack = stack
        try:
            write(self.root / "lease-receipt.json", {
                "schema": "framework-lora-dual4090-lease-v1",
                "time_utc": _now(), "active": True,
                "leases": {label: {"gpu_uuid": u,
                             "path": str((lease_dir / (digest({"dual4090_gpu": u}) + ".lock")).resolve()),
                             "started_epoch": self._lease_started_at[label]}
                           for label, u in self.physical_cards.items()},
            })
        except Exception:
            self._lease_stack = None
            stack.close()
            raise

    def _event(self, name, **fields):
        path = self.root / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, "time_utc": _now(), **fields},
                                    ensure_ascii=False, sort_keys=True) + "\n")

    def _register_initial(self, initial_model, model_ref):
        if not isinstance(model_ref, object):
            raise Dual4090Error("Missing initial model reference")
        ref = _as_model_ref(model_ref)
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
                raise Dual4090Error("Initial LoRA adapter path is missing",
                                    path=adapter)
            from self_curate.training.artifacts import checkpoint_fingerprint
            value["adapter_fingerprint"] = checkpoint_fingerprint(Path(adapter))[0]
        self._store_record(value, [ref.model_hash, ref.adapter_hash])

    def _store_record(self, value, keys=None):
        record = {
            "identity": value.get("identity") or value.get("model_hash"),
            "base_identity": value.get("base_identity") or value.get("weights_hash"),
            "base_path": str(Path(value.get("base_path")).resolve()) if value.get("base_path") else None,
            "adapter": str(Path(value.get("adapter")).resolve()) if value.get("adapter") else None,
            "adapter_hash": value.get("adapter_hash"),
            "adapter_fingerprint": value.get("adapter_fingerprint"),
            "parameterization": value.get("parameterization") or "lora",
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
        if not isinstance(trained_or_model, dict):
            raise Dual4090Error("Trainer result must be a dict")
        value = trained_or_model.get("model_ref") if isinstance(
            trained_or_model.get("model_ref"), dict) else trained_or_model
        keys = [trained_or_model.get(k) for k in ("model_hash", "identity", "adapter_hash")]
        keys += [value.get(k) for k in ("model_hash", "identity", "adapter_hash")]
        parameterization = value.get("parameterization") or "lora"
        base_path = value.get("base_path")
        adapter = value.get("adapter")
        if not adapter:
            raise Dual4090Error("Trained LoRA result lacks adapter path",
                                identity=value.get("identity"))
        from self_curate.training.artifacts import checkpoint_fingerprint
        actual_fp = checkpoint_fingerprint(Path(adapter))[0]
        record_value = {
            **value, "parameterization": parameterization,
            "identity": value.get("identity") or trained_or_model.get("model_hash"),
            "base_identity": value.get("base_identity") or value.get("weights_hash")
            or self.initial_ref.weights_hash,
            "base_path": base_path, "adapter": adapter,
            "adapter_hash": value.get("adapter_hash") or value.get("identity"),
            "adapter_fingerprint": actual_fp,
        }
        record = self._store_record(record_value, keys)
        if hasattr(self.store, "register_reference"):
            self.store.register_reference(record_value)
        self._event("model_registered", identity=record["identity"],
                    adapter=record["adapter"], adapter_fingerprint=actual_fp)
        return record

    def register_accepted_record(self, record):
        """Register a runtime-normalized accepted adapter record for serving/NICE."""
        if not isinstance(record, dict) or not record.get("adapter"):
            raise Dual4090Error("Accepted adapter record lacks adapter path")
        from self_curate.training.artifacts import checkpoint_fingerprint
        path = Path(record["adapter"])
        if not path.is_dir():
            raise Dual4090Error("Accepted adapter directory is missing", path=str(path))
        fingerprint = checkpoint_fingerprint(path)[0]
        expected = record.get("adapter_hash") or record.get("adapter_fingerprint")
        if expected and fingerprint != expected:
            raise Dual4090Error("Accepted adapter bytes differ from adapter_hash",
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

    def _base_path_for_refresh(self):
        for record in self._registered.values():
            if record.get("base_path"):
                return record["base_path"]
        return self.bundle.get("model_path")

    def _base_fingerprint(self, base_path):
        if not base_path:
            return None
        key = str(Path(base_path).resolve())
        if key not in self._base_fingerprints:
            from self_curate.training.artifacts import checkpoint_fingerprint
            self._base_fingerprints[key] = checkpoint_fingerprint(Path(key))[0]
        return self._base_fingerprints[key]

    def _resume_record_lookup(self, ref):
        state_path = self.output / "v3-state.json"
        if not state_path.is_file():
            return None
        try:
            state = read(state_path)
        except Exception:
            return None
        candidates = []
        if isinstance(state.get("current_model"), dict):
            candidates.append(state["current_model"])
        for row in state.get("rounds") or []:
            if isinstance(row, dict):
                for key in ("model_after", "model_before"):
                    if isinstance(row.get(key), dict):
                        candidates.append(row[key])
        for row in state.get("attempts") or []:
            if isinstance(row, dict):
                for key in ("candidate", "model_ref"):
                    value = row.get(key)
                    if isinstance(value, dict):
                        if isinstance(value.get("model_ref"), dict):
                            candidates.append(value["model_ref"])
                        if isinstance(value.get("trained"), dict) and isinstance(
                                value["trained"].get("model_ref"), dict):
                            candidates.append(value["trained"]["model_ref"])
        for value in candidates:
            try:
                if isinstance(value.get("model_ref"), dict) and (
                        value["model_ref"].get("schema_version")
                        and value["model_ref"].get("base_model_id")):
                    nested_ref = _as_model_ref(value["model_ref"])
                    record_value = {**value["model_ref"], **value,
                                    "identity": nested_ref.model_hash,
                                    "adapter": value.get("adapter") or value.get("base_path")
                                    if value.get("parameterization") == "lora" else None}
                    record_value["adapter"] = value.get("adapter") or value.get("base_path")
                    if (nested_ref.model_hash == ref.model_hash
                            or (ref.adapter_hash and nested_ref.adapter_hash == ref.adapter_hash)):
                        record_value["model_ref"] = value["model_ref"]
                        return self.register_model({
                            "model_hash": nested_ref.model_hash,
                            "model_ref": record_value,
                        })
                elif value.get("identity") or value.get("model_hash"):
                    parsed = _as_model_ref(value) if value.get("schema_version") else None
                    identity = parsed.model_hash if parsed else (value.get("model_hash") or value.get("identity"))
                    if identity == ref.model_hash or (
                            ref.adapter_hash and value.get("adapter_hash") == ref.adapter_hash):
                        candidate = {**value, "model_ref": value.get("model_ref") or (
                            parsed.to_dict() if parsed else None)}
                        return self.register_model(candidate)
            except Exception:
                continue
        return None

    def _resolve(self, model_ref):
        ref = _as_model_ref(model_ref)
        if ref.parameterization != "lora":
            raise Dual4090Error("dual4090 only supports frozen-base LoRA references",
                                parameterization=ref.parameterization)
        record = (self._registered.get(str(ref.model_hash)) or
                  self._registered.get(str(ref.adapter_hash)))
        if record is None:
            record = self._resume_record_lookup(ref)
        if record is None:
            # Try verified store paths for an already persisted adapter.
            adapter = None
            for mapping_name in ("paths", "_registered"):
                mapping = getattr(self.store, mapping_name, None)
                if isinstance(mapping, dict):
                    value = mapping.get(str(ref.model_hash)) or mapping.get(str(ref.adapter_hash))
                    if isinstance(value, str):
                        adapter = value
                    elif isinstance(value, dict) and value.get("path"):
                        adapter = value["path"]
                    if adapter:
                        break
            if adapter and Path(adapter).is_dir():
                from self_curate.training.artifacts import checkpoint_fingerprint
                fp = checkpoint_fingerprint(Path(adapter))[0]
                base_path = getattr(self.store, "base_path", None)
                record = self._store_record({
                    "identity": ref.model_hash,
                    "base_identity": ref.weights_hash,
                    "base_path": str(base_path) if base_path else None,
                    "adapter": adapter,
                    "adapter_hash": ref.adapter_hash,
                    "adapter_fingerprint": fp,
                    "parameterization": "lora",
                    "model_ref": ref.to_dict(),
                }, [ref.model_hash, ref.adapter_hash])
        if record is None:
            raise Dual4090Error("No verified local model/adapter path for dual4090 serving",
                                model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
        if record.get("adapter") is None:
            raise Dual4090Error("LoRA reference has no registered adapter path",
                                model_hash=ref.model_hash)
        return ref, record

    def _serve_model(self, ref, record):
        return {
            "identity": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": record["base_path"],
            "adapter": record.get("adapter") if ref.parameterization == "lora" else None,
            "adapter_hash": ref.adapter_hash,
            "parameterization": ref.parameterization,
        }

    def _gpu_processes(self, gpu_uuid, exclude_backend=None):
        if self.nvml_module is False:
            return []
        snap = device_snapshot(gpu_uuid, self.nvml_module)
        return blocking(gpu_uuid, snap.get("processes") or [])

    def _both_snapshots(self):
        result = {}
        for label, uuid_value in (("role", self.role_gpu_uuid),
                                  ("compute", self.compute_gpu_uuid)):
            try:
                result[label] = device_snapshot(uuid_value, self.nvml_module)
            except Exception as exc:
                result[label] = {"error_type": type(exc).__name__, "error": str(exc)}
        return result

    def _wait_release(self, gpu_uuid, stage, *, require_no_processes=True):
        if self.nvml_module is False:
            return None
        deadline = time.monotonic() + self.release_timeout
        last = None
        target = float(self.serving.get("required_free_gpu_gb", 0.0))
        while True:
            try:
                last = device_snapshot(gpu_uuid, self.nvml_module)
            except Exception as exc:
                raise Dual4090Error("NVML release check failed",
                                    failure_stage=stage, gpu_uuid=gpu_uuid,
                                    error=str(exc)) from exc
            processes = blocking(gpu_uuid, last.get("processes") or [])
            if adaptive(gpu_uuid):
                # Release only verifies ownership. The next allocation checks
                # its own capacity independently, including before:serial_*.
                target = 0.0
            free_gb = last["memory_free_bytes"] / GIB
            if (not require_no_processes or not processes) and free_gb >= target:
                return last
            if time.monotonic() >= deadline:
                raise Dual4090ResourceError(
                    f"GPU release blocked at {stage} on {gpu_uuid}: "
                    f"pids={[p.get('pid') for p in processes[:12]]}, "
                    f"free={free_gb:.2f} GiB, required={target:.2f} GiB",
                    failure_stage=stage, gpu_uuid=gpu_uuid, nvml=last,
                    processes=processes, required_free_gpu_gb=target,
                    required_adjustment=(
                        "Stop only this job's owned service/worker; unknown processes "
                        "block the next stage and must be handled by their owner"))
            time.sleep(0.25)

    def _longest_request_check(self, serving=None):
        serving = serving or self.serving
        max_model_len = int(serving["max_model_len"])
        reserve = int(serving["context_output_reserve"])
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
                    raise Dual4090Error("Cannot verify longest request token length",
                                        error=str(exc), tokenizer=tokenizer_path) from exc
        if longest is not None and longest + reserve > max_model_len:
            raise Dual4090Error("Longest request plus output reserve exceeds 32K context",
                                longest_request_tokens=longest, output_reserve=reserve,
                                max_model_len=max_model_len)
        if longest is None and not self.bundle.get("test_profile"):
            raise Dual4090Error("Longest request token check requires a real tokenizer",
                                tokenizer=tokenizer_path)
        return {"max_model_len": max_model_len, "output_reserve": reserve,
                "longest_request_tokens": longest,
                "longest_plus_reserve": (None if longest is None else longest + reserve),
                "headroom_tokens": (None if longest is None else max_model_len - longest - reserve),
                "source": source}

    def validate_startup(self):
        if self.bundle.get("test_profile") and self.nvml_module is None:
            return {"status": "skipped_test_profile"}
        _validate_device_pair(self.config.get("hardware"))
        bf16 = validate_bf16_model(self.bundle["model_path"])
        check_port_free(self.role_port, self.serving.get("host", "127.0.0.1"))
        check_port_free(self.compute_port, self.serving.get("host", "127.0.0.1"))
        if self.serial and adaptive(self.role_gpu_uuid):
            _wait_adaptive_capacity(self.role_gpu_uuid, self.nvml_module, "startup")
        devices = {
            "role": device_snapshot(self.role_gpu_uuid, self.nvml_module),
            "compute": device_snapshot(self.compute_gpu_uuid, self.nvml_module),
        }
        required_total = float(self.config.get("resources", {}).get("gpu_memory_gb", 24))
        required_free = float(self.serving["required_free_gpu_gb"]) * GIB
        for label in ("role", "compute"):
            snap = devices[label]
            if snap["memory_total_bytes"] < (required_total - 1.0) * GIB:
                raise Dual4090ResourceError(
                    "GPU memory is smaller than the dual4090 24GB profile",
                    failure_stage="startup_gpu_memory", service=label,
                    gpu_uuid=snap["gpu_uuid"], device_name=snap.get("device_name"),
                    memory_total_bytes=snap["memory_total_bytes"],
                    required_gpu_memory_gb=required_total,
                    required_adjustment="Use two >=24GiB cards; do not quantize or alter protocol")
            if adaptive(snap["gpu_uuid"]):
                required_free = MIN_FREE
                print(f"[GPU] auto memory {label}: free={snap['memory_free_bytes']/GIB:.2f} GiB "
                      f"minimum={required_free/GIB:.1f} GiB", flush=True)
            if snap["memory_free_bytes"] < required_free:
                raise Dual4090ResourceError(
                    "Insufficient free GPU memory for dual4090 startup",
                    failure_stage="startup_free_memory", service=label,
                    gpu_uuid=snap["gpu_uuid"], device_name=snap.get("device_name"),
                    memory_free_bytes=snap["memory_free_bytes"],
                    required_free_gpu_gb=required_free/GIB,
                    processes=snap["processes"],
                    required_adjustment="Wait for owned/other jobs to release the card; never kill unknown processes")
            if blocking(snap["gpu_uuid"], snap["processes"]):
                raise Dual4090ResourceError(
                    "Authorized dual4090 GPU already has compute processes at startup",
                    failure_stage="startup_gpu_busy", service=label,
                    gpu_uuid=snap["gpu_uuid"], processes=snap["processes"],
                    required_adjustment="Use two idle cards; never disturb another job")
        if not devices["role"].get("device_name") or not devices["compute"].get("device_name"):
            raise Dual4090Error("NVML device names must be recorded for both cards",
                                devices=devices)
        longest = self._longest_request_check()
        self._longest_plus_reserve = longest["longest_plus_reserve"]
        self.device_info = devices
        components = {
            "role_shared_vllm": {"gpu_uuid": self.role_gpu_uuid,
                                 "device_name": devices["role"].get("device_name"),
                                 "port": self.role_port,
                                 "effective_serving": self.role_service.effective},
            "compute_dev_vllm": {"gpu_uuid": self.compute_gpu_uuid,
                                 "device_name": devices["compute"].get("device_name"),
                                 "port": self.compute_port,
                                 "effective_serving": self.compute_service.effective},
            "signal_refresh": {"gpu_uuid": self.compute_gpu_uuid,
                               "device_name": devices["compute"].get("device_name")},
            "nice": {"gpu_uuid": self.compute_gpu_uuid,
                     "device_name": devices["compute"].get("device_name")},
            "outer_lora_training": {"gpu_uuid": self.compute_gpu_uuid,
                                    "device_name": devices["compute"].get("device_name")},
            "benchmark_inference": {"gpu_uuid": self.compute_gpu_uuid,
                                    "device_name": devices["compute"].get("device_name"),
                                    "port": self.compute_port},
            "nvml_telemetry_and_leases": {
                "gpus": list(self.physical_cards.values()),
                "both_cards_explicit": not self.serial},
        }
        for component, mode in (("signal_refresh", "REFRESH"), ("nice", "NICE"),
                                ("outer_lora_training", "TRAIN")):
            if _use_pair(mode):
                components[component] = {"gpu_uuids": [self.role_gpu_uuid, self.compute_gpu_uuid],
                                         "mode": "ddp" if mode == "TRAIN" else "sharded"}
        self.hardware_summary = (
            f"2×24GB role={self.role_gpu_uuid} ({devices['role'].get('device_name')}, "
            f"{devices['role']['memory_total_bytes'] / GIB:.2f}GiB) "
            f"compute={self.compute_gpu_uuid} ({devices['compute'].get('device_name')}, "
            f"{devices['compute']['memory_total_bytes'] / GIB:.2f}GiB)")
        if self.serial:
            self.hardware_summary = f"serial 1x24GB role+compute={self.role_gpu_uuid}"
        receipt = {
            "schema": "framework-lora-dual4090-startup-v1", "serial": self.serial,
            "status": "ok", "time_utc": _now(), "profile": PROFILE,
            "hardware": {
                "original_serial_uuid": os.environ.get("DUAL4090_SERIAL_UUID"),
                "role_gpu_uuid": self.role_gpu_uuid,
                "compute_gpu_uuid": self.compute_gpu_uuid,
                "devices": devices,
            },
            "gpu_bf16": bf16,
            "ports": {"role": self.role_port, "compute": self.compute_port,
                      "distinct": True, "both_free": True},
            "nvml_before": devices,
            "adaptive_memory": adaptive(self.role_gpu_uuid),
            "serving": self.serving,
            "effective_role_serving": self.role_service.effective,
            "effective_compute_serving": self.compute_service.effective,
            "low_memory": self.low_memory,
            "longest_request": longest,
            "components": components,
            "monitored_gpu_uuids": list(self.physical_cards.values()),
            "parent_cuda_initialized": False,
            "parent_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "owned_service_only": True,
            "lease_receipt": str((self.root / "lease-receipt.json").resolve()),
        }
        print("[dual4090] " + " ".join(f"{name}={2 if _use_pair(name) else 1}"
              for name in ("REFRESH", "NICE", "TRAIN")), flush=True)
        write(self.root / "startup-receipt.json", receipt)
        self._event("startup_validated", role_gpu_uuid=self.role_gpu_uuid,
                    compute_gpu_uuid=self.compute_gpu_uuid,
                    role_port=self.role_port, compute_port=self.compute_port,
                    serving=self.serving)
        print(f"[双4090启动] {self.hardware_summary}; role_port={self.role_port} "
              f"compute_port={self.compute_port}; 初始serving="
              f"{json.dumps({k: self.serving[k] for k in ('max_num_seqs', 'gpu_memory_utilization', 'max_model_len', 'max_num_batched_tokens', 'enable_chunked_prefill', 'tool_parser')}, ensure_ascii=False, sort_keys=True)}",
              flush=True)
        return receipt

    def _can_retry_capacity(self):
        return not self._capacity_retry_path.exists()

    def _consume_capacity_retry(self, *, service, stage, error, before,
                                current_effective):
        if not self._can_retry_capacity():
            return None
        old = dict(current_effective)
        new = copy.deepcopy(old)
        old_util = float(old.get("gpu_memory_utilization", 0.75))
        old_tokens = int(old.get("max_num_batched_tokens", 2048))
        adjustment = None
        if old_util > 0.55:
            new["gpu_memory_utilization"] = round(max(0.50, old_util - 0.05), 4)
            adjustment = {"field": "gpu_memory_utilization",
                          "old": old_util, "new": new["gpu_memory_utilization"]}
        elif old_tokens > 512:
            new["max_num_batched_tokens"] = max(512, old_tokens // 2)
            adjustment = {"field": "max_num_batched_tokens",
                          "old": old_tokens, "new": new["max_num_batched_tokens"]}
        else:
            return None
        # Protocol-critical fields cannot be changed by capacity retry.
        if (int(new["max_num_seqs"]) != 1 or int(new["max_model_len"]) != int(old["max_model_len"])
                or new.get("enable_chunked_prefill") is not True):
            return None
        receipt = {
            "schema": "framework-lora-dual4090-capacity-retry-v1",
            "time_utc": _now(), "service": service, "stage": stage,
            "status": "retrying_once", "error": str(error),
            "adjustment": adjustment,
            "old_effective": old, "new_effective": new,
            "diagnostics_before": before,
            "diagnostics_at_retry": self._both_snapshots(),
            "note": "Only scheduling/prefill capacity changed; max_num_seqs=1, "
                    "runtime context ceiling and protocol/data/scoring unchanged",
        }
        write(self._capacity_retry_path, receipt)
        self._event("capacity_retry_once", service=service, adjustment=adjustment)
        print(f"[双4090容量重试] service={service} adjustment={adjustment} "
              f"(最多一次，已记录 {self._capacity_retry_path})", flush=True)
        return receipt

    def _record_service_failure(self, service, ref, exc, switch, **extra):
        record = {
            "schema": "framework-lora-dual4090-service-failure-v1",
            "time_utc": _now(), "service": service.label,
            "gpu_uuid": service.gpu_uuid, "port": service.port,
            "stage": switch, "model_identity": ref.model_hash,
            "error_type": type(exc).__name__, "error": str(exc),
            "diagnostics": self._both_snapshots(),
            "cpu_memory": cpu_memory_snapshot(),
            "state_path": str((self.output / "v3-state.json").resolve())
            if (self.output / "v3-state.json").is_file() else None,
            "capacity_retry": str(self._capacity_retry_path.resolve())
            if self._capacity_retry_path.is_file() else None,
            **extra,
        }
        write(self.root / f"service-failure-{service.label}-{switch}.json", record)
        self._event("service_failure", service=service.label,
                    stage=switch, error=str(exc))

    def serial_config(self, config):
        if not self.serial:
            return config
        train = config.get("training") or {}
        if train.get("dual4090_ddp") or train.get("world_size", 1) != 1:
            raise Dual4090DeviceError("Cannot run distributed training in serial mode")
        return {**config, "hardware": {"gpu_uuids": [self.role_gpu_uuid]},
                "resources": {**config.get("resources", {}), "gpus": 1}}

    def role_identity_check(self, model_ref, model_id):
        if self.serial and self._active_stage and not self._active_stage.startswith("role_"):
            return False
        if str(model_id) != str(self.model_id):
            return False
        try:
            ref, record = self._resolve(model_ref)
            self.role_service.ensure(ref, reason="role_identity_check")
            return bool(self.role_service._verify_identity(ref, record))
        except Exception:
            return False

    def ensure_role_service(self, model_ref, *, reason="role"):
        return self.role_service.ensure(model_ref, reason=reason)

    def preload_role_service(self):
        """Start the same owned service used by subsequent role requests."""
        if not self.serial or os.environ.get("DUAL4090_PRELOAD_ROLE") != "1":
            return
        if adaptive(self.role_gpu_uuid) and (self.output / "v3-state.json").is_file():
            self._event("role_preload_deferred", reason="resume_with_current_model")
            print("[serial] resume: load the current adapter on first role request", flush=True)
            return
        try:
            print(f"[serial] preload role service on {self.role_gpu_uuid}", flush=True)
            result = self.ensure_role_service(self.initial_ref, reason="startup_preload")
            self._event("role_preloaded", gpu_uuid=self.role_gpu_uuid)
            return result
        except BaseException:
            self.close()
            raise

    def ensure_compute_service(self, model_ref, *, reason="dev"):
        if self.serial:
            self.role_service.stop("before:serial_" + reason)
        return self.compute_service.ensure(model_ref, reason=reason)

    def _run_worker(self, stage_name, worker_spec, *, refresh_gpu=None, cancel=None):
        gpu = self.compute_gpu_uuid
        if refresh_gpu is not None:
            if stage_name not in ("refresh", "nice") or refresh_gpu not in (gpu, self.role_gpu_uuid):
                raise Dual4090DeviceError("Invalid refresh assignment")
            gpu = refresh_gpu
        job_dir = self.workers_dir / (stage_name.replace("/", "_") + "-" + uuid.uuid4().hex[:8])
        job_dir.mkdir(parents=True, exist_ok=True)
        payload_path = job_dir / "payload.pkl"
        result_path = job_dir / "result.pkl"
        job_path = job_dir / "job.json"
        log_path = job_dir / "worker.log"
        with payload_path.open("wb") as stream:
            pickle.dump(worker_spec.get("payload"), stream, protocol=pickle.HIGHEST_PROTOCOL)
        job = {
            "schema": "framework-lora-dual4090-worker-job-v1",
            "module": worker_spec["module"],
            "function": worker_spec["function"],
            "payload_file": str(payload_path),
            "result_file": str(result_path),
            "expected_gpu_uuid": gpu,
            "stage": stage_name,
        }
        if adaptive(gpu):
            job["adaptive_memory"] = True
        write(job_path, job)
        src_root = str(Path(__file__).resolve().parents[3])
        existing_pythonpath = os.environ.get("PYTHONPATH") or ""
        paths = [src_root] + ([existing_pythonpath] if existing_pythonpath else [])
        if worker_spec.get("environment_whitelist"):
            from .device_env import restricted_child_env
            env = restricted_child_env(
                gpu,
                ray_tmpdir=job_dir / "ray-tmp",
                extra={
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONPATH": os.pathsep.join(paths),
                },
            )
        else:
            env = child_env(
                gpu,
                ray_tmpdir=job_dir / "ray-tmp",
                extra={
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                    "PYTHONPATH": os.pathsep.join(paths),
                },
            )
        process = None
        ownership = {}
        try:
            if cancel is not None and cancel.is_set():
                raise Dual4090Error("Refresh cancelled before launch")
            with log_path.open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "self_curate.experiments.ordinary.dual_worker",
                     "--job", str(job_path)],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                    cwd=os.getcwd(), start_new_session=os.name != "nt")
                ownership = {"launcher_pid": int(process.pid),
                             "owned_process_pids": process_group_pids(process),
                             "assigned_gpu_uuid": gpu,
                             "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"]}
                if cancel is None:
                    process.wait()
                else:
                    print(f"[{stage_name}] GPU={gpu} pid={process.pid} log={log_path}", flush=True)
                    offset = 0
                    while process.poll() is None:
                        if cancel.wait(0.5):
                            raise Dual4090Error(f"Sibling {stage_name} worker failed or was interrupted")
                        if stage_name == "nice":
                            try:
                                with log_path.open("rb") as progress:
                                    progress.seek(offset)
                                    for line in progress:
                                        if not line.endswith(b"\n"):
                                            break
                                        offset += len(line)
                                        if line.startswith(b"[NICE] shard="):
                                            print(line.decode("utf-8", "replace").strip(), flush=True)
                            except OSError:
                                pass
        except BaseException:
            if process is not None and process.poll() is None:
                terminate_process_group(process)
            raise
        if process.returncode != 0:
            error_text = ""
            if result_path.is_file():
                try:
                    with result_path.open("rb") as stream:
                        envelope = pickle.load(stream)
                    error_text = envelope.get("error") or envelope.get("traceback") or ""
                except Exception:
                    pass
            summary = " ".join(str(error_text).split())[:500] or "no worker error receipt"
            raise Dual4090Error(
                f"Compute child stage failed on assigned GPU ({stage_name}, "
                f"exit={process.returncode}): {summary} [log={log_path}]",
                stage=stage_name, gpu_uuid=gpu,
                returncode=process.returncode, log=str(log_path),
                error=error_text[:4000])
        if not result_path.is_file():
            raise Dual4090Error("Compute child produced no result artifact",
                                stage=stage_name, log=str(log_path))
        with result_path.open("rb") as stream:
            envelope = pickle.load(stream)
        if envelope.get("status") != "ok":
            raise Dual4090Error("Compute child stage returned error",
                                stage=stage_name, log=str(log_path),
                                error=envelope.get("error"))
        envelope["worker_log"] = str(log_path)
        envelope["worker_dir"] = str(job_dir)
        envelope["child_ownership"] = ownership
        return envelope

    def run_scoring_calibration(self, request):
        """Run accepted-model scoring calibration in an owned compute-card worker."""
        from .framework_scoring_assets import (
            CALIBRATION_RUN_REQUEST_SCHEMA, CALIBRATION_WORKER_SCHEMA,
        )
        if getattr(self, "serial", False) is None:
            raise Dual4090Error("Scoring calibration manager is not initialized")
        if not isinstance(request, dict) or request.get("schema") != CALIBRATION_RUN_REQUEST_SCHEMA:
            raise Dual4090Error("Unsupported scoring calibration run request")
        ref, record = self._resolve(request.get("model_ref"))
        if ref.parameterization != "lora" or not ref.adapter_hash:
            raise Dual4090Error("Scoring calibration requires a LoRA accepted model")
        from self_curate.training.artifacts import checkpoint_fingerprint
        adapter = record.get("adapter")
        if not adapter or not Path(adapter).is_dir() or \
                checkpoint_fingerprint(Path(adapter))[0] != ref.adapter_hash:
            raise Dual4090Error("Registered accepted adapter does not match ModelRef",
                                model_hash=ref.model_hash, adapter=adapter)
        gpu = self.compute_gpu_uuid
        if not isinstance(gpu, str) or not gpu.startswith("GPU-"):
            raise Dual4090DeviceError("Scoring calibration needs one authorized GPU UUID")
        job = dict(request["job"])
        job["expected_gpu_uuid"] = gpu
        job["test_profile"] = bool(request.get("test_profile"))
        job["allow_cpu_test"] = bool(request.get("allow_cpu_test"))
        job["test_device"] = ("cpu" if request.get("requested_device") == "cpu"
                              and job["test_profile"] and job["allow_cpu_test"]
                              else "cuda:0")
        job_dir = self.workers_dir / ("scoring-calibration-" + uuid.uuid4().hex[:8])
        job_dir.mkdir(parents=True, exist_ok=True)
        job_path = job_dir / "job.json"
        result_file = Path(job["result_path"])
        write(job_path, job)
        stage_name = "scoring_calibration"
        spec = {
            "module": __name__, "function": "run_scoring_calibration_managed_worker",
            "payload": {"job_path": str(job_path), "result_file": str(result_file)},
            "environment_whitelist": True,
        }
        with self.stage(stage_name, local_gpu=True, release_after=True,
                        model_ref=ref, worker=spec) as handle:
            envelope = handle.result if isinstance(handle.result, dict) else {}
        child_result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        stage_receipt_path = self.stages_dir / f"{stage_name}.json"
        stage_receipt = read(stage_receipt_path)
        nvml_after = stage_receipt.get("nvml_after") or {}
        compute_after = (nvml_after.get("compute") or {}) if isinstance(nvml_after, dict) else {}
        cleanup_verified = bool(
            stage_receipt.get("release_verified") is True
            and not compute_after.get("error") and "processes" in compute_after
            and not blocking(gpu, compute_after["processes"]))
        if not cleanup_verified:
            raise Dual4090Error("Scoring calibration stage cleanup was not verified",
                                stage_receipt=str(stage_receipt_path))
        actual_visible = (envelope.get("actual_cuda_visible_devices")
                          or child_result.get("actual_cuda_visible_devices"))
        if actual_visible != gpu or envelope.get("expected_gpu_uuid") != gpu:
            raise Dual4090DeviceError("Scoring calibration worker GPU UUID mismatch",
                                      expected=gpu, actual=actual_visible)
        env_keys = child_result.get("environment_keys") or []
        return {
            "worker": {
                "schema": CALIBRATION_WORKER_SCHEMA,
                "gateway": "dual4090_managed_stage",
                "expected_gpu_uuid": envelope.get("expected_gpu_uuid"),
                "authorized_gpu_uuid": gpu,
                "actual_cuda_visible_devices": actual_visible,
                "pid": int(child_result.get("worker_pid") or
                           (envelope.get("child_ownership") or {}).get("launcher_pid") or 0),
                "child_ownership": envelope.get("child_ownership"),
                "environment_keys": list(env_keys),
                "cleanup_verified": cleanup_verified,
                "stage_receipt": str(stage_receipt_path.resolve()),
                "stage_release_verified": bool(stage_receipt.get("release_verified")),
                "worker_log": envelope.get("worker_log"),
                "worker_dir": envelope.get("worker_dir"),
                "job_path": str(job_path.resolve()),
                "worker_entry": "framework_scoring_adam.worker_main",
                "model_hash": ref.model_hash,
                "adapter_hash": ref.adapter_hash,
                "device": child_result.get("device"),
                "result_file": str(result_file.resolve()),
            }
        }

    def _parallel_refresh(self, spec):
        parts = _refresh_parts(spec["payload"])
        if getattr(self, "serial", False):
            results = []
            for part in parts:
                print(f"[serial] refresh shard {len(results)+1}/2 on {self.compute_gpu_uuid}", flush=True)
                item = self._run_worker("refresh", dict(spec, payload=part))
                if item.get("actual_cuda_visible_devices") != self.compute_gpu_uuid:
                    raise Dual4090DeviceError("Serial refresh GPU mismatch")
                results.append(item)
            notes = [{k:v for k,v in r.items() if k != "result"} for r in results]
        else:
            results, notes = self._paired_workers("refresh", spec, parts)
        merged = _merge_refresh(spec["payload"], parts, [r["result"] for r in results])
        return {"result": merged, "refresh_workers": notes,
                "child_ownership": [r["child_ownership"] for r in results],
                "worker_log": [r["worker_log"] for r in results]}

    def _paired_workers(self, stage, spec, parts):
        if self.role_gpu_uuid == self.compute_gpu_uuid:
            raise Dual4090DeviceError("Concurrent workers require distinct devices")
        from concurrent.futures import ThreadPoolExecutor, as_completed
        cancel = threading.Event()
        results = [None, None]
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                jobs = {pool.submit(self._run_worker, stage, dict(spec, payload=part),
                                    refresh_gpu=gpu, cancel=cancel): i
                        for i, (part, gpu) in enumerate(zip(
                            parts, (self.role_gpu_uuid, self.compute_gpu_uuid)))}
                for job in as_completed(jobs):
                    results[jobs[job]] = job.result()
            finally:
                cancel.set()
        notes = []
        for result, gpu in zip(results, (self.role_gpu_uuid, self.compute_gpu_uuid)):
            if result.get("actual_cuda_visible_devices") != gpu:
                raise Dual4090DeviceError(f"{stage} worker GPU mismatch")
            notes.append({k: v for k, v in result.items() if k != "result"})
        return results, notes

    def _parallel_nice(self, spec):
        parts = [dict(spec["payload"], nice_shard=i) for i in range(2)]
        results, notes = self._paired_workers("nice", spec, parts)
        receipts = [r["result"] for r in results]
        merged = self._run_worker("nice", dict(spec, payload=dict(
            spec["payload"], nice_shards=receipts)))
        merged["nice_workers"] = notes
        return merged

    def _write_failure(self, stage, exc, before, sampling, extra=None):
        details = getattr(exc, "details", {}) if isinstance(exc, Lab24Error) else {}
        observed = details.get("diagnostics") or self._both_snapshots()
        body = {
            "schema": "framework-lora-dual4090-stage-failure-v1",
            "time_utc": _now(), "failure_stage": details.get("failure_stage", stage),
            "stage": stage, "error_type": type(exc).__name__, "error": str(exc),
            "details": details,
            "gpu_uuids": {"role": self.role_gpu_uuid, "compute": self.compute_gpu_uuid},
            "nvml_before": before,
            "sampling": sampling,
            "diagnostics": observed,
            "cpu_memory": cpu_memory_snapshot(),
            "state_path": str((self.output / "v3-state.json").resolve())
            if (self.output / "v3-state.json").is_file() else None,
            "capacity_retry": str(self._capacity_retry_path.resolve())
            if self._capacity_retry_path.is_file() else None,
            "required_adjustment": details.get("required_adjustment") or (
                "Keep max_num_seqs=1 and max_model_len=32768; release only owned services; "
                "do not change protocol/data/scoring or auto-restart."),
        }
        if extra:
            body.update(extra)
        write(self.stages_dir / f"{stage}.failure.json", body)
        self._event("stage_failed", stage=stage, failure_stage=body["failure_stage"],
                    error_type=type(exc).__name__, error=str(exc),
                    required_adjustment=body["required_adjustment"])
        return body

    @contextmanager
    def stage(self, name, *, uses_role_service=False, uses_compute_service=False,
              local_gpu=False, backend_direct=False, model_ref=None,
              model_dict=None, release_after=False, worker=None):
        """Run exactly one serial stage with both-card NVML/release evidence."""
        with self._lock:
            if self._active_stage is not None:
                raise Dual4090Error("dual4090 serial stage overlap refused",
                                    active=self._active_stage, requested=name)
            self._active_stage = name
        before = self._both_snapshots()
        sampler = (_DualNvmlSampler(self.nvml_module, self.role_gpu_uuid,
                                    self.compute_gpu_uuid,
                                    max(0.05, self.telemetry_interval))
                   if self.nvml_module is not False else None)
        started = time.monotonic()
        if sampler is not None:
            sampler.start()
        self._event("stage_start", stage=name,
                    uses_role_service=uses_role_service,
                    uses_compute_service=uses_compute_service,
                    local_gpu=local_gpu, backend_direct=backend_direct,
                    model_ref=hash_only_ref(model_ref))
        handle = SimpleNamespace(result=None, stage=name)
        parallel = bool(name == "refresh" and worker and worker.get("parallel_refresh"))
        paired_nice = bool(name == "nice" and worker and worker.get("parallel_nice"))
        paired = parallel or paired_nice or (name == "train" and _use_pair("TRAIN"))
        error = None
        try:
            if self.serial and not uses_role_service:
                self.role_service.stop("before:serial_" + name)
            if paired:
                self.role_service.stop("before:parallel_" + name)
                if self.nvml_module is not False:
                    remaining = self._gpu_processes(self.role_gpu_uuid)
                    if remaining:
                        raise Dual4090ResourceError(
                            "Role card busy before parallel " + name, failure_stage=name,
                            gpu_uuid=self.role_gpu_uuid, processes=remaining)
            if uses_role_service:
                if model_ref is None:
                    raise Dual4090Error("ROLE stage needs model_ref")
                # Algorithm stages are serial; compute service is never left
                # resident while a role stage is executing.
                if getattr(self.compute_service_backend, "processes", None) or \
                        getattr(self.compute_service_backend, "serving", None) is not None:
                    self.compute_service.stop("before:" + name)
                self.role_service.ensure(model_ref, reason=name)
            if uses_compute_service:
                if model_ref is None:
                    raise Dual4090Error("COMPUTE service stage needs model_ref")
                # Role service may remain resident on the role card; compute
                # service is separate and adapter-verified.
                self.compute_service.ensure(model_ref, reason=name)
            if local_gpu or backend_direct:
                if getattr(self.compute_service_backend, "processes", None) or \
                        getattr(self.compute_service_backend, "serving", None) is not None:
                    self.compute_service.stop("before:" + name)
                if self.nvml_module is not False:
                    if self.serial and adaptive(self.compute_gpu_uuid):
                        _wait_adaptive_capacity(self.compute_gpu_uuid, self.nvml_module, name)
                    foreign = self._gpu_processes(self.compute_gpu_uuid)
                    if foreign:
                        raise Dual4090ResourceError(
                            "Compute card has processes before serial local stage",
                            failure_stage=name, gpu_uuid=self.compute_gpu_uuid,
                            processes=foreign,
                            required_adjustment="Only owned role service may remain; compute card must be free before local compute stage")
            if backend_direct:
                from self_curate.training.artifacts import checkpoint_fingerprint
                model_dict = model_dict or {}
                adapter = model_dict.get("adapter")
                if not adapter or not Path(adapter).is_dir():
                    raise Dual4090Error("Benchmark model lacks a verified adapter path",
                                        stage=name, adapter=adapter)
                fp = checkpoint_fingerprint(Path(adapter))[0]
                ref_for_eval, record_for_eval = self._resolve(model_ref)
                if (not record_for_eval.get("adapter")
                        or symlink_safe_path(record_for_eval["adapter"]) != symlink_safe_path(adapter)
                        or record_for_eval.get("adapter_fingerprint") != fp):
                    raise Dual4090Error(
                        "Compute benchmark adapter does not match registered evaluated model",
                        stage=name, adapter=adapter,
                        record_adapter=record_for_eval.get("adapter"),
                        record_fingerprint=record_for_eval.get("adapter_fingerprint"),
                        actual_fingerprint=fp)
                model_adapter_hash = model_dict.get("adapter_hash")
                if model_adapter_hash and str(model_adapter_hash) != str(ref_for_eval.adapter_hash):
                    raise Dual4090Error(
                        "Benchmark model adapter_hash differs from evaluated ModelRef",
                        stage=name, expected=ref_for_eval.adapter_hash,
                        actual=model_adapter_hash)
                self.backend.port_base = self.compute_port
            if worker is not None:
                handle.result = (self._parallel_refresh(worker) if parallel or worker.get("serial_shards")
                                 else self._parallel_nice(worker) if paired_nice
                                 else self._run_worker(name, worker))
            if sampler is not None:
                try:
                    sampler.sample()
                except Exception:
                    pass
            yield handle
        except Exception as exc:
            error = exc
            raise
        finally:
            try:
                if sampler is not None:
                    try:
                        sampler.sample()
                    except Exception:
                        pass
                release_error = None
                if release_after:
                    try:
                        checked = None
                        if uses_compute_service or local_gpu or backend_direct:
                            checked = self.compute_service.stop("after:" + name)
                        if self.nvml_module is not False:
                            if paired:
                                self._wait_release(self.role_gpu_uuid, "after:parallel_" + name)
                            if checked is None:
                                self._wait_release(self.compute_gpu_uuid, "after:" + name)
                    except Exception as stop_exc:
                        release_error = stop_exc
                        self._event("release_after_stage_error", stage=name,
                                    error=str(stop_exc))
                if release_after:
                    gc.collect()
                peaks = sampler.stop() if sampler is not None else None
                if error is not None or release_error is not None:
                    self._write_failure(name, error or release_error, before, peaks, extra={
                        "release_error": str(release_error) if release_error else None,
                        "worker": (getattr(handle, "result", None) or {}).get("worker_dir")
                        if isinstance(getattr(handle, "result", None), dict) else None})
                if release_error is not None and error is None:
                    raise release_error
                worker_peaks = {}
                if isinstance(getattr(handle, "result", None), dict):
                    for key in ("torch_peak_allocated_bytes", "torch_peak_reserved_bytes",
                                "torch_allocated_bytes", "torch_reserved_bytes",
                                "torch_cuda_available", "cpu_memory"):
                        if key in handle.result:
                            worker_peaks[key] = handle.result[key]
                after = self._both_snapshots()
                body = {
                    "schema": "framework-lora-dual4090-stage-v1",
                    "stage": name, "time_utc": _now(),
                    "paired_compute": paired,
                    "started_unix": started,
                    "wall_seconds": time.monotonic() - started,
                    "role_gpu_uuid": self.role_gpu_uuid,
                    "compute_gpu_uuid": self.compute_gpu_uuid,
                    "monitored_gpu_uuids": list(self.physical_cards.values()),
                    "serial": self.serial,
                    "uses_role_service": bool(uses_role_service),
                    "uses_compute_service": bool(uses_compute_service),
                    "local_gpu": bool(local_gpu or backend_direct),
                    "release_after": bool(release_after),
                    "model_ref": hash_only_ref(model_ref),
                    "nvml_before": before,
                    "sampling": peaks,
                    "nvml_after": after,
                    "worker_peaks": worker_peaks,
                    "torch_peaks": {
                        "allocated_peak_bytes": worker_peaks.get("torch_peak_allocated_bytes"),
                        "reserved_peak_bytes": worker_peaks.get("torch_peak_reserved_bytes"),
                        "note": ("Child torch allocator peaks when the stage was a Torch child; "
                                 "for vLLM services NVML used memory is never equated to torch allocated bytes.")
                    },
                    "cpu_memory": cpu_memory_snapshot(),
                    "release_verified": bool(release_after and release_error is None),
                    "released_services_only_owned": True,
                    "role_service_running": bool(getattr(self.role_service_backend, "processes", None)),
                    "compute_service_running": bool(getattr(self.compute_service_backend, "processes", None)),
                    "role_service_pids": [int(getattr(p, "pid", 0) or 0)
                                          for p in (getattr(self.role_service_backend, "processes", []) or [])],
                    "compute_service_pids": [int(getattr(p, "pid", 0) or 0)
                                             for p in (getattr(self.compute_service_backend, "processes", []) or [])],
                    "low_memory": self.low_memory,
                }
                if worker is not None and isinstance(handle.result, dict):
                    body["worker_log"] = handle.result.get("worker_log")
                    if parallel or worker.get("serial_shards"):
                        body["refresh_workers"] = handle.result["refresh_workers"]
                    if paired_nice:
                        body["nice_workers"] = handle.result["nice_workers"]
                    body["worker_dir"] = handle.result.get("worker_dir")
                    body["child_ownership"] = handle.result.get("child_ownership")
                    body["process_gpu_mapping"] = {
                        "role": {
                            "gpu_uuid": self.role_gpu_uuid,
                            "observed_pids": (peaks or {}).get("role", {}).get("observed_pids", []),
                        },
                        "compute": {
                            "gpu_uuid": self.compute_gpu_uuid,
                            "observed_pids": (peaks or {}).get("compute", {}).get("observed_pids", []),
                        },
                        "note": "Actual NVML processes observed only on the task's two cards; "
                                "worker launch pid/process group recorded in child_ownership.",
                    }
                write(self.stages_dir / f"{name}.json", body)
                self._event("stage_end", stage=name,
                            wall_seconds=body["wall_seconds"],
                            release_verified=body["release_verified"],
                            role_service_running=body["role_service_running"],
                            compute_service_running=body["compute_service_running"])
            finally:
                self._active_stage = None

    def close(self):
        if self._closed:
            return None
        self._closed = True
        errors = []
        for service in (self.compute_service, self.role_service):
            # An idle sibling shares the active service's UUID. Checking for an
            # empty GPU before stopping the owner would time out on our own PID.
            if (self.serial and not service._owned and not service._pids()
                    and getattr(service.backend, "serving", None) is None
                    and not getattr(service.backend, "processes", None)
                    and any(s._owned for s in (self.compute_service, self.role_service))):
                continue
            try:
                service.stop("manager_close")
            except Exception as exc:
                errors.append((service.label, type(exc).__name__ + ": " + str(exc)))
        ended = time.time()
        per_card = {}
        try:
            for label, uuid_value in self.physical_cards.items():
                start = self._lease_started_at.get(label, ended)
                seconds = max(0.0, ended - start)
                per_card[label] = {
                    "gpu_uuid": uuid_value,
                    "lease_started_epoch": start,
                    "lease_ended_epoch": ended,
                    "resident_seconds": seconds,
                    "gpu_hours": seconds / 3600.0,
                }
            total_hours = sum(item["gpu_hours"] for item in per_card.values())
            cost = {
                "schema": "framework-lora-dual4090-cost-v1",
                "time_utc": _now(),
                "profile": PROFILE,
                "cards": per_card,
                "gpu_count": len(self.physical_cards),
                "gpu_hours": total_hours,
                "monetary_cost": None,
                "monetary_cost_status": "missing",
                "basis": ("Sum of each physical card's actual lease/residency seconds; "
                          "each card counted once. Training/evaluation child cost receipts "
                          "are component evidence and are not added again here."),
                "wall_seconds_scope": "coordinator wall time is not multiplied to derive gpu_hours",
            }
            write(self.root / "gpu-cost.json", cost)
            if self._lease_stack is not None:
                for item in per_card.values():
                    item["lease_released"] = True
                write(self.root / "lease-receipt.json", {
                    "schema": "framework-lora-dual4090-lease-v1",
                    "time_utc": _now(), "active": False,
                    "leases": per_card,
                })
        except Exception as exc:
            errors.append(("cost", type(exc).__name__ + ": " + str(exc)))
        if self._lease_stack is not None:
            try:
                self._lease_stack.close()
            except Exception as exc:
                errors.append(("lease_release", type(exc).__name__ + ": " + str(exc)))
            self._lease_stack = None
        if self._cuda_env_changed:
            if self._previous_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = self._previous_cuda_visible
            self._cuda_env_changed = False
        if errors:
            raise Dual4090Error("Dual4090 close/release reported errors", errors=errors)
        return None


def hash_only_ref(value):
    if value is None:
        return None
    if hasattr(value, "model_hash"):
        return value.model_hash
    if isinstance(value, dict):
        if value.get("model_ref") and isinstance(value["model_ref"], dict):
            return value["model_ref"].get("model_hash") or value["model_ref"].get("adapter_hash")
        return value.get("model_hash") or value.get("identity")
    return str(value)


def _use_pair(stage):
    key = f"DUAL4090_{stage}_GPUS"
    mode = os.environ.get(key, "1")
    if mode not in ("1", "2"):
        raise Dual4090Error(f"{key} must be 1 or 2")
    return mode == "2"


def _refresh_parts(payload):
    """Balance token work without reordering records within either shard."""
    groups = [[], []]
    loads = [0, 0]
    excluded = set(payload["excluded_ids"])
    for r in payload["records"]:
        i = int((loads[1], len(groups[1])) < (loads[0], len(groups[0])))
        groups[i].append(r)
        if r.data_id not in excluded:
            loads[i] += r.stats.context_tokens
    parts = []
    for i, group in enumerate(groups):
        ids = {r.data_id for r in group}
        previous = payload.get("last_versions") or {}
        parts.append(dict(payload, records=tuple(group),
                          last_versions={k: v for k, v in previous.items() if k in ids},
                          last_refreshed=[k for k in payload["last_refreshed"] if k in ids],
                          output=str(Path(payload["output"]) / f"shard-{i}")))
    return parts


class _JoinedRefresh:
    """Keep both original plans and ledgers. Expose one ordered selection view."""
    status = "completed"

    def __init__(self, shards, records):
        self.shards = shards
        self.records = records

    def focused_context(self, template):
        from dataclasses import replace
        from self_curate.data import MetricView
        first = next((s for s in self.shards if s.plan.eligible_ids), None)
        if first is None:
            raise Dual4090Error("No eligible records across refresh shards")
        ctx = first.focused_context(template)
        eligible = {i for s in self.shards for i in s.plan.eligible_ids}
        return replace(ctx, view=MetricView(tuple(r for r in self.records if r.data_id in eligible)))


def _merge_refresh(payload, parts, results):
    from .framework_adapters import _RefreshView
    rows, versions, refreshed, shards = {}, {}, [], []
    excluded = set(payload["excluded_ids"])
    for part, result in zip(parts, results, strict=True):
        shard = result["view"].result
        req = shard.plan.request
        if (shard.status != "completed" or req["model_ref"] != payload["model_ref"]
                or req["outer_round"] != payload["round_index"]
                or req["branch_id"] != payload["branch_id"]):
            raise Dual4090Error("Refresh shard identity or status mismatch")
        if shards:
            first = shards[0].plan.request
            if any(first[k] != req[k] for k in ("specs", "computation_hash", "focus",
                                                 "history_hash", "backend", "known_skills")):
                raise Dual4090Error("Inconsistent refresh shard protocols")
        expected = tuple(r.data_id for r in part["records"] if r.data_id not in excluded)
        if (tuple(r.data_id for r in shard.records) != expected or
                set(result["last_versions"]) != {r.data_id for r in part["records"]}):
            raise Dual4090Error("Refresh shard coverage mismatch")
        active = iter(shard.records)
        for old, new in zip(part["records"], result["records"], strict=True):
            if (old.data_id != new.data_id or old.content_hash != new.content_hash
                    or new != (old if old.data_id in excluded else next(active))
                    or new.data_id in rows):
                raise Dual4090Error("Duplicate or mismatched refresh row")
            rows[new.data_id] = new
        versions.update(result["last_versions"])
        refreshed.extend(expected)
        shards.append(shard)
    ordered = tuple(rows[r.data_id] for r in payload["records"])
    versions = {r.data_id: versions[r.data_id] for r in ordered}
    view = _RefreshView(_JoinedRefresh(tuple(shards), ordered), records=ordered,
                        metric_versions=versions, metrics_source="refreshed", refreshed=refreshed)
    return dict(view=view, records=ordered, last_versions=versions, last_refreshed=view.refreshed)


class _DualRefreshProxy:
    """Refresh adapter whose model work runs in a compute-card child process."""

    def __init__(self, manager, original=None):
        self._manager = manager
        self._original = original
        self.skills = tuple(getattr(original, "skills", manager.bundle.get("skill_catalog") or ()))
        self.branch_id = getattr(original, "branch_id", "framework")
        self.feedback_id = getattr(original, "feedback_id", "v3-round-policy")
        self.records = tuple(getattr(original, "records", ()) or ())
        self._last_versions = getattr(original, "_last_versions", None)
        self.last_refreshed = tuple(getattr(original, "last_refreshed", ()) or ())
        history = getattr(original, "history", None)
        self._history_dict = history.to_dict() if hasattr(history, "to_dict") else None

    def __getattr__(self, name):
        return getattr(self._original, name)

    def _history_payload(self):
        if self._history_dict is not None:
            return self._history_dict
        return None

    def __call__(self, *, model_ref, round_index, focus, excluded_ids):
        if getattr(self._original, "skip_refresh", False):
            return self._original(model_ref=model_ref, round_index=round_index,
                                  focus=focus, excluded_ids=excluded_ids)
        ref = _as_model_ref(model_ref)
        payload = {
            "bundle": self._manager.bundle,
            "records": self.records,
            "skills": self.skills,
            "history": self._history_payload(),
            "branch_id": self.branch_id,
            "feedback_id": self.feedback_id,
            "last_versions": self._last_versions,
            "last_refreshed": self.last_refreshed,
            "model_ref": ref.to_dict(),
            "round_index": int(round_index),
            "focus": list(focus) if isinstance(focus, (list, tuple)) else focus,
            "excluded_ids": list(excluded_ids),
            "output": str(self._manager.output / "refresh"),
            "base_path": self._manager._base_path_for_refresh(),
            "adapter_records": list(self._manager._registered.values()),
        }
        spec = {
            "module": __name__, "function": "run_refresh_worker",
            "payload": payload,
        }
        # Never multiply an explicit whole-pool cap by dispatching it twice.
        bundle = self._manager.bundle
        mode = os.environ.get("DUAL4090_REFRESH_GPUS", "1")
        if mode not in ("1", "2"):
            raise Dual4090Error("DUAL4090_REFRESH_GPUS must be 1 or 2")
        excluded = set(payload["excluded_ids"])
        serial_shards = (self._manager.serial and round_index == 1
                         and bool(os.environ.get("DUAL4090_RETRY_SHORT_OPERATION")))
        if (mode == "2" or serial_shards) and sum(r.data_id not in excluded for r in self.records) >= 2:
            if bundle.get("refresh_module") not in (
                    None, "self_curate.experiments.ordinary.framework_production_site"
            ) or any(k in bundle for k in (
                    "max_refresh_records", "max_refresh_context_tokens")):
                raise Dual4090Error("Custom refresh or explicit shared cap requires single GPU refresh")
            spec["serial_shards" if serial_shards else "parallel_refresh"] = True
        with self._manager.stage("refresh", local_gpu=True, release_after=True,
                                 model_ref=ref,
                                 worker=spec) as handle:
            result = handle.result.get("result") if isinstance(handle.result, dict) else None
        if not isinstance(result, dict) or "view" not in result:
            raise Dual4090Error("Refresh child returned invalid result")
        self.records = tuple(result.get("records") or ())
        self._last_versions = result.get("last_versions")
        self.last_refreshed = tuple(result.get("last_refreshed") or ())
        return result["view"]


class _DualNiceProxy:
    """NICE evaluator built/called only in a compute-card child process."""

    def __init__(self, manager, *, output):
        self._manager = manager
        self._output = str(output)
        self.synthetic = False

    def register_adapter_record(self, record):
        # The manager registry is the single source passed to child processes;
        # runtime registration already goes through manager.register_model.
        if isinstance(record, dict) and record.get("adapter"):
            try:
                self._manager.register_model(record)
            except Exception:
                pass
        return record

    def __call__(self, **kwargs):
        model_ref_value = kwargs.get("model_ref")
        ref = _as_model_ref(model_ref_value)
        kwargs = dict(kwargs)
        kwargs["model_ref"] = ref.to_dict()
        payload = {
            "bundle": self._manager.bundle,
            "output": self._output,
            "kwargs": kwargs,
            "adapter_records": list(self._manager._registered.values()),
        }
        spec = {
            "module": __name__, "function": "run_nice_worker",
            "payload": payload, "parallel_nice": _use_pair("NICE"),
        }
        with self._manager.stage("nice", local_gpu=True, release_after=True,
                                 model_ref=ref, worker=spec) as handle:
            result = handle.result.get("result") if isinstance(handle.result, dict) else None
        if not isinstance(result, dict):
            raise Dual4090Error("NICE child returned invalid report")
        return result


class _DualDevProxy:
    """Routes dev evaluation to the compute-card service with explicit endpoint."""

    synthetic = False

    def __init__(self, manager, inner):
        self._manager = manager
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _run(self, kwargs):
        model_ref_value = kwargs.get("model_ref")
        ref = _as_model_ref(model_ref_value)
        old_endpoint = self._inner.endpoint if hasattr(self._inner, "endpoint") else None
        old_model_id = self._inner.model_id if hasattr(self._inner, "model_id") else None
        had_endpoint = hasattr(self._inner, "endpoint")
        had_model_id = hasattr(self._inner, "model_id")
        old_env_endpoint = os.environ.get("FRAMEWORK_DEV_ENDPOINT")
        old_env_model = os.environ.get("FRAMEWORK_DEV_MODEL_ID")
        with self._manager.stage("dev", uses_compute_service=True, model_ref=ref,
                                 release_after=True):
            if hasattr(self._inner, "endpoint"):
                self._inner.endpoint = self._manager.compute_endpoint
            if hasattr(self._inner, "model_id"):
                self._inner.model_id = self._manager.model_id
            os.environ["FRAMEWORK_DEV_ENDPOINT"] = self._manager.compute_endpoint
            os.environ["FRAMEWORK_DEV_MODEL_ID"] = self._manager.model_id
            try:
                if hasattr(self._inner, "evaluate"):
                    return self._inner.evaluate(**kwargs)
                return self._inner(**kwargs)
            finally:
                if had_endpoint:
                    self._inner.endpoint = old_endpoint
                elif hasattr(self._inner, "endpoint"):
                    delattr(self._inner, "endpoint")
                if had_model_id:
                    self._inner.model_id = old_model_id
                elif hasattr(self._inner, "model_id"):
                    delattr(self._inner, "model_id")
                if old_env_endpoint is None:
                    os.environ.pop("FRAMEWORK_DEV_ENDPOINT", None)
                else:
                    os.environ["FRAMEWORK_DEV_ENDPOINT"] = old_env_endpoint
                if old_env_model is None:
                    os.environ.pop("FRAMEWORK_DEV_MODEL_ID", None)
                else:
                    os.environ["FRAMEWORK_DEV_MODEL_ID"] = old_env_model

    def evaluate(self, **kwargs):
        return self._run(kwargs)

    def __call__(self, **kwargs):
        return self._run(kwargs)


class _DualTrainerProxy:
    synthetic = False

    def __init__(self, manager, inner):
        self._manager = manager
        if getattr(manager, "serial", False) and hasattr(inner, "config"):
            inner = copy.copy(inner)
            inner.config = manager.serial_config(inner.config)
        elif _use_pair("TRAIN"):
            inner = copy.copy(inner)
            cfg = copy.deepcopy(inner.config)
            t = cfg["training"]
            if (t.get("parameterization"), t.get("world_size"), t.get("micro_batch_size"),
                    t.get("gradient_accumulation_steps"), t.get("global_batch_size")) != (
                    "lora", 1, 1, 32, 32):
                raise Dual4090Error("Dual LoRA requires the frozen 1x1x32 profile")
            t.update(world_size=2, gradient_accumulation_steps=16,
                     dual4090_ddp=True)
            t["lora"] = dict(t["lora"], world_size=2, gradient_accumulation_steps=16)
            cfg["hardware"] = dict(cfg["hardware"], role_gpu_uuid=manager.role_gpu_uuid,
                                   compute_gpu_uuid=manager.compute_gpu_uuid)
            inner.config = cfg
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, **kwargs):
        model_ref = kwargs.get("model_ref")
        nested = model_ref.get("model_ref", model_ref) if isinstance(model_ref, dict) else model_ref
        ref = _as_model_ref(nested) if isinstance(nested, dict) and (
            nested.get("base_model_id") or nested.get("schema_version")) else None
        stage_model_ref = ref or self._manager.initial_ref
        with self._manager.stage("train", local_gpu=True, release_after=True,
                                 model_ref=stage_model_ref):
            original_config = getattr(self._inner, "config", None)
            if self._manager.serial and original_config is not None:
                from .training_device_identity import pin_training_config
                origin_gpu = self._manager.config["hardware"]["role_gpu_uuid"]
                self._inner.config = pin_training_config(
                    original_config, run=kwargs['output'],
                    round_index=kwargs['round_index'], origin_gpu=origin_gpu)
            try:
                result = self._inner(**kwargs)
            finally:
                if original_config is not None:
                    self._inner.config = original_config
            self._manager.register_model(result)
            return result


class _DualRoleClientProxy:
    def __init__(self, manager, inner, model_ref):
        self._inner = inner
        self._manager = manager
        self._model_ref = model_ref
        self.endpoint = manager.endpoint
        self.model_id = manager.model_id
        if hasattr(inner, "endpoint"):
            inner.endpoint = manager.endpoint
        if hasattr(inner, "model_id"):
            inner.model_id = manager.model_id
        if hasattr(inner, "identity_check"):
            inner.identity_check = manager.role_identity_check
        self.identity_check = manager.role_identity_check

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in ("_inner", "_manager", "_model_ref", "endpoint", "model_id",
                    "identity_check"):
            object.__setattr__(self, name, value)
        elif name in ("token_account", "tool_budget", "max_tokens", "max_steps",
                      "guided_forms", "form_preview", "request_extra_body"):
            # Production attaches per-stage accounts after wrapping this client.
            # Reads and writes must reach the same underlying model client.
            setattr(self._inner, name, value)
        else:
            object.__setattr__(self, name, value)

    def generate_json(self, **kwargs):
        role = str(kwargs.get("role", "unknown"))
        work = (kwargs.get("payload") or {}).get("work") or {}
        stage = work.get("task_card_id") or work.get("task")
        # ReplayClient has already checked the original request key. Change only
        # the live transport deadline, never persisted work or dispatch counts.
        base = kwargs.get("timeout_seconds")
        if base == 30 and (role == "leval" or (role == "lopt" and stage == "inner_revision")):
            kwargs["timeout_seconds"] = 300 if stage in ("leval_trace", "inner_revision") else 180
        with self._manager.stage("role_" + role, uses_role_service=True,
                                 model_ref=self._model_ref):
            with self._manager.role_service.request_session():
                account = getattr(self._inner, "token_account", None)
                saved = None
                started = time.monotonic()
                try:
                    if account is not None and adaptive(self._manager.role_gpu_uuid):
                        saved = account.limit
                        account.limit = min(saved, self._manager.role_service.effective["max_model_len"])
                    return self._inner.generate_json(**kwargs)
                except Exception as exc:
                    if "timed out" in str(exc).lower() or "deadline exhausted" in str(exc).lower():
                        print(f"[role timeout] role={role} stage={stage} "
                              f"elapsed={time.monotonic()-started:.1f}s "
                              f"deadline={kwargs.get('timeout_seconds')}s "
                              f"model={str(getattr(self._model_ref, 'model_hash', 'unknown'))[:12]}",
                              flush=True)
                    raise
                finally:
                    if saved is not None:
                        account.limit = saved


class _DualComputeBackendProxy:
    """Expose the original backend but route benchmark/eval stages explicitly."""

    def __init__(self, manager, original):
        self._manager = manager
        self._original = original

    def __getattr__(self, name):
        return getattr(self._original, name)

    def serve(self, model, config, output):
        if self._manager._active_stage is None:
            raise Dual4090Error("Direct backend.serve is outside a dual4090 owned stage",
                                gpu_uuid=self._manager.compute_gpu_uuid)
        return self._original.serve(model, self._serve_config(config), output)

    def _serve_config(self, config):
        cfg = self._manager.serial_config(config)
        if adaptive(self._manager.compute_gpu_uuid):
            service = self._manager.compute_service
            service._adapt_memory()
            ev = dict(cfg["evaluation"])
            for key in ("gpu_memory_utilization", "max_num_batched_tokens", "max_model_len"):
                ev[key] = min(ev.get(key, service.effective[key]), service.effective[key])
            cfg = dict(cfg, evaluation=ev)
        return cfg

    def train(self, *args, **kwargs):
        if self._manager.serial:
            if len(args) >= 2:
                args = (args[0], self._manager.serial_config(args[1]), *args[2:])
            else:
                kwargs["config"] = self._manager.serial_config(kwargs["config"])
        if self._manager._active_stage is not None:
            return self._original.train(*args, **kwargs)
        with self._manager.stage("train", local_gpu=True, release_after=True,
                                 model_ref=self._manager.initial_ref):
            return self._original.train(*args, **kwargs)

    def evaluate(self, job, config, model, benchmark, output, *, resume):
        model_ref_dict = None
        if isinstance(model, dict) and isinstance(model.get("model_ref"), dict):
            model_ref_dict = model["model_ref"]
        adapter = model.get("adapter") if isinstance(model, dict) else None
        if not adapter or not Path(adapter).is_dir():
            raise Dual4090Error("Dual benchmark evaluation requires a LoRA adapter",
                                benchmark=benchmark)
        from self_curate.training.artifacts import checkpoint_fingerprint
        adapter_fp = checkpoint_fingerprint(Path(adapter))[0]
        if model_ref_dict is not None and model_ref_dict.get("base_model_id") and \
                model_ref_dict.get("schema_version"):
            ref = _as_model_ref(model_ref_dict)
        else:
            adapter_hash = (model.get("adapter_hash") if isinstance(model, dict) else None) or adapter_fp
            from self_curate.contracts import ModelRef
            ref = ModelRef(
                base_model_id=self._manager.initial_ref.base_model_id,
                revision=self._manager.initial_ref.revision,
                weights_hash=(
                    (model.get("base_identity") or model.get("weights_hash"))
                    if isinstance(model, dict) else None
                ) or self._manager.initial_ref.weights_hash,
                tokenizer=self._manager.initial_ref.tokenizer,
                parameterization="lora",
                adapter_hash=adapter_hash,
            )
        base_path = (((model.get("base_path") if isinstance(model, dict) else None)
                      or str(getattr(self._manager.store, "base_path", "") or "")) or None)
        if not base_path:
            existing = (self._manager._registered.get(str(ref.model_hash))
                        or self._manager._registered.get(str(ref.adapter_hash)))
            base_path = existing.get("base_path") if existing else None
        existing = (self._manager._registered.get(str(ref.model_hash))
                    or self._manager._registered.get(str(ref.adapter_hash)))
        if existing is None or symlink_safe_path(existing.get("adapter")) != symlink_safe_path(adapter):
            self._manager._store_record({
                "identity": ref.model_hash, "base_identity": ref.weights_hash,
                "base_path": base_path, "adapter": adapter,
                "adapter_hash": ref.adapter_hash, "adapter_fingerprint": adapter_fp,
                "parameterization": "lora", "model_ref": ref.to_dict(),
            }, [ref.model_hash, ref.adapter_hash, str(model.get("identity") or ""),
                str(model.get("model_hash") or "")])
        with self._manager.stage("benchmark_" + str(benchmark), backend_direct=True,
                                 model_ref=ref, model_dict=model,
                                 release_after=True):
            cfg = self._serve_config(config)
            return self._original.evaluate(job, cfg, model, benchmark, output,
                                           resume=resume)


# ---- Worker functions (executed in a fresh compute-card child process) ----

def _register_adapter_records(store, records, bundle):
    seen = set()
    for item in records or ():
        if not isinstance(item, dict) or not item.get("adapter"):
            continue
        adapter = item["adapter"]
        if adapter in seen:
            continue
        seen.add(adapter)
        try:
            if hasattr(store, "register_reference"):
                store.register_reference(item)
            elif hasattr(store, "register"):
                store.register(item.get("identity") or item.get("model_hash"), adapter)
        except Exception:
            continue


def run_refresh_worker(payload):
    """Run the default/existing refresh adapter in a compute-card child."""
    from self_curate.contracts.parsing import model_ref as parse_model_ref
    from self_curate.data.outer_usage import parse_outer_exposures
    from self_curate.experiments.ordinary import framework_production_site as fps
    bundle = payload["bundle"]
    records = tuple(payload["records"])
    output = Path(payload["output"])
    module_spec = bundle.get("refresh_module") or (
        "self_curate.experiments.ordinary.framework_production_site")
    module = _get_module(module_spec)
    if not hasattr(module, "build_refresh"):
        raise Dual4090Error("Refresh module lacks build_refresh", module=module_spec)
    store = None
    try:
        store_bundle = dict(bundle)
        base_path = payload.get("base_path")
        if base_path and Path(base_path).is_dir():
            store_bundle["model_path"] = base_path
        store, _ = fps._store(store_bundle, output)
        _register_adapter_records(store, payload.get("adapter_records") or (), bundle)
    except Exception:
        store = None
    try:
        adapter = module.build_refresh(bundle=bundle, records=records,
                                       output=output, store=store)
    except TypeError:
        adapter = module.build_refresh(bundle=bundle, records=records, output=output)
    adapter.records = records
    adapter.reuse_matching_refresh = True
    adapter.reuse_first_refresh = bool(os.environ.get("DUAL4090_RETRY_SHORT_OPERATION"))
    adapter.skills = tuple(payload.get("skills") or ())
    adapter.branch_id = payload.get("branch_id", "framework")
    adapter.feedback_id = payload.get("feedback_id", "v3-round-policy")
    adapter._last_versions = payload.get("last_versions")
    adapter.last_refreshed = tuple(payload.get("last_refreshed") or ())
    if payload.get("history") is not None and hasattr(adapter, "history"):
        adapter.history = parse_outer_exposures(payload["history"])
    ref = parse_model_ref(payload["model_ref"])
    view = adapter(model_ref=ref, round_index=int(payload["round_index"]),
                   focus=payload.get("focus"), excluded_ids=payload.get("excluded_ids") or ())
    return {
        "view": view,
        "records": tuple(getattr(adapter, "records", ()) or ()),
        "last_versions": getattr(adapter, "_last_versions", None),
        "last_refreshed": tuple(getattr(adapter, "last_refreshed", ()) or ()),
    }


def run_scoring_calibration_managed_worker(payload):
    """Dual compute-card child entry using the existing calibration worker."""
    from .framework_scoring_adam import run_calibration_job_worker
    return run_calibration_job_worker(payload)


def run_nice_worker(payload):
    """Build and call the real NICE evaluator only in a compute-card child."""
    from self_curate.experiments.ordinary import framework_production_site as fps
    bundle = payload["bundle"]
    evaluator = fps.build_nice_evaluator(bundle=bundle, output=Path(payload["output"]))
    if payload.get("adapter_records") is not None and hasattr(evaluator, "adapter_records"):
        evaluator.adapter_records = list(payload["adapter_records"])
    kwargs = dict(payload.get("kwargs") or {})
    if "nice_shard" in payload or "nice_shards" in payload:
        from .framework_nice_evaluator import NICEProductionEvaluator
        if not isinstance(evaluator, NICEProductionEvaluator):
            raise Dual4090Error("Paired NICE needs the production LoRA evaluator")
        kwargs.update(nice_shard=payload.get("nice_shard"), nice_shards=payload.get("nice_shards"))
    import inspect
    try:
        signature = inspect.signature(evaluator)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD
                   for p in signature.parameters.values()):
            if "main_skills" not in signature.parameters:
                kwargs.pop("main_skills", None)
    except (TypeError, ValueError):
        pass
    report = evaluator(**kwargs)
    if not isinstance(report, dict):
        raise Dual4090Error("NICE evaluator returned a non-object report")
    return report


def attach_dual4090_site(site, *, bundle, config, backend, store, output,
                         initial_model, model_ref, nvml_module=None,
                         role_service_backend=None, compute_service_backend=None):
    """Attach the two-card manager/proxies to the existing site components."""
    manager = Dual4090StageManager(
        bundle=bundle, config=config, backend=backend, store=store,
        output=output, initial_model=initial_model, model_ref=model_ref,
        nvml_module=nvml_module, role_service_backend=role_service_backend,
        compute_service_backend=compute_service_backend)
    try:
        startup = manager.validate_startup()
    except Exception:
        try:
            manager.close()
        except Exception:
            pass
        raise
    original_role_factory = site["role_client_factory"]
    original_dev = site["dev_evaluator"]
    original_trainer = site["trainer"]
    original_refresh = site.get("refresh")

    def role_client_factory(model_ref_value, tools_by_role):
        client = original_role_factory(model_ref_value, tools_by_role)
        return _DualRoleClientProxy(manager, client, model_ref_value)

    site = dict(site)
    site["role_client_factory"] = role_client_factory
    site["dev_evaluator"] = _DualDevProxy(manager, original_dev)
    site["trainer"] = _DualTrainerProxy(manager, original_trainer)
    site["refresh"] = _DualRefreshProxy(manager, original_refresh)
    site["nice_evaluator"] = _DualNiceProxy(manager, output=Path(output) / "nice")
    site["backend"] = _DualComputeBackendProxy(manager, backend)
    site["dual4090_manager"] = manager
    site["resource_manager"] = manager
    site["scoring_calibration_runner"] = manager.run_scoring_calibration
    site["scoring_calibration"] = bundle.get("scoring_calibration")
    site["identity_check"] = manager.role_identity_check
    site["endpoint"] = manager.endpoint
    site["model_id"] = manager.model_id
    site["hardware_summary"] = manager.hardware_summary
    site["startup_receipt"] = startup
    site["compute_endpoint"] = manager.compute_endpoint
    # Expose the authoritative startup mapping for runtime/observability docs.
    site["role_gpu_uuid"] = manager.role_gpu_uuid
    site["compute_gpu_uuid"] = manager.compute_gpu_uuid
    manager.preload_role_service()
    return site
