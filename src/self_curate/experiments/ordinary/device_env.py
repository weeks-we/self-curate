"""Stdlib-only child environment isolation for GPU/Ray child processes.

Every child that can initialize CUDA receives its own explicit
``CUDA_VISIBLE_DEVICES`` before Python/torch/vLLM starts.  Shared Ray connection
variables are stripped and ``RAY_TMPDIR`` is isolated so accidental attachment
to a host-wide Ray cluster that sees other GPUs cannot occur.
"""
from __future__ import annotations

from pathlib import Path
import os
import re
import signal
import time

_SHARED_RAY = re.compile(
    r"^RAY_(ADDRESS|CLUSTER_ADDRESS|GCS_SERVER_ADDRESS|REDIS_ADDRESS|"
    r"NODE_IP_ADDRESS|NODE_ID|SESSION_NAME|NAMESPACE|JOB_ID|CLUSTER_ID)$",
    re.IGNORECASE,
)


def sanitize_ray_env(env, *, tmpdir=None):
    clean = {key: value for key, value in dict(env).items()
             if not _SHARED_RAY.match(str(key))}
    if tmpdir is not None:
        path = Path(tmpdir)
        path.mkdir(parents=True, exist_ok=True)
        clean["RAY_TMPDIR"] = str(path.resolve())
    return clean


def sanitize_ray_env_inplace(*, tmpdir=None):
    clean = sanitize_ray_env(os.environ, tmpdir=tmpdir)
    for key in list(os.environ):
        if key not in clean:
            os.environ.pop(key, None)
    for key, value in clean.items():
        os.environ[key] = value
    return os.environ


def child_env(cuda_visible_devices, *, ray_tmpdir=None, extra=None):
    """Build an isolated child env with fresh Ray tmp and explicit CUDA visibility."""
    text = str(cuda_visible_devices or "").strip()
    if not text:
        raise ValueError("Explicit non-empty CUDA_VISIBLE_DEVICES is required")
    env = dict(os.environ)
    env = sanitize_ray_env(env, tmpdir=ray_tmpdir)
    if extra:
        env.update({str(key): str(value) for key, value in dict(extra).items()})
    # Re-assert after extra so no caller can accidentally broaden/replace the
    # assigned device list.
    env["CUDA_VISIBLE_DEVICES"] = text
    return env


RESTRICTED_CHILD_ENV_ALLOWLIST = (
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP",
    "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS", "LANG", "LC_ALL", "SHELL",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "CONDA_PREFIX", "VIRTUAL_ENV",
    "PYTHONPATH", "PYTHONHOME", "PYTHONIOENCODING", "PYTHONUTF8",
    "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
    "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "CUDA_DEVICE_ORDER",
)


def restricted_child_env(cuda_visible_devices, *, ray_tmpdir=None, extra=None,
                         allowlist=RESTRICTED_CHILD_ENV_ALLOWLIST):
    """Build a credential-free child env from an explicit key allowlist.

    Only the single authorized physical GPU UUID is visible; shared Ray and
    proxy/credential variables from the coordinator are not inherited.
    """
    text = str(cuda_visible_devices or "").strip()
    if not text:
        raise ValueError("Explicit non-empty CUDA_VISIBLE_DEVICES is required")
    allowed = set(allowlist or ())
    env = {key: os.environ[key] for key in os.environ if key in allowed}
    env = sanitize_ray_env(env, tmpdir=ray_tmpdir)
    for key, value in dict(extra or {}).items():
        if str(key) in allowed or str(key) in {
                "PYTHONPATH", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONIOENCODING",
                "PYTHONUTF8", "RAY_TMPDIR", "CUDA_DEVICE_ORDER"}:
            env[str(key)] = str(value)
    env["CUDA_VISIBLE_DEVICES"] = text
    env["NVIDIA_VISIBLE_DEVICES"] = "void"
    return env


def assert_single_gpu_child(expected_uuid):
    """Validate a child's explicit single physical GPU UUID before CUDA use."""
    expected = str(expected_uuid or "").strip()
    actual = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not expected.startswith("GPU-") or "," in expected:
        raise ValueError("Child requires exactly one explicit physical GPU UUID, got "
                         + repr(expected))
    if actual != expected:
        raise RuntimeError(
            "WRONG_DEVICE: child CUDA_VISIBLE_DEVICES differs from assigned GPU "
            f"(expected={expected!r}, actual={actual!r})")
    return actual


def process_group_pids(process):
    """Return our owned child's process group pids without querying other jobs."""
    root = int(getattr(process, "pid", 0) or 0)
    if not root:
        return []
    pids = {root}
    if os.name == "nt":
        return sorted(pids)
    proc = Path("/proc")
    if not proc.is_dir():
        return sorted(pids)
    try:
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                tail = text.rsplit(")", 1)[-1].split()
                # after comm: state ppid pgrp session ...
                if len(tail) >= 3 and int(tail[2]) == root:
                    pids.add(int(entry.name))
            except Exception:
                continue
    except Exception:
        pass
    return sorted(pids)


def terminate_process_group(process, *, timeout=60.0, kill_timeout=20.0):
    """Terminate only the process group/session this runtime started."""
    if process is None:
        return True
    try:
        if process.poll() is not None:
            return True
    except Exception:
        pass
    try:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            process.terminate()
    except Exception:
        pass
    try:
        process.wait(timeout=timeout)
        return True
    except Exception:
        try:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=kill_timeout)
            return True
        except Exception:
            return False
