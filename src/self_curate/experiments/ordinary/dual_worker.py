"""Fresh compute-card child entry for dual4090 Torch/refresh/NICE stages."""
from __future__ import annotations

import argparse
import importlib
import os
import pickle
import platform
import sys
import traceback
from pathlib import Path


from .device_env import assert_single_gpu_child, sanitize_ray_env_inplace


def _cpu_memory():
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
    except Exception:
        pass
    return result


def _torch_peaks():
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
        return {"torch_cuda_available": None,
                "torch_error": type(exc).__name__ + ": " + str(exc)}
    return {"torch_cuda_available": False}


def _write_result(path, envelope):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        # Rebuild the immutable event index in CostLedger.__post_init__.
        from self_curate.contracts.workflow import CostLedger
        import copyreg
        writer = pickle.Pickler(stream, protocol=pickle.HIGHEST_PROTOCOL)
        writer.dispatch_table = copyreg.dispatch_table.copy()
        writer.dispatch_table[CostLedger] = lambda ledger: (
            CostLedger, (ledger.ledger_id, ledger.events, ledger.backend, ledger.schema_version))
        writer.dump(envelope)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    import json
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    expected = job.get("expected_gpu_uuid")
    actual_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    result_path = Path(job["result_file"])
    # Set/check device and isolate Ray BEFORE importing any module that could
    # touch torch/CUDA or attempt a shared Ray connection.
    sanitize_ray_env_inplace(tmpdir=result_path.parent / "ray-tmp")
    if expected is None:
        envelope = {"status": "error",
                    "error": "MISSING_DEVICE: job lacks expected_gpu_uuid"}
        _write_result(result_path, envelope)
        print(envelope["error"], file=sys.stderr)
        return 3
    try:
        actual_visible = assert_single_gpu_child(expected)
    except Exception as exc:
        envelope = {
            "status": "error",
            "error": "WRONG_DEVICE: child CUDA_VISIBLE_DEVICES does not match assigned GPU",
            "expected_gpu_uuid": expected,
            "actual_cuda_visible_devices": actual_visible,
            "traceback": "",
        }
        _write_result(result_path, envelope)
        print(str(exc), file=sys.stderr)
        return 3
    try:
        if job.get("adaptive_memory") is True:
            import torch
            from .gpu_ownership import limit_torch
            limit_torch(torch)
        module = importlib.import_module(job["module"])
        function = getattr(module, job["function"])
        with Path(job["payload_file"]).open("rb") as stream:
            payload = pickle.load(stream)
        result = function(payload)
        envelope = {
            "status": "ok",
            "result": result,
            "expected_gpu_uuid": expected,
            "actual_cuda_visible_devices": actual_visible,
            "cpu_memory": _cpu_memory(),
            **_torch_peaks(),
        }
        # NVML release is verified by the parent after this process exits.
        try:
            import gc
            gc.collect()
        except Exception:
            pass
        _write_result(result_path, envelope)
        return 0
    except BaseException as exc:
        envelope = {
            "status": "error",
            "error": type(exc).__name__ + ": " + str(exc),
            "traceback": traceback.format_exc(),
            "expected_gpu_uuid": expected,
            "actual_cuda_visible_devices": actual_visible,
            "cpu_memory": _cpu_memory(),
            **_torch_peaks(),
        }
        try:
            _write_result(result_path, envelope)
        except Exception:
            pass
        print(envelope["traceback"], file=sys.stderr)
        return 1


def gc_collect():
    import gc
    gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
