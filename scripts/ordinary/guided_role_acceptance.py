#!/usr/bin/env python3
"""One-command minimal real-server guided-role acceptance entry.

Run on the executing server with the env template variables exported.  This
entry never scripts model responses and never falls back to synthetic fixtures.
It starts only its own vLLM process on the explicitly supplied single GPU UUID
and writes evidence only under the fresh --output / GUIDED_ACCEPT_OUTPUT dir.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT_CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_CODE / "src"))

# The coordinator stays CUDA-free; the owned vLLM child receives one UUID.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = ""


def _load_env_file(path):
    values = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            raise ValueError("Invalid env line: " + raw[:120])
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ordinary/guided_acceptance_knowledge_forms.json")
    parser.add_argument("--env-file", help="Optional KEY=VALUE env template; existing env wins.")
    parser.add_argument("--model-profile")
    parser.add_argument("--model-path")
    parser.add_argument("--tokenizer")
    parser.add_argument("--pool")
    parser.add_argument("--source-run")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output")
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-hash")
    parser.add_argument("--role-model-id")
    parser.add_argument("--base-model-id")
    parser.add_argument("--revision")
    parser.add_argument("--dev-report")
    parser.add_argument("--flow-dir")
    parser.add_argument("--nice-report")
    parser.add_argument("--program")
    parser.add_argument("--old-run", action="append", default=[])
    args = parser.parse_args(argv)
    env = dict(os.environ)
    if args.env_file:
        file_values = _load_env_file(args.env_file)
        for key, value in file_values.items():
            env.setdefault(key, value)
            # Export non-overriding env-file values so owned vLLM/child
            # processes inherit the same configuration as the coordinator.
            os.environ.setdefault(key, value)
    overrides = {key: getattr(args, key) for key in (
        "model_profile", "model_path", "tokenizer", "pool", "source_run",
        "gpu_uuid", "port", "output", "adapter", "adapter_hash",
        "role_model_id", "base_model_id", "revision", "dev_report",
        "flow_dir", "nice_report", "program") if getattr(args, key) is not None}
    if args.old_run:
        overrides["old_runs"] = list(args.old_run)
    try:
        from self_curate.experiments.ordinary.guided_role_acceptance import (
            exit_code_for_status, run_acceptance,
        )
        result = run_acceptance(
            args.config, environ=env, overrides=overrides, root=ROOT_CODE)
    except KeyboardInterrupt as exc:
        print(json.dumps({
            "status": "cancelled", "passed": False,
            "error": type(exc).__name__ + ": user cancelled acceptance entry"},
            ensure_ascii=False, indent=2))
        return 130
    except BaseException as exc:
        print(json.dumps({
            "status": "blocked_or_failed", "passed": False,
            "error": type(exc).__name__ + ": " + str(exc)[:2000]},
            ensure_ascii=False, indent=2))
        return 2
    summary = {
        "status": result.get("status"),
        "passed": result.get("passed"),
        "output": result.get("output"),
        "result_json": str((Path(result.get("output") or ".") / "result.json").resolve())
        if result.get("output") else None,
        "elapsed_seconds": result.get("elapsed_seconds"),
        "cases": {
            name: {
                "status": (row or {}).get("status"),
                "passed": (row or {}).get("passed"),
                "chat_completion_request_count": (row or {}).get("chat_completion_request_count"),
                "elapsed_seconds": (row or {}).get("elapsed_seconds"),
                "failure": (row or {}).get("failure"),
            }
            for name, row in (result.get("cases") or {}).items()},
        "failure": result.get("failure"),
        "service_stop": result.get("service_stop"),
        "old_runs_unchanged": result.get("old_runs_unchanged"),
        "frozen_read_hashes_unchanged": result.get("frozen_read_hashes_unchanged"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return exit_code_for_status(result.get("status"))


if __name__ == "__main__":
    raise SystemExit(main())
