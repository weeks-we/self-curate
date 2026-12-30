"""One-entry, resumable bootstrap for the dual4090 Qwen3-4B LoRA short test.

The bootstrap works from existing rsi/lab24 assets and never downloads models,
data or grader repositories.  It separates four phases explicitly:

1. deterministic CPU preparation: frozen benchmark tasks/exclusions, dev split,
   initial LoRA adapter A0, scoring Adam asset, bindings (draft), bundle, plan;
2. isolated two-card probes in fresh probe directories;
3. real verification of the probe receipts followed by a hash-bound framework
   smoke receipt and update of the canonical bindings file;
4. a strict post-smoke preflight (no provisional flag) before formal launch.

Every step has a hash-checked receipt under the ignored run tree so a rerun
skips verified completed work and preserves failed attempts.  Missing pieces
print concrete resolution commands; no placeholder module or fake score is
generated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import shlex
import shutil
import subprocess
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT_CODE = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT_CODE / "configs" / "ordinary" / "exp003_knowledge_forms_qwen3_4b_lora_dual4090_20261229.json"
DEFAULT_ROOT = ROOT_CODE / "lab24"
MODEL_KEY = "qwen3_4b"
MODEL_REPO = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PROFILE = "framework_lora_dual4090"
SKILLS = ("format", "lexical", "length", "case", "language",
          "punctuation", "composition", "required_content", "boundary")
ROLE_IDENTITY_CHECK = (
    "self_curate.experiments.ordinary.framework_site_identity:check_identity")
BOOTSTRAP_SCHEMA = "framework-lora-dual4090-bootstrap-state-v1"
STEP_SCHEMA = "framework-lora-dual4090-bootstrap-step-v1"

CPU_STEPS = ("inputs", "adapter", "scoring-adam", "bindings", "bundle", "plan")
PROBE_STEPS = ("probe-preflight", "probe-role-service", "probe-compute-dev",
               "probe-train-step", "probe-nice-contract", "probe-nice-input",
               "probe-nice-score", "probe-two-card-handoff", "verify-smoke",
               "final-preflight")
ALL_STEPS = CPU_STEPS + PROBE_STEPS


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _q(value):
    return shlex.quote(str(value))


def _write_atomic(path, value):
    from self_curate.experiments.ordinary.common import write
    write(path, value)


def _tail(path, limit=2500):
    try:
        data = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return data[-limit:]


def _layout(root=None, config=None, *, smoke_root=None, job_root=None,
            bundle_dir=None, create=False):
    root = Path(root or os.environ.get("LAB24_ROOT") or DEFAULT_ROOT).resolve()
    config = Path(config or os.environ.get("DUAL4090_CONFIG") or DEFAULT_CONFIG).resolve()
    model_path = Path(os.environ.get("MODEL_PATH")
                      or (root / "assets/models/qwen3_4b")).resolve()
    tokenizer = Path(os.environ.get("TOKENIZER") or model_path).resolve()
    pool = Path(os.environ.get("POOL") or (root / "if-pool.jsonl")).resolve()
    lengths = Path(os.environ.get("LENGTHS")
                   or (root / "lengths-qwen3_4b.json")).resolve()
    ifbench_source = Path(os.environ.get("IFBENCH_SOURCE")
                          or (root / "assets/datasets/ifbench")).resolve()
    multi_if_source = Path(os.environ.get("MULTI_IF_SOURCE")
                           or (root / "assets/datasets/multi_if")).resolve()
    ifscale_source = Path(os.environ.get("IFSCALE_SOURCE")
                          or (root / "assets/ifscale")).resolve()
    smoke = Path(smoke_root or os.environ.get("DUAL4090_SMOKE_ROOT")
                 or (root / "dual4090")).resolve()
    job = Path(job_root or os.environ.get("JOB_ROOT")
               or (smoke / "jobs/dual4090" / MODEL_KEY)).resolve()
    bdir = Path(bundle_dir or os.environ.get("BUNDLE_DIR")
                or (job / (MODEL_KEY + "-lora_dual4090"))).resolve()
    initial_dir = root / "initial" / MODEL_KEY
    initial_adapter = Path(os.environ.get("INITIAL_ADAPTER")
                           or (initial_dir / "adapter")).resolve()
    scoring_dir = root / "scoring" / "lora-qwen3_4b"
    scoring_asset = Path(os.environ.get("SCORING_ASSETS")
                         or (scoring_dir / "asset.json")).resolve()
    bindings = Path(os.environ.get("BINDINGS")
                    or (root / "bindings-qwen3_4b.json")).resolve()
    excluded_ids = Path(os.environ.get("BENCHMARK_IDS")
                        or (root / "dual4090/benchmark-excluded-ids.txt")).resolve()
    storage = Path(os.environ.get("STORAGE") or root).resolve()
    role_uuid, compute_uuid = _resolve_gpu_pair(root)
    role_port = int(os.environ.get("ROLE_PORT", "8101"))
    compute_port = int(os.environ.get("COMPUTE_PORT", "8102"))
    result = SimpleNamespace(
        root=root, config_path=config, model_key=os.environ.get("MODEL", MODEL_KEY),
        model_path=model_path, tokenizer=tokenizer, pool=pool, lengths=lengths,
        ifbench_source=ifbench_source, multi_if_source=multi_if_source,
        ifscale_source=ifscale_source, smoke_root=smoke, job_root=job,
        bundle_dir=bdir, bundle=bdir / "bundle/bundle.json",
        initial_dir=initial_dir, initial_adapter=initial_adapter,
        initial_manifest=initial_dir / "initial-model.json",
        scoring_dir=scoring_dir, scoring_asset=scoring_asset,
        scoring_state=scoring_dir / "scoring-adam-state.pt",
        bindings=bindings, excluded_ids=excluded_ids,
        if_benchmarks=root / "dual4090/if-benchmarks",
        split_preview=root / "dual4090/if-split-preview.json",
        storage=storage, project=ROOT_CODE, run_root=smoke,
        state_path=smoke / "bootstrap-state.json",
        seal_path=smoke / "asset-seal.json",
        receipt_dir=smoke / "bootstrap-receipts",
        failure_dir=smoke / "bootstrap-failures",
        probe_root=smoke / "probes",
        role_gpu_uuid=role_uuid, compute_gpu_uuid=compute_uuid,
        role_port=role_port, compute_port=compute_port,
    )
    if create:
        result.smoke_root.mkdir(parents=True, exist_ok=True)
        result.root.mkdir(parents=True, exist_ok=True)
    return result


# ---------------------------------------------------------------------------
# Path / environment diagnostics
# ---------------------------------------------------------------------------
def _nvidia_smi_map(root=None):
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20)
    except Exception:
        return {}, "nvidia-smi unavailable"
    if completed.returncode != 0:
        return {}, "nvidia-smi failed: " + (completed.stderr or "").strip()[:200]
    values = {}
    for line in completed.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            values[int(parts[0])] = parts[1]
    return values, None


def _resolve_gpu_pair(root=None):
    role = os.environ.get("ROLE_GPU_UUID", "").strip()
    compute = os.environ.get("COMPUTE_GPU_UUID", "").strip()
    if role and compute:
        return role, compute
    mapping, error = _nvidia_smi_map(root)
    if mapping:
        if not role:
            role = mapping.get(int(os.environ.get("ROLE_GPU_INDEX", "4")), "")
        if not compute:
            compute = mapping.get(int(os.environ.get("COMPUTE_GPU_INDEX", "5")), "")
    return role, compute


def _uuid_valid(value):
    return bool(isinstance(value, str) and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", value))


def resolve_gpu_pair(layout, *, require_role=True, require_compute=True):
    role, compute = _resolve_gpu_pair()
    errors = []
    if require_role and not _uuid_valid(role):
        errors.append("ROLE_GPU_UUID")
    if require_compute and not _uuid_valid(compute):
        errors.append("COMPUTE_GPU_UUID")
    serial = os.environ.get("DUAL4090_SERIAL_UUID", "").strip()
    if serial and (not _uuid_valid(serial) or role != serial or compute != serial):
        errors.append("serial UUID must match both assigned UUIDs")
    if role and compute and role == compute and not serial:
        errors.append("ROLE_GPU_UUID == COMPUTE_GPU_UUID (must differ)")
    if errors:
        index = os.environ.get("ROLE_GPU_INDEX", "4")
        cindex = os.environ.get("COMPUTE_GPU_INDEX", "5")
        command = (
            f"export ROLE_GPU_UUID=$(nvidia-smi -i {index} --query-gpu=uuid "
            f"--format=csv,noheader) && export COMPUTE_GPU_UUID=$(nvidia-smi "
            f"-i {cindex} --query-gpu=uuid --format=csv,noheader)")
        raise RuntimeError(
            "Missing/invalid explicit GPU UUIDs: " + ", ".join(errors)
            + "; run: " + command)
    return role, compute


def _existing_binding_grader_roots(layout):
    try:
        if layout.bindings.is_file():
            from self_curate.experiments.ordinary.common import read
            roots = read(layout.bindings).get("framework_grader_roots") or {}
            return {k: v for k, v in roots.items() if isinstance(v, str)}
    except Exception:
        pass
    return {}


def _grader_candidates(layout):
    saved = _existing_binding_grader_roots(layout)
    return {
        "ifbench": ([
            os.environ.get("IFBENCH_GRADER_ROOT"),
            saved.get("ifbench"),
            str(layout.root / "assets/graders/ifbench"),
            str(layout.root / "assets/grader/ifbench"),
            str(layout.root / "assets/datasets/ifbench_grader"),
            str(layout.root / "assets/datasets/ifbench"),
            str(layout.root / "assets/ifbench_grader"),
        ], ("evaluation_lib.py",), "https://github.com/allenai/IFBench.git",
            "488918665d53f867fa908a293769ec6e71e74aec"),
        "multi_if": ([
            os.environ.get("MULTI_IF_GRADER_ROOT"),
            saved.get("multi_if"),
            str(layout.root / "assets/graders/multi_if"),
            str(layout.root / "assets/grader/multi_if"),
            str(layout.root / "assets/datasets/multi_if_grader"),
            str(layout.root / "assets/datasets/multi_if"),
            str(layout.root / "assets/multi_if_grader"),
        ], ("metrics.py",), "https://github.com/facebookresearch/Multi-IF.git",
            "1cdb53ed18499ad729e0766e5d3099dd5344406f"),
        "ifscale": ([
            os.environ.get("IFSCALE_GRADER_ROOT"),
            saved.get("ifscale"),
            str(layout.root / "assets/graders/ifscale"),
            str(layout.ifscale_source),
            str(layout.root / "assets/ifscale"),
        ], ("src/util.py", "src/runner.py", "src/inputs/pruned_rules.csv"),
            "https://github.com/DistylAI/distylai.github.io.git",
            "4ee2d961c9847993d8101d32be0d9b3f888ba94c"),
    }


def resolve_grader_roots(layout):
    found, missing = {}, {}
    for key, (candidates, required, repo, revision) in _grader_candidates(layout).items():
        selected = None
        for value in candidates:
            if not value:
                continue
            path = Path(value).resolve()
            if key == "ifbench" and (path / "ifbench/evaluation_lib.py").is_file():
                path = path / "ifbench"
            if path.is_dir() and all((path / name).is_file() for name in required):
                selected = path
                break
        if selected is None:
            # Discover an existing pinned download under the lab24 root (skip
            # VCS/internal directories), never downloading anything here.
            marker = required[0]
            marker_name = Path(marker).name
            try:
                for base, dirs, files in os.walk(layout.root):
                    dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__")]
                    if marker_name in files:
                        path = Path(base).resolve()
                        if all((path / name).is_file() for name in required):
                            selected = path
                            break
            except OSError:
                selected = None
        if selected is None:
            env_name = key.upper() + "_GRADER_ROOT"
            target = layout.root / "assets/graders" / key
            command = (
                f"git clone {repo} {_q(target)} && git -C {_q(target)} "
                f"checkout {revision} && export {env_name}={_q(target)}")
            missing[key] = {"env": env_name, "required": list(required),
                            "candidates": [c for c in candidates if c],
                            "resolve": command}
        else:
            found[key] = selected
    return found, missing


def resolve_grader_image(layout):
    mode = os.environ.get("DUAL4090_IF_GRADER", "docker")
    if mode == "local_python":
        return None
    if mode != "docker":
        raise ValueError("Expected docker or local_python for DUAL4090_IF_GRADER")
    image = os.environ.get("GRADER_IMAGE", "").strip()
    if image and (image.startswith("sha256:") or "@sha256:" in image):
        return image
    existing = None
    if layout.bindings.is_file():
        try:
            from self_curate.experiments.ordinary.common import read
            existing = (read(layout.bindings).get("grader_image") or None)
        except Exception:
            existing = None
    if existing and (existing.startswith("sha256:") or "@sha256:" in existing):
        return existing
    raise RuntimeError(
        "Missing digest-pinned GRADER_IMAGE (sha256:<id> or repo@sha256:<digest>). "
        "Resolve with an existing local image: export GRADER_IMAGE=$(docker image "
        "inspect --format '{{.Id}}' <grader-image-name>)")


# ---------------------------------------------------------------------------
# State / step receipts
# ---------------------------------------------------------------------------
def _load_state(layout):
    if layout.state_path.is_file():
        from self_curate.experiments.ordinary.common import read
        state = read(layout.state_path)
        if state.get("schema") != BOOTSTRAP_SCHEMA:
            raise ValueError("Unsupported bootstrap state schema")
        return state
    return {"schema": BOOTSTRAP_SCHEMA, "profile": PROFILE, "steps": {},
            "probes": {}, "created_utc": _now()}


def _save_state(layout, state):
    state = {**state, "updated_utc": _now()}
    _write_atomic(layout.state_path, state)


def _step_record(state, name):
    return (state.get("steps") or {}).get(name) or {}


def _completed_receipt(layout, state, name):
    record = _step_record(state, name)
    if record.get("status") != "complete":
        return None
    path = record.get("receipt")
    if not path or not Path(path).is_file():
        return None
    from self_curate.experiments.ordinary.common import sha
    if sha(path) != record.get("receipt_sha256"):
        return None
    return Path(path)


def _run_step(layout, state, name, function):
    receipt = _completed_receipt(layout, state, name)
    if receipt is not None:
        print(f"[skip] {name}: verified {receipt}", flush=True)
        return _step_record(state, name).get("result") or {}
    print(f"[step] {name}", flush=True)
    started = _now()
    try:
        result = function()
    except Exception as exc:
        failure = {
            "schema": "framework-lora-dual4090-bootstrap-failure-v1",
            "step": name, "time_utc": _now(), "error_type": type(exc).__name__,
            "error": str(exc), "traceback": traceback.format_exc(),
        }
        layout.failure_dir.mkdir(parents=True, exist_ok=True)
        failure_path = layout.failure_dir / (
            name + "-" + _utc_id() + ".json")
        _write_atomic(failure_path, failure)
        state.setdefault("steps", {})[name] = {
            "status": "blocked", "error": str(exc), "time_utc": _now(),
            "failure_receipt": str(failure_path)}
        _save_state(layout, state)
        raise
    layout.receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = layout.receipt_dir / (name + "-" + _utc_id() + ".json")
    body = {
        "schema": STEP_SCHEMA, "step": name, "status": "complete",
        "started_utc": started, "finished_utc": _now(), "result": result,
        "profile": PROFILE,
    }
    _write_atomic(receipt_path, body)
    from self_curate.experiments.ordinary.common import sha
    state.setdefault("steps", {})[name] = {
        "status": "complete", "receipt": str(receipt_path.resolve()),
        "receipt_sha256": sha(receipt_path), "time_utc": _now(),
        "result": result}
    _save_state(layout, state)
    print(f"[done] {name}: {receipt_path}", flush=True)
    return result


def _utc_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]


# ---------------------------------------------------------------------------
# Initial adapter / model references
# ---------------------------------------------------------------------------
def _config_value(layout):
    from self_curate.experiments.ordinary.common import read
    return read(layout.config_path)


def _config_lora_parts(layout):
    config = _config_value(layout)
    model = config.get("model") if isinstance(config.get("model"), dict) else {}
    revision = model.get("revision") or MODEL_REVISION
    lora = dict(config.get("lora") or {})
    for key, expected in (("rank", 8), ("alpha", 16), ("dropout", 0.0),
                          ("bias", "none"), ("max_length", 2048),
                          ("parameterization", "lora"), ("base_frozen", True)):
        if lora.get(key) != expected:
            raise ValueError("dual4090 config LoRA field differs: " + key)
    return config, revision, lora


def _tokenizer_identity(tokenizer_path):
    from transformers import AutoTokenizer
    from self_curate.preparation.ordinary_tokenization import renderer
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    return renderer(tokenizer).identity


def _validate_adapter_manifest(layout, manifest, *, base_fp, adapter_fp,
                               revision, lora, tokenizer_identity=None):
    if not isinstance(manifest, dict):
        raise ValueError("initial-model.json must be an object")
    if manifest.get("schema") != "framework-lora-initial-v1":
        raise ValueError("Unsupported initial-model schema")
    if manifest.get("adapter_hash") != adapter_fp:
        raise ValueError("Initial adapter hash differs from its manifest")
    if manifest.get("base_fingerprint") != base_fp:
        raise ValueError("Initial base fingerprint differs from its manifest")
    if manifest.get("lora") != lora:
        raise ValueError("Initial adapter LoRA config differs from frozen config")
    ref = manifest.get("model_ref") or {}
    if (ref.get("revision") != revision
            or ref.get("weights_hash") != base_fp
            or ref.get("adapter_hash") != adapter_fp
            or ref.get("parameterization") != "lora"):
        raise ValueError("Initial ModelRef differs from current base/adapter")
    if tokenizer_identity is not None:
        from self_curate.contracts.parsing import model_ref as parse_model_ref
        parsed = parse_model_ref(ref)
        if parsed.tokenizer != tokenizer_identity:
            raise ValueError("Initial ModelRef tokenizer identity changed")


def initial_model_ref(layout, *, validate_tokenizer=True):
    from self_curate.contracts import ModelRef
    from self_curate.training.artifacts import checkpoint_fingerprint
    config, revision, lora = _config_lora_parts(layout)
    if not (layout.model_path / "config.json").is_file():
        raise ValueError("Missing model path config.json: " + str(layout.model_path))
    if not (layout.tokenizer / "tokenizer.json").is_file():
        raise ValueError("Missing tokenizer.json: " + str(layout.tokenizer))
    if not layout.initial_adapter.is_dir():
        raise ValueError("Missing initial adapter: " + str(layout.initial_adapter))
    base_fp = checkpoint_fingerprint(layout.model_path)[0]
    adapter_fp = checkpoint_fingerprint(layout.initial_adapter)[0]
    tokenizer_identity = _tokenizer_identity(layout.tokenizer) if validate_tokenizer else None
    if tokenizer_identity is None:
        from self_curate.contracts import TokenizerRef
        raise ValueError("Tokenizer identity is required for canonical ModelRef")
    return ModelRef(
        base_model_id=layout.model_key, revision=revision,
        weights_hash=base_fp, tokenizer=tokenizer_identity,
        parameterization="lora", adapter_hash=adapter_fp)


def _existing_initial_ref(layout):
    ref = initial_model_ref(layout)
    manifest = None
    if layout.initial_manifest.is_file():
        from self_curate.experiments.ordinary.common import read
        manifest = read(layout.initial_manifest)
        config, revision, lora = _config_lora_parts(layout)
        _validate_adapter_manifest(
            layout, manifest, base_fp=ref.weights_hash,
            adapter_fp=ref.adapter_hash, revision=revision, lora=lora,
            tokenizer_identity=ref.tokenizer)
    return ref, manifest


def step_inputs(layout):
    from self_curate.experiments.ordinary.dual_bootstrap import prepare_inputs
    if not layout.pool.is_file():
        raise ValueError("Missing IF pool: " + str(layout.pool))
    if not layout.lengths.is_file():
        raise ValueError("Missing length receipt: " + str(layout.lengths))
    model = prepare_inputs(
        layout.root, layout.config_path, model_path=layout.model_path,
        tokenizer=layout.tokenizer, pool=layout.pool, lengths=layout.lengths,
        ifbench_source=layout.ifbench_source,
        multi_if_source=layout.multi_if_source,
        ifscale_source=layout.ifscale_source,
        out_dir=layout.root / "dual4090")
    from self_curate.experiments.ordinary.common import read
    manifest = read(layout.if_benchmarks / "manifest.json")
    benchmarks = manifest.get("benchmarks") or {}
    if set(benchmarks) != {"ifbench", "multi_if", "ifscale"}:
        raise ValueError("Prepared IF benchmark set differs from the three required benchmarks")
    if not layout.excluded_ids.is_file():
        raise ValueError("benchmark-excluded-ids.txt was not generated")
    if not layout.split_preview.is_file():
        raise ValueError("if-split-preview.json was not generated")
    return {
        "model_path": str(Path(model).resolve()),
        "benchmarks": {k: {"path": v["path"], "count": v["count"],
                           "sha256": v["sha256"]}
                       for k, v in benchmarks.items()},
        "excluded_ids": str(layout.excluded_ids),
        "split_preview": str(layout.split_preview),
    }


def step_adapter(layout):
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.training.artifacts import checkpoint_fingerprint
    config, revision, lora = _config_lora_parts(layout)
    if not (layout.model_path / "config.json").is_file():
        raise ValueError("Missing model path config.json: " + str(layout.model_path))
    if not (layout.tokenizer / "tokenizer.json").is_file():
        raise ValueError("Missing tokenizer.json: " + str(layout.tokenizer))
    layout.initial_dir.parent.mkdir(parents=True, exist_ok=True)
    adapter = layout.initial_adapter
    if not adapter.is_dir():
        if layout.initial_manifest.is_file() or layout.initial_dir.exists():
            raise ValueError("initial adapter directory is missing while its "
                             "publication directory exists; refusing replacement")
        from self_curate.experiments.ordinary.exp003_bundle import init_adapter
        staging = layout.initial_dir.parent / (".staging-" + _utc_id())
        staging.mkdir(parents=True, exist_ok=False)
        try:
            meta = init_adapter(
                layout.config_path, base=layout.model_path,
                tokenizer=layout.tokenizer, output=staging / "adapter",
                model_id=layout.model_key, revision=revision,
                loader="AutoModelForCausalLM", dtype="bfloat16")
            meta["adapter_path"] = str(adapter.resolve())
            meta["model_ref"]["base_model_id"] = layout.model_key
            _write_atomic(staging / "initial-model.json", meta)
            os.replace(staging, layout.initial_dir)
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise
    base_fp = checkpoint_fingerprint(layout.model_path)[0]
    adapter_fp = checkpoint_fingerprint(adapter)[0]
    tokenizer_identity = _tokenizer_identity(layout.tokenizer)
    if layout.initial_manifest.is_file():
        manifest = read(layout.initial_manifest)
        _validate_adapter_manifest(
            layout, manifest, base_fp=base_fp, adapter_fp=adapter_fp,
            revision=revision, lora=lora, tokenizer_identity=tokenizer_identity)
    else:
        from self_curate.contracts import ModelRef
        ref = ModelRef(
            base_model_id=layout.model_key, revision=revision,
            weights_hash=base_fp, tokenizer=tokenizer_identity,
            parameterization="lora", adapter_hash=adapter_fp)
        manifest = {
            "schema": "framework-lora-initial-v1",
            "model_ref": ref.to_dict(),
            "base_path": str(layout.model_path),
            "base_fingerprint": base_fp,
            "adapter_path": str(adapter.resolve()),
            "adapter_hash": adapter_fp,
            "lora": lora,
        }
        _write_atomic(layout.initial_manifest, manifest)
    ref = initial_model_ref(layout)
    return {
        "adapter": str(adapter.resolve()), "adapter_hash": adapter_fp,
        "base_fingerprint": base_fp, "model_ref": ref.to_dict(),
        "model_hash": ref.model_hash, "initial_manifest_sha256": sha(layout.initial_manifest),
    }


def _validate_existing_scoring(layout, ref):
    from self_curate.experiments.ordinary.common import read
    from self_curate.experiments.ordinary.framework_adapters import validate_scoring_asset
    if not layout.scoring_asset.is_file():
        return None
    manifest = validate_scoring_asset(
        read(layout.scoring_asset), expected_model_ref=ref,
        expected_adapter_hash=ref.adapter_hash)
    return manifest


def step_scoring_adam(layout):
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.experiments.ordinary.framework_scoring_adam import (
        select_calibration_rows,
    )
    from self_curate.experiments.ordinary.device_env import child_env
    ref, _manifest = _existing_initial_ref(layout)
    existing = _validate_existing_scoring(layout, ref)
    if existing is not None:
        return {"source": "existing", "asset": str(layout.scoring_asset),
                "asset_identity": existing.get("asset_identity"),
                "model_hash": ref.model_hash,
                "adapter_hash": ref.adapter_hash}
    if layout.scoring_asset.exists():
        raise ValueError("Existing scoring asset failed identity validation; "
                         "preserve and inspect instead of overwriting")
    if not layout.excluded_ids.is_file() or not layout.split_preview.is_file():
        raise ValueError("Prepare inputs (benchmark exclusions/dev split) before scoring Adam")
    role_uuid, compute_uuid = resolve_gpu_pair(layout, require_role=True,
                                               require_compute=True)
    from self_curate.experiments.ordinary.framework_dual4090 import device_snapshot
    snapshot = device_snapshot(compute_uuid, None)
    if snapshot.get("processes"):
        raise RuntimeError(
            "Compute GPU is busy; scoring Adam calibration requires an idle card. "
            "processes=" + json.dumps(snapshot["processes"]))
    if int(snapshot.get("memory_free_bytes") or 0) < 20 * 1024 ** 3:
        raise RuntimeError(
            "Compute GPU has less than 20GiB free for scoring Adam calibration: "
            + str(snapshot.get("memory_free_bytes")))
    plan = select_calibration_rows(
        layout.root, layout.config_path, pool=layout.pool, lengths=layout.lengths,
        benchmark_ids=layout.excluded_ids, preview=layout.split_preview)
    layout.scoring_dir.mkdir(parents=True, exist_ok=True)
    job_path = layout.smoke_root / "bootstrap-jobs" / (
        "scoring-adam-" + _utc_id() + ".json")
    result_path = layout.scoring_dir / "calibration-result.json"
    job = {
        "schema": "framework-scoring-adam-job-v1",
        "plan": plan, "output_dir": str(layout.scoring_dir),
        "model_path": str(layout.model_path), "tokenizer": str(layout.tokenizer),
        "adapter_path": str(layout.initial_adapter),
        "config_path": str(layout.config_path),
        "expected_gpu_uuid": compute_uuid, "result_path": str(result_path),
        "test_profile": False,
    }
    _write_atomic(job_path, job)
    log_path = layout.smoke_root / "logs" / (
        "scoring-adam-" + _utc_id() + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = child_env(
        compute_uuid, ray_tmpdir=layout.smoke_root / "ray-tmp" / "scoring-adam",
        extra={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    with log_path.open("wb") as stream:
        completed = subprocess.run(
            [sys.executable, "-m",
             "self_curate.experiments.ordinary.framework_scoring_adam",
             "--job", str(job_path)],
            env=env, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(
            "Scoring Adam calibration failed (exit %s); inspect %s:\n%s"
            % (completed.returncode, log_path, _tail(log_path)))
    manifest = _validate_existing_scoring(layout, ref)
    if manifest is None:
        raise RuntimeError("Scoring Adam calibration did not publish asset.json")
    calibration = read(layout.scoring_dir / "calibration.json")
    if calibration.get("weights_unchanged") is not True or \
            calibration.get("base_unchanged") is not True:
        raise RuntimeError("Scoring Adam calibration did not prove weight/base immutability")
    return {"source": "calibration", "asset": str(layout.scoring_asset),
            "asset_identity": manifest.get("asset_identity"),
            "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash,
            "calibration": str(layout.scoring_dir / "calibration.json"),
            "calibration_sha256": sha(layout.scoring_dir / "calibration.json"),
            "log": str(log_path), "step": calibration.get("step"),
            "records": calibration.get("records"),
            "weights_unchanged": True, "optimizer_step_called": False}


# ---------------------------------------------------------------------------
# Bindings / asset seal
# ---------------------------------------------------------------------------
def _seal_files(layout, roots):
    files = {}
    storage = layout.storage.resolve()
    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            raise ValueError("Seal source missing: " + str(root))
        if not root.is_relative_to(storage):
            raise ValueError("Seal source must stay under storage root: " + str(root))
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if path.is_dir():
                continue
            if path.is_symlink():
                target = path.resolve(strict=True)
                if not target.is_relative_to(storage) or not target.is_file():
                    raise ValueError("Unsafe asset symlink for seal: " + str(path))
            relative = path.resolve().relative_to(storage).as_posix()
            files[relative] = _file_sha256(path)
    if not files:
        raise ValueError("Asset seal has no files")
    return files


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def _ensure_seal(layout, roots, *, lock_hash):
    from self_curate.experiments.ordinary.common import digest, write
    from self_curate.experiments.ordinary.workstation import verify_seal
    expected = _seal_files(layout, roots)
    if layout.seal_path.exists():
        existing = verify_seal(layout.storage, layout.seal_path)
        if existing.get("files") != expected or existing.get("lock_hash") != lock_hash:
            raise ValueError(
                "Existing asset seal differs from current asset files; preserving "
                "the old seal and refusing to overwrite: " + str(layout.seal_path))
        return existing["seal_hash"], existing
    value = {
        "schema": "ordinary-asset-seal-v1", "lock_hash": lock_hash,
        "files": expected,
    }
    value["seal_hash"] = digest(value)
    layout.seal_path.parent.mkdir(parents=True, exist_ok=True)
    write(layout.seal_path, value)
    verified = verify_seal(layout.storage, layout.seal_path)
    if verified["seal_hash"] != value["seal_hash"]:
        raise ValueError("New asset seal failed verification")
    return verified["seal_hash"], verified


def _bindings_expected(layout, *, grader_roots, grader_image, model_ref, seal_hash,
                       seal_file, manifest, base_fp):
    from self_curate.experiments.ordinary.common import digest
    benchmarks = {}
    for key in ("ifbench", "multi_if", "ifscale"):
        info = manifest["benchmarks"][key]
        path = Path(info["path"]).resolve()
        if not path.is_file():
            raise ValueError("Prepared benchmark task file missing: " + str(path))
        if info.get("sha256") and _file_sha256(path) != info["sha256"]:
            raise ValueError("Prepared benchmark task checksum changed: " + key)
        entry = {
            "path": str(path), "sha256": info["sha256"], "count": info["count"],
            "source": info.get("source"),
            "grader_root": str(Path(grader_roots[key]).resolve()),
        }
        for extra in ("excluded_path", "excluded_sha256", "excluded_count",
                      "scope", "source_records", "english_records", "denominator"):
            if extra in info:
                entry[extra] = info[extra]
        benchmarks[key] = entry
    lock_hash = digest({
        "schema": "framework-lora-dual4090-assets-v1",
        "profile": PROFILE, "model": model_ref.to_dict(),
        "grader_image": grader_image,
        "benchmarks": {k: {"path": v["path"], "sha256": v["sha256"],
                           "grader_root": v["grader_root"]}
                       for k, v in benchmarks.items()},
        "modules": {
            "role_identity_check": ROLE_IDENTITY_CHECK,
            "if_checker": "self_curate.experiments.ordinary.framework_if_checker",
            "nice_evaluator": "self_curate.experiments.ordinary.framework_nice_evaluator",
        },
    })
    return {
        "schema": "ordinary-server-bindings-v1",
        "profile": PROFILE,
        "lock_hash": lock_hash,
        "models": {
            layout.model_key: {
                "path": str(layout.model_path), "loader": "AutoModelForCausalLM",
                "repo": MODEL_REPO, "revision": model_ref.revision,
                "model_hash": base_fp,
                "asset_index_hash": digest({
                    "revision": model_ref.revision,
                    "weights_hash": base_fp}),
            },
        },
        "benchmarks": benchmarks,
        "storage": str(layout.storage.resolve()),
        "project": str(layout.project.resolve()),
        "run_root": str(layout.run_root.resolve()),
        "grader_image": grader_image,
        "grader_images": {"bigcodebench": None},
        **({"grader_mode": "local_python"} if grader_image is None else {}),
        "nice_grader_root": None,
        "server_smoke_passed": False,
        "server_smoke_receipt": None,
        "server_smoke_sha256": None,
        "framework_smoke_passed": False,
        "framework_smoke_receipt": None,
        "framework_smoke_sha256": None,
        "framework_model_identity": model_ref.model_hash,
        "framework_initial_ref": model_ref.to_dict(),
        "framework_initial_adapter_hash": model_ref.adapter_hash,
        "asset_seal_file": str(layout.seal_path.resolve()),
        "asset_seal_hash": seal_hash,
        "framework_modules": {
            "role_identity_check": ROLE_IDENTITY_CHECK,
            "if_checker_module": "self_curate.experiments.ordinary.framework_if_checker",
            "nice_evaluator_module": "self_curate.experiments.ordinary.framework_nice_evaluator",
            "if_generator_module": "self_curate.experiments.ordinary.framework_production_site",
            "refresh_module": "self_curate.experiments.ordinary.framework_production_site",
        },
        "framework_grader_roots": {k: str(v) for k, v in grader_roots.items()},
        "framework_scoring_asset": str(layout.scoring_asset.resolve()),
    }


def _archive_bindings(layout, bindings_path):
    if not bindings_path.is_file():
        return None
    from self_curate.experiments.ordinary.common import sha
    archive = layout.smoke_root / "bindings-archive"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / ("bindings-" + sha(bindings_path)[:16] + ".json")
    if not target.exists():
        shutil.copy2(bindings_path, target)
    return str(target)


def step_bindings(layout):
    from self_curate.experiments.ordinary.common import read, sha
    config, revision, lora = _config_lora_parts(layout)
    ref, manifest = _existing_initial_ref(layout)
    if not layout.scoring_asset.is_file():
        raise ValueError("Prepared scoring asset is missing; run prepare-scoring-adam first")
    _validate_existing_scoring(layout, ref)
    if not (layout.if_benchmarks / "manifest.json").is_file():
        raise ValueError("Prepared IF benchmark manifest is missing; run prepare-inputs first")
    manifest = read(layout.if_benchmarks / "manifest.json")
    grader_roots, missing_graders = resolve_grader_roots(layout)
    if missing_graders:
        raise RuntimeError(
            "Missing official IF grader roots: " + json.dumps(
                missing_graders, ensure_ascii=False)
            + "\nresolve with: " + "; ".join(
                v["resolve"] for v in missing_graders.values()))
    grader_image = resolve_grader_image(layout)
    if grader_image is None:
        from .lab_if_grader import check_graders
        check_graders(layout, grader_roots)
    roots = [layout.model_path, layout.tokenizer, layout.if_benchmarks]
    roots.extend(grader_roots.values())
    from self_curate.experiments.ordinary.common import digest
    lock_hash = digest({
        "schema": "framework-lora-dual4090-assets-v1",
        "profile": PROFILE, "model": ref.to_dict(),
        "grader_image": grader_image,
        "benchmarks": {k: {"path": str(Path(v["path"]).resolve()),
                           "sha256": v.get("sha256"),
                           "grader_root": str(Path(grader_roots[k]).resolve())}
                       for k, v in manifest["benchmarks"].items()
                       if k in ("ifbench", "multi_if", "ifscale")},
        "modules": {
            "role_identity_check": ROLE_IDENTITY_CHECK,
            "if_checker": "self_curate.experiments.ordinary.framework_if_checker",
            "nice_evaluator": "self_curate.experiments.ordinary.framework_nice_evaluator",
        },
    })
    seal_hash, seal = _ensure_seal(layout, roots, lock_hash=lock_hash)
    expected = _bindings_expected(
        layout, grader_roots=grader_roots, grader_image=grader_image,
        model_ref=ref, seal_hash=seal_hash, seal_file=layout.seal_path,
        manifest=manifest, base_fp=ref.weights_hash)
    smoke_fields = ("framework_smoke_passed", "framework_smoke_receipt",
                    "framework_smoke_sha256")
    if layout.bindings.is_file():
        existing = read(layout.bindings)
        existing_body = {k: v for k, v in existing.items() if k not in smoke_fields}
        if existing_body == expected:
            # Preserve an already verified smoke receipt.
            if existing.get("framework_smoke_passed") is True:
                return {"bindings": str(layout.bindings),
                        "bindings_sha256": sha(layout.bindings),
                        "asset_seal_hash": seal_hash, "provisional": False,
                        "archived": None}
            return {"bindings": str(layout.bindings),
                    "bindings_sha256": sha(layout.bindings),
                    "asset_seal_hash": seal_hash, "provisional": True,
                    "archived": None}
        if existing.get("framework_smoke_passed") is True:
            raise ValueError(
                "Existing verified bindings differ from current assets/modules; "
                "preserve the verified binding artifact and use a fresh root "
                "instead of silently invalidating its smoke receipt")
        archived = _archive_bindings(layout, layout.bindings)
        merged = {**expected, "framework_smoke_passed": False,
                  "framework_smoke_receipt": None,
                  "framework_smoke_sha256": None}
        _write_atomic(layout.bindings, merged)
        return {"bindings": str(layout.bindings),
                "bindings_sha256": sha(layout.bindings),
                "asset_seal_hash": seal_hash, "provisional": True,
                "archived": archived, "regenerated": True}
    archived = _archive_bindings(layout, layout.bindings)
    _write_atomic(layout.bindings, expected)
    return {"bindings": str(layout.bindings),
            "bindings_sha256": sha(layout.bindings),
            "asset_seal_hash": seal_hash, "provisional": True,
            "archived": archived}


def step_bundle(layout):
    from self_curate.experiments.ordinary.common import read, sha
    config, revision, lora = _config_lora_parts(layout)
    ref, _ = _existing_initial_ref(layout)
    if not layout.bindings.is_file():
        raise ValueError("Missing bindings; run prepare-bindings first")
    if not layout.scoring_asset.is_file():
        raise ValueError("Missing scoring asset; run prepare-scoring-adam first")
    scoring = _validate_existing_scoring(layout, ref)
    if not layout.excluded_ids.is_file():
        raise ValueError("Missing benchmark-excluded-ids.txt")
    role_uuid, compute_uuid = resolve_gpu_pair(layout)
    if layout.bundle.is_file():
        existing = read(layout.bundle)
        problems = []
        if existing.get("profile") != PROFILE:
            problems.append("profile")
        if existing.get("initial_adapter_hash") != ref.adapter_hash:
            problems.append("initial_adapter_hash")
        if str(Path(existing.get("bindings", "")).resolve()) != str(layout.bindings):
            problems.append("bindings")
        if (existing.get("hardware") or {}).get("role_gpu_uuid") != role_uuid or \
                (existing.get("hardware") or {}).get("compute_gpu_uuid") != compute_uuid:
            problems.append("hardware.gpu_uuids")
        if existing.get("scoring_assets") != scoring:
            problems.append("scoring_assets")
        current_cfg = read(layout.config_path)
        raw_calibration = current_cfg.get("scoring_calibration")
        if raw_calibration is not None:
            from self_curate.experiments.ordinary.framework_scoring_assets import (
                normalize_scoring_calibration_config,
            )
            normalized = normalize_scoring_calibration_config(
                raw_calibration, source=str(layout.config_path))
            existing_cal = existing.get("scoring_calibration")
            if normalized and normalized.get("enabled"):
                if not isinstance(existing_cal, dict) or existing_cal.get("enabled") is not True:
                    problems.append("scoring_calibration")
                elif existing_cal.get("config_sha256") != sha(layout.config_path):
                    problems.append("scoring_calibration")
            elif existing_cal is not None and existing_cal.get("enabled") is True:
                problems.append("scoring_calibration")
        elif isinstance(existing.get("scoring_calibration"), dict) and \
                existing["scoring_calibration"].get("enabled") is True:
            problems.append("scoring_calibration")
        if list(existing.get("skill_catalog") or ()) != list(SKILLS):
            problems.append("skill_catalog")
        from self_curate.experiments.ordinary.site_builder import missing as site_missing
        problems.extend(site_missing(existing))
        if problems:
            raise ValueError("Existing frozen bundle differs from current preparation: "
                             + ", ".join(sorted(set(problems))))
        return {"bundle": str(layout.bundle.resolve()),
                "bundle_identity": existing.get("bundle_identity"),
                "reused": True, "prepared": str(layout.bundle_dir / "prepare.json")}
    from self_curate.experiments.ordinary.framework_prepare import prepare
    excluded = [line.strip() for line in
                layout.excluded_ids.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    summary = prepare(
        config=layout.config_path, output=layout.bundle_dir, rows_path=layout.pool,
        model_path=layout.model_path, tokenizer=layout.tokenizer,
        bindings=layout.bindings, model_key=layout.model_key,
        model_family="qwen3", revision=revision, skills=list(SKILLS),
        lengths_path=layout.lengths, benchmark_ids=tuple(excluded),
        role_endpoint=f"http://127.0.0.1:{layout.role_port}/v1",
        role_model_id="lora-role",
        initial_adapter=str(layout.initial_adapter),
        initial_adapter_hash=ref.adapter_hash,
        scoring_assets=scoring,
        world_size=1, role_identity_check=ROLE_IDENTITY_CHECK,
        role_gpu_uuid=role_uuid, compute_gpu_uuid=compute_uuid,
        require_smoke=False)
    if summary.get("missing_assets"):
        raise RuntimeError("Bundle preparation is blocked by explicit missing assets: "
                           + json.dumps(summary["missing_assets"]))
    bundle = read(layout.bundle)
    from self_curate.experiments.ordinary.common import sha as _sha
    return {"bundle": str(layout.bundle.resolve()),
            "bundle_identity": bundle.get("bundle_identity"),
            "prepare": str(layout.bundle_dir / "prepare.json"),
            "prepare_sha256": _sha(layout.bundle_dir / "prepare.json"),
            "pending_before_formal": summary.get("pending_before_formal") or [],
            "missing_assets": summary.get("missing_assets") or []}


def step_plan(layout):
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.experiments.ordinary.exp003_six_run import expand, load_plan
    # The six-run plan directory is JOB_ROOT; its entry bundle dir must match.
    plan_root = layout.job_root
    plan = expand([layout.model_key], ["lora_dual4090"], plan_root,
                  config_overrides={"lora_dual4090": str(layout.config_path)})
    loaded = load_plan(plan_root / "plan.json")
    entry = next(entry for entry in loaded["entries"]
                 if entry["key"] == layout.model_key + "-lora_dual4090")
    if Path(entry["bundle_dir"]).resolve() != (layout.bundle_dir / "bundle").resolve():
        raise ValueError("Prepared bundle directory differs from the six-run plan entry")
    if not layout.bundle.is_file():
        raise ValueError("Plan points to a missing bundle; run prepare-bundle first")
    return {"plan": str((plan_root / "plan.json").resolve()),
            "plan_hash": loaded["plan_hash"], "entry": entry["key"],
            "bundle_dir": entry["bundle_dir"],
            "plan_sha256": sha(plan_root / "plan.json")}


# ---------------------------------------------------------------------------
# Probe orchestration
# ---------------------------------------------------------------------------
def _probe_script():
    return ROOT_CODE / "scripts" / "ordinary" / "framework_lora_dual4090_probe.py"


def _run_probe_command(layout, step, args, *, step_dir, log_path):
    if args[0] == "preflight" and log_path.resolve().is_relative_to(step_dir.resolve()):
        raise ValueError("Preflight launcher log must be outside the fresh probe directory")
    step_dir.mkdir(parents=True, exist_ok=True)
    layout.smoke_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NVIDIA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT_CODE / "src") + (
        (os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # Guided bundles are explicit; ensure child processes never inherit a
    # conflicting legacy-only protocol flag.
    bundle_path = layout.bundle
    if bundle_path.is_file():
        try:
            bundle_doc = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
            if bundle_doc.get("interaction_protocol") == "guided-knowledge-forms-v1":
                env["SELF_CURATE_GUIDED_FORMS"] = "1"
                env.pop("SELF_CURATE_GUIDED_STEPS", None)
        except Exception:
            pass
    command = [sys.executable, str(_probe_script())] + list(args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("xb") as stream:
        completed = subprocess.run(command, cwd=str(ROOT_CODE), env=env,
                                   stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Probe step {step} failed (exit {completed.returncode}); inspect {log_path}:\n"
            + _tail(log_path))
    return command


def _probe_attempt_dir(layout, state, step, name):
    probes = state.setdefault("probes", {})
    batch = probes.get("batch")
    if not batch:
        batch = "probe-" + _utc_id()
        probes["batch"] = batch
        _save_state(layout, state)
    attempts = probes.setdefault("attempts", {}).get(step, 0) + 1
    probes["attempts"][step] = attempts
    _save_state(layout, state)
    step_dir = layout.probe_root / batch / f"{name}-a{attempts}"
    if step_dir.exists() and any(step_dir.iterdir()):
        raise RuntimeError("Probe attempt directory is not fresh: " + str(step_dir))
    step_dir.mkdir(parents=True, exist_ok=True)
    return step_dir, batch


def _probe_common_args(layout):
    return ["--bundle", str(layout.bundle.resolve())]


def _make_probe_step(layout, state, step):
    def function():
        if not layout.bundle.is_file():
            raise ValueError("Missing bundle; run prepare-bundle first")
        role_uuid, compute_uuid = resolve_gpu_pair(layout)
        probe_script = _probe_script()
        if not probe_script.is_file():
            raise ValueError("Missing probe script: " + str(probe_script))
        if step == "probe-preflight":
            step_dir, batch = _probe_attempt_dir(layout, state, step, "preflight")
            args = ["preflight", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--role-gpu-uuid", role_uuid, "--compute-gpu-uuid", compute_uuid]
            from self_curate.experiments.ordinary.common import read
            bindings = read(layout.bindings) if layout.bindings.is_file() else {}
            if not bindings.get("framework_smoke_passed"):
                args.append("--provisional-bindings")
            log = step_dir.with_suffix(".log")
            command = _run_probe_command(layout, step, args,
                                         step_dir=step_dir, log_path=log)
            return {"probe_dir": str(step_dir.resolve()), "batch": batch,
                    "receipt": str((step_dir / "preflight.json").resolve()),
                    "log": str(log), "command": command}
        preflight_dir = None
        for name in ("probe-preflight",):
            rec = _step_record(state, name)
            if rec.get("status") == "complete":
                preflight_dir = Path((rec.get("result") or {}).get("probe_dir"))
        if preflight_dir is None or not (preflight_dir / "preflight.json").is_file():
            raise ValueError("probe-preflight must complete before other probes")
        preflight_receipt = str((preflight_dir / "preflight.json").resolve())
        if step == "probe-nice-input":
            step_dir, batch = _probe_attempt_dir(layout, state, step, "nice-input")
            input_info = _make_nice_probe_input(layout, step_dir)
            return {"probe_dir": str(step_dir.resolve()), "batch": batch,
                    **input_info}
        step_dir, batch = _probe_attempt_dir(
            layout, state, step, step.replace("probe-", ""))
        log = step_dir / f"bootstrap-{step}.log"
        if step == "probe-role-service":
            args = ["role-service", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--preflight-receipt", preflight_receipt]
        elif step == "probe-compute-dev":
            args = ["compute-dev", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--preflight-receipt", preflight_receipt]
        elif step == "probe-train-step":
            args = ["train-step", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--preflight-receipt", preflight_receipt]
        elif step == "probe-nice-contract":
            args = ["nice-contract", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir)]
        elif step == "probe-nice-score":
            input_record = _step_record(state, "probe-nice-input")
            input_path = (input_record.get("result") or {}).get("input_pickle")
            if not input_path or not Path(input_path).is_file():
                raise ValueError("probe-nice-input receipt/file missing")
            args = ["nice-score", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--preflight-receipt", preflight_receipt,
                    "--input-pickle", str(input_path)]
        elif step == "probe-two-card-handoff":
            args = ["two-card-handoff", "--bundle", str(layout.bundle.resolve()),
                    "--probe-dir", str(step_dir),
                    "--preflight-receipt", preflight_receipt]
        else:
            raise ValueError("Unknown probe step: " + step)
        command = _run_probe_command(layout, step, args,
                                     step_dir=step_dir, log_path=log)
        files = {}
        for path in sorted(step_dir.glob("*.json")):
            files[path.name] = {"path": str(path.resolve()),
                                "sha256": _file_sha256(path)}
        return {"probe_dir": str(step_dir.resolve()), "batch": batch,
                "log": str(log), "command": command, "receipts": files}
    return function


def _make_nice_probe_input(layout, step_dir):
    """Create a real local request/batch pickle from the frozen pool/dev split."""
    from self_curate.experiments.ordinary.common import digest, read
    bundle = read(layout.bundle)
    ref, _ = _existing_initial_ref(layout)
    pool_dir = Path(bundle["pool"])
    rows = [json.loads(line) for line in
            (pool_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    preferences = ["format", "case", "length", "lexical", "punctuation",
                   "required_content", "language", "composition", "boundary"]
    skills = tuple(bundle.get("skill_catalog") or SKILLS)
    chosen = None
    for skill in preferences + sorted(skills):
        if skill not in skills:
            continue
        for row in sorted(rows, key=lambda item: item["id"]):
            row_skills = [s for s in (row.get("skills") or ()) if s in skills]
            if skill in row_skills:
                chosen = (row, skill, row_skills)
                break
        if chosen is not None:
            break
    if chosen is None:
        raise ValueError("No eligible frozen training row for NICE probe")
    row, main_skill, row_skills = chosen
    batch = {
        "batch_id": "bootstrap-nice-probe-" + digest(
            {"row": row["id"], "model": ref.model_hash})[:16],
        "training_order": [row["id"]],
    }
    payload = {
        "request": {"request_hash": digest({"probe": "nice-score",
                                            "batch": batch["batch_id"]}),
                    "batch": batch, "model_ref": ref.to_dict()},
        "batch": batch, "model_ref": ref.to_dict(),
        "main_skills": [main_skill],
        "probe_source": "bootstrap frozen selected-row NICE probe",
    }
    input_path = step_dir / "nice-probe-input.pkl"
    with input_path.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    meta_path = step_dir / "nice-probe-input.json"
    _write_atomic(meta_path, {
        "schema": "framework-lora-dual4090-nice-probe-input-v1",
        "batch": batch, "main_skills": [main_skill],
        "sample_id": row["id"], "sample_skills": row_skills,
        "model_ref": ref.to_dict(),
        "note": "Real frozen-pool selected row plus frozen per-skill dev tasks; "
                "no synthetic score or moment.",
    })
    return {"input_pickle": str(input_path.resolve()),
            "input_sha256": _file_sha256(input_path),
            "input_meta": str(meta_path.resolve()),
            "batch_id": batch["batch_id"], "sample_id": row["id"],
            "main_skills": [main_skill], "model_ref": ref.to_dict()}


# ---------------------------------------------------------------------------
# Real smoke verification and final preflight
# ---------------------------------------------------------------------------
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_smoke(layout, state):
    from self_curate.experiments.ordinary.common import digest, read, sha, write
    from self_curate.experiments.ordinary.backend import ServerBackend
    from self_curate.experiments.ordinary.workstation import verify_seal
    from self_curate.experiments.ordinary.framework_adapters import canonical_model_hash
    role_uuid, compute_uuid = resolve_gpu_pair(layout)
    ref, _ = _existing_initial_ref(layout)
    bindings = read(layout.bindings)
    _require(bindings.get("profile") == PROFILE, "Bindings profile mismatch")
    _require(bindings.get("framework_model_identity") == ref.model_hash,
             "Bindings model identity differs from canonical A0 ModelRef")
    _require(bindings["models"][layout.model_key]["model_hash"] == ref.weights_hash,
             "Bindings model hash differs from frozen base fingerprint")
    seal = verify_seal(layout.storage, bindings.get("asset_seal_file"))
    _require(seal["seal_hash"] == bindings.get("asset_seal_hash"),
             "Asset seal hash changed")
    bundle = read(layout.bundle)
    _require(bundle.get("profile") == PROFILE, "Bundle profile mismatch")
    _require(bundle.get("initial_adapter_hash") == ref.adapter_hash,
             "Bundle initial adapter hash differs from A0")

    def step_result(name):
        rec = _step_record(state, name)
        _require(rec.get("status") == "complete", "Prerequisite probe step incomplete: " + name)
        return rec.get("result") or {}

    probe_receipts = {}
    checks = {}

    # 1. provisional preflight
    pre = step_result("probe-preflight")
    pre_path = Path(pre["probe_dir"]) / "preflight.json"
    pre_body = read(pre_path)
    _require(pre_body.get("schema") == "framework-lora-dual4090-probe-preflight-v1",
             "Probe preflight schema mismatch")
    _require(pre_body.get("status") in ("ok", "ok_for_probes")
             and not pre_body.get("missing_assets"),
             "Probe preflight is blocked: " + str(pre_body.get("missing_assets")))
    _require(pre_body.get("role_gpu_uuid") == role_uuid
             and pre_body.get("compute_gpu_uuid") == compute_uuid,
             "Probe preflight GPU UUID mismatch")
    _require(Path(pre_body.get("bundle", "")).resolve() == layout.bundle.resolve(),
             "Probe preflight bundle mismatch")
    checks["preflight"] = {"status": pre_body["status"],
                           "pending_before_formal": pre_body.get("pending_before_formal") or []}
    probe_receipts["preflight"] = {"path": str(pre_path.resolve()),
                                   "sha256": sha(pre_path)}

    # 2. role service
    role = step_result("probe-role-service")
    role_dir = Path(role["probe_dir"])
    role_doc = read(role_dir / "role-roundtrip.json")
    _require(role_doc.get("schema") == "framework-lora-dual4090-role-probe-v1",
             "Role probe schema mismatch")
    _require(role_doc.get("first_status") == 200 and role_doc.get("tool_result_status") == 200,
             "Role probe request did not return HTTP 200")
    _require(role_doc.get("arguments_verified") is True
             and role_doc.get("tool_result_seen") is True
             and role_doc.get("exact_echo") is True,
             "Role probe tool roundtrip/exact echo did not pass")
    _require(role_doc.get("dev_generation", {}).get("status") == 200
             and role_doc.get("dev_generation", {}).get("has_text") is True,
             "Role dev generation capacity probe failed")
    _require(role_doc.get("gpu_uuid") == role_uuid, "Role probe GPU mismatch")
    role_sampling = read(role_dir / "role-sampling.json")
    _require(role_sampling.get("cleanup_verified") is True,
             "Role probe cleanup was not verified")
    role_dev = read(role_dir / "role-dev-generation.json")
    _require(role_dev.get("status") == 200 and role_dev.get("has_text") is True,
             "Role dev generation receipt invalid")
    checks["role_service"] = {"exact_echo": True, "cleanup_verified": True}
    for filename in ("role-roundtrip.json", "role-lookup.json",
                     "role-dev-generation.json", "role-sampling.json"):
        path = role_dir / filename
        if path.is_file():
            probe_receipts["role_service/" + filename] = {"path": str(path.resolve()),
                                                          "sha256": sha(path)}

    # 3. compute dev
    compute = step_result("probe-compute-dev")
    compute_dir = Path(compute["probe_dir"])
    dev_doc = read(compute_dir / "compute-dev.json")
    _require(dev_doc.get("schema") == "framework-lora-dual4090-compute-dev-probe-v1",
             "Compute dev probe schema mismatch")
    _require(dev_doc.get("first_status") == 200 and dev_doc.get("health_after_switch") == 200,
             "Compute dev probe failed")
    _require(dev_doc.get("gpu_uuid") == compute_uuid, "Compute dev probe GPU mismatch")
    _require(dev_doc.get("models_after_switch"), "Compute dev models missing after reload")
    compute_sampling = read(compute_dir / "compute-sampling.json")
    _require(compute_sampling.get("cleanup_verified") is True,
             "Compute dev cleanup was not verified")
    checks["compute_dev"] = {"first_status": dev_doc.get("first_status"),
                             "cleanup_verified": True}
    for filename in ("compute-dev.json", "compute-sampling.json"):
        path = compute_dir / filename
        if path.is_file():
            probe_receipts["compute_dev/" + filename] = {
                "path": str(path.resolve()), "sha256": sha(path)}

    # 4. real 2048 train step
    train = step_result("probe-train-step")
    train_dir = Path(train["probe_dir"])
    train_doc = read(train_dir / "train-step.json")
    _require(train_doc.get("schema") == "framework-lora-dual4090-probe-train-step-v1",
             "Train-step probe schema mismatch")
    _require(train_doc.get("cuda_visible_devices") == compute_uuid
             and train_doc.get("max_length") == 2048
             and train_doc.get("optimizer_step") == 1
             and train_doc.get("lora_gradient_parameters", 0) > 0,
             "Train-step probe values are invalid")
    _require(train_doc.get("base_fingerprint_before") == train_doc.get("base_fingerprint_after"),
             "Train-step probe modified base bytes")
    _require(train_doc.get("cleanup_verified") is True,
             "Train-step probe cleanup was not verified")
    _require(not (train_doc.get("nvml_after_compute") or {}).get("processes")
             and not (train_doc.get("nvml_after_role") or {}).get("processes"),
             "Train-step probe left assigned GPU processes")
    checks["train_step"] = {"max_length": 2048, "optimizer_step": 1,
                            "cleanup_verified": True}
    probe_receipts["train_step"] = {"path": str((train_dir / "train-step.json").resolve()),
                                    "sha256": sha(train_dir / "train-step.json")}

    # 5. NICE contract
    contract = step_result("probe-nice-contract")
    contract_dir = Path(contract["probe_dir"])
    contract_doc = read(contract_dir / "nice-contract.json")
    _require(contract_doc.get("schema") == "framework-lora-dual4090-probe-nice-contract-v1",
             "NICE contract probe schema mismatch")
    _require(contract_doc.get("role_model_matches_scoring_asset") is True,
             "NICE scoring asset does not bind A0")
    _require(canonical_model_hash(contract_doc.get("accepted_model_ref")) == ref.model_hash,
             "NICE contract accepted model mismatch")
    checks["nice_contract"] = {"module": contract_doc.get("module"),
                               "match": True}
    probe_receipts["nice_contract"] = {
        "path": str((contract_dir / "nice-contract.json").resolve()),
        "sha256": sha(contract_dir / "nice-contract.json")}

    # 6. real NICE scoring probe
    input_rec = step_result("probe-nice-input")
    score = step_result("probe-nice-score")
    score_dir = Path(score["probe_dir"])
    score_doc = read(score_dir / "nice-score.json")
    _require(score_doc.get("schema") == "framework-lora-dual4090-probe-nice-score-v1",
             "NICE score probe schema mismatch")
    _require(score_doc.get("gpu_uuid") == compute_uuid
             and score_doc.get("child_env_gpu") == compute_uuid,
             "NICE score probe GPU mapping mismatch")
    _require(canonical_model_hash(score_doc.get("accepted_model_ref")) == ref.model_hash,
             "NICE score probe accepted model mismatch")
    report = score_doc.get("report") or {}
    _require(report.get("batch_id") == input_rec.get("batch_id")
             and list(report.get("training_order") or []) ==
             [input_rec.get("sample_id")],
             "NICE score report did not bind the supplied batch")
    _require(report.get("optimizer_step_called") is False
             and report.get("weights_updated") is False,
             "NICE score probe was not read-only")
    _require(report.get("comparable") is True,
             "NICE score probe did not produce a comparable report: "
             + str(report.get("reason")))
    _require(len(report.get("task_ids") or []) == 20 * len(input_rec.get("main_skills") or []),
             "NICE score probe task count mismatch")
    _require(int(report.get("rollouts_per_task", 0)) == 1,
             "NICE score probe must use M=1")
    score_sampling = read(score_dir / "nice-score-sampling.json")
    _require(score_sampling.get("cleanup_verified") is True,
             "NICE score probe cleanup was not verified")
    checks["nice_score"] = {"comparable": True,
                            "task_count": len(report.get("task_ids") or []),
                            "usage": report.get("usage")}
    for filename in ("nice-score.json", "nice-score-sampling.json"):
        path = score_dir / filename
        if path.is_file():
            probe_receipts["nice_score/" + filename] = {
                "path": str(path.resolve()), "sha256": sha(path)}
    probe_receipts["nice_input"] = {
        "path": input_rec["input_pickle"], "sha256": input_rec["input_sha256"]}

    # 7. two-card resident handoff
    handoff = step_result("probe-two-card-handoff")
    handoff_dir = Path(handoff["probe_dir"])
    handoff_doc = read(handoff_dir / "two-card-handoff.json")
    if role_uuid == compute_uuid:
        _require(handoff_doc.get("schema") == "framework-lora-serial-handoff-v1"
                 and handoff_doc.get("gpu_uuid") == role_uuid
                 and handoff_doc.get("passed") is True, "Serial handoff schema/UUID/result mismatch")
        phases = handoff_doc.get("phases") or []
        _require([p.get("phase") for p in phases] == ["role-before", "compute", "role-after"],
                 "Serial handoff phase order mismatch")
        for phase in phases:
            _require(phase.get("cleanup_verified") is True and phase.get("request_ok") is True,
                     "Serial handoff phase did not release/succeed")
        checks["serial_handoff"] = {"cleanup": True, "phases": phases}
    else:
        _require(handoff_doc.get("schema") == "framework-lora-dual4090-probe-two-card-handoff-v1",
                 "Two-card handoff schema mismatch")
        _require(handoff_doc.get("role_gpu_uuid") == role_uuid
                 and handoff_doc.get("compute_gpu_uuid") == compute_uuid,
                 "Two-card handoff UUID mismatch")
        cleanup = handoff_doc.get("cleanup") or {}
        _require(cleanup.get("owned_processes_terminated") is True
                 and cleanup.get("both_cards_idle") is True
                 and cleanup.get("monitor_thread_stopped") is True,
                 "Two-card handoff cleanup verification failed")
        _require(handoff_doc.get("requests_while_both_resident", {}).get("role_status") == 200
                 and handoff_doc.get("requests_while_both_resident", {}).get("compute_status") == 200
                 and handoff_doc.get("role_request_after_compute_release_status") == 200,
                 "Two-card handoff request check failed")
        checks["two_card_handoff"] = {"cleanup": cleanup.get("both_cards_idle") is True}
    probe_receipts["two_card_handoff"] = {
        "path": str((handoff_dir / "two-card-handoff.json").resolve()),
        "sha256": sha(handoff_dir / "two-card-handoff.json")}

    batch = state.get("probes", {}).get("batch") or "bootstrap"
    smoke_dir = layout.smoke_root / "receipts"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = smoke_dir / ("framework-smoke-" + batch + ".json")
    if smoke_path.exists():
        raise ValueError("Smoke receipt already exists; use a fresh probe batch")
    proof = {
        "schema": "framework-lora-dual4090-smoke-receipt-v1",
        "time_utc": _now(), "passed": True, "profile": PROFILE,
        "world_size": 1, "parameterization": "lora",
        "model_identity": bindings.get("framework_model_identity"),
        "asset_seal_hash": seal["seal_hash"],
        "bundle": str(layout.bundle.resolve()),
        "bundle_identity": bundle.get("bundle_identity"),
        "bindings_path": str(layout.bindings.resolve()),
        "probe_batch": batch,
        "probe_receipts": probe_receipts,
        "probe_receipts_digest": digest(probe_receipts),
        "checks": checks,
        "gpu_uuids": {"role": role_uuid, "compute": compute_uuid},
        "grace_note": "Verified from real GPU probe receipts; no synthetic score.",
    }
    write(smoke_path, proof)
    archived = _archive_bindings(layout, layout.bindings)
    updated = dict(bindings)
    updated["framework_smoke_passed"] = True
    updated["framework_smoke_receipt"] = str(smoke_path.resolve())
    updated["framework_smoke_sha256"] = sha(smoke_path)
    _write_atomic(layout.bindings, updated)
    # Verify the actual production gate, including seal hashing and receipt checks.
    backend = ServerBackend(str(layout.bindings), execution_profile=PROFILE)
    if getattr(backend, "bindings", None) is None:
        raise ValueError("ServerBackend construction failed")
    return {
        "smoke_receipt": str(smoke_path.resolve()),
        "smoke_sha256": sha(smoke_path),
        "bindings": str(layout.bindings.resolve()),
        "bindings_sha256": sha(layout.bindings),
        "asset_seal_hash": seal["seal_hash"],
        "model_hash": ref.model_hash,
        "adapter_hash": ref.adapter_hash,
        "probe_receipts": probe_receipts,
        "archived_bindings": archived,
        "server_backend_gate": "passed",
        "checks": checks,
    }


def _final_preflight(layout):
    role_uuid, compute_uuid = resolve_gpu_pair(layout)
    layout.probe_root.mkdir(parents=True, exist_ok=True)
    step_dir = layout.probe_root / ("final-preflight-" + _utc_id())
    args = ["preflight", "--bundle", str(layout.bundle.resolve()),
            "--probe-dir", str(step_dir),
            "--role-gpu-uuid", role_uuid, "--compute-gpu-uuid", compute_uuid]
    log = step_dir.with_suffix(".log")
    command = _run_probe_command(layout, "final-preflight", args,
                                 step_dir=step_dir, log_path=log)
    return {"probe_dir": str(step_dir.resolve()),
            "receipt": str((step_dir / "preflight.json").resolve()),
            "receipt_sha256": _file_sha256(step_dir / "preflight.json"),
            "log": str(log), "command": command}


# ---------------------------------------------------------------------------
# Diagnosis / check
# ---------------------------------------------------------------------------
def diagnose(layout):
    items = []
    role_uuid, compute_uuid = _resolve_gpu_pair()
    resolve_gpu = (
        f"export ROLE_GPU_UUID=$(nvidia-smi -i {os.environ.get('ROLE_GPU_INDEX', '4')} "
        f"--query-gpu=uuid --format=csv,noheader) && export COMPUTE_GPU_UUID="
        f"$(nvidia-smi -i {os.environ.get('COMPUTE_GPU_INDEX', '5')} "
        f"--query-gpu=uuid --format=csv,noheader)")

    def add(name, ok, detail="", resolve=None, status=None):
        items.append({"name": name, "ok": bool(ok),
                      "status": status or ("ok" if ok else "missing"),
                      "detail": detail, "resolve": resolve})

    # Inputs / frozen assets
    missing_inputs = []
    for label, path, child in (
            ("model", layout.model_path, "config.json"),
            ("tokenizer", layout.tokenizer, "tokenizer.json"),
            ("pool", layout.pool, None),
            ("lengths", layout.lengths, None)):
        if not path.exists() or (child and not (path / child).is_file()):
            missing_inputs.append(f"{label}:{path}")
    for label, path, child in (
            ("ifbench_source", layout.ifbench_source, None),
            ("multi_if_source", layout.multi_if_source, None),
            ("ifscale_source", layout.ifscale_source, "src/util.py")):
        if not path.exists() or (child and not (path / child).is_file()):
            missing_inputs.append(f"{label}:{path}")
    if missing_inputs:
        add("inputs", False, "missing " + ", ".join(missing_inputs),
            "export MODEL_PATH=... TOKENIZER=... POOL=... LENGTHS=... "
            "IFBENCH_SOURCE=... MULTI_IF_SOURCE=... IFSCALE_SOURCE=... "
            "(point to existing downloaded assets), then rerun prepare-inputs")
    else:
        add("inputs", True, str(layout.model_path))
    # benchmark manifests / excluded ids
    prep_ok = ((layout.if_benchmarks / "manifest.json").is_file()
               and layout.excluded_ids.is_file() and layout.split_preview.is_file())
    add("benchmark_exclusions", prep_ok,
        str(layout.excluded_ids) if prep_ok else "missing prepared benchmark tasks/excluded IDs",
        f"{sys.executable} {ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"prepare-inputs --root {_q(layout.root)}")

    # adapter
    adapter_ok = False
    adapter_detail = ""
    if layout.model_path.is_dir() and layout.tokenizer.is_dir() and layout.initial_adapter.is_dir():
        try:
            ref, manifest = _existing_initial_ref(layout)
            adapter_ok = True
            adapter_detail = f"{layout.initial_adapter} hash={ref.adapter_hash[:12]}"
        except Exception as exc:
            adapter_detail = str(exc)
    else:
        adapter_detail = "missing initial adapter"
    add("adapter", adapter_ok, adapter_detail,
        f"{sys.executable} {ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"prepare-adapter --root {_q(layout.root)}")

    # scoring Adam
    scoring_ok = False
    scoring_detail = ""
    ref = None
    if adapter_ok:
        try:
            ref = initial_model_ref(layout)
            existing = _validate_existing_scoring(layout, ref)
            if existing is not None:
                scoring_ok = True
                scoring_detail = f"asset={layout.scoring_asset} identity={existing.get('asset_identity', '')[:12]}"
            else:
                scoring_detail = "missing matching named Adam asset"
        except Exception as exc:
            scoring_detail = "invalid/missing matching named Adam asset: " + str(exc)
    else:
        scoring_detail = "waiting for initial adapter"
    add("scoring_adam", scoring_ok, scoring_detail,
        f"{resolve_gpu} && {sys.executable} "
        f"{ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"prepare-scoring-adam --root {_q(layout.root)} --config {_q(layout.config_path)}")

    # grader roots
    grader_roots, missing_graders = resolve_grader_roots(layout)
    if missing_graders:
        add("if_grader_roots", False,
            "missing " + ", ".join(missing_graders),
            "; ".join(v["resolve"] for v in missing_graders.values()))
    else:
        add("if_grader_roots", True,
            ", ".join(f"{k}={v}" for k, v in grader_roots.items()))
    try:
        image = resolve_grader_image(layout)
        if image is None:
            add("grader_image", True, "local_python explicitly selected; no Docker image, check at bindings")
        else:
            add("grader_image", True, image)
    except Exception as exc:
        add("grader_image", False, str(exc),
            "export GRADER_IMAGE=$(docker image inspect --format '{{.Id}}' <grader-image>)")

    # bindings
    from self_curate.experiments.ordinary.common import read
    bindings_ok = False
    smoke_verified = False
    bindings_detail = "missing"
    if layout.bindings.is_file():
        try:
            b = read(layout.bindings)
            bindings_detail = f"present sha={_file_sha256(layout.bindings)[:12]}"
            if b.get("framework_smoke_passed") is True:
                smoke_verified = True
            # verify seal header/content only if manageable
            if b.get("asset_seal_file") and Path(b["asset_seal_file"]).is_file():
                from self_curate.experiments.ordinary.workstation import verify_seal
                seal = verify_seal(layout.storage, b["asset_seal_file"])
                bindings_ok = seal.get("seal_hash") == b.get("asset_seal_hash")
                if not bindings_ok:
                    bindings_detail = "asset seal mismatch"
            else:
                bindings_detail = "missing asset seal"
        except Exception as exc:
            bindings_detail = "invalid: " + str(exc)
    else:
        bindings_detail = "missing bindings-qwen3_4b.json"
    add("bindings", bindings_ok, bindings_detail,
        f"{sys.executable} {ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"prepare-bindings --root {_q(layout.root)} --config {_q(layout.config_path)}")

    # bundle / plan
    bundle_ok = layout.bundle.is_file()
    bundle_detail = str(layout.bundle) if bundle_ok else "missing bundle"
    if bundle_ok:
        try:
            bundle = read(layout.bundle)
            from self_curate.experiments.ordinary.site_builder import missing as site_missing
            gaps = site_missing(bundle)
            if gaps:
                bundle_ok = False
                bundle_detail = "site gaps: " + ", ".join(gaps)
            else:
                bundle_detail = f"{layout.bundle} identity={str(bundle.get('bundle_identity'))[:12]}"
        except Exception as exc:
            bundle_ok = False
            bundle_detail = "invalid bundle: " + str(exc)
    add("bundle", bundle_ok, bundle_detail,
        f"{sys.executable} {ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"prepare-bundle --root {_q(layout.root)} --config {_q(layout.config_path)}")
    plan_ok = (layout.job_root / "plan.json").is_file()
    add("plan", plan_ok, str(layout.job_root / "plan.json") if plan_ok else "missing plan.json",
        f"{sys.executable} {ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"plan --root {_q(layout.root)} --config {_q(layout.config_path)}")

    # GPU pair
    serial = os.environ.get("DUAL4090_SERIAL_UUID", "").strip()
    gpu_ok = (_uuid_valid(role_uuid) and _uuid_valid(compute_uuid)
              and (role_uuid != compute_uuid or role_uuid == serial)
              and (not serial or role_uuid == compute_uuid == serial))
    add("gpu_uuids", gpu_ok,
        ("role=" + str(role_uuid) + " compute=" + str(compute_uuid)) if gpu_ok
        else f"role={role_uuid!r} compute={compute_uuid!r}", resolve_gpu)

    # probes/smoke state
    try:
        state = _load_state(layout)
    except Exception as exc:
        state = {"steps": {}}
        add("state", False, str(exc))
    probe_missing = []
    for name in PROBE_STEPS:
        if name in ("verify-smoke", "final-preflight"):
            continue
        if _completed_receipt(layout, state, name) is None:
            probe_missing.append(name)
    if not smoke_verified:
        add("probes_and_smoke", False,
            "pending probes: " + ", ".join(probe_missing) if probe_missing
            else "probe receipts present but bindings smoke not verified",
            f"{resolve_gpu} && {sys.executable} "
            f"{ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
            f"run --root {_q(layout.root)} --config {_q(layout.config_path)} "
            f"--steps {','.join(PROBE_STEPS)}")
    else:
        add("probes_and_smoke", True,
            f"bindings smoke receipt={read(layout.bindings).get('framework_smoke_receipt')}")
    final_ok = _completed_receipt(layout, state, "final-preflight") is not None
    final_detail = "strict post-smoke preflight pending"
    if final_ok:
        try:
            final_detail = str(_step_record(state, "final-preflight").get("result", {}).get("receipt"))
        except Exception:
            final_detail = "final preflight receipt exists"
    add("final_preflight", final_ok, final_detail,
        f"{resolve_gpu} && {sys.executable} "
        f"{ROOT_CODE / 'scripts/ordinary/framework_lora_dual4090_bootstrap.py'} "
        f"step final-preflight --root {_q(layout.root)} --config {_q(layout.config_path)}")
    ready = all(item["ok"] for item in items if item["name"] in (
        "inputs", "benchmark_exclusions", "adapter", "scoring_adam",
        "if_grader_roots", "grader_image", "bindings", "bundle", "plan",
        "gpu_uuids", "probes_and_smoke", "final_preflight"))
    return {"root": str(layout.root), "config": str(layout.config_path),
            "profile": PROFILE, "items": items,
            "ready_for_formal": ready}


def print_check(report):
    print(f"root: {report['root']}\nconfig: {report['config']}\nprofile: {report['profile']}")
    for item in report["items"]:
        mark = "OK" if item["ok"] else item["status"].upper()
        print(f"[{mark}] {item['name']}: {item['detail']}")
        if not item["ok"] and item.get("resolve"):
            print(f"  resolve: {item['resolve']}")
    print("ready_for_formal:", bool(report["ready_for_formal"]))
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _steps_from_arg(value):
    if not value:
        return list(ALL_STEPS)
    requested = [part.strip() for part in value.replace(" ", ",").split(",") if part.strip()]
    steps = []
    for name in requested:
        if name == "all":
            steps.extend(ALL_STEPS)
        elif name == "cpu":
            steps.extend(CPU_STEPS)
        elif name == "gpu" or name == "probes":
            steps.extend(PROBE_STEPS)
        elif name in ALL_STEPS:
            steps.append(name)
        else:
            raise ValueError("Unknown bootstrap step: " + name)
    result = []
    for name in steps:
        if name not in result:
            result.append(name)
    return result


def _prepare_layout(args, *, create=False):
    return _layout(args.root, args.config, smoke_root=getattr(args, "smoke_root", None),
                   job_root=getattr(args, "job_root", None),
                   bundle_dir=getattr(args, "bundle_dir", None), create=create)


def main(argv=None):
    # Local vLLM endpoints must not go through an inherited download proxy.
    bypass = ",".join(dict.fromkeys(x.strip() for x in (
        "127.0.0.1,localhost,::1," + os.getenv("no_proxy", "") + "," +
        os.getenv("NO_PROXY", "")).split(",") if x.strip()))
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = bypass
    # The coordinator must remain CUDA-free before any child import.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

    def add_common(parser, top=False):
        if top:
            parser.add_argument("--root", default=None)
            parser.add_argument("--config", default=None)
            parser.add_argument("--smoke-root", default=None)
            parser.add_argument("--job-root", default=None)
            parser.add_argument("--bundle-dir", default=None)
        else:
            parser.add_argument("--root", default=argparse.SUPPRESS)
            parser.add_argument("--config", default=argparse.SUPPRESS)
            parser.add_argument("--smoke-root", default=argparse.SUPPRESS)
            parser.add_argument("--job-root", default=argparse.SUPPRESS)
            parser.add_argument("--bundle-dir", default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        description="Resumable bootstrap for the dual4090 framework LoRA short test")
    add_common(parser, top=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="validate prerequisites and print resolution commands")
    add_common(p_check)
    p_check.add_argument("--json", action="store_true")
    p_run = sub.add_parser("run", help="execute bootstrap steps with resume-safe receipts")
    add_common(p_run)
    p_run.add_argument("--steps", default="cpu",
                       help="all|cpu|gpu|step1,step2,... (default: cpu)")
    p_run.add_argument("--resume", action="store_true", help="explicit resume alias")
    p_resume = sub.add_parser("resume", help="alias of run (all steps, skips verified receipts)")
    add_common(p_resume)
    p_resume.add_argument("--steps", default="all")
    for name in ("prepare-inputs", "prepare-adapter", "prepare-scoring-adam",
                 "prepare-bindings", "prepare-bundle", "plan"):
        p = sub.add_parser(name)
        add_common(p)
    p_step = sub.add_parser("step")
    add_common(p_step)
    p_step.add_argument("name", choices=ALL_STEPS)
    p_probes = sub.add_parser("run-probes", help="run all real two-card probes and verification")
    add_common(p_probes)
    p_final = sub.add_parser("final-preflight", help="strict post-smoke preflight")
    add_common(p_final)
    args = parser.parse_args(argv)
    layout = _prepare_layout(args, create=(args.command != "check"))
    if args.command == "check":
        report = diagnose(layout)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print_check(report)
        return 0 if report["ready_for_formal"] else 1
    if args.command in ("run", "resume"):
        steps = _steps_from_arg(getattr(args, "steps", "all"))
        state = _load_state(layout)
        for name in ALL_STEPS:
            if name not in steps:
                continue
            if name == "inputs":
                _run_step(layout, state, name, lambda: step_inputs(layout))
            elif name == "adapter":
                _run_step(layout, state, name, lambda: step_adapter(layout))
            elif name == "scoring-adam":
                _run_step(layout, state, name, lambda: step_scoring_adam(layout))
            elif name == "bindings":
                _run_step(layout, state, name, lambda: step_bindings(layout))
            elif name == "bundle":
                _run_step(layout, state, name, lambda: step_bundle(layout))
            elif name == "plan":
                _run_step(layout, state, name, lambda: step_plan(layout))
            elif name.startswith("probe-"):
                _run_step(layout, state, name, _make_probe_step(layout, state, name))
            elif name == "verify-smoke":
                _run_step(layout, state, name, lambda: _verify_smoke(layout, state))
            elif name == "final-preflight":
                _run_step(layout, state, name, lambda: _final_preflight(layout))
        return 0
    single_map = {
        "prepare-inputs": "inputs", "prepare-adapter": "adapter",
        "prepare-scoring-adam": "scoring-adam", "prepare-bindings": "bindings",
        "prepare-bundle": "bundle", "plan": "plan",
    }
    state = _load_state(layout)
    if args.command == "run-probes":
        for name in PROBE_STEPS:
            if name == "verify-smoke":
                _run_step(layout, state, name, lambda: _verify_smoke(layout, state))
            elif name == "final-preflight":
                _run_step(layout, state, name, lambda: _final_preflight(layout))
            else:
                _run_step(layout, state, name, _make_probe_step(layout, state, name))
        return 0
    if args.command == "final-preflight":
        _run_step(layout, state, "final-preflight", lambda: _final_preflight(layout))
        return 0
    if args.command == "step":
        name = args.name
        if name.startswith("probe-"):
            _run_step(layout, state, name, _make_probe_step(layout, state, name))
        elif name == "verify-smoke":
            _run_step(layout, state, name, lambda: _verify_smoke(layout, state))
        elif name == "final-preflight":
            _run_step(layout, state, name, lambda: _final_preflight(layout))
        else:
            callbacks = {
                "inputs": lambda: step_inputs(layout),
                "adapter": lambda: step_adapter(layout),
                "scoring-adam": lambda: step_scoring_adam(layout),
                "bindings": lambda: step_bindings(layout),
                "bundle": lambda: step_bundle(layout),
                "plan": lambda: step_plan(layout),
            }
            _run_step(layout, state, name, callbacks[name])
        return 0
    name = single_map.get(args.command)
    callbacks = {
        "inputs": lambda: step_inputs(layout),
        "adapter": lambda: step_adapter(layout),
        "scoring-adam": lambda: step_scoring_adam(layout),
        "bindings": lambda: step_bindings(layout),
        "bundle": lambda: step_bundle(layout),
        "plan": lambda: step_plan(layout),
    }
    _run_step(layout, state, name, callbacks[name])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
