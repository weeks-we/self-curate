"""Local ModernBERT encoder lock and extraction helpers for GIP+SC."""
from __future__ import annotations
import json
import os
import time
from pathlib import Path

from ..common import digest, read_json, sha256_file, write_json
from ..errors import BaselineError, Codes

LOCK_SCHEMA = "gip-sc-encoder-lock-v1"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
TOKENIZER_MARKERS = ("tokenizer", "vocab", "merges", "special_tokens", "chat_template")


def _files(root):
    root = Path(root)
    if not root.is_dir():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Encoder directory is missing", path=str(root))
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "encoder-lock.json":
            rows.append({"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
                         "bytes": path.stat().st_size})
    if not rows:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Encoder directory is empty", path=str(root))
    return rows


def fingerprint_encoder_dir(root):
    root = Path(root)
    files = _files(root)
    if not (root / "config.json").is_file():
        raise BaselineError(Codes.INVALID_POOL, "Encoder needs config.json", path=str(root))
    weights = [row for row in files if row["path"].lower().endswith(WEIGHT_SUFFIXES)]
    tokenizer_files = [row for row in files if any(m in row["path"].lower() for m in TOKENIZER_MARKERS)]
    if not weights:
        raise BaselineError(Codes.INVALID_POOL, "Encoder has no weight file", path=str(root))
    if not tokenizer_files:
        raise BaselineError(Codes.INVALID_POOL, "Encoder has no tokenizer files", path=str(root))
    config = read_json(root / "config.json")
    tokenizer_max = None
    tok_cfg_path = root / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            possible = read_json(tok_cfg_path).get("model_max_length")
            if isinstance(possible, int) and 0 < possible < 10**9:
                tokenizer_max = possible
        except Exception:
            tokenizer_max = None
    return {
        "files": files,
        "tree_sha256": digest({row["path"]: row["sha256"] for row in files}),
        "weights_sha256": digest({row["path"]: row["sha256"] for row in weights}),
        "tokenizer_sha256": digest({row["path"]: row["sha256"] for row in tokenizer_files}),
        "config_sha256": sha256_file(root / "config.json"),
        "tokenizer_files": [row["path"] for row in tokenizer_files],
        "weight_files": [row["path"] for row in weights],
        "model_type": config.get("model_type"),
        "hidden_size": config.get("hidden_size"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "tokenizer_model_max_length": tokenizer_max,
        "vocab_size": config.get("vocab_size"),
    }


def write_encoder_lock(model_dir, output, *, repo_id, revision, synthetic=False):
    fp = fingerprint_encoder_dir(model_dir)
    if not synthetic and (not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)):
        raise BaselineError(Codes.INVALID_CONFIG, "Formal encoder lock needs the resolved 40-hex commit revision",
                            revision=revision)
    if fp["model_type"] != "modernbert":
        raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC encoder must be ModernBERT", model_type=fp["model_type"])
    lock = {
        "schema": LOCK_SCHEMA, "synthetic": bool(synthetic), "repo_id": str(repo_id),
        "revision": str(revision), "model_dir": str(Path(model_dir).resolve()),
        **{k: v for k, v in fp.items() if k != "files"}, "files": fp["files"],
        "local_files_only": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    lock["lock_hash"] = digest({k: v for k, v in lock.items() if k != "lock_hash"})
    write_json(output, lock)
    return lock


def load_encoder_lock(path):
    lock = read_json(path)
    if lock.get("schema") != LOCK_SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported encoder lock schema", path=str(path))
    if lock.get("lock_hash") != digest({k: v for k, v in lock.items() if k != "lock_hash"}):
        raise BaselineError(Codes.INTEGRITY, "Encoder lock hash changed", path=str(path))
    if type(lock.get("synthetic")) is not bool:
        raise BaselineError(Codes.INTEGRITY, "Encoder lock lacks an explicit synthetic marker",
                            path=str(path), value=repr(lock.get("synthetic")))
    return lock


def verify_encoder_asset(model_dir, lock, *, allow_synthetic=False):
    if lock.get("synthetic") and not allow_synthetic:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Synthetic test encoder is forbidden in formal mode")
    if not lock.get("synthetic"):
        revision = str(lock.get("revision") or "")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal encoder identity lacks a real resolved commit revision")
    fp = fingerprint_encoder_dir(model_dir)
    for key in ("tree_sha256", "weights_sha256", "tokenizer_sha256", "config_sha256",
                "model_type", "hidden_size", "max_position_embeddings", "vocab_size",
                "tokenizer_model_max_length"):
        if fp.get(key) != lock.get(key):
            raise BaselineError(Codes.STALE_CACHE, "Encoder asset differs from its frozen lock",
                                field=key, expected=lock.get(key), actual=fp.get(key))
    return fp


def freeze_encoder_asset(repo_id, revision, output, *, download=False):
    """Preparation-side network helper: resolve actual commit and freeze files.

    Runtime consumers use local_files_only and never call this function.
    """
    if not download:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Encoder freezing needs --download on a network-enabled preparation host; runtime stays local",
                            repo_id=repo_id, revision=revision)
    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception as exc:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "huggingface_hub is required to freeze the encoder") from exc
    api = HfApi()
    info = api.model_info(repo_id=repo_id, revision=revision)
    commit = info.sha
    if not commit:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "HuggingFace did not resolve an encoder commit", repo_id=repo_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=commit, local_dir=str(output), local_files_only=False)
    lock = write_encoder_lock(output, output / "encoder-lock.json", repo_id=repo_id,
                              revision=commit, synthetic=False)
    return lock


def load_local_encoder(model_dir, *, device="cpu", dtype="float32"):
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "transformers/torch are required for GIP+SC vector extraction") from exc
    if dtype not in ("float32", "float16", "bfloat16"):
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported encoder dtype", dtype=dtype)
    if device not in ("cpu",) and not str(device).startswith("cuda"):
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported encoder device", device=device)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "CUDA device requested but unavailable")
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch_dtype)
    model.to(device)
    model.eval()
    return tokenizer, model
