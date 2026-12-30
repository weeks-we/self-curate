"""GIP+SC vector manifest, sharded atomic cache, and extraction entry."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np

from ..common import digest, read_json, sha256_file, write_json, write_jsonl
from ..errors import BaselineError, Codes
from . import inputs as gip_inputs
from .binding import derive_synthetic_from_manifest, strict_synthetic
from .encoder import (LOCK_SCHEMA, fingerprint_encoder_dir, load_encoder_lock,
                      load_local_encoder, verify_encoder_asset)

VECTOR_SCHEMA = "gip-sc-vector-manifest-v1"
COMPLETE_SCHEMA = "gip-sc-vector-complete-v1"
IMPLEMENTATION_FILES = ("inputs.py", "greedy.py", "vectors.py", "encoder.py", "selector.py")


def implementation_hash():
    root = Path(__file__).resolve().parent
    return digest({name: sha256_file(root / name) for name in IMPLEMENTATION_FILES if (root / name).is_file()})


def peak_rss_bytes():
    try:
        import psutil
        process = psutil.Process()
        info = process.memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except Exception:
        return None


def _torch():
    import torch
    return torch


def encoder_identity_from_lock(lock, *, dtype, device):
    return {
        "model_id": lock["repo_id"], "revision": lock["revision"],
        "model_type": lock["model_type"], "hidden_size": lock["hidden_size"],
        "max_position_embeddings": lock["max_position_embeddings"],
        "vocab_size": lock["vocab_size"], "weights_sha256": lock["weights_sha256"],
        "tokenizer_sha256": lock["tokenizer_sha256"],
        "config_sha256": lock["config_sha256"], "tree_sha256": lock["tree_sha256"],
        "synthetic": bool(lock.get("synthetic")),
        "dtype": dtype, "device": str(device).split(":")[0],
    }


def encoder_identity_from_config(method_config):
    enc = method_config.get("encoder") if isinstance(method_config, dict) else None
    if not isinstance(enc, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC config lacks encoder identity")
    required = ("model_id", "revision", "model_type", "hidden_size", "max_position_embeddings",
                "vocab_size", "weights_sha256", "tokenizer_sha256", "config_sha256", "tree_sha256")
    missing = [key for key in required if enc.get(key) in (None, "")]
    if missing:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC encoder identity is unresolved", missing=missing)
    if "synthetic" not in enc:
        raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC encoder config lacks explicit synthetic marker")
    synthetic = strict_synthetic(enc.get("synthetic"), field="methods.gip_sc.encoder.synthetic")
    if not synthetic:
        revision = str(enc.get("revision"))
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal GIP+SC needs a resolved 40-hex encoder revision")
    return {
        "model_id": enc["model_id"], "revision": enc["revision"],
        "model_type": enc["model_type"], "hidden_size": int(enc["hidden_size"]),
        "max_position_embeddings": int(enc["max_position_embeddings"]),
        "vocab_size": int(enc["vocab_size"]),
        "weights_sha256": enc["weights_sha256"], "tokenizer_sha256": enc["tokenizer_sha256"],
        "config_sha256": enc["config_sha256"], "tree_sha256": enc["tree_sha256"],
        "synthetic": synthetic,
        "dtype": str(method_config.get("dtype") or "float32"),
        "device": str(method_config.get("device") or "cpu").split(":")[0],
    }


def effective_max_length(configured, lock, tokenizer=None):
    hard_limit = int(lock["max_position_embeddings"])
    token_limit = getattr(tokenizer, "model_max_length", None) if tokenizer is not None else lock.get("tokenizer_model_max_length")
    if isinstance(token_limit, int) and 0 < token_limit < 10**9:
        hard_limit = min(hard_limit, token_limit)
    if configured is None:
        chosen = hard_limit
    else:
        if isinstance(configured, bool) or not isinstance(configured, int) or configured < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC max_length must be a positive integer")
        if configured > hard_limit:
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC max_length exceeds encoder/tokenizer support",
                                max_length=configured, supported=hard_limit)
        chosen = int(configured)
    return int(chosen), hard_limit


def vector_identity(pool, *, lock, dtype, device, input_view, max_length, chunking,
                    pooling="masked_mean_last_hidden_state"):
    inp = gip_inputs.input_identity(pool, input_view=input_view)
    enc = encoder_identity_from_lock(lock, dtype=dtype, device=device)
    return {
        "schema": "gip-sc-vector-identity-v1",
        "domain": str(pool.domain),
        "canonical_pool_identity": inp["canonical_pool_identity"],
        "ordered_ids_hash": inp["ordered_ids_hash"],
        "content_hashes_hash": inp["content_hashes_hash"],
        "input_hashes_hash": inp["input_hashes_hash"],
        "input_view": input_view,
        "serialization_version": gip_inputs.SERIALIZATION_VERSION,
        "encoder": enc,
        "pooling": pooling,
        "special_tokens": "tokenizer_default_included" if chunking == "reject_over_length" else "content_tokens_only_per_chunk",
        "precision": "vectors_float32_compute_float64_residual",
        "max_length": int(max_length),
        "chunking": chunking,
        "dimension": int(enc["hidden_size"]),
        "vector_implementation_hash": implementation_hash(),
        "synthetic": strict_synthetic(lock.get("synthetic"), field="vector lock synthetic"),
    }


def expected_identity_from_config(pool, method_config):
    enc = encoder_identity_from_config(method_config)
    lock_stub = {
        "repo_id": enc["model_id"], "revision": enc["revision"],
        "model_type": enc["model_type"], "hidden_size": enc["hidden_size"],
        "max_position_embeddings": enc["max_position_embeddings"],
        "vocab_size": enc["vocab_size"], "weights_sha256": enc["weights_sha256"],
        "tokenizer_sha256": enc["tokenizer_sha256"],
        "config_sha256": enc["config_sha256"], "tree_sha256": enc["tree_sha256"],
        "synthetic": enc["synthetic"],
    }
    configured_max = method_config.get("max_length")
    hard = int(enc["max_position_embeddings"])
    if configured_max is None:
        effective = hard
    else:
        if isinstance(configured_max, bool) or not isinstance(configured_max, int) or configured_max < 1 or configured_max > hard:
            raise BaselineError(Codes.INVALID_CONFIG, "Invalid GIP+SC max_length in config",
                                max_length=configured_max, supported=hard)
        effective = int(configured_max)
    chunking = str(method_config.get("chunking") or "reject_over_length")
    if chunking not in ("reject_over_length", "length_weighted_v1"):
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown GIP+SC chunking variant", chunking=chunking)
    return vector_identity(
        pool, lock=lock_stub, dtype=enc["dtype"], device=enc["device"],
        input_view=str(method_config.get("input_view") or "paper_v1"),
        max_length=effective, chunking=chunking,
        pooling=str(method_config.get("pooling") or "masked_mean_last_hidden_state"),
    )


def load_vector_manifest(root):
    root = Path(root)
    manifest_path = root / "manifest.json"
    complete_path = root / "complete.json"
    if not manifest_path.is_file() or not complete_path.is_file():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC vector cache is incomplete", path=str(root))
    complete = read_json(complete_path)
    if complete.get("schema") != COMPLETE_SCHEMA or complete.get("status") != "completed":
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector completion marker is invalid", path=str(root))
    if sha256_file(manifest_path) != complete.get("manifest_sha256"):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector manifest hash changed", path=str(root))
    manifest = read_json(manifest_path)
    if manifest.get("schema") != VECTOR_SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC vector manifest schema")
    if manifest.get("manifest_hash") != digest({k: v for k, v in manifest.items() if k != "manifest_hash"}):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector manifest identity changed")
    synthetic = derive_synthetic_from_manifest(manifest, complete=complete,
                                               context="vector cache")
    if manifest.get("encoder_identity") != (manifest.get("vector_identity") or {}).get("encoder"):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector encoder identities disagree")
    if complete.get("vector_identity_hash") != manifest.get("vector_identity_hash"):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector completion identity differs from manifest")
    if complete.get("shape") != manifest.get("shape") or int(complete.get("rows", -1)) != int((manifest.get("shape") or [0])[0]):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector completion shape/rows differ from manifest")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector shards are missing")
    if list(complete.get("shards") or []) != [shard.get("path") for shard in shards]:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector completion shard set differs from manifest")
    total = int(manifest.get("shape", [0, 0])[0])
    expected_start = 0
    for shard in shards:
        path = root / shard["path"]
        if not path.is_file() or sha256_file(path) != shard.get("sha256"):
            raise BaselineError(Codes.INTEGRITY, "GIP+SC vector shard checksum mismatch", path=str(path))
        matrix = np.load(path, allow_pickle=False, mmap_mode="r")
        if list(matrix.shape) != list(shard.get("shape")) or matrix.dtype != np.dtype("float32"):
            raise BaselineError(Codes.INTEGRITY, "GIP+SC vector shard shape/dtype changed", path=str(path))
        if int(shard.get("start")) != expected_start or int(shard.get("rows")) != matrix.shape[0]:
            raise BaselineError(Codes.INTEGRITY, "GIP+SC vector shard ranges changed")
        expected_start += matrix.shape[0]
    if expected_start != total or total != len(manifest.get("ids") or []):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector row count differs from IDs")
    if manifest.get("vector_identity_hash") != digest(manifest.get("vector_identity") or {}):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC vector identity hash mismatch")
    return manifest, root


class ShardVectorReader:
    def __init__(self, manifest, root):
        self.manifest = manifest
        self.root = Path(root)
        self.ids = tuple(manifest["ids"])
        self.matrix_shape = tuple(int(v) for v in manifest["shape"])
        self.dimension = int(self.matrix_shape[1])
        if self.dimension != int(manifest["vector_identity"]["dimension"]):
            raise BaselineError(Codes.INTEGRITY, "GIP+SC vector dimension differs from identity")
        self._shards = []
        for shard in manifest["shards"]:
            matrix = np.load(self.root / shard["path"], allow_pickle=False, mmap_mode="r")
            self._shards.append((int(shard["start"]), int(shard["start"]) + int(shard["rows"]), matrix))

    @property
    def shape(self):
        return self.matrix_shape

    def iter_chunks(self, chunk_rows=4096):
        limit = int(chunk_rows)
        for start, end, matrix in self._shards:
            cursor = 0
            while cursor < (end - start):
                take = min(limit, (end - start) - cursor)
                yield start + cursor, matrix[cursor:cursor + take]
                cursor += take

    def row(self, index):
        if index < 0 or index >= self.shape[0]:
            raise IndexError(index)
        for start, end, matrix in self._shards:
            if start <= index < end:
                return np.asarray(matrix[index - start], dtype=np.float64)
        raise IndexError(index)

    def validate_all_finite(self):
        for _, chunk in self.iter_chunks(8192):
            if not np.isfinite(chunk).all():
                raise BaselineError(Codes.INVALID_SCORE, "GIP+SC vector cache contains non-finite values")


def _tokenizer_max_length(tokenizer, configured, lock):
    possible = getattr(tokenizer, "model_max_length", None)
    if isinstance(possible, int) and 0 < possible < 10**9:
        return int(possible)
    stored = lock.get("tokenizer_model_max_length")
    if isinstance(stored, int) and 0 < stored < 10**9:
        return int(stored)
    return int(lock["max_position_embeddings"])


def _normalize_rows(rows):
    torch = _torch()
    vectors = rows.to(dtype=torch.float32)
    if not torch.isfinite(vectors).all():
        raise BaselineError(Codes.INVALID_SCORE, "Encoder produced NaN/Inf")
    norms = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or bool((norms <= 0).any()):
        raise BaselineError(Codes.INVALID_SCORE, "Encoder produced zero-norm or non-finite vectors")
    normalized = vectors / norms
    result = normalized.detach().cpu().numpy()
    if result.dtype != np.float32 or not np.isfinite(result).all():
        raise BaselineError(Codes.INVALID_SCORE, "Normalized vectors are invalid")
    return result.astype(np.float32, copy=False)


def _encode_normal_batch(model, tokenizer, texts, *, device, max_length, expected_dim):
    torch = _torch()
    encoded = tokenizer(texts, padding=True, truncation=False, return_tensors="pt",
                        return_attention_mask=True)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    if input_ids.ndim != 2 or input_ids.shape[0] != len(texts):
        raise BaselineError(Codes.INVALID_SCORE, "Tokenizer mask shape invalid")
    if int(input_ids.shape[1]) > max_length:
        raise BaselineError(Codes.INVALID_POOL, "Input exceeds configured max_length; truncation is forbidden",
                            max_length=max_length, observed=int(input_ids.shape[1]))
    if not bool((attention_mask.sum(dim=1) > 0).all()):
        raise BaselineError(Codes.INVALID_SCORE, "Invalid empty attention mask")
    with torch.inference_mode():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
    hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
    if hidden.ndim != 3 or int(hidden.shape[2]) != int(expected_dim):
        raise BaselineError(Codes.INVALID_SCORE, "Encoder output dimension invalid",
                            expected=int(expected_dim), observed=list(hidden.shape))
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp_min(1)
    pooled = summed / count
    return _normalize_rows(pooled), int(input_ids.shape[1])


def _encode_chunked_row(model, tokenizer, text, *, device, max_length, expected_dim):
    torch = _torch()
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    if not isinstance(ids, list) or not ids:
        raise BaselineError(Codes.INVALID_POOL, "Chunked row has no content tokens")
    vectors = []
    weights = []
    for start in range(0, len(ids), max_length):
        chunk = ids[start:start + max_length]
        if not chunk:
            continue
        input_ids = torch.tensor([chunk], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            output = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        if hidden.ndim != 3 or int(hidden.shape[2]) != int(expected_dim):
            raise BaselineError(Codes.INVALID_SCORE, "Chunk encoder output dimension invalid")
        pooled = hidden.mean(dim=1)
        normalized = _normalize_rows(pooled)[0]
        vectors.append(normalized.astype(np.float64))
        weights.append(len(chunk))
    combined = np.average(np.stack(vectors, axis=0), axis=0, weights=np.asarray(weights, dtype=np.float64))
    norm = float(np.linalg.norm(combined))
    if not math.isfinite(norm) or norm <= 0:
        raise BaselineError(Codes.INVALID_SCORE, "Chunked L2 normalization failed")
    return (combined / norm).astype(np.float32), len(ids), len(vectors)


def _preflight_token_lengths(pool, tokenizer, *, input_view, chunking, max_length):
    over = []
    lengths = []
    for example in sorted(pool.examples(), key=lambda item: item.sample_id):
        text, _ = gip_inputs.serialize_example(example, input_view=input_view)
        tokens = tokenizer(text, add_special_tokens=(chunking == "reject_over_length"),
                           truncation=False)["input_ids"]
        length = len(tokens)
        lengths.append(length)
        if chunking == "reject_over_length" and (length < 1 or length > max_length):
            over.append((example.sample_id, length))
    if over:
        raise BaselineError(
            Codes.INVALID_POOL,
            "GIP+SC input token length exceeds encoder support; no silent truncation",
            missing_or_overlong=len(over), first_id=over[0][0], first_length=over[0][1],
            max_length=max_length, min_length=min(lengths) if lengths else None,
            max_observed=max(lengths) if lengths else None, stats_count=len(lengths),
        )
    return lengths


def _atomic_save_npy(path, matrix):
    path = Path(path)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def extract_vectors(*, pool, encoder_model, encoder_lock, output, device="cpu", batch_size=32,
                    max_length=None, input_view="paper_v1", chunking="reject_over_length",
                    dtype="float32", shard_rows=4096, resume=False,
                    allow_synthetic_test_encoder=False):
    if chunking not in ("reject_over_length", "length_weighted_v1"):
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown GIP+SC chunking variant", chunking=chunking)
    if input_view not in gip_inputs.INPUT_SCHEMES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown GIP+SC input view", input_view=input_view)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "batch_size must be positive")
    if isinstance(shard_rows, bool) or not isinstance(shard_rows, int) or shard_rows < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "shard_rows must be positive")
    output = Path(output)
    lock = load_encoder_lock(encoder_lock)
    verify_encoder_asset(encoder_model, lock, allow_synthetic=bool(allow_synthetic_test_encoder))
    if lock.get("synthetic") and not allow_synthetic_test_encoder:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Synthetic encoder requires explicit --allow-synthetic-test-encoder")
    configured_max = max_length
    hard_limit = int(lock["max_position_embeddings"])
    stored_tok_max = lock.get("tokenizer_model_max_length")
    if isinstance(stored_tok_max, int) and 0 < stored_tok_max < 10**9:
        hard_limit = min(hard_limit, stored_tok_max)
    if configured_max is None:
        chosen_max = hard_limit
    else:
        if configured_max > hard_limit or configured_max < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "max_length outside encoder support",
                                max_length=configured_max, supported=hard_limit)
        chosen_max = int(configured_max)
    inp = gip_inputs.input_identity(pool, input_view=input_view)
    identity = vector_identity(
        pool, lock=lock, dtype=dtype, device=device, input_view=input_view,
        max_length=chosen_max, chunking=chunking,
        pooling="masked_mean_last_hidden_state",
    )
    identity_hash = digest(identity)
    # Cache hit: never load the encoder model/tokenizer and never recompute.
    if (output / "complete.json").is_file():
        manifest, root = load_vector_manifest(output)
        if manifest.get("vector_identity_hash") != identity_hash or manifest.get("vector_identity") != identity:
            raise BaselineError(Codes.STALE_CACHE, "Existing GIP+SC vector cache belongs to another request",
                                output=str(output), expected_identity_hash=identity_hash,
                                actual_identity_hash=manifest.get("vector_identity_hash"))
        return {"status": "completed", "cached": True, "output": str(root.resolve()),
                "manifest": str((root / "manifest.json").resolve()), "vector_identity_hash": identity_hash,
                "rows": len(manifest["ids"]), "dimension": int(manifest["shape"][1]),
                "encoder_loads": 0, "forward_batches": 0, "rows_encoded": 0,
                "metrics": manifest.get("metrics") or {}}
    partial_path = output / "plan.partial.json"
    existing_shards = {}
    if output.exists() and any(output.iterdir()) and not resume:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Incomplete vector output exists; pass --resume", output=str(output))
    if resume and partial_path.is_file():
        partial = read_json(partial_path)
        if partial.get("vector_identity_hash") != identity_hash or partial.get("vector_identity") != identity:
            raise BaselineError(Codes.STALE_CACHE, "Partial vector output belongs to another identity", output=str(output))
        for shard in partial.get("shards") or []:
            path = output / shard["path"]
            if path.is_file() and sha256_file(path) == shard["sha256"]:
                existing_shards[int(shard["start"])] = shard
    elif resume and output.exists() and any(output.iterdir()):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Partial vector plan is missing; cannot resume safely", output=str(output))
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".vector-extract.lock"
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC vector extraction lock exists", path=str(lock_path))
    os.close(descriptor)
    started = time.perf_counter()
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(encoder_model, local_files_only=True)
        chosen_max = min(chosen_max, _tokenizer_max_length(tokenizer, chosen_max, lock))
        if configured_max is not None and chosen_max < int(configured_max):
            raise BaselineError(Codes.INVALID_CONFIG, "Configured max_length exceeds tokenizer support",
                                max_length=configured_max, supported=chosen_max)
        identity = vector_identity(
            pool, lock=lock, dtype=dtype, device=device, input_view=input_view,
            max_length=chosen_max, chunking=chunking,
            pooling="masked_mean_last_hidden_state",
        )
        identity_hash = digest(identity)
        rows = sorted(pool.examples(), key=lambda item: item.sample_id)
        lengths = _preflight_token_lengths(pool, tokenizer, input_view=input_view,
                                           chunking=chunking, max_length=chosen_max)
        shard_specs = []
        for start in range(0, len(rows), shard_rows):
            end = min(len(rows), start + shard_rows)
            shard_specs.append({"path": f"shard-{len(shard_specs):06d}.npy",
                                "start": start, "end": end, "rows": end - start,
                                "shape": [end - start, int(lock["hidden_size"])],
                                "dtype": "float32", "sha256": None})
        for spec in shard_specs:
            prior = existing_shards.get(spec["start"])
            if prior is not None and prior.get("sha256"):
                spec["sha256"] = prior["sha256"]
        partial = {"schema": "gip-sc-vector-plan-v1", "vector_identity": identity,
                   "vector_identity_hash": identity_hash, "shards": shard_specs,
                   "ids": [item.sample_id for item in rows]}
        write_json(partial_path, partial)
        missing_specs = [spec for spec in shard_specs if spec["start"] not in existing_shards]
        encoder_loads = 0
        forward_batches = 0
        rows_encoded = 0
        if missing_specs:
            tokenizer_local, model = load_local_encoder(encoder_model, device=device, dtype=dtype)
            encoder_loads = 1
            model_dim = int(getattr(model.config, "hidden_size", 0))
            if model_dim != int(lock["hidden_size"]):
                raise BaselineError(Codes.INVALID_SCORE, "Encoder hidden size differs from lock")
            for spec in missing_specs:
                start, end = spec["start"], spec["end"]
                buffers = []
                cursor = start
                while cursor < end:
                    stop = min(end, cursor + batch_size)
                    batch_examples = rows[cursor:stop]
                    texts, _ = zip(*(gip_inputs.serialize_example(item, input_view=input_view)
                                     for item in batch_examples))
                    if chunking == "reject_over_length":
                        batch_vectors, _max_tok = _encode_normal_batch(
                            model, tokenizer_local, list(texts), device=device,
                            max_length=chosen_max, expected_dim=lock["hidden_size"])
                        forward_batches += 1
                        rows_encoded += len(batch_examples)
                        buffers.append(batch_vectors)
                    else:
                        for text in texts:
                            vec, _n_tokens, chunks = _encode_chunked_row(
                                model, tokenizer_local, text, device=device,
                                max_length=chosen_max, expected_dim=lock["hidden_size"])
                            forward_batches += max(1, chunks)
                            rows_encoded += 1
                            buffers.append(vec.reshape(1, -1))
                    cursor = stop
                matrix = np.concatenate(buffers, axis=0).astype(np.float32, copy=False)
                if list(matrix.shape) != spec["shape"] or not np.isfinite(matrix).all():
                    raise BaselineError(Codes.INVALID_SCORE, "Extracted shard has invalid shape/values")
                path = output / spec["path"]
                _atomic_save_npy(path, matrix)
                spec["sha256"] = sha256_file(path)
                existing_shards[spec["start"]] = spec
                write_json(partial_path, partial)
        for spec in shard_specs:
            path = output / spec["path"]
            if not path.is_file() or spec["sha256"] is None:
                raise BaselineError(Codes.INTEGRITY, "GIP+SC shard was not produced", path=str(path))
            if sha256_file(path) != spec["sha256"]:
                raise BaselineError(Codes.INTEGRITY, "GIP+SC shard checksum changed after write", path=str(path))
        elapsed = time.perf_counter() - started
        manifest = {
            "schema": VECTOR_SCHEMA,
            "domain": str(pool.domain),
            "ids": [item.sample_id for item in rows],
            "shape": [len(rows), int(lock["hidden_size"])],
            "dtype": "float32",
            "shards": shard_specs,
            "vector_identity": identity,
            "vector_identity_hash": identity_hash,
            "input_view": input_view,
            "serialization_version": gip_inputs.SERIALIZATION_VERSION,
            "input_identity_hash": inp["input_identity_hash"],
            "ordered_ids_hash": inp["ordered_ids_hash"],
            "content_hashes_hash": inp["content_hashes_hash"],
            "input_hashes_hash": inp["input_hashes_hash"],
            "canonical_pool_identity": inp["canonical_pool_identity"],
            "source_pool_fingerprint": pool.fingerprint(),
            "source_pool_sha256": pool.manifest.get("pool_sha256"),
            "row_content_hashes": [item.content_hash for item in rows],
            "row_input_hashes": [row["input_sha256"] for row in inp["rows"]],
            "row_metadata": [row["meta"] for row in inp["rows"]],
            "deidentified_samples": inp.get("deidentified_samples"),
            "encoder_identity": identity["encoder"],
            "encoder_lock_schema": LOCK_SCHEMA,
            "synthetic": strict_synthetic(lock.get("synthetic"), field="encoder lock synthetic"),
            "metrics": {
                "rows": len(rows), "dimension": int(lock["hidden_size"]),
                "effective_token_lengths": {"count": len(lengths),
                                            "min": min(lengths) if lengths else None,
                                            "max": max(lengths) if lengths else None,
                                            "sum": int(sum(lengths))},
                "rows_encoded": rows_encoded, "forward_batches": forward_batches,
                "encoder_loads": encoder_loads,
                "encode_wall_seconds": elapsed,
                "peak_rss_bytes": peak_rss_bytes(),
                "max_length": chosen_max, "chunking": chunking,
                "dtype": dtype, "device": str(device),
                "shard_rows": shard_rows,
                "precision_note": "ModernBERT encoder eval/inference_mode masked mean, L2 row normalize, stored float32; selection uses float64 residual",
            },
        }
        manifest["manifest_hash"] = digest({k: v for k, v in manifest.items() if k != "manifest_hash"})
        write_json(output / "manifest.json", manifest)
        complete = {
            "schema": COMPLETE_SCHEMA, "status": "completed",
            "vector_identity_hash": identity_hash,
            "manifest_sha256": sha256_file(output / "manifest.json"),
            "shape": manifest["shape"], "rows": len(rows),
            "shards": [spec["path"] for spec in shard_specs],
            "synthetic": strict_synthetic(lock.get("synthetic"), field="encoder lock synthetic"),
        }
        write_json(output / "complete.json", complete)
        try:
            partial_path.unlink()
        except FileNotFoundError:
            pass
        return {"status": "completed", "cached": False, "output": str(output.resolve()),
                "manifest": str((output / "manifest.json").resolve()),
                "vector_identity_hash": identity_hash, "rows": len(rows),
                "dimension": int(lock["hidden_size"]), "encoder_loads": encoder_loads,
                "forward_batches": forward_batches, "rows_encoded": rows_encoded,
                "metrics": manifest["metrics"]}
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def preflight_vectors(*, pool, encoder_model, encoder_lock, input_view="paper_v1",
                      chunking="reject_over_length", max_length=None, allow_synthetic_test_encoder=False,
                      vector_manifest=None):
    lock = load_encoder_lock(encoder_lock)
    verify_encoder_asset(encoder_model, lock, allow_synthetic=bool(allow_synthetic_test_encoder))
    if lock.get("synthetic") and not allow_synthetic_test_encoder:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Synthetic encoder requires explicit test flag")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(encoder_model, local_files_only=True)
    hard = int(lock["max_position_embeddings"])
    if max_length is None:
        eff = hard
    else:
        eff = effective_max_length(int(max_length), lock, tokenizer)[0]
    inp = gip_inputs.input_identity(pool, input_view=input_view)
    identity = vector_identity(pool, lock=lock, dtype="float32", device="cpu",
                               input_view=input_view, max_length=eff, chunking=chunking)
    lengths = _preflight_token_lengths(pool, tokenizer, input_view=input_view,
                                       chunking=chunking, max_length=eff)
    result = {"status": "ready", "domain": pool.domain, "rows": len(pool),
              "max_length": eff, "supported_max_length": min(hard, _tokenizer_max_length(tokenizer, eff, lock)),
              "token_lengths": {"min": min(lengths), "max": max(lengths), "sum": sum(lengths)},
              "vector_identity_hash": digest(identity), "synthetic": bool(lock.get("synthetic"))}
    if vector_manifest:
        manifest, _ = load_vector_manifest(vector_manifest)
        result["existing_vector_manifest_compatible"] = manifest.get("vector_identity_hash") == result["vector_identity_hash"]
        if not result["existing_vector_manifest_compatible"]:
            raise BaselineError(Codes.STALE_CACHE, "Existing vector manifest differs from preflight identity",
                                expected=result["vector_identity_hash"],
                                actual=manifest.get("vector_identity_hash"))
        result["vector_manifest"] = str(Path(vector_manifest).resolve())
    return result
