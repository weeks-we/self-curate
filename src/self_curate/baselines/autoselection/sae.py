"""SAE/MONA identity, producer and consumer contracts.

Upstream AutoSelection relies on a model-specific sparse autoencoder.  A public
SAE for another model/revision, a different layer, or an unverified weight file
is *not* the same object and must never be substituted with hidden-state cosine
or zero-filled features.  This module validates identity, produces sparse
features from an explicit encoder, binds target vectors, and checks feature
manifests before the search consumes them.

Nothing here trains an SAE or downloads weights.  The ``produce_*`` helpers
require a validated local checkout/weight hash; test fixtures must be marked
synthetic by the caller and are never accepted as a formal publication.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..common import digest, read_json, sha256_file, write_json
from ..errors import BaselineError, Codes

HASH = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
LAYER_IN_HOOK = re.compile(r"(?:^|[._])(\d+)(?:[._]|$)")
WEIGHT_SUFFIXES = (".safetensors", ".pt", ".pth", ".bin", ".ckpt")
TOP_K_ARCHITECTURES = ("topk", "batchtopk", "batch_topk", "top_k")


@dataclass(frozen=True)
class SAEIdentity:
    base_model_id: str
    revision: str
    layer: int
    hook_module: str
    activation_dim: int
    dict_size: int
    normalization: str
    path: str
    sha256: str
    training_data: str | None = None
    external: bool = False
    external_source: str | None = None
    # Optional but required for strict/formal release acceptance.
    repo_id: str | None = None
    repo_commit: str | None = None
    architecture: str | None = None
    top_k: int | None = None
    hook_output: str | None = None
    dtype: str | None = None
    feature_index_semantics: str | None = None
    weights_filename: str | None = None
    target_vectors_path: str | None = None
    target_vectors_sha256: str | None = None
    synthetic_fixture: bool = False
    notes: str | None = None

    def to_dict(self):
        return {
            "base_model_id": self.base_model_id,
            "revision": self.revision,
            "layer": self.layer,
            "hook_module": self.hook_module,
            "activation_dim": self.activation_dim,
            "dict_size": self.dict_size,
            "normalization": self.normalization,
            "path": self.path,
            "sha256": self.sha256,
            "training_data": self.training_data,
            "external": self.external,
            "external_source": self.external_source,
            "repo_id": self.repo_id,
            "repo_commit": self.repo_commit,
            "architecture": self.architecture,
            "top_k": self.top_k,
            "hook_output": self.hook_output,
            "dtype": self.dtype,
            "feature_index_semantics": self.feature_index_semantics,
            "weights_filename": self.weights_filename,
            "target_vectors_path": self.target_vectors_path,
            "target_vectors_sha256": self.target_vectors_sha256,
            "synthetic_fixture": self.synthetic_fixture,
            "notes": self.notes,
        }

    @property
    def identity_hash(self):
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "SAE identity must be an object")
        required = ("base_model_id", "revision", "layer", "hook_module",
                    "activation_dim", "dict_size", "normalization", "path", "sha256")
        missing = [key for key in required if key not in value]
        if missing:
            raise BaselineError(Codes.INVALID_CONFIG, "SAE identity is incomplete", missing=missing)
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise BaselineError(Codes.INVALID_CONFIG, "SAE identity has unknown fields", keys=unknown)
        return cls(**{key: value.get(key) for key in cls.__dataclass_fields__})


def _identity_dict(identity):
    if isinstance(identity, SAEIdentity):
        return identity
    if isinstance(identity, dict):
        return SAEIdentity.from_dict(identity)
    raise BaselineError(Codes.INVALID_CONFIG, "SAE identity must be SAEIdentity or object")


def _find_weight_file(path, weights_filename=None):
    path = Path(path)
    if not path.exists():
        return None
    if path.is_file():
        return path
    if weights_filename:
        candidate = path / weights_filename
        return candidate if candidate.is_file() else None
    candidates = sorted(item for item in path.rglob("*")
                        if item.is_file() and item.suffix.lower() in WEIGHT_SUFFIXES)
    if len(candidates) == 1:
        return candidates[0]
    return None


def local_weights_sha256(path, weights_filename=None):
    """Return the SHA-256 of one unambiguous local weights file."""
    candidate = _find_weight_file(path, weights_filename)
    if candidate is None:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "SAE weights file is not present or cannot be identified uniquely",
            path=str(path), weights_filename=weights_filename,
        )
    return sha256_file(candidate), candidate


def validate(identity, *, target_model_id, target_revision, require_local=True,
             require_release=False, allow_synthetic=False):
    """Validate SAE identity against the target model and on-disk weights.

    ``require_release`` additionally requires repository id/commit, architecture
    and feature-index semantics.  ``allow_synthetic`` is only for explicit local
    contract tests and stamps the result with ``synthetic_fixture=True``.
    """
    identity = _identity_dict(identity)
    if identity.synthetic_fixture and not allow_synthetic:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Synthetic SAE fixture cannot be used as a formal model asset",
            path=identity.path,
        )
    if identity.base_model_id != target_model_id or identity.revision != target_revision:
        raise BaselineError(
            Codes.STALE_CACHE,
            "SAE was trained for another model/revision",
            sae_model=identity.base_model_id,
            sae_revision=identity.revision,
            target_model=target_model_id,
            target_revision=target_revision,
        )
    if isinstance(identity.layer, bool) or not isinstance(identity.layer, int) or identity.layer < 0:
        raise BaselineError(Codes.INVALID_CONFIG, "SAE layer must be a non-negative integer", value=identity.layer)
    if not isinstance(identity.hook_module, str) or not identity.hook_module.strip():
        raise BaselineError(Codes.INVALID_CONFIG, "SAE hook must be declared")
    layer_tokens = [int(token) for token in LAYER_IN_HOOK.findall(identity.hook_module)]
    if layer_tokens and identity.layer not in layer_tokens:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "SAE hook layer token disagrees with declared layer",
            layer=identity.layer, hook_module=identity.hook_module,
        )
    if not isinstance(identity.normalization, str) or not identity.normalization.strip():
        raise BaselineError(Codes.INVALID_CONFIG, "SAE normalization must be declared")
    for name in ("activation_dim", "dict_size"):
        value = getattr(identity, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, f"SAE {name} must be a positive integer", value=value)
    if not isinstance(identity.sha256, str) or not HASH.match(identity.sha256):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE sha256 must be a 64-hex digest")
    if identity.repo_commit is not None and not COMMIT.match(str(identity.repo_commit)):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE repository commit must be a 40-hex SHA")
    architecture = (identity.architecture or "").lower()
    if architecture:
        if architecture in TOP_K_ARCHITECTURES:
            if isinstance(identity.top_k, bool) or not isinstance(identity.top_k, int) \
                    or identity.top_k < 1 or identity.top_k > identity.dict_size:
                raise BaselineError(Codes.INVALID_CONFIG,
                                    "Top-k SAE requires positive integer top_k <= dict_size",
                                    architecture=identity.architecture, top_k=identity.top_k)
        elif identity.top_k is not None:
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Non-top-k SAE must not claim a top_k",
                                architecture=identity.architecture, top_k=identity.top_k)
    if require_release:
        missing = []
        if not identity.repo_id:
            missing.append("repo_id")
        if not identity.repo_commit:
            missing.append("repo_commit")
        if not identity.architecture:
            missing.append("architecture")
        if not identity.feature_index_semantics:
            missing.append("feature_index_semantics")
        if architecture in TOP_K_ARCHITECTURES and identity.top_k is None:
            missing.append("top_k")
        if missing:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "SAE release identity is incomplete", missing=missing)
    path = Path(identity.path)
    verified_file = None
    if require_local:
        if not path.exists():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "SAE checkpoint is not present on this host", path=str(path))
        digest_actual, verified_file = local_weights_sha256(path, identity.weights_filename)
        if digest_actual != identity.sha256:
            raise BaselineError(
                Codes.INTEGRITY,
                "SAE checkpoint checksum mismatch",
                path=str(verified_file), expected=identity.sha256, actual=digest_actual,
            )
    if identity.external and not identity.external_source:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "An external SAE must name its source and must not be reported as self-trained",
        )
    if (identity.target_vectors_path is None) != (identity.target_vectors_sha256 is None):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Target vectors path and sha256 must be declared together")
    target_verified = False
    if identity.target_vectors_path and identity.target_vectors_sha256:
        tv_path = Path(identity.target_vectors_path)
        if not HASH.match(identity.target_vectors_sha256):
            raise BaselineError(Codes.INVALID_CONFIG, "Target vectors sha256 must be 64-hex")
        if require_local:
            if not tv_path.is_file():
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Target vectors asset is missing",
                                    path=str(tv_path))
            if sha256_file(tv_path) != identity.target_vectors_sha256:
                raise BaselineError(Codes.INTEGRITY, "Target vectors checksum mismatch",
                                    path=str(tv_path))
            target_verified = True
    return {
        "status": "validated",
        "identity": identity.to_dict(),
        "identity_hash": identity.identity_hash,
        "weights_file": str(verified_file.resolve()) if verified_file else None,
        "cold_start_owner": "external" if identity.external else "self_trained",
        "synthetic_fixture": bool(identity.synthetic_fixture),
        "target_vectors_verified": target_verified,
        "formal_release_identity": bool(require_release),
    }


def record_cost(ledger, *, identity, gpu_hours=0.0, wall_seconds=None, cache_hit=False):
    """Charge SAE production.  ``cache_hit`` makes the warm view explicit."""
    if identity is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "No SAE identity to charge")
    return ledger.append(
        "sae_training",
        gpu_hours=float(gpu_hours),
        cache_hit=bool(cache_hit),
        sae_sha256=identity.sha256,
        sae_external=bool(identity.external),
        wall_seconds=wall_seconds,
    )


def _to_float_list(vector):
    try:
        if hasattr(vector, "detach"):
            vector = vector.detach().cpu()
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if isinstance(vector, (list, tuple)) and vector and isinstance(vector[0], (list, tuple)):
            if len(vector) != 1:
                raise BaselineError(Codes.INVALID_SCORE, "SAE encoder must return one vector per sample")
            vector = vector[0]
        return [float(value) for value in vector]
    except BaselineError:
        raise
    except Exception as exc:
        raise BaselineError(Codes.INVALID_SCORE, "SAE encoder returned a non-vector") from exc


def produce_sae_topk(samples, *, encode_fn, identity, target_model_id, target_revision,
                     top_k=None, allow_synthetic=False, receipt_path=None):
    """Produce ID-keyed sparse top-k features from an explicit SAE encoder.

    ``encode_fn(sample)`` must return a dense ``dict_size`` vector or an object
    exposing ``indices`` and ``values`` already encoded by the official SAE.
    The output preserves the input sample ID order and never invents missing
    rows; any shape/normalization/non-finite violation is fatal.
    """
    validated = validate(identity, target_model_id=target_model_id,
                         target_revision=target_revision, require_local=True,
                         allow_synthetic=allow_synthetic)
    identity = _identity_dict(identity)
    if not callable(encode_fn):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE producer needs an encode_fn")
    k_limit = top_k if top_k is not None else identity.top_k
    if k_limit is not None and (isinstance(k_limit, bool) or not isinstance(k_limit, int)
                                or k_limit < 1 or k_limit > identity.dict_size):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE top_k is invalid", value=k_limit)
    rows = {}
    ordered_ids = []
    for sample in samples:
        if isinstance(sample, dict):
            sample_id = sample.get("id") or sample.get("sample_id")
        else:
            sample_id = getattr(sample, "sample_id", None) or getattr(sample, "id", None)
        if not isinstance(sample_id, str) or not sample_id or sample_id in rows:
            raise BaselineError(Codes.INTEGRITY, "SAE samples need unique ordered IDs", value=sample_id)
        ordered_ids.append(sample_id)
        encoded = encode_fn(sample)
        if isinstance(encoded, dict) and "indices" in encoded and "values" in encoded:
            indices = list(encoded.get("indices") or [])
            values = [float(v) for v in (encoded.get("values") or [])]
        else:
            dense = _to_float_list(encoded)
            if len(dense) != identity.dict_size:
                raise BaselineError(Codes.INVALID_SCORE,
                                    "SAE encoded vector dimension differs from dict_size",
                                    expected=identity.dict_size, actual=len(dense))
            if any(not math.isfinite(v) for v in dense):
                raise BaselineError(Codes.INVALID_SCORE, "SAE encoded vector has non-finite values")
            pairs = [(idx, value) for idx, value in enumerate(dense) if value != 0.0]
            if k_limit is not None and len(pairs) > k_limit:
                pairs = sorted(pairs, key=lambda item: (-abs(item[1]), item[0]))[:k_limit]
            indices = [idx for idx, _ in pairs]
            values = [value for _, value in pairs]
        if len(indices) != len(values) or not indices:
            raise BaselineError(Codes.INVALID_SCORE, "SAE sparse feature must be nonempty with aligned lists",
                                sample_id=sample_id)
        if k_limit is not None and len(indices) > k_limit:
            raise BaselineError(Codes.INVALID_SCORE, "SAE sparse feature exceeds declared top_k",
                                sample_id=sample_id, actual=len(indices), top_k=k_limit)
        if len(set(indices)) != len(indices):
            raise BaselineError(Codes.INVALID_SCORE, "SAE sparse feature has duplicate indices",
                                sample_id=sample_id)
        cleaned = []
        for idx, value in zip(indices, values):
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= identity.dict_size:
                raise BaselineError(Codes.INVALID_SCORE, "SAE feature index is outside the dictionary",
                                    sample_id=sample_id, index=idx, dict_size=identity.dict_size)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise BaselineError(Codes.INVALID_SCORE, "SAE feature value is not finite",
                                    sample_id=sample_id)
            cleaned.append((idx, float(value)))
        cleaned.sort(key=lambda item: item[0])
        rows[sample_id] = {"indices": [idx for idx, _ in cleaned],
                           "values": [value for _, value in cleaned]}
    receipt = {
        "schema": "sae-producer-receipt-v1",
        "identity": identity.to_dict(),
        "identity_hash": identity.identity_hash,
        "validation": validated,
        "sample_ids": ordered_ids,
        "sample_ids_sha256": digest(ordered_ids),
        "feature_count": len(rows),
        "dict_size": identity.dict_size,
        "top_k": k_limit,
        "normalization": identity.normalization,
        "feature_index_semantics": identity.feature_index_semantics,
        "synthetic_fixture": bool(identity.synthetic_fixture),
    }
    receipt["receipt_hash"] = digest(receipt)
    if receipt_path:
        write_json(receipt_path, receipt)
    return {"features": rows, "receipt": receipt, "identity": identity}


def sparse_generalized_jaccard(left, right):
    """Generalized Jaccard similarity over two nonnegative sparse vectors."""
    a = {int(i): float(v) for i, v in zip(left["indices"], left["values"])}
    b = {int(i): float(v) for i, v in zip(right["indices"], right["values"])}
    keys = set(a) | set(b)
    denom = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    if denom <= 0:
        return 0.0
    return sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys) / denom


def produce_mona_scores(sae_features, *, target_vectors, identity, target_model_id,
                        target_revision, allow_synthetic=False, receipt_path=None):
    """Score per-task MONA similarity from sparse features and target vectors.

    Target vectors may be a task->sparse-vector mapping (already extracted by
    the official MONA path) or a JSON file containing one.  Their shape must
    match the same SAE dictionary identity; no hidden-state cosine fallback is
    permitted.
    """
    validated = validate(identity, target_model_id=target_model_id,
                         target_revision=target_revision, require_local=True,
                         allow_synthetic=allow_synthetic)
    identity = _identity_dict(identity)
    if isinstance(target_vectors, (str, Path)):
        target_vectors = read_json(target_vectors)
    if not isinstance(target_vectors, dict) or not target_vectors:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "MONA needs nonempty per-task target vectors")
    if identity.target_vectors_sha256 and isinstance(target_vectors, dict):
        raw_sha = digest(target_vectors)
        # Receipt hash for structured JSON differs from file SHA; file binding
        # is checked by validate() above.  Keep the computed map hash too.
    scores = {}
    for sample_id, sparse in sae_features.items():
        row = {}
        for task, target in target_vectors.items():
            if not isinstance(target, dict) or "indices" not in target or "values" not in target:
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "MONA target vectors must be sparse SAE-space vectors",
                                    task=task)
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= identity.dict_size
                   for i in target["indices"]):
                raise BaselineError(Codes.INVALID_SCORE, "MONA target index outside SAE dictionary",
                                    task=task)
            row[str(task)] = float(sparse_generalized_jaccard(sparse, target))
        scores[sample_id] = row
    receipt = {
        "schema": "sae-mona-producer-receipt-v1",
        "identity": identity.to_dict(),
        "identity_hash": identity.identity_hash,
        "validation": validated,
        "sample_ids": list(sae_features),
        "sample_ids_sha256": digest(list(sae_features)),
        "tasks": sorted(str(task) for task in target_vectors),
        "target_vectors_map_sha256": digest(target_vectors),
        "target_vectors_file_sha256": identity.target_vectors_sha256,
        "synthetic_fixture": bool(identity.synthetic_fixture),
    }
    receipt["receipt_hash"] = digest(receipt)
    if receipt_path:
        write_json(receipt_path, receipt)
    return {"scores": scores, "receipt": receipt, "identity": identity}


def feature_identity_block(identity, *, model_hash, tokenizer_hash, template_hash,
                           producer_receipt=None, algorithm="sae_topk_v1"):
    """Feature-manifest identity fields required for SAE/MONA features."""
    identity = _identity_dict(identity)
    block = {
        "algorithm": algorithm,
        "model_hash": model_hash,
        "tokenizer_hash": tokenizer_hash,
        "template_hash": template_hash,
        "sae_identity_hash": identity.identity_hash,
        "sae_sha256": identity.sha256,
        "sae_base_model_id": identity.base_model_id,
        "sae_revision": identity.revision,
        "sae_layer": identity.layer,
        "sae_hook_module": identity.hook_module,
        "sae_activation_dim": identity.activation_dim,
        "sae_dict_size": identity.dict_size,
        "sae_normalization": identity.normalization,
        "sae_architecture": identity.architecture,
        "sae_top_k": identity.top_k,
        "sae_target_vectors_sha256": identity.target_vectors_sha256,
        "sae_synthetic_fixture": bool(identity.synthetic_fixture),
    }
    if producer_receipt is not None:
        block["producer_receipt_hash"] = producer_receipt.get("receipt_hash")
        block["producer_identity_hash"] = producer_receipt.get("identity_hash")
        block["producer_synthetic_fixture"] = bool(producer_receipt.get("synthetic_fixture"))
    return block


def validate_feature_manifest_sae(manifest, pool, *, identity=None, target_model_id=None,
                                  target_revision=None, formal=True):
    """Validate SAE/MONA feature blocks before search consumption.

    When SAE/MONA features are present, formal consumption requires the full
    asset identity fields and complete ID coverage.  An explicit ``identity``
    additionally pins the weights hash/layer/hook/dims/target-vector hash.
    """
    if not isinstance(manifest, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Feature manifest must be an object")
    features = manifest.get("features") or {}
    sae_features = [name for name in ("sae_topk", "mona_scores", "mona_score", "similarities")
                    if name in features]
    if not sae_features:
        return {"status": "not_applicable"}
    identity_obj = _identity_dict(identity) if identity is not None else None
    if identity_obj is not None:
        validate(identity_obj, target_model_id=target_model_id or identity_obj.base_model_id,
                 target_revision=target_revision or identity_obj.revision,
                 require_local=False, allow_synthetic=not formal and identity_obj.synthetic_fixture)
    for name in sae_features:
        block = features[name]
        identity_block = block.get("identity") or {}
        if formal:
            required = ("sae_identity_hash", "sae_sha256", "sae_base_model_id",
                        "sae_revision", "sae_layer", "sae_hook_module",
                        "sae_activation_dim", "sae_dict_size", "sae_normalization")
            missing = [key for key in required if identity_block.get(key) in (None, "")]
            if missing:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Formal SAE/MONA feature identity is incomplete",
                    feature=name, missing=missing,
                )
            if identity_block.get("sae_synthetic_fixture") is True:
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "Synthetic SAE fixture features forbidden in formal manifest",
                                    feature=name)
            if identity_block.get("producer_receipt_hash") is None:
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "SAE/MONA feature lacks a producer receipt hash",
                                    feature=name)
        if identity_obj is not None:
            for key, expected in (
                ("sae_identity_hash", identity_obj.identity_hash),
                ("sae_sha256", identity_obj.sha256),
                ("sae_base_model_id", identity_obj.base_model_id),
                ("sae_revision", identity_obj.revision),
                ("sae_layer", identity_obj.layer),
                ("sae_hook_module", identity_obj.hook_module),
                ("sae_activation_dim", identity_obj.activation_dim),
                ("sae_dict_size", identity_obj.dict_size),
            ):
                if identity_block.get(key) != expected:
                    raise BaselineError(
                        Codes.STALE_CACHE,
                        "SAE/MONA feature identity differs from declared SAE asset",
                        feature=name, field=key, expected=expected,
                        actual=identity_block.get(key),
                    )
            if identity_obj.target_vectors_sha256 and \
                    identity_block.get("sae_target_vectors_sha256") != identity_obj.target_vectors_sha256:
                raise BaselineError(Codes.STALE_CACHE,
                                    "MONA target-vector identity differs from declared asset",
                                    feature=name)
        values = block.get("values") or {}
        ids = list(pool.ids)
        missing_ids = [sample_id for sample_id in ids if sample_id not in values]
        extra_ids = [sample_id for sample_id in values if sample_id not in set(ids)]
        if formal and (missing_ids or extra_ids):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "SAE/MONA feature coverage is incomplete or has unknown IDs",
                feature=name, missing=len(missing_ids), missing_examples=missing_ids[:5],
                extra=len(extra_ids), extra_examples=extra_ids[:5],
            )
        if name == "sae_topk":
            dict_size = (identity_obj.dict_size if identity_obj else identity_block.get("sae_dict_size"))
            if not isinstance(dict_size, int) or dict_size < 1:
                raise BaselineError(Codes.INVALID_CONFIG, "SAE manifest lacks dict_size")
            k_limit = (identity_obj.top_k if identity_obj and identity_obj.top_k else
                       identity_block.get("sae_top_k"))
            for sample_id in ids:
                row = values.get(sample_id)
                if row is None:
                    continue
                indices = row.get("indices") if isinstance(row, dict) else None
                vals = row.get("values") if isinstance(row, dict) else None
                if not isinstance(indices, list) or not isinstance(vals, list) or len(indices) != len(vals) or not indices:
                    raise BaselineError(Codes.INVALID_SCORE, "SAE sparse vector is invalid",
                                        feature=name, sample_id=sample_id)
                if len(set(indices)) != len(indices):
                    raise BaselineError(Codes.INVALID_SCORE, "SAE sparse vector repeats dictionary index",
                                        sample_id=sample_id)
                if k_limit is not None and len(indices) > int(k_limit):
                    raise BaselineError(Codes.INVALID_SCORE, "SAE sparse vector exceeds top_k",
                                        sample_id=sample_id, actual=len(indices), top_k=k_limit)
                for index, value in zip(indices, vals):
                    if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= dict_size:
                        raise BaselineError(Codes.INVALID_SCORE, "SAE index outside dictionary",
                                            sample_id=sample_id, index=index)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        raise BaselineError(Codes.INVALID_SCORE, "SAE value is non-finite",
                                            sample_id=sample_id)
        if name in ("mona_scores", "similarities"):
            for sample_id in ids:
                row = values.get(sample_id)
                if row is None:
                    continue
                if not isinstance(row, dict) or not row:
                    raise BaselineError(Codes.INVALID_SCORE, "MONA per-task scores are empty",
                                        sample_id=sample_id)
                for task, value in row.items():
                    if not isinstance(task, str) or not task or isinstance(value, bool) \
                            or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        raise BaselineError(Codes.INVALID_SCORE, "MONA task score is invalid",
                                            sample_id=sample_id, task=task)
    return {"status": "validated", "features": sae_features}
