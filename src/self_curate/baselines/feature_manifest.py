"""Strict consumer contract for LESS/NICE gradient-feature manifests.

The producer writes one immutable entry per checkpoint/group.  This module is
the *consumer* side: it verifies the pool/ID order, checkpoint content hash,
full feature identity, tensor checksum/shape/dtype and the NICE/LESS weight and
sign gates.  Row count alone is never enough.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .common import digest, read_json, sha256_file
from .errors import BaselineError, Codes

SCHEMA = "baseline-features-manifest-v2"
IDENTITY_FIELDS = (
    "method",
    "pool_fingerprint",
    "model_hash",
    "tokenizer_hash",
    "template_hash",
    "max_length",
    "mask",
    "reduction",
    "parameter_layout_hash",
    "projection",
    "projection_dtype",
    "feature_dtype",
)
REQUIRED_IDENTITY = tuple(IDENTITY_FIELDS)
FEATURE_DTYPE = "float32"
WEIGHT_RULES = ("epoch_average_lr", "explicit")


def _fail(code, message, **details):
    raise BaselineError(code, message, **details)


def _check_identity(identity, *, method, expected=None):
    if not isinstance(identity, dict):
        _fail(Codes.INVALID_CONFIG, "Feature identity is missing")
    missing = [name for name in REQUIRED_IDENTITY if name not in identity]
    if missing:
        _fail(Codes.INVALID_CONFIG, "Feature identity is incomplete", missing=missing)
    if identity.get("method") != method:
        _fail(Codes.STALE_CACHE, "Feature identity method differs", expected=method, actual=identity.get("method"))
    if identity.get("feature_dtype") != FEATURE_DTYPE:
        _fail(Codes.STALE_CACHE, "Feature dtype is not float32", actual=identity.get("feature_dtype"))
    if identity.get("projection_dtype") != "float32":
        _fail(Codes.STALE_CACHE, "Projection dtype is not float32", actual=identity.get("projection_dtype"))
    projection = identity.get("projection")
    if not isinstance(projection, dict) or not projection.get("projector"):
        _fail(Codes.INVALID_CONFIG, "Feature identity lacks a projection identity")
    if method == "less":
        if identity.get("gradient_type") not in ("adam", "sgd"):
            _fail(Codes.INVALID_CONFIG, "LESS gradient_type is invalid", value=identity.get("gradient_type"))
        if identity.get("gradient_type") == "adam":
            adam = identity.get("adam") or {}
            if adam.get("optimizer_state") != "present":
                _fail(Codes.BLOCKED_RESOURCE, "LESS Adam features lack optimizer state")
    elif method == "nice":
        if identity.get("gradient_type") != "policy_reward":
            _fail(Codes.INVALID_CONFIG, "NICE gradient_type must be policy_reward")
        if identity.get("mc") != 20:
            _fail(Codes.INVALID_CONFIG, "NICE EXP002 requires MC=20", mc=identity.get("mc"))
        if not identity.get("reward"):
            _fail(Codes.INVALID_CONFIG, "NICE identity lacks reward/checker name")
        if identity.get("policy") not in ("vanilla", "rejection", "hard_rejection", "topk_rejection", "topk_hard"):
            _fail(Codes.INVALID_CONFIG, "NICE policy variant is invalid", policy=identity.get("policy"))
        if type(identity.get("do_normalize")) is not bool:
            _fail(Codes.INVALID_CONFIG, "NICE do_normalize must be explicit boolean")
    if expected:
        for key, value in expected.items():
            if value is None:
                continue
            actual = identity.get(key)
            if key == "projection" and isinstance(value, dict):
                for sub, sub_value in value.items():
                    if sub_value is not None and (actual or {}).get(sub) != sub_value:
                        _fail(Codes.STALE_CACHE, "Feature projection differs from the system expectation", field=sub, expected=sub_value, actual=(actual or {}).get(sub))
                continue
            if actual != value:
                _fail(Codes.STALE_CACHE, "Feature identity differs from the system expectation", field=key, expected=value, actual=actual)


def _entry(cache_root, key, *, checkpoint, checkpoint_hash, role, group=None):
    folder = Path(cache_root) / key[:2] / key
    rows_path = folder / "rows.json"
    tensor_path = folder / "features.npy"
    if not rows_path.is_file() or not tensor_path.is_file():
        _fail(Codes.BLOCKED_RESOURCE, "Feature cache entry is incomplete", key=key)
    rows = read_json(rows_path)
    if rows.get("rows_hash") != digest({k: v for k, v in rows.items() if k != "rows_hash"}):
        _fail(Codes.INTEGRITY, "Feature metadata hash mismatch", key=key)
    if rows.get("key") != key:
        _fail(Codes.INTEGRITY, "Feature key differs from its directory", key=key)
    if rows.get("identity_hash") != digest(rows.get("identity")):
        _fail(Codes.INTEGRITY, "Feature identity hash mismatch", key=key)
    if sha256_file(tensor_path) != rows.get("feature_sha256"):
        _fail(Codes.INTEGRITY, "Feature tensor checksum mismatch", key=key)
    matrix = np.load(tensor_path, allow_pickle=False)
    if list(matrix.shape) != list(rows.get("shape") or []):
        _fail(Codes.INTEGRITY, "Feature shape changed on disk", key=key)
    if matrix.dtype != np.dtype(FEATURE_DTYPE):
        _fail(Codes.STALE_CACHE, "Feature dtype changed on disk", key=key, dtype=str(matrix.dtype))
    ids = rows.get("ids")
    if not isinstance(ids, list) or len(ids) != matrix.shape[0] or len(set(ids)) != len(ids):
        _fail(Codes.INTEGRITY, "Feature ID order/count is invalid", key=key)
    if not np.isfinite(matrix).all():
        _fail(Codes.INVALID_SCORE, "Feature tensor contains non-finite values", key=key)
    return {
        "path": str(tensor_path.resolve()),
        "rows_path": str(rows_path.resolve()),
        "key": key,
        "checkpoint": checkpoint,
        "checkpoint_hash": checkpoint_hash,
        "role": role,
        "group": group,
        "ids": list(ids),
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "sha256": sha256_file(tensor_path),
        "rows_hash": rows["rows_hash"],
        "identity_hash": rows["identity_hash"],
        "meta": rows.get("meta") or {},
    }


def checkpoint_content_hash(path):
    from .common import sha256_file
    root = Path(path)
    files = [p for p in sorted(root.rglob("*")) if p.is_file()]
    if not files:
        _fail(Codes.BLOCKED_RESOURCE, "Checkpoint directory is empty", path=str(root))
    return digest({str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in files})


def build_manifest(*, cache_root, method, pool, identity, training, dev, checkpoints, checkpoint_hashes, weight_rule, weights=None, average_learning_rates=None, dev_tasks=None, extra=None, training_identity=None, checkpoint_paths=None):
    """Build a v2 manifest from cache keys.  Callers still must publish it."""
    if method not in ("less", "nice"):
        _fail(Codes.INVALID_CONFIG, "Unknown feature method", method=method)
    if len(set(checkpoints)) != len(checkpoints) or set(checkpoints) != set(checkpoint_hashes):
        _fail(Codes.INVALID_CONFIG, "Checkpoint list/hash keys differ")
    training_entries = {}
    for name in checkpoints:
        key, _ids = training[name]
        training_entries[name] = _entry(cache_root, key, checkpoint=name, checkpoint_hash=checkpoint_hashes[name], role="train")
    dev_entries = {}
    for name in checkpoints:
        dev_entries[name] = {}
        for group, key in dev[name].items():
            dev_entries[name][group] = _entry(cache_root, key, checkpoint=name, checkpoint_hash=checkpoint_hashes[name], role="dev", group=group)
    value = {
        "schema": SCHEMA,
        "method": method,
        "pool": {"path": str(Path(pool.root).resolve()), "fingerprint": pool.fingerprint(), "ids": list(pool.ids)},
        "identity": identity,
        "identity_hash": digest(identity),
        "training_identity": training_identity or identity,
        "training_identity_hash": digest(training_identity or identity),
        "checkpoints": list(checkpoints),
        "checkpoint_hashes": dict(checkpoint_hashes),
        "checkpoint_paths": {k: str(Path(v).resolve()) for k, v in (checkpoint_paths or {}).items()},
        "training": training_entries,
        "dev": dev_entries,
        "weight_rule": weight_rule,
        "weights": weights,
        "average_learning_rates": average_learning_rates,
        "dev_tasks": dev_tasks or {},
        "dev_task_sha256": digest(dev_tasks or {}),
        "synthetic": bool(extra.get("synthetic", False)) if extra else False,
    }
    if extra:
        value.update(extra)
    value["features_id"] = digest({k: v for k, v in value.items() if k != "features_id"})
    return value


def _load_entry(entry, expected_ids, *, identity_hash, checkpoint, checkpoint_hash, role, group=None):
    if not isinstance(entry, dict):
        _fail(Codes.INVALID_CONFIG, "Feature manifest entry is not an object", checkpoint=checkpoint, role=role)
    if entry.get("identity_hash") != identity_hash:
        _fail(Codes.STALE_CACHE, "Feature entry identity differs", checkpoint=checkpoint, role=role, group=group)
    if entry.get("checkpoint") != checkpoint or entry.get("checkpoint_hash") != checkpoint_hash:
        _fail(Codes.STALE_CACHE, "Feature entry checkpoint identity differs", checkpoint=checkpoint)
    if entry.get("role") != role or (group is not None and entry.get("group") != group):
        _fail(Codes.STALE_CACHE, "Feature entry role/group differs", checkpoint=checkpoint, role=role, group=group)
    path = Path(entry.get("path") or "")
    rows_path = Path(entry.get("rows_path") or "")
    if not path.is_file():
        _fail(Codes.BLOCKED_RESOURCE, "Feature file is missing", path=str(path))
    if not rows_path.is_file():
        _fail(Codes.BLOCKED_RESOURCE, "Feature metadata is missing", path=str(rows_path))
    rows = read_json(rows_path)
    if rows.get("rows_hash") != digest({k: v for k, v in rows.items() if k != "rows_hash"}):
        _fail(Codes.INTEGRITY, "Feature metadata hash mismatch", path=str(rows_path))
    if rows.get("key") != entry.get("key") or rows.get("rows_hash") != entry.get("rows_hash"):
        _fail(Codes.INTEGRITY, "Feature entry is not the metadata record it claims", path=str(rows_path))
    if rows.get("feature_sha256") != entry.get("sha256") or rows.get("ids") != entry.get("ids") or rows.get("shape") != entry.get("shape"):
        _fail(Codes.INTEGRITY, "Feature entry disagrees with its metadata record", path=str(rows_path))
    if sha256_file(path) != entry.get("sha256"):
        _fail(Codes.INTEGRITY, "Feature file checksum differs", path=str(path))
    matrix = np.load(path, allow_pickle=False)
    if matrix.ndim != 2 or list(matrix.shape) != entry.get("shape"):
        _fail(Codes.INTEGRITY, "Feature file shape differs from manifest", path=str(path))
    if matrix.dtype != np.dtype(entry.get("dtype")):
        _fail(Codes.STALE_CACHE, "Feature file dtype differs from manifest", path=str(path))
    if not np.isfinite(matrix).all():
        _fail(Codes.INVALID_SCORE, "Feature file contains non-finite values", path=str(path))
    ids = entry.get("ids")
    if not isinstance(ids, list) or len(ids) != matrix.shape[0] or len(set(ids)) != len(ids):
        _fail(Codes.INTEGRITY, "Feature IDs are duplicate/missing for their rows", path=str(path))
    if expected_ids is not None and list(expected_ids) != ids:
        _fail(Codes.STALE_CACHE, "Feature rows are bound to a different ID order", path=str(path), expected=len(expected_ids), actual=len(ids))
    return matrix, list(ids)


def load(path, pool, *, method, expected=None):
    manifest = read_json(path)
    if manifest.get("schema") != SCHEMA:
        _fail(Codes.INVALID_CONFIG, "Unsupported feature manifest schema", schema=manifest.get("schema"))
    if manifest.get("features_id") != digest({k: v for k, v in manifest.items() if k != "features_id"}):
        _fail(Codes.INTEGRITY, "Feature manifest identity hash mismatch", path=str(path))
    if manifest.get("method") != method:
        _fail(Codes.STALE_CACHE, "Feature manifest method differs", expected=method, actual=manifest.get("method"))
    pool_block = manifest.get("pool") or {}
    if pool_block.get("fingerprint") != pool.fingerprint() or list(pool_block.get("ids") or []) != list(pool.ids):
        _fail(Codes.STALE_CACHE, "Feature manifest belongs to a different pool or ID order")
    identity = manifest.get("identity") or {}
    training_identity = manifest.get("training_identity") or identity
    _check_identity(identity, method=method, expected=expected)
    if training_identity != identity:
        _check_identity(training_identity, method="less" if method == "nice" else method, expected={
            "pool_fingerprint": identity.get("pool_fingerprint"),
            "projection": identity.get("projection"),
            "projection_dtype": identity.get("projection_dtype"),
            "feature_dtype": identity.get("feature_dtype"),
        })
    if manifest.get("identity_hash") != digest(identity) or manifest.get("training_identity_hash") != digest(training_identity):
        _fail(Codes.INTEGRITY, "Feature identity hash mismatch")
    checkpoints = manifest.get("checkpoints")
    hashes = manifest.get("checkpoint_hashes")
    if not isinstance(checkpoints, list) or not checkpoints or len(set(checkpoints)) != len(checkpoints):
        _fail(Codes.INVALID_CONFIG, "Feature checkpoints are missing/duplicate")
    if not isinstance(hashes, dict) or set(hashes) != set(checkpoints):
        _fail(Codes.INVALID_CONFIG, "Feature checkpoint hashes are incomplete")
    checkpoint_paths = manifest.get("checkpoint_paths")
    if not isinstance(checkpoint_paths, dict) or set(checkpoint_paths) != set(checkpoints):
        _fail(Codes.BLOCKED_RESOURCE, "Feature checkpoint paths are missing; content hash is unverifiable")
    for checkpoint in checkpoints:
        observed = checkpoint_content_hash(checkpoint_paths[checkpoint])
        if observed != hashes[checkpoint]:
            _fail(Codes.STALE_CACHE, "Checkpoint content differs from the feature manifest", checkpoint=checkpoint)
    training = {}
    for checkpoint in checkpoints:
        if checkpoint not in (manifest.get("training") or {}):
            _fail(Codes.BLOCKED_RESOURCE, "Training feature is missing", checkpoint=checkpoint)
        matrix, ids = _load_entry(
            manifest["training"][checkpoint],
            pool.ids,
            identity_hash=manifest["training_identity_hash"],
            checkpoint=checkpoint,
            checkpoint_hash=hashes[checkpoint],
            role="train",
        )
        training[checkpoint] = matrix
    dev = {}
    group_sets = set()
    dev_id_sets = {}
    for checkpoint in checkpoints:
        groups = (manifest.get("dev") or {}).get(checkpoint)
        if not isinstance(groups, dict) or not groups:
            _fail(Codes.BLOCKED_RESOURCE, "Development features are missing", checkpoint=checkpoint)
        dev[checkpoint] = {}
        group_sets.add(tuple(sorted(groups)))
        for group, entry in groups.items():
            matrix, ids = _load_entry(
                entry,
                None,
                identity_hash=manifest["identity_hash"],
                checkpoint=checkpoint,
                checkpoint_hash=hashes[checkpoint],
                role="dev",
                group=group,
            )
            if set(ids) & set(pool.ids):
                _fail(Codes.STALE_CACHE, "Development features overlap the candidate pool", checkpoint=checkpoint, group=group)
            dev_id_sets.setdefault(group, set()).add(tuple(ids))
            dev[checkpoint][group] = matrix
    if len(group_sets) != 1:
        _fail(Codes.STALE_CACHE, "Development group sets differ across checkpoints")
    for group, variants in dev_id_sets.items():
        if len(variants) != 1:
            _fail(Codes.STALE_CACHE, "Development feature rows changed across checkpoints", group=group)
    dev_task_sha = manifest.get("dev_task_sha256")
    if not dev_task_sha or digest(manifest.get("dev_tasks") or {}) != dev_task_sha:
        _fail(Codes.INTEGRITY, "Development task identity is missing/changed")
    if method == "nice" and manifest.get("dev_task_files"):
        task_files = manifest["dev_task_files"]
        if not isinstance(task_files, dict) or set(task_files) != set(checkpoints):
            _fail(Codes.INVALID_CONFIG, "NICE per-checkpoint development task files are incomplete")
        for checkpoint, entry in task_files.items():
            task_path = Path(entry.get("path") or "")
            if not task_path.is_file() or sha256_file(task_path) != entry.get("sha256"):
                _fail(Codes.STALE_CACHE, "NICE development task file is missing or changed", checkpoint=checkpoint)
        if set(manifest.get("dev_tasks_by_checkpoint") or {}) != set(checkpoints):
            _fail(Codes.INTEGRITY, "NICE per-checkpoint development task identities are missing")
    rule = manifest.get("weight_rule")
    weights = manifest.get("weights")
    rates = manifest.get("average_learning_rates")
    if rule not in WEIGHT_RULES:
        _fail(Codes.BLOCKED_RESOURCE, "Checkpoint weight rule is missing; equal weights are not a default", rule=rule)
    if rule == "epoch_average_lr":
        if not isinstance(rates, list) or len(rates) != len(checkpoints) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in rates):
            _fail(Codes.BLOCKED_RESOURCE, "Epoch-average learning rates are required for LESS/NICE weights")
        if weights is not None and (not isinstance(weights, list) or len(weights) != len(checkpoints)):
            _fail(Codes.INVALID_CONFIG, "Checkpoint weights have the wrong length")
        resolved = [float(v) / sum(float(v) for v in rates) for v in rates]
    else:
        if not isinstance(weights, list) or len(weights) != len(checkpoints) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in weights) or sum(float(v) for v in weights) <= 0:
            _fail(Codes.BLOCKED_RESOURCE, "Explicit checkpoint weights are required")
        resolved = [float(v) / sum(float(v) for v in weights) for v in weights]
        if len(set(round(v, 12) for v in resolved)) == 1 and manifest.get("weight_variant") != "equal_explicit":
            _fail(Codes.BLOCKED_RESOURCE, "Equal weights must be an explicitly named variant")
    if method == "nice":
        if manifest.get("sign_check") != "passed":
            _fail(Codes.BLOCKED_RESOURCE, "NICE sign_check is not passed", value=manifest.get("sign_check"))
        receipt_path = Path(manifest.get("sign_check_receipt") or "")
        receipt_sha = manifest.get("sign_check_receipt_sha256")
        if not receipt_path.is_file() or not receipt_sha or sha256_file(receipt_path) != receipt_sha:
            _fail(Codes.BLOCKED_RESOURCE, "NICE sign_check receipt is missing or changed")
        try:
            receipt = read_json(receipt_path)
        except Exception as exc:
            raise BaselineError(Codes.INTEGRITY, "NICE sign_check receipt is unreadable") from exc
        if receipt.get("passed") is not True or receipt.get("synthetic") is True:
            _fail(Codes.BLOCKED_RESOURCE, "NICE sign_check receipt did not pass as non-synthetic real-asset evidence")
        if receipt.get("schema") != "nice-sign-check-receipt-v1":
            _fail(Codes.INVALID_CONFIG, "NICE sign_check receipt schema is unsupported", value=receipt.get("schema"))
        expected_receipt = {
            "features_id": manifest.get("sign_check_features_id"),
            "manifest_sha256": digest({k: v for k, v in manifest.items() if k not in (
                "sign_check", "sign_check_receipt", "sign_check_receipt_sha256",
                "sign_check_features_id", "features_id")}),
            "identity_hash": manifest.get("identity_hash"),
            "training_identity_hash": manifest.get("training_identity_hash"),
            "checkpoints": list(checkpoints),
            "checkpoint_hashes": dict(hashes),
            "mc_samples": 20,
            "reward": manifest.get("reward"),
            "reduction": (identity.get("reduction") or training_identity.get("reduction")),
            "projection": identity.get("projection"),
        }
        for field, value in expected_receipt.items():
            if receipt.get(field) != value:
                _fail(Codes.STALE_CACHE, "NICE sign_check receipt is not bound to this manifest", field=field)
        implementation = receipt.get("implementation") or {}
        if not implementation.get("source_sha256") or not implementation.get("module"):
            _fail(Codes.BLOCKED_RESOURCE, "NICE sign_check receipt lacks an implementation identity")
        checks = receipt.get("checks") or {}
        required_checks = ("numeric_recompute", "sign_convention", "sum_nll", "different_lengths", "normalization", "checkpoint_aggregation")
        missing_checks = [name for name in required_checks if checks.get(name) is not True]
        if missing_checks:
            _fail(Codes.BLOCKED_RESOURCE, "NICE sign_check receipt did not verify every required check", missing=missing_checks)
        numeric = receipt.get("numeric") or {}
        if numeric.get("tasks_checked", 0) < 1 or numeric.get("max_abs_error") is None or float(numeric["max_abs_error"]) > 1e-4:
            _fail(Codes.INVALID_SCORE, "NICE sign_check numeric recomputation differs", numeric=numeric)
        aggregation = receipt.get("checkpoint_aggregation") or {}
        if aggregation.get("rule") != rule:
            _fail(Codes.STALE_CACHE, "NICE sign_check aggregation rule differs", value=aggregation.get("rule"))
        expected_weights = resolved
        receipt_weights = aggregation.get("weights")
        if (not isinstance(receipt_weights, list) or len(receipt_weights) != len(expected_weights)
                or any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(receipt_weights, expected_weights))):
            _fail(Codes.STALE_CACHE, "NICE sign_check aggregation weights differ", actual=receipt_weights)
        if manifest.get("mc_samples") != 20:
            _fail(Codes.INVALID_CONFIG, "NICE manifest MC must be 20", value=manifest.get("mc_samples"))
        diagnostics = manifest.get("reward_diagnostics") or {}
        if diagnostics.get("all_zero") is True or diagnostics.get("mean") in (None, 0):
            _fail(Codes.BLOCKED_RESOURCE, "NICE reward diagnostics show no usable signal", diagnostics=diagnostics)
        if not manifest.get("reward"):
            _fail(Codes.INVALID_CONFIG, "NICE manifest lacks reward/checker identity")
    if manifest.get("synthetic") is True:
        _fail(Codes.BLOCKED_RESOURCE, "Synthetic feature manifest is not accepted by the production selector")
    return {
        "training": training,
        "dev": dev,
        "checkpoints": list(checkpoints),
        "weights": resolved,
        "average_learning_rates": rates,
        "weight_rule": rule,
        "gradient_type": training_identity.get("gradient_type") if method == "nice" else identity.get("gradient_type"),
        "normalization": (manifest.get("meta") or {}).get("normalization") or "normalized",
        "meta": manifest.get("meta") or {},
        "reward_diagnostics": manifest.get("reward_diagnostics"),
        "policy_variant": manifest.get("policy_variant") or identity.get("policy") or "vanilla",
        "do_normalize": manifest.get("do_normalize", identity.get("do_normalize", False)),
        "mc_samples": manifest.get("mc_samples"),
        "sign_check": manifest.get("sign_check"),
        "manifest": manifest,
        "dev_tasks": manifest.get("dev_tasks") or {},
    }
