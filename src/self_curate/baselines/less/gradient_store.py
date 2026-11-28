"""Cache of projected gradient features, bound to a complete identity.

A feature file that was produced for another pool, checkpoint, parameter order,
projection or dtype is a *different* feature.  Reading it because the filename
looked similar is the classic silent-corruption path, so every read verifies the
ID order, row count, width and meta hash.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import digest, read_json, sha256_file, write_json
from ..errors import BaselineError, Codes
from .adam_features import AdamMoments

IDENTITY_FIELDS = (
    "method",
    "pool_fingerprint",
    "model_hash",
    "tokenizer_hash",
    "template_hash",
    "max_length",
    "mask",
    "reduction",
    "gradient_type",
    "adam",
    "parameter_layout_hash",
    "projection",
    "projection_dtype",
    "feature_dtype",
    "reward",
    "mc",
)


class GradientCache:
    def __init__(self, root, identity: dict):
        missing = [field for field in IDENTITY_FIELDS if field not in identity]
        if missing:
            raise BaselineError(Codes.INVALID_CONFIG, "Gradient cache identity is incomplete", missing=missing)
        self.root = Path(root)
        self.identity = dict(identity)
        if identity["gradient_type"] == "adam":
            moments = identity.get("adam") or {}
            if moments.get("optimizer_state") != "present":
                # Upstream asserts a non-null optimizer state for adam gradients.
                # Degrading to SGD here would silently change the method.
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Adam-feature collection requires the warmup optimizer state",
                    method=identity.get("method"),
                )
            AdamMoments(**{k: moments[k] for k in ("beta1", "beta2", "eps")}).check()
        self.identity_hash = digest(self.identity)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, *, role, checkpoint, extra=None):
        return digest(
            {
                "identity": self.identity,
                "role": role,
                "checkpoint": checkpoint,
                "extra": extra or {},
            }
        )

    def directory(self, key):
        return self.root / key[:2] / key

    def exists(self, key):
        folder = self.directory(key)
        return (folder / "rows.json").exists() and (folder / "features.npy").exists()

    def write(self, key, *, ids, matrix, meta=None):
        folder = self.directory(key)
        if folder.exists():
            raise BaselineError(Codes.INTEGRITY, "Feature key already published; never overwrite", key=key)
        folder.mkdir(parents=True)
        array = np.asarray(matrix, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(ids):
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Feature matrix rows must match ID order",
                rows=int(array.shape[0]) if array.ndim else 0,
                ids=len(ids),
            )
        np.save(folder / "features.npy", array)
        rows = {
            "schema": "baseline-feature-v1",
            "key": key,
            "identity": self.identity,
            "identity_hash": self.identity_hash,
            "ids": list(ids),
            "shape": list(array.shape),
            "meta": meta or {},
            "feature_sha256": sha256_file(folder / "features.npy"),
        }
        rows["rows_hash"] = digest({k: v for k, v in rows.items() if k != "rows_hash"})
        write_json(folder / "rows.json", rows)
        return folder

    def read(self, key, *, expected_ids=None):
        folder = self.directory(key)
        if not self.exists(key):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "No cached gradient features for this identity; run gradient collection first",
                key=key,
                identity_hash=self.identity_hash,
            )
        rows = read_json(folder / "rows.json")
        if rows.get("rows_hash") != digest({k: v for k, v in rows.items() if k != "rows_hash"}):
            raise BaselineError(Codes.INTEGRITY, "Feature metadata hash mismatch", key=key)
        if rows["identity_hash"] != self.identity_hash:
            raise BaselineError(Codes.STALE_CACHE, "Feature identity differs from the request", key=key)
        if sha256_file(folder / "features.npy") != rows["feature_sha256"]:
            raise BaselineError(Codes.INTEGRITY, "Feature tensor checksum mismatch", key=key)
        if expected_ids is not None and list(expected_ids) != rows["ids"]:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Feature rows are bound to a different ID order",
                key=key,
                expected=len(expected_ids),
                actual=len(rows["ids"]),
            )
        matrix = np.load(folder / "features.npy")
        if list(matrix.shape) != rows["shape"]:
            raise BaselineError(Codes.INTEGRITY, "Feature shape changed on disk", key=key)
        return matrix, rows
