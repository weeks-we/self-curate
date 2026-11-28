"""MONA/SAE adapter: load the upstream scorer and attach official features.

Asset existence is checked at construction; missing assets block the real run but
not this adapter.  ``attach_sparse_cache`` and ``annotate`` call upstream code.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..errors import BaselineError, Codes


def _dir_sha256(path):
    path = Path(path)
    if not path.exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Asset path is missing", path=str(path))
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
        return digest.hexdigest()
    for file in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(file.relative_to(path)).encode("utf-8"))
        digest.update(file.read_bytes())
    return digest.hexdigest()


class MonaStateAdapter:
    def __init__(self, *, model_path, sae_path, target_vectors_path, d_sae=None, device=None, max_length=2048, layer=None):
        for name, value in (
            ("model_path", model_path),
            ("sae_path", sae_path),
            ("target_vectors_path", target_vectors_path),
        ):
            if not Path(value).exists():
                raise BaselineError(Codes.BLOCKED_RESOURCE, "MONA asset is missing", asset=name, path=str(value))
        self.identity = {
            "model_sha256": _dir_sha256(model_path),
            "sae_sha256": _dir_sha256(sae_path),
            "target_vectors_sha256": _dir_sha256(target_vectors_path),
            "d_sae": d_sae,
            "layer": layer,
            "max_length": int(max_length),
        }
        self.layer = layer
        self.model_path = model_path
        self.sae_path = sae_path
        self.target_vectors_path = target_vectors_path
        self.d_sae = d_sae
        self.device = device
        self.max_length = max_length
        self._scorer = None

    def scorer(self):
        if self._scorer is None:
            from .upstream_mcts import load_upstream

            load_upstream()
            from recipe_sandbox.scoring.mona import MonaScorer

            self._scorer = MonaScorer.from_paths(
                model_path=self.model_path,
                sae_path=self.sae_path,
                target_vectors_path=self.target_vectors_path,
                d_sae=self.d_sae,
                device=self.device,
                max_length=self.max_length,
            )
        return self._scorer

    def bind_scorer(self, scorer):
        """Inject an already-built official ``MonaScorer`` (offline fixture)."""
        self._scorer = scorer
        return self

    def annotate(self, samples):
        scorer = self.scorer()
        records = []
        for sample in samples:
            records.append(scorer.annotate_sample(sample))
        return records

    def sparse_cache(self, samples):
        from .upstream_mcts import load_upstream

        load_upstream()
        from recipe_sandbox.scoring.sparse_features import SparseFeatureCache

        if not self.d_sae:
            raise BaselineError(Codes.INVALID_CONFIG, "d_sae is required for the sparse cache")
        return SparseFeatureCache.from_samples(list(samples), d_sae=int(self.d_sae))
