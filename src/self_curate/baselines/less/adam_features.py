"""Exact LESS "Adam" feature arithmetic and the random projection.

Upstream ``less/data_selection/collect_grad_reps.py``:

    updated_avg    = beta1 * avg + (1 - beta1) * g
    updated_avg_sq = beta2 * avg_sq + (1 - beta2) * g**2
    vectorized     = updated_avg / sqrt(updated_avg_sq + eps)

with ``beta1=0.9, beta2=0.999, eps=1e-8``.  There is **no** bias correction and
``avg``/``avg_sq`` are the *frozen* warmup-checkpoint optimizer moments, not
updated between candidates.  Then ``merge_and_normalize_info`` L2-normalizes
each projected row (``torch.nn.functional.normalize``, so a zero row stays
zero).  ``all_orig.pt`` is therefore already normalized, despite its name.

The projector in the pinned repo is ``trak``'s ``BasicProjector`` with
``ProjectionType.rademacher``, ``seed=0``, ``block_size=128``.  This module
implements the dense Rademacher matmul that the BasicProjector path performs
when the CUDA fast-JL extension is unavailable, in float32, and records that
choice in the cache key.  Using the CUDA sparse projector is a deviation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..errors import BaselineError, Codes

BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


@dataclass(frozen=True)
class AdamMoments:
    beta1: float = BETA1
    beta2: float = BETA2
    eps: float = EPS

    def to_dict(self):
        return {"beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}

    def check(self):
        if not (0 <= self.beta1 < 1 and 0 <= self.beta2 < 1 and self.eps > 0):
            raise BaselineError(Codes.INVALID_CONFIG, "Invalid Adam moments", **self.to_dict())
        return self


def adam_direction(gradient, avg, avg_sq, moments: AdamMoments = AdamMoments()):
    """Return (updated_avg, updated_avg_sq, direction) with upstream's formula."""
    moments.check()
    g = np.asarray(gradient, dtype=np.float64)
    m = np.asarray(avg, dtype=np.float64)
    v = np.asarray(avg_sq, dtype=np.float64)
    if g.shape != m.shape or g.shape != v.shape:
        raise BaselineError(
            Codes.INVALID_SCORE,
            "Gradient and optimizer state have different shapes",
            grad=list(g.shape),
            avg=list(m.shape),
            avg_sq=list(v.shape),
        )
    if not (np.isfinite(g).all() and np.isfinite(m).all() and np.isfinite(v).all()):
        raise BaselineError(Codes.INVALID_SCORE, "Non-finite gradient or optimizer state")
    updated_avg = moments.beta1 * m + (1 - moments.beta1) * g
    updated_avg_sq = moments.beta2 * v + (1 - moments.beta2) * g**2
    direction = updated_avg / np.sqrt(updated_avg_sq + moments.eps)
    return updated_avg, updated_avg_sq, direction


def parameter_layout(named_shapes):
    """Bind a flat vector to a stable parameter order.

    ``named_shapes`` is an ordered sequence of (name, numel).  The flattened
    order is the order the optimizer state is concatenated in upstream, so the
    layout is part of every cache key.
    """
    layout, offset = [], 0
    for name, numel in named_shapes:
        if isinstance(numel, bool) or not isinstance(numel, int) or numel < 0:
            raise BaselineError(Codes.INVALID_CONFIG, "Parameter numel must be a nonnegative int", name=name)
        layout.append({"name": name, "offset": offset, "numel": numel})
        offset += numel
    if not layout:
        raise BaselineError(Codes.INVALID_CONFIG, "Empty parameter layout")
    return {"entries": layout, "total": offset}


def normalize_rows(matrix, *, eps=1e-12):
    """``torch.nn.functional.normalize(x, dim=1)`` semantics."""
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise BaselineError(Codes.INVALID_SCORE, "Expected a 2D feature matrix", shape=list(array.shape))
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, eps)


class RademacherProjector:
    """Deterministic dense Rademacher projection, applied in column chunks."""

    def __init__(self, grad_dim: int, proj_dim: int, *, seed: int = 0, dtype="float32", chunk_rows=2048):
        if grad_dim < 1 or proj_dim < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "Projection dims must be positive", grad_dim=grad_dim, proj_dim=proj_dim)
        self.grad_dim = int(grad_dim)
        self.proj_dim = int(proj_dim)
        self.seed = int(seed)
        self.dtype = dtype
        self.chunk_rows = int(chunk_rows)
        self._generator = np.random.Generator(np.random.PCG64(self.seed))
        self._matrix = None

    def identity(self):
        return {
            "projector": "dense_rademacher",
            "grad_dim": self.grad_dim,
            "proj_dim": self.proj_dim,
            "seed": self.seed,
            "dtype": self.dtype,
            "block_size": 128,
            "stand_in_for": "trak.BasicProjector(ProjectionType.rademacher)",
        }

    def matrix(self):
        if self._matrix is None:
            self._matrix = self._generator.integers(0, 2, size=(self.grad_dim, self.proj_dim), dtype=np.int8) * 2 - 1
        return self._matrix

    def project(self, vectors):
        array = np.asarray(vectors, dtype=np.float32 if self.dtype == "float32" else np.float64)
        if array.ndim == 1:
            array = array[None, :]
        if array.shape[1] != self.grad_dim:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Feature width does not match the projector",
                width=array.shape[1],
                grad_dim=self.grad_dim,
            )
        matrix = self.matrix()
        output = np.empty((array.shape[0], self.proj_dim), dtype=array.dtype)
        for start in range(0, array.shape[0], self.chunk_rows):
            block = array[start : start + self.chunk_rows]
            output[start : start + block.shape[0]] = block @ matrix
        return output


def project_and_normalize(vectors, projector: RademacherProjector):
    return normalize_rows(projector.project(vectors))


def influence_rows(training_features, target_features):
    return np.asarray(training_features, dtype=np.float64) @ np.asarray(target_features, dtype=np.float64).T
