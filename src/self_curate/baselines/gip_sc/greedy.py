"""GIP+SC greedy residual selector and dense small-matrix oracle.

Paper reference (Algorithm 1, Eq. 9 with n=1 and lambda=1):
  X = N x d row-L2-normalized candidate matrix, g = X @ (X.T @ 1)
  w = g; repeat K times: s = argmax_unselected w_j^2; update
  w_j -= lambda * (X_j . X_s) * w_s for unselected j.

For SC (one score channel), w = X @ r with r initialized to sum_i X_i, so
the paper update is exactly r <- r - lambda * (X_s . r) * X_s.  Production
scans every chunk for the global max and never forms an N x N Gram matrix.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

ALGORITHM = "gip_sc_residual_greedy_v1"
TIE_BREAK = "smallest_data_id_on_equal_abs_residual"
NUMERIC_POLICY = "float32_vectors_sequential_float64_residual_chunk_global_scan_v1"
DEFAULT_CHUNK_ROWS = 4096


class DenseVectorReader:
    """Small in-memory reader used to exercise the exact production path."""
    def __init__(self, matrix, ids):
        self.matrix = np.asarray(matrix, dtype=np.float32)
        if self.matrix.ndim != 2:
            raise ValueError("vector matrix must be two-dimensional")
        self.ids = tuple(str(item) for item in ids)
        if len(self.ids) != self.matrix.shape[0] or len(set(self.ids)) != len(self.ids):
            raise ValueError("vector ids do not match rows")
        if list(self.ids) != sorted(self.ids):
            raise ValueError("vector ids must be in stable sorted order")
        if not np.isfinite(self.matrix).all():
            raise ValueError("vector matrix contains non-finite values")

    @property
    def shape(self):
        return self.matrix.shape

    def iter_chunks(self, chunk_rows=DEFAULT_CHUNK_ROWS):
        n = self.matrix.shape[0]
        for start in range(0, n, int(chunk_rows)):
            end = min(n, start + int(chunk_rows))
            yield start, self.matrix[start:end]

    def row(self, index):
        return self.matrix[index]


@dataclass(frozen=True)
class GreedyResult:
    ids: tuple[str, ...]
    initial_scores: np.ndarray
    steps: tuple[dict, ...]
    final_residual: np.ndarray
    residual_norm2: float
    numeric_policy: str
    lambda_: float
    k: int
    chunk_rows: int


def _validate_lambda(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("lambda must be numeric")
    value = float(value)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError("lambda must lie in [0, 1]")
    return value


def initial_residual(reader, *, chunk_rows=DEFAULT_CHUNK_ROWS):
    d = int(reader.shape[1])
    residual = np.zeros(d, dtype=np.float64)
    # Sequential row accumulation in canonical ordered ID order; the result
    # does not depend on the chunk size used to stream the vectors.
    for start, chunk in reader.iter_chunks(chunk_rows):
        for row in np.asarray(chunk):
            np.add(residual, np.asarray(row, dtype=np.float64), out=residual)
    if not np.isfinite(residual).all():
        raise ValueError("initial residual is non-finite")
    return residual


def initial_scores(reader, residual=None, *, chunk_rows=DEFAULT_CHUNK_ROWS):
    residual = initial_residual(reader, chunk_rows=chunk_rows) if residual is None else residual
    values = np.empty(int(reader.shape[0]), dtype=np.float64)
    for start, chunk in reader.iter_chunks(chunk_rows):
        for offset, row in enumerate(np.asarray(chunk)):
            values[start + offset] = float(np.dot(np.asarray(row, dtype=np.float64), residual))
    if not np.isfinite(values).all():
        raise ValueError("initial SC scores are non-finite")
    return values


def greedy_residual(reader, *, k, lambda_=1.0, chunk_rows=DEFAULT_CHUNK_ROWS,
                    collect_steps=True, initial=None, residual=None):
    n, d = (int(reader.shape[0]), int(reader.shape[1]))
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > n:
        raise ValueError(f"K must be an integer in [1, {n}]")
    lambda_value = _validate_lambda(lambda_)
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    r = (initial_residual(reader, chunk_rows=chunk_rows)
         if residual is None else np.asarray(residual, dtype=np.float64).copy())
    if r.shape != (d,):
        raise ValueError("residual dimension mismatch")
    scores = (initial_scores(reader, r, chunk_rows=chunk_rows)
              if initial is None else np.asarray(initial, dtype=np.float64).copy())
    if scores.shape != (n,):
        raise ValueError("initial score dimension mismatch")
    selected = np.zeros(n, dtype=bool)
    chosen = []
    steps = []
    started = time.perf_counter()
    for rank in range(1, k + 1):
        best_index = -1
        best_abs = -1.0
        best_signed = 0.0
        # Full scan over every unselected candidate at every step.
        for start, chunk in reader.iter_chunks(chunk_rows):
            block = np.asarray(chunk, dtype=np.float64)
            dots = block @ r
            abs_dots = np.abs(dots)
            mask = selected[start:start + len(abs_dots)]
            if mask.any():
                abs_dots = abs_dots.copy()
                abs_dots[mask] = -1.0
            pos = int(np.argmax(abs_dots))
            score = float(abs_dots[pos])
            global_index = start + pos
            # Since IDs are sorted and chunks are scanned in ascending order,
            # a strict comparison keeps the smallest canonical ID on exact
            # absolute-residual ties (and on all-zero remaining residuals).
            if score > best_abs:
                best_abs = score
                best_index = global_index
                best_signed = float(dots[pos])
        if best_index < 0 or best_abs < 0.0:
            raise ValueError("no unselected candidate remains")
        selected[best_index] = True
        data_id = reader.ids[best_index]
        chosen.append(data_id)
        if collect_steps:
            steps.append({
                "rank": rank,
                "index": best_index,
                "data_id": data_id,
                "signed_residual": best_signed,
                "squared_gain": float(best_signed * best_signed),
                "abs_residual": best_abs,
                "initial_sc": float(scores[best_index]),
                "residual_norm2_before": float(np.dot(r, r)),
            })
        selected_row = np.asarray(reader.row(best_index), dtype=np.float64)
        if selected_row.shape != (d,):
            raise ValueError("selected vector dimension mismatch")
        r = r - lambda_value * best_signed * selected_row
        if not np.isfinite(r).all():
            raise ValueError("residual became non-finite")
    elapsed = time.perf_counter() - started
    return GreedyResult(
        ids=tuple(chosen), initial_scores=scores, steps=tuple(steps),
        final_residual=r, residual_norm2=float(np.dot(r, r)),
        numeric_policy=NUMERIC_POLICY, lambda_=lambda_value, k=k,
        chunk_rows=chunk_rows,
    )


def oracle_greedy_dense(matrix, ids, *, k, lambda_=1.0):
    """Small-matrix oracle directly following the paper's W/Gram equations.

    Only call this on a tiny CPU matrix; production never allocates N x N.
    """
    X = np.asarray(matrix, dtype=np.float64)
    ids = tuple(str(item) for item in ids)
    if X.ndim != 2 or len(ids) != X.shape[0] or list(ids) != sorted(ids):
        raise ValueError("oracle needs sorted ids and a matching N x d matrix")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > X.shape[0]:
        raise ValueError("invalid K")
    lambda_value = _validate_lambda(lambda_)
    rows = X.shape[0]
    gram = X @ X.T           # explicit N x N only in this tiny oracle
    w = gram @ np.ones(rows, dtype=np.float64)
    initial = w.copy()
    unselected = np.ones(rows, dtype=bool)
    r = X.T @ np.ones(rows, dtype=np.float64)
    chosen, steps = [], []
    for rank in range(1, k + 1):
        objective = np.where(unselected, w * w, -1.0)
        best = int(np.argmax(objective))
        if not unselected.any():
            raise ValueError("oracle has no remaining candidate")
        # Ties: np.argmax returns the first (smallest canonical ID).
        signed = float(w[best])
        chosen.append(ids[best])
        steps.append({
            "rank": rank, "index": best, "data_id": ids[best],
            "signed_residual": signed, "squared_gain": float(signed * signed),
            "abs_residual": abs(signed), "initial_sc": float(initial[best]),
            "residual_norm2_before": float(np.dot(r, r)),
        })
        unselected[best] = False
        w = w - lambda_value * gram[:, best] * signed
        w[~unselected] = 0.0
        update = X[best]
        r = r - lambda_value * signed * update
    return {
        "ids": tuple(chosen), "initial_scores": initial, "steps": tuple(steps),
        "final_residual": r, "residual_norm2": float(np.dot(r, r)),
        "gram_shape": tuple(gram.shape), "numeric_policy": "dense_float64_oracle",
    }
