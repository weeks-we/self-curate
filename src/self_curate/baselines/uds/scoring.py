"""Utility and diversity scores exactly as in ``UDSamplingTrainer``.

``utility = sum(svdvals(logits))`` — the nuclear norm of the ``(T, V)`` logits
matrix, not a token mean and not a low-rank approximation.

``FastJLProjector`` mirrors upstream:

    right: X * d2 -> real FFT over vocab -> take idx2 -> * sqrt(V)/sqrt(r2)
    left : X * d1 -> real FFT over time  -> take idx1 -> * sqrt(T)/sqrt(r1)

with ``r1 = projection_dim2`` (time) and ``r2 = projection_dim1`` (vocab), so the
flattened representation has ``projection_dim1 * projection_dim2`` entries.
Upstream draws the masks from the global torch RNG without a seed; here the seed
is explicit and part of the resume state, which is a recorded deviation.

Because multiplying a zero row by ``d1`` is zero and both transforms are linear
per row, right-zero padding contributes nothing to the projection.  SVD also
gets extra zero singular values.  Padding is therefore score-invariant, which is
checked on CPU.
"""

from __future__ import annotations

import numpy as np

from ..errors import BaselineError, Codes


def nuclear_norm(logits) -> float:
    matrix = np.asarray(logits, dtype=np.float64)
    if matrix.ndim != 2:
        raise BaselineError(Codes.INVALID_SCORE, "Nuclear norm expects (T, V) logits", shape=list(matrix.shape))
    if not np.isfinite(matrix).all():
        raise BaselineError(Codes.INVALID_SCORE, "Logits contain NaN/Inf")
    return float(np.linalg.svd(matrix, compute_uv=False).sum())


class FastJLProjector:
    def __init__(self, T: int, V: int, r1: int, r2: int, *, seed=0):
        if min(T, V, r1, r2) < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "FastJL dimensions must be positive", T=T, V=V, r1=r1, r2=r2)
        self.T, self.V, self.r1, self.r2 = int(T), int(V), int(r1), int(r2)
        self.seed = int(seed)
        generator = np.random.Generator(np.random.PCG64(self.seed))
        self.d2 = (generator.integers(0, 2, size=V, dtype=np.int8) * 2 - 1).astype(np.float32)
        self.idx2 = generator.integers(0, V, size=r2)
        self.d1 = (generator.integers(0, 2, size=T, dtype=np.int8) * 2 - 1).astype(np.float32)
        self.idx1 = generator.integers(0, T, size=r1)
        self.scale_r = float(np.sqrt(V) / np.sqrt(r2))
        self.scale_l = float(np.sqrt(T) / np.sqrt(r1))

    @property
    def dim(self):
        # Flattening a (r1, r2) output gives projection_dim2 * projection_dim1.
        return self.r1 * self.r2

    def identity(self):
        return {
            "projector": "FastJL",
            "T": self.T,
            "V": self.V,
            "r1": self.r1,
            "r2": self.r2,
            "seed": self.seed,
            "scale_r": self.scale_r,
            "scale_l": self.scale_l,
        }

    def project(self, matrix):
        array = np.asarray(matrix, dtype=np.float32)
        if array.ndim != 2:
            raise BaselineError(Codes.INVALID_SCORE, "FastJL expects one (T, V) matrix", shape=list(array.shape))
        seq_len, vocab = array.shape
        if vocab != self.V:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Vocabulary width does not match the projector; check model.config.text_config.vocab_size",
                got=vocab,
                expected=self.V,
            )
        if seq_len > self.T:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Sequence is longer than the projector's fixed T; upstream assumes L == max_seq_len",
                got=seq_len,
                T=self.T,
            )
        if seq_len < self.T:
            padded = np.zeros((self.T, vocab), dtype=array.dtype)
            padded[:seq_len] = array
            array = padded
        transformed = array * self.d2
        transformed = np.fft.fft(transformed, axis=-1).real
        transformed = transformed[..., self.idx2] * self.scale_r
        transformed = transformed * self.d1[:, None]
        transformed = np.fft.fft(transformed, axis=0).real
        transformed = transformed[self.idx1, :] * self.scale_l
        return transformed.reshape(-1)


def combined_scores(utility, diversity, alpha):
    utility = np.asarray(utility, dtype=np.float64)
    diversity = np.asarray(diversity, dtype=np.float64)
    if utility.shape != diversity.shape:
        raise BaselineError(
            Codes.INVALID_SCORE,
            "Utility and diversity vectors must align",
            utility=list(utility.shape),
            diversity=list(diversity.shape),
        )
    if not np.isfinite(float(alpha)):
        raise BaselineError(Codes.INVALID_CONFIG, "UDS alpha must be finite", alpha=alpha)
    return utility + float(alpha) * diversity
