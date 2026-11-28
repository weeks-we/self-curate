"""Small Gaussian-process surrogate over recipe encodings.

Upstream uses a GP as a ranking aid, not as the decision maker: the ranker still
chooses a complete recipe, and the full-SFT evaluation is what enters history.
This implementation is a straightforward RBF GP with a Cholesky solve, which is
enough for the B=3/5 budgets and deterministic on CPU.
"""

from __future__ import annotations

import numpy as np

from ..errors import BaselineError, Codes


class GPRegressor:
    def __init__(self, *, length_scale=0.5, signal=1.0, noise=1e-6, normalize=True):
        if length_scale <= 0 or signal <= 0 or noise <= 0:
            raise BaselineError(Codes.INVALID_CONFIG, "GP hyperparameters must be positive")
        self.length_scale = float(length_scale)
        self.signal = float(signal)
        self.noise = float(noise)
        self.normalize = bool(normalize)
        self._X = None
        self._y = None
        self._mean = 0.0
        self._std = 1.0
        self._cholesky = None
        self._alpha = None

    def _kernel(self, A, B):
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        sq = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return self.signal * np.exp(-0.5 * sq / (self.length_scale**2))

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != len(y):
            raise BaselineError(Codes.INVALID_SCORE, "GP inputs are misaligned", X=list(X.shape), y=len(y))
        if len(y) < 1:
            raise BaselineError(Codes.INVALID_SCORE, "GP needs at least one observation")
        self._mean = float(y.mean()) if self.normalize else 0.0
        self._std = float(y.std()) or 1.0 if self.normalize else 1.0
        target = (y - self._mean) / self._std
        K = self._kernel(X, X) + self.noise * np.eye(len(X))
        try:
            cholesky = np.linalg.cholesky(K)
        except np.linalg.LinAlgError as exc:
            raise BaselineError(Codes.INVALID_SCORE, "GP kernel is not positive definite") from exc
        self._X, self._y = X, target
        self._cholesky = cholesky
        self._alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, target))
        return self

    def predict(self, X):
        if self._X is None:
            raise BaselineError(Codes.INVALID_SCORE, "GP has not been fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        Ks = self._kernel(self._X, X)
        mean = Ks.T @ self._alpha
        v = np.linalg.solve(self._cholesky, Ks)
        variance = np.clip(self.signal - (v**2).sum(axis=0), 1e-12, None)
        return mean * self._std + self._mean, np.sqrt(variance) * self._std

    def ucb(self, X, *, beta=1.0):
        mean, std = self.predict(X)
        return mean + float(beta) * std
