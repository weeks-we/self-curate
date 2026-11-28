"""FIFO representation queue, including wrap-around and resume state."""

from __future__ import annotations

import numpy as np

from ..errors import BaselineError, Codes


class ReprQueue:
    def __init__(self, size: int, dim: int):
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "queue_size must be a positive int", value=repr(size))
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "queue dim must be a positive int", value=repr(dim))
        self.size = size
        self.dim = dim
        self._storage = np.zeros((size, dim), dtype=np.float32)
        self.pointer = 0
        self.count = 0

    def __len__(self):
        return self.count

    @property
    def matrix(self):
        return self._storage[: self.count]

    def push(self, projected):
        array = np.asarray(projected, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        if array.shape[1] != self.dim:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Queue entry has the wrong width",
                got=int(array.shape[1]),
                expected=self.dim,
            )
        indices = (np.arange(self.pointer, self.pointer + array.shape[0]) % self.size).astype(np.int64)
        self._storage[indices] = array
        self.pointer = int((self.pointer + array.shape[0]) % self.size)
        self.count = min(self.size, self.count + int(array.shape[0]))

    def mean_distance(self, projected):
        """Mean Euclidean distance to the queue; zeros when the queue is empty."""
        array = np.asarray(projected, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        if self.count == 0:
            return np.zeros(array.shape[0], dtype=np.float32)
        valid = self._storage[: self.count]
        # cdist(p=2) without padding tricks: differences are small in smoke runs,
        # and chunking keeps memory bounded for long pools.
        output = np.empty(array.shape[0], dtype=np.float32)
        for start in range(0, array.shape[0], 64):
            block = array[start : start + 64]
            diff = block[:, None, :] - valid[None, :, :]
            output[start : start + block.shape[0]] = np.sqrt((diff * diff).sum(-1)).mean(axis=1)
        return output

    def state_dict(self):
        return {
            "size": self.size,
            "dim": self.dim,
            "pointer": self.pointer,
            "count": self.count,
            "storage": self._storage.copy(),
        }

    def load_state_dict(self, state):
        if state.get("size") != self.size or state.get("dim") != self.dim:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Queue state belongs to another queue shape",
                size=state.get("size"),
                dim=state.get("dim"),
            )
        storage = np.asarray(state["storage"], dtype=np.float32)
        if storage.shape != (self.size, self.dim):
            raise BaselineError(Codes.STALE_CACHE, "Queue storage shape mismatch", shape=list(storage.shape))
        self._storage = storage.copy()
        self.pointer = int(state["pointer"])
        self.count = int(state["count"])
        if not (0 <= self.pointer < self.size and 0 <= self.count <= self.size):
            raise BaselineError(Codes.STALE_CACHE, "Queue counters are out of range")
        return self
