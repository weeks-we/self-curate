"""Random-dynamic: the online reference's schedule with random selection."""

from __future__ import annotations

import numpy as np

from ..common import digest
from ..errors import BaselineError, Codes
from ..interfaces import Context


class RandomDynamicSelector:
    method = "random_dynamic"
    selection_mode = "online"

    def __init__(self, *, k_per_batch, seed=0, no_revisit=False, start_step=0):
        if isinstance(k_per_batch, bool) or not isinstance(k_per_batch, int) or k_per_batch < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "k_per_batch must be a positive integer", value=repr(k_per_batch))
        self.k_per_batch = k_per_batch
        self.seed = int(seed)
        self.no_revisit = bool(no_revisit)
        self.start_step = int(start_step)
        self.seen: set[str] = set()
        self.steps = 0
        self.presentations = 0
        self.exposures: dict[str, int] = {}

    def identity(self):
        return {
            "method": self.method,
            "k_per_batch": self.k_per_batch,
            "seed": self.seed,
            "no_revisit": self.no_revisit,
            "start_step": self.start_step,
        }

    def _rng(self, step):
        return np.random.Generator(np.random.PCG64(int(digest({"seed": self.seed, "step": step})[:16], 16)))

    def select(self, ids, *, step):
        ids = list(ids)
        if len(ids) < self.k_per_batch:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Candidate batch is smaller than k",
                batch=len(ids),
                k=self.k_per_batch,
            )
        if self.no_revisit:
            candidates = [i for i in ids if i not in self.seen]
            if len(candidates) < self.k_per_batch:
                return [], {"stopped": "unseen_exhausted", "unseen": len(candidates)}
        else:
            candidates = ids
        rng = self._rng(step)
        chosen = rng.choice(len(candidates), size=self.k_per_batch, replace=False)
        selected = [candidates[int(i)] for i in sorted(chosen)]
        self.seen.update(selected)
        self.steps += 1
        self.presentations += len(selected)
        for sample_id in selected:
            self.exposures[sample_id] = self.exposures.get(sample_id, 0) + 1
        return selected, {"stopped": None, "step": step}

    # -- OnlineSelector -------------------------------------------------
    def score_and_select(self, candidate_batch, model_state, ctx: Context):
        step = int(candidate_batch.get("step", self.steps))
        if step < self.start_step:
            return list(candidate_batch["ids"]), {"stopped": None, "warmup": True, "step": step}
        return self.select(candidate_batch["ids"], step=step)

    def after_update(self, update_stats, ctx: Context) -> None:
        return None

    def state_dict(self):
        return {
            "identity": self.identity(),
            "seen": sorted(self.seen),
            "steps": self.steps,
            "presentations": self.presentations,
            "exposures": self.exposures,
        }

    def load_state_dict(self, state):
        if state.get("identity") != self.identity():
            raise BaselineError(Codes.STALE_CACHE, "Random-dynamic state belongs to another schedule/seed")
        self.seen = set(state["seen"])
        self.steps = int(state["steps"])
        self.presentations = int(state["presentations"])
        self.exposures = dict(state["exposures"])
        return self
