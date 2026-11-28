"""Fixed policy + dynamic refresh.

The policy (rule, threshold, k) is frozen at M0.  Only the *inputs* the rule
reads may be refreshed from the current student checkpoint, at the same cadence
as the online reference.  Refresh cost is charged by the caller.
"""

from __future__ import annotations

from ..common import digest
from ..errors import BaselineError, Codes
from ..interfaces import Context

RULES = ("max_nll", "max_entropy", "min_ppl", "max_ifd")


class FixedPolicySelector:
    method = "fixed_policy_refresh"
    selection_mode = "online"

    def __init__(self, *, rule, k_per_batch, refresh_interval_steps=1, seed=0):
        if rule not in RULES:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown fixed rule", value=rule)
        if refresh_interval_steps < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "refresh interval must be positive")
        self.rule = rule
        self.k_per_batch = int(k_per_batch)
        self.refresh_interval_steps = int(refresh_interval_steps)
        self.seed = int(seed)
        self.scores: dict[str, float] = {}
        self.score_version = 0
        self.last_refresh_step = None
        self.policy_identity = digest({"rule": rule, "seed": seed, "k": k_per_batch})

    def identity(self):
        return {
            "method": self.method,
            "rule": self.rule,
            "k_per_batch": self.k_per_batch,
            "refresh_interval_steps": self.refresh_interval_steps,
            "policy_identity": self.policy_identity,
        }

    def refresh(self, scores: dict, *, step):
        """Install freshly computed signals without changing the rule."""
        if not scores:
            raise BaselineError(Codes.INVALID_SCORE, "Refresh produced no scores")
        self.scores = {k: float(v) for k, v in scores.items()}
        self.score_version += 1
        self.last_refresh_step = int(step)
        return {"score_version": self.score_version, "step": step, "scored": len(self.scores)}

    def due(self, step):
        return self.last_refresh_step is None or (int(step) - self.last_refresh_step) >= self.refresh_interval_steps

    def select(self, ids, *, step):
        if self.due(step):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Fixed-policy refresh is due but no fresh signals were supplied",
                step=step,
                last_refresh_step=self.last_refresh_step,
            )
        available = [i for i in ids if i in self.scores]
        if len(available) < self.k_per_batch:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Not enough scored candidates in this microbatch",
                available=len(available),
                k=self.k_per_batch,
            )
        descending = self.rule.startswith("max_")
        ranked = sorted(available, key=lambda i: (-self.scores[i] if descending else self.scores[i], i))
        return ranked[: self.k_per_batch], {"score_version": self.score_version}

    # -- OnlineSelector --------------------------------------------------
    def score_and_select(self, candidate_batch, model_state, ctx: Context):
        step = int(candidate_batch.get("step", 0))
        if candidate_batch.get("scores"):
            self.refresh(candidate_batch["scores"], step=step)
        return self.select(candidate_batch["ids"], step=step)

    def after_update(self, update_stats, ctx: Context) -> None:
        return None

    def state_dict(self):
        return {
            "identity": self.identity(),
            "scores": self.scores,
            "score_version": self.score_version,
            "last_refresh_step": self.last_refresh_step,
        }

    def load_state_dict(self, state):
        if state.get("identity") != self.identity():
            raise BaselineError(Codes.STALE_CACHE, "Fixed-policy state belongs to another rule/policy")
        self.scores = dict(state["scores"])
        self.score_version = int(state["score_version"])
        self.last_refresh_step = state["last_refresh_step"]
        return self
