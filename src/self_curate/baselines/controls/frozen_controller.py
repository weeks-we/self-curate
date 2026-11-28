"""Frozen-controller control: proposals only ever come from M0.

The student still trains exactly like the online reference.  What is frozen is
the *controller* (plus any internalized adapter it may have), which is the point
of the comparison: it isolates parameter self-evolution from having a policy at
all.
"""

from __future__ import annotations

from ..errors import BaselineError, Codes


class FrozenControllerSelector:
    method = "frozen_controller"
    selection_mode = "online"

    def __init__(self, *, controller, m0_identity, freeze_adapter=True, k_per_batch=None):
        if not callable(getattr(controller, "propose", None)):
            raise BaselineError(Codes.INVALID_CONFIG, "Frozen controller must expose propose(state, history, ctx)")
        if not isinstance(m0_identity, str) or not m0_identity:
            raise BaselineError(Codes.INVALID_CONFIG, "m0_identity (hash) is required")
        self.controller = controller
        self.m0_identity = m0_identity
        self.freeze_adapter = bool(freeze_adapter)
        self.k_per_batch = k_per_batch
        self.history = []
        self.refresh_attempts = 0

    def identity(self):
        return {
            "method": self.method,
            "m0_identity": self.m0_identity,
            "freeze_adapter": self.freeze_adapter,
            "k_per_batch": self.k_per_batch,
        }

    def propose(self, state, ctx):
        if state.get("controller_checkpoint") not in (None, self.m0_identity):
            raise BaselineError(
                Codes.INTEGRITY,
                "Controller checkpoint moved; this control freezes it at M0",
                expected=self.m0_identity,
                got=state.get("controller_checkpoint"),
            )
        if self.freeze_adapter and state.get("controller_adapter_hash") not in (None, self.m0_identity):
            raise BaselineError(
                Codes.INTEGRITY,
                "Internalized controller adapter changed; freeze it or rename the control",
                got=state.get("controller_adapter_hash"),
            )
        proposal = self.controller.propose(state, self.history, ctx)
        self.history.append({"state": state, "proposal": proposal})
        return proposal

    # -- OnlineSelector ---------------------------------------------------
    def score_and_select(self, candidate_batch, model_state, ctx):
        step = int(candidate_batch.get("step", 0))
        proposal = self.propose(
            {
                "controller_checkpoint": model_state.get("controller_checkpoint", self.m0_identity),
                "controller_adapter_hash": model_state.get("controller_adapter_hash"),
                "step": step,
                "candidates": list(candidate_batch.get("ids") or ()),
            },
            ctx,
        )
        ids = list(proposal.get("ids") or ())
        k = self.k_per_batch or len(ids)
        if len(ids) < k:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Frozen controller proposed too few IDs", got=len(ids), k=k)
        return ids[:k], {"proposal": proposal}

    def after_update(self, update_stats, ctx):
        return None

    def state_dict(self):
        return {"identity": self.identity(), "history": self.history}

    def load_state_dict(self, state):
        if state.get("identity") != self.identity():
            raise BaselineError(Codes.STALE_CACHE, "Frozen-controller state belongs to another control")
        self.history = list(state["history"])
        return self
