"""NICE's policy-gradient construction, separated from generation and autograd.

Upstream ``obtain_policy_gradients``:

* MC-sample ``mc`` answers, append the ground-truth answer, score all of them,
  then ``pop`` the ground truth (vanilla) or keep it as a rejection threshold.
* For each kept sample: ``loss = mean NLL over answer tokens`` (HF causal LM),
  ``loss *= answer_token_count`` when ``do_normalize=False``, ``loss *= reward``,
  ``backward()`` and accumulate.
* ``rejection`` policies skip samples with ``reward <= true_reward - 1e-5``
  (hard) or ``reward <= 0`` and divide by the number of kept positives.
* If nothing survives and ``worst_case_protect`` is set, fall back to the
  ground-truth answer with its own reward; otherwise the gradient is zero.

Sign convention: the dev gradient is ``sum_i R_i * grad(sum_t -log p(y_i,t))``,
i.e. ``grad(-J)`` for ``J = E[R]``.  Training features are also gradients of
``-log p``; a positive dot product therefore means "this sample's update moves
the policy in the direction that increased reward".  Upstream does *not* add a
second negative sign, and neither do we.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..errors import BaselineError, Codes

POLICIES = ("vanilla", "rejection", "hard_rejection", "topk_rejection", "topk_hard")
TOPK = 10
HARD_MARGIN = 1e-5


@dataclass
class Rollout:
    reward: float
    tokens: int
    gradient: np.ndarray | None = None
    sequence_id: str | None = None


@dataclass
class RolloutBatch:
    """One development example's samples.  ``true_reward`` is the reference answer's reward."""

    rollouts: list[Rollout]
    true_reward: float
    reference_gradient: np.ndarray | None = None
    reference_tokens: int = 0
    mc_requested: int = 0

    def __post_init__(self):
        if not self.rollouts:
            raise BaselineError(Codes.INVALID_SCORE, "A rollout batch cannot be empty")
        for rollout in self.rollouts:
            if not math.isfinite(float(rollout.reward)):
                raise BaselineError(Codes.INVALID_SCORE, "Non-finite rollout reward")
            if isinstance(rollout.tokens, bool) or not isinstance(rollout.tokens, int) or rollout.tokens < 1:
                raise BaselineError(Codes.INVALID_SCORE, "Rollout needs a positive answer-token count", tokens=rollout.tokens)


@dataclass
class PolicyGradient:
    vector: np.ndarray
    used: int
    positives: int
    fallback_used: bool
    weights: list[float] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "used": self.used,
            "positives": self.positives,
            "fallback_used": self.fallback_used,
            "weights": self.weights,
            "diagnostics": self.diagnostics,
        }


def _policy_flags(policy):
    if policy not in POLICIES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown NICE policy variant", value=policy)
    rejection = policy != "vanilla"
    hard = policy in ("hard_rejection", "topk_hard")
    topk = TOPK if policy in ("topk_rejection", "topk_hard") else -1
    return rejection, hard, topk


def build_policy_gradient(
    batch: RolloutBatch,
    *,
    policy="vanilla",
    do_normalize=False,
    worst_case_protect=False,
):
    """Return the accumulated dev gradient and the exact weights that produced it."""
    rejection, hard, topk = _policy_flags(policy)
    rewards = [float(r.reward) for r in batch.rollouts]
    true_reward = float(batch.true_reward)
    rejection_score = true_reward - HARD_MARGIN if hard else 0.0

    order = list(range(len(rewards)))
    if topk > 0:
        order = sorted(order, key=lambda i: (rewards[i], -i))[-topk:][::-1]

    dimension = None
    accumulator = None
    used = 0
    positives = 0
    weights = []
    for index in order:
        rollout = batch.rollouts[index]
        if rejection and rewards[index] <= rejection_score:
            continue
        if rollout.gradient is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Rollout gradient was not computed", sequence_id=rollout.sequence_id)
        if dimension is None:
            dimension = rollout.gradient.shape
            accumulator = np.zeros(dimension, dtype=np.float64)
        if rollout.gradient.shape != dimension:
            raise BaselineError(Codes.INVALID_SCORE, "Rollout gradients have different parameter layouts")
        scale = 1.0 if do_normalize else float(rollout.tokens)
        weight = rewards[index] * scale
        accumulator += weight * np.asarray(rollout.gradient, dtype=np.float64)
        weights.append(weight)
        used += 1
        if rewards[index] > 0:
            positives += 1

    fallback = False
    if rejection and used == 0:
        if worst_case_protect:
            if batch.reference_gradient is None:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "worst_case_protect needs the reference-answer gradient",
                )
            scale = 1.0 if do_normalize else float(batch.reference_tokens)
            weight = true_reward * scale
            accumulator = weight * np.asarray(batch.reference_gradient, dtype=np.float64)
            weights = [weight]
            used, positives, fallback = 1, int(true_reward > 0), True
        else:
            dimension = batch.reference_gradient.shape if batch.reference_gradient is not None else (1,)
            accumulator = np.zeros(dimension, dtype=np.float64)
    elif rejection and used:
        # Upstream divides by the number of retained samples:
        # sum(score > rejection_score) (line 439 of upstream collect_grad_reps).
        # For rejection (threshold 0) this equals positives, but for
        # hard_rejection the threshold is true_reward - 1e-5, so dividing by
        # "reward > 0" was wrong whenever a kept rollout had reward <= 0.
        accumulator = accumulator / used

    diagnostics = reward_diagnostics(rewards)
    diagnostics.update(
        {
            "policy": policy,
            "do_normalize": bool(do_normalize),
            "rejection_score": rejection_score if rejection else None,
            "true_reward": true_reward,
            "topk": topk,
            "kept": used,
            "mc_requested": batch.mc_requested or len(rewards),
        }
    )
    return PolicyGradient(
        vector=accumulator,
        used=used,
        positives=positives,
        fallback_used=fallback,
        weights=weights,
        diagnostics=diagnostics,
    )


def reward_diagnostics(rewards):
    values = [float(r) for r in rewards]
    if not values:
        return {"count": 0, "mean": None, "nonzero": 0, "variance": None, "all_zero": True}
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    nonzero = sum(1 for v in values if v != 0)
    return {
        "count": len(values),
        "mean": mean,
        "nonzero": nonzero,
        "variance": variance,
        "min": min(values),
        "max": max(values),
        "all_zero": nonzero == 0,
    }


def kept_weights(rewards, true_reward, *, policy, tokens, do_normalize=False, worst_case_protect=False):
    """Which rollouts enter the gradient and with what scalar weight.

    Mirrors ``build_policy_gradient`` without touching autograd, so the collector
    can accumulate gradients itself on GPU.
    """
    rejection, hard, topk = _policy_flags(policy)
    rewards = [float(r) for r in rewards]
    tokens = [int(t) for t in tokens]
    if len(rewards) != len(tokens):
        raise BaselineError(Codes.INVALID_SCORE, "Rewards and token counts differ", rewards=len(rewards), tokens=len(tokens))
    rejection_score = float(true_reward) - HARD_MARGIN if hard else 0.0
    order = list(range(len(rewards)))
    if topk > 0:
        order = sorted(order, key=lambda i: (rewards[i], -i))[-topk:][::-1]
    kept = []
    for index in order:
        if rejection and rewards[index] <= rejection_score:
            continue
        scale = 1.0 if do_normalize else float(tokens[index])
        kept.append((index, rewards[index] * scale))
    positives = sum(1 for index, _ in kept if rewards[index] > 0)
    fallback = bool(rejection and not kept and worst_case_protect)
    if rejection and kept:
        # Upstream denominator: sum(score > rejection_score) over reward_score.
        # Every retained entry satisfies score > rejection_score, so this is
        # len(kept), not the count of strictly positive rewards.
        denominator = len(kept)
        kept = [(index, weight / denominator) for index, weight in kept]
    return kept, {
        "rejection": rejection,
        "hard": hard,
        "topk": topk,
        "rejection_score": rejection_score,
        "positives": positives,
        "fallback": fallback,
    }
