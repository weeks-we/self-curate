"""NICE selector: match NICE dev gradients against training-gradient features.

The development side is a *reward* gradient, so it can never reuse LESS's
reference-answer gradient cache.  The selector therefore takes its own
``dev_features`` mapping produced by the NICE gradient stage and refuses to run
if the reward diagnostics show an all-zero target: a zero target would make
every influence score zero and would not be a NICE run.
"""

from __future__ import annotations

import numpy as np

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from ..less.matching import aggregate, influence, normalize_weights


class NICESelector:
    method = "nice"
    selection_mode = "static"

    def __init__(
        self,
        training_features,
        dev_features,
        *,
        checkpoints,
        checkpoint_weights,
        reward_diagnostics,
        policy_variant="vanilla",
        do_normalize=False,
        mc_samples=None,
        aggregation="mean_then_max",
        sign_check=None,
    ):
        self.training_features = training_features
        self.dev_features = dev_features
        self.checkpoints = tuple(checkpoints)
        self.checkpoint_weights = tuple(checkpoint_weights)
        self.reward_diagnostics = reward_diagnostics
        self.policy_variant = policy_variant
        self.do_normalize = bool(do_normalize)
        self.mc_samples = mc_samples
        self.aggregation = aggregation
        self.sign_check = sign_check

    def _validate(self, pool):
        if self.policy_variant not in (
            "vanilla",
            "rejection",
            "hard_rejection",
            "topk_rejection",
            "topk_hard",
        ):
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown NICE policy variant", value=self.policy_variant)
        diagnostics = self.reward_diagnostics or {}
        if diagnostics.get("all_zero") is True:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Every development reward is zero; NICE would have a degenerate target. "
                "Increase MC, fix the verifier, or change development difficulty; do not swap in reference gradients.",
                mc=self.mc_samples,
            )
        if diagnostics.get("mean") in (None, 0):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "NICE target has no usable reward signal", diagnostics=diagnostics)
        if not self.checkpoints:
            raise BaselineError(Codes.INVALID_CONFIG, "NICE needs at least one warmup checkpoint")
        if len(self.checkpoints) != len(self.checkpoint_weights):
            raise BaselineError(Codes.INVALID_CONFIG, "One weight per checkpoint is required")
        group_signature = None
        width = None
        for checkpoint in self.checkpoints:
            if checkpoint not in self.training_features or checkpoint not in self.dev_features:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Missing NICE gradient features", checkpoint=checkpoint)
            matrix = np.asarray(self.training_features[checkpoint])
            if matrix.ndim != 2 or matrix.shape[0] != len(pool.ids):
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Training features are not aligned to the pool",
                    checkpoint=checkpoint,
                    shape=list(matrix.shape),
                    pool=len(pool.ids),
                )
            if width is None:
                width = int(matrix.shape[1])
            elif int(matrix.shape[1]) != width:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "NICE training feature widths differ across checkpoints",
                    checkpoint=checkpoint,
                    width=int(matrix.shape[1]),
                    expected=width,
                )
            blocks = self.dev_features[checkpoint]
            if not isinstance(blocks, dict) or not blocks:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "NICE development feature groups are missing",
                    checkpoint=checkpoint,
                )
            signature = tuple(sorted(blocks))
            if group_signature is None:
                group_signature = signature
            elif signature != group_signature:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "NICE development feature groups differ across checkpoints",
                    checkpoint=checkpoint,
                    groups=list(signature),
                    expected=list(group_signature),
                )
            for group in signature:
                block = np.asarray(blocks[group])
                if block.ndim != 2 or block.shape[0] < 1 or block.shape[1] < 1:
                    raise BaselineError(
                        Codes.INVALID_SCORE,
                        "NICE dev feature block must be a nonempty 2D matrix",
                        checkpoint=checkpoint,
                        group=group,
                        shape=list(block.shape),
                    )
                if int(block.shape[1]) != width:
                    raise BaselineError(
                        Codes.STALE_CACHE,
                        "NICE development feature width differs from training features",
                        checkpoint=checkpoint,
                        group=group,
                        width=int(block.shape[1]),
                        expected=width,
                    )
        unexpected = sorted(set(self.training_features) - set(self.checkpoints))
        if unexpected:
            raise BaselineError(
                Codes.STALE_CACHE,
                "NICE training features contain checkpoints outside the configured list",
                checkpoints=unexpected,
            )

    def prepare(self, ctx):
        return None

    def score(self, pool, ctx):
        self._validate(pool)
        groups = sorted(next(iter(self.dev_features.values())))
        per_checkpoint = []
        columns = {}
        for checkpoint in self.checkpoints:
            offset = 0
            blocks = []
            for group in groups:
                block = np.asarray(self.dev_features[checkpoint][group], dtype=np.float64)
                columns[group] = list(range(offset, offset + block.shape[0]))
                offset += block.shape[0]
                blocks.append(block)
            per_checkpoint.append(influence(self.training_features[checkpoint], np.vstack(blocks)))
        combined = aggregate(
            per_checkpoint,
            normalize_weights(self.checkpoint_weights),
            columns,
            nan_to_num=True,
            aggregation=self.aggregation,
        )
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "reward_policy_gradient_influence",
                "checkpoints": list(self.checkpoints),
                "checkpoint_weights": normalize_weights(self.checkpoint_weights),
                "groups": groups,
                "policy_variant": self.policy_variant,
                "do_normalize": self.do_normalize,
                "mc_samples": self.mc_samples,
                "reward_diagnostics": self.reward_diagnostics,
                "sign_convention": "dev grad of sum -log p weighted by reward; positive dot product is beneficial",
                "sign_check": self.sign_check,
                "pool_fingerprint": ctx.pool_fingerprint,
            },
        )
        for sample_id, value in zip(pool.ids, combined):
            table.set(sample_id, float(value))
        return table

    def select(self, scores, pool, ctx):
        scores.require_all(pool.ids)
        ranked = scores.ranked(pool.ids)
        ids = ranked[: ctx.quota]
        if len(ids) < ctx.quota:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Fewer scored rows than the requested quota", requested=ctx.quota)
        deviations = ["nice.absolute_k", f"nice.policy_{self.policy_variant}"]
        if self.mc_samples is not None and self.mc_samples != 500:
            deviations.append(f"nice.mc_{self.mc_samples}_transferred_budget")
        if self.sign_check != "passed":
            deviations.append("nice.sign_check_pending")
        return StaticSelection(
            scores,
            tuple(ids),
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids)),
            deviations=tuple(deviations),
            artifacts={"top_score": scores.score(ids[0]), "cutoff_score": scores.score(ids[-1])},
        )
