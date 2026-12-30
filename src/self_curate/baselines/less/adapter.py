"""LESS selector: consume cached gradient features, match, take K.

The selector never computes a gradient.  If the warmup optimizer state, the
training features or the target features are missing, it refuses: computing a
cheaper substitute (SGD direction, loss ranking) and still calling it LESS is
exactly what the protocol forbids.

Checkpoint weights follow the official run scripts: the epoch-average learning
rate, renormalized to 1.  Normalization of the feature rows is a separate,
explicit switch because the official matching example passes *unnormalized*
gradients while ``get_info``'s default directory path resolves to ``all_orig.pt``
(which is normalized).  Both are recorded in the receipt.
"""

from __future__ import annotations

import numpy as np

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from .matching import aggregate, influence, top_k
from .weights import resolve_weights

NORMALIZATIONS = ("normalized", "unnormalized")


class LESSSelector:
    method = "less"
    selection_mode = "static"

    def __init__(
        self,
        training_features,
        dev_features,
        *,
        checkpoints,
        checkpoint_weights=None,
        average_learning_rates=None,
        weight_rule="explicit",
        gradient_type="adam",
        feature_normalization="normalized",
        feature_meta=None,
        aggregation="mean_then_max",
    ):
        """
        training_features: {checkpoint -> (N, P) matrix aligned to pool.ids}
        dev_features:      {checkpoint -> {group -> (V_g, P) matrix}}
        """
        if feature_normalization not in NORMALIZATIONS:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown feature normalization", value=feature_normalization)
        self.training_features = training_features
        self.dev_features = dev_features
        self.checkpoints = tuple(checkpoints)
        self.checkpoint_weights = tuple(checkpoint_weights or ())
        self.average_learning_rates = tuple(average_learning_rates or ())
        self.weight_rule = weight_rule
        self.gradient_type = gradient_type
        self.feature_normalization = feature_normalization
        self.feature_meta = feature_meta or {}
        self.aggregation = aggregation
        self._weights = None
        self._weight_meta = None

    # -- validation ----------------------------------------------------
    def _check_identity(self, pool, ctx):
        if not self.checkpoints:
            raise BaselineError(Codes.INVALID_CONFIG, "LESS needs at least one warmup checkpoint")
        weights, meta = resolve_weights(
            checkpoint_weights=self.checkpoint_weights,
            average_learning_rates=self.average_learning_rates,
            weight_rule=self.weight_rule,
        )
        if len(self.checkpoints) != len(weights):
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "One weight per checkpoint is required",
                checkpoints=len(self.checkpoints),
                weights=len(weights),
            )
        self._weights, self._weight_meta = weights, meta
        if self.gradient_type == "adam" and self.feature_meta.get("optimizer_state") != "present":
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "LESS adam features are missing the warmup optimizer state; refusing to degrade to SGD",
            )
        declared = self.feature_meta.get("normalization", "normalized")
        if declared != self.feature_normalization:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Feature normalization differs from the selector's declaration",
                declared=declared,
                requested=self.feature_normalization,
            )
        expected = len(pool.ids)
        group_signature = None
        width = None
        for checkpoint in self.checkpoints:
            if checkpoint not in self.training_features:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Missing training features", checkpoint=checkpoint)
            if checkpoint not in self.dev_features:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Missing development features", checkpoint=checkpoint)
            matrix = np.asarray(self.training_features[checkpoint])
            if matrix.ndim != 2 or matrix.shape[0] != expected:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Training features are not aligned to the current pool",
                    checkpoint=checkpoint,
                    shape=list(matrix.shape),
                    pool=expected,
                )
            if width is None:
                width = int(matrix.shape[1])
            elif int(matrix.shape[1]) != width:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Training feature widths differ across checkpoints",
                    checkpoint=checkpoint,
                    width=int(matrix.shape[1]),
                    expected=width,
                )
            blocks = self.dev_features[checkpoint]
            if not isinstance(blocks, dict) or not blocks:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Development feature groups are missing",
                    checkpoint=checkpoint,
                )
            signature = tuple(sorted(blocks))
            if group_signature is None:
                group_signature = signature
            elif signature != group_signature:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Development feature groups differ across checkpoints",
                    checkpoint=checkpoint,
                    groups=list(signature),
                    expected=list(group_signature),
                )
            for group in signature:
                block = np.asarray(blocks[group])
                if block.ndim != 2 or block.shape[0] < 1 or block.shape[1] < 1:
                    raise BaselineError(
                        Codes.INVALID_SCORE,
                        "Dev feature block must be a nonempty 2D matrix",
                        checkpoint=checkpoint,
                        group=group,
                        shape=list(block.shape),
                    )
                if int(block.shape[1]) != width:
                    raise BaselineError(
                        Codes.STALE_CACHE,
                        "Development feature width differs from training features",
                        checkpoint=checkpoint,
                        group=group,
                        width=int(block.shape[1]),
                        expected=width,
                    )
        unexpected = sorted(set(self.training_features) - set(self.checkpoints))
        if unexpected:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Training features contain checkpoints outside the configured list",
                checkpoints=unexpected,
            )

    def prepare(self, ctx):
        return None

    # -- interface -----------------------------------------------------
    def score(self, pool, ctx):
        self._check_identity(pool, ctx)
        groups = sorted(next(iter(self.dev_features.values())))
        per_checkpoint = []
        columns = {}
        for checkpoint in self.checkpoints:
            training = self.training_features[checkpoint]
            blocks, offset = [], 0
            for group in groups:
                block = np.asarray(self.dev_features[checkpoint][group], dtype=np.float64)
                if block.ndim != 2:
                    raise BaselineError(Codes.INVALID_SCORE, "Dev feature block must be 2D", group=group)
                columns[group] = list(range(offset, offset + block.shape[0]))
                offset += block.shape[0]
                blocks.append(block)
            per_checkpoint.append(influence(training, np.vstack(blocks)))
        combined = aggregate(
            per_checkpoint,
            self._weights,
            columns,
            nan_to_num=False,
            aggregation=self.aggregation,
        )
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "adam_direction_influence",
                "checkpoints": list(self.checkpoints),
                "checkpoint_weights": list(self._weights),
                "checkpoint_weight_meta": self._weight_meta,
                "groups": groups,
                "aggregation": self.aggregation,
                "gradient_type": self.gradient_type,
                "feature_normalization": self.feature_normalization,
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
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Fewer scored rows than the requested quota",
                requested=ctx.quota,
                eligible=len(ranked),
            )
        deviations = ["less.absolute_k"]
        if self.gradient_type != "adam":
            deviations.append(f"less.gradient_type_{self.gradient_type}")
        if self.aggregation != "mean_then_max":
            deviations.append(f"less.aggregation_{self.aggregation}")
        if self.feature_meta.get("projector") == "dense_rademacher":
            deviations.append("less.dense_rademacher_projection")
        if self._weight_meta and self._weight_meta.get("rule") == "epoch_average_lr":
            deviations.append("less.weight_rule_epoch_average_lr")
        if self.feature_normalization == "unnormalized":
            deviations.append("less.feature_normalization_unnormalized")
        return StaticSelection(
            scores,
            tuple(ids),
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids)),
            deviations=tuple(deviations),
            artifacts={
                "top_score": scores.score(ids[0]),
                "cutoff_score": scores.score(ids[-1]),
                "checkpoint_weight_meta": self._weight_meta,
            },
        )
