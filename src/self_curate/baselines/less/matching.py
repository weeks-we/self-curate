"""LESS / NICE matching arithmetic (upstream ``matching*.py``).

Both upstream scripts do the same three things:

1. ``influence = training_info @ validation_info.T``
2. Weighted sum over warmup checkpoints, weights renormalized to sum to 1.
3. Reshape (N, n_subtasks, -1) -> mean over the task group -> max over groups.

LESS keeps NaN as NaN; NICE applies ``nan_to_num(0)`` before the reshape.  That
difference is real and preserved here behind ``nan_to_num``.
"""

from __future__ import annotations

import numpy as np

from ..errors import BaselineError, Codes

AGGREGATIONS = ("mean_then_max", "mean_then_mean", "max_then_max")


def normalize_weights(weights):
    values = [float(w) for w in weights]
    if not values or any(not np.isfinite(w) for w in values):
        raise BaselineError(Codes.INVALID_CONFIG, "Checkpoint weights must be finite", weights=weights)
    total = sum(values)
    if total == 0:
        raise BaselineError(Codes.INVALID_CONFIG, "Checkpoint weights sum to zero", weights=weights)
    return [w / total for w in values]


def influence(training_features, validation_features):
    training = np.asarray(training_features, dtype=np.float64)
    validation = np.asarray(validation_features, dtype=np.float64)
    if training.ndim != 2 or validation.ndim != 2 or training.shape[1] != validation.shape[1]:
        raise BaselineError(
            Codes.INVALID_SCORE,
            "Training and validation features must share the projection width",
            training=list(training.shape),
            validation=list(validation.shape),
        )
    return training @ validation.T


def aggregate(per_checkpoint_scores, weights, groups, *, nan_to_num=False, aggregation="mean_then_max"):
    """Combine checkpoint influence matrices into one score per training row.

    ``per_checkpoint_scores``: sequence of (N, V) matrices in the same checkpoint
    order as ``weights``.  ``groups``: {group -> column indices} into V.
    """
    if aggregation not in AGGREGATIONS:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown group aggregation", value=aggregation)
    if len(per_checkpoint_scores) != len(weights):
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "One weight per checkpoint is required",
            checkpoints=len(per_checkpoint_scores),
            weights=len(weights),
        )
    normalized = normalize_weights(weights)
    total = None
    for matrix, weight in zip(per_checkpoint_scores, normalized):
        array = np.asarray(matrix, dtype=np.float64)
        if total is None:
            total = np.zeros_like(array)
        if array.shape != total.shape:
            raise BaselineError(Codes.INVALID_SCORE, "Checkpoint score shapes disagree", shape=list(array.shape))
        total = total + weight * array
    if nan_to_num:
        total = np.nan_to_num(total, nan=0.0)
    elif not np.isfinite(total).all():
        raise BaselineError(Codes.INVALID_SCORE, "Influence scores contain NaN/Inf")
    if not groups:
        raise BaselineError(Codes.INVALID_CONFIG, "At least one target group is required")
    per_group = []
    for group, columns in groups.items():
        columns = list(columns)
        if not columns:
            raise BaselineError(Codes.INVALID_CONFIG, "Empty target group", group=group)
        block = total[:, columns]
        if aggregation.startswith("mean"):
            values = block.mean(axis=1)
        else:
            values = block.max(axis=1)
        per_group.append(np.asarray(values, dtype=np.float64))
    stacked = np.vstack(per_group)
    if aggregation.endswith("max"):
        combined = stacked.max(axis=0)
    else:
        combined = stacked.mean(axis=0)
    if not np.isfinite(combined).all():
        raise BaselineError(Codes.INVALID_SCORE, "Aggregated influence is not finite")
    return combined


def top_k(ids, scores, k):
    if len(ids) != len(scores):
        raise BaselineError(Codes.INVALID_SCORE, "Score vector does not match ID count", ids=len(ids), scores=len(scores))
    ranked = sorted(zip(ids, (float(v) for v in scores)), key=lambda pair: (-pair[1], pair[0]))
    selected = [sample_id for sample_id, _ in ranked[:k]]
    return selected, max(0, k - len(selected))
