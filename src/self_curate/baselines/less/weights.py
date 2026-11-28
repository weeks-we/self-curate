"""LESS checkpoint weights, taken from the official run scripts.

The upstream ``run/unnormalized_grad/matching.sh`` passes

    CKPTS="105 211 317 420"
    CHECKPOINT_WEIGHTS="1.6877e-05 1.2859e-05 7.7030e-06 2.5616e-06"  # average lr of the epoch

so the weight rule is *the average learning rate over each epoch*, not a
bias-correction formula.  ``matching.py`` then renormalizes the list to sum to 1.
We therefore implement ``epoch_average_lr`` and keep the raw values in the
receipt for audit.
"""

from __future__ import annotations

from ..errors import BaselineError, Codes

WEIGHT_RULES = ("epoch_average_lr", "explicit")


def weights_from_average_lr(average_learning_rates):
    values = [float(v) for v in average_learning_rates]
    if not values or any(not (v > 0) for v in values):
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Epoch-average learning rates must be positive and nonempty",
            values=list(average_learning_rates),
        )
    total = sum(values)
    return [v / total for v in values], {"rule": "epoch_average_lr", "raw": values, "source": "LESS run/*/matching.sh"}


def resolve_weights(*, checkpoint_weights=None, average_learning_rates=None, weight_rule="explicit"):
    """Explicit weights win; otherwise derive them from epoch-average LRs."""
    if weight_rule not in WEIGHT_RULES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown checkpoint weight rule", value=weight_rule)
    if checkpoint_weights:
        values = [float(v) for v in checkpoint_weights]
        if any(v < 0 for v in values) or sum(values) <= 0:
            raise BaselineError(Codes.INVALID_CONFIG, "Explicit checkpoint weights are invalid", values=values)
        total = sum(values)
        return [v / total for v in values], {"rule": "explicit", "raw": values}
    if weight_rule == "epoch_average_lr":
        if not average_learning_rates:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "epoch_average_lr needs one learning rate per checkpoint",
            )
        return weights_from_average_lr(average_learning_rates)
    raise BaselineError(Codes.INVALID_CONFIG, "No checkpoint weights and no derivable rule")
