"""Framework-internal NICE estimator.

This is an estimator for the *already selected* BatchManifest, not a selector.
It reuses the experiment-1 NICE math (20 task directions, 20 rollouts, SUM-NLL
target divided by 20, MEAN-NLL candidate, named read-only Adam, CountSketch)
without creating candidate pools, High/Low groups, warmup or optimizer steps.
Targets are reward-weighted raw gradients; only candidate directions receive
the named Adam transform.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from self_curate.contracts import digest
from self_curate.contracts.types import require
from self_curate.valuation.nice import count_sketch, score_matrix


class FrameworkNICEResourceError(RuntimeError):
    def __init__(self, message, *, missing=None):
        super().__init__(message)
        self.missing = list(missing or [])


class FrameworkNICEInvalid(ValueError):
    pass


@dataclass(frozen=True)
class FrameworkNICEConfig:
    tasks: int = 20
    rollouts_per_task: int = 20
    projection_dimension: int = 8192
    projection_seed: int = 42
    adam_epsilon: float = 1e-8
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon_inside_sqrt: bool = True
    bias_correction: bool = False
    gradient_clipping: bool = False
    zero_target: str = "retain_zero_subtasks"
    sample_aggregation: str = "max"
    batch_reduction: str = "mean_of_sample_max"
    version: str = "framework-nice-v1"

    def __post_init__(self):
        require(self.tasks == 20 and self.rollouts_per_task == 20,
                "Framework NICE must reuse the fixed 20-task/20-rollout protocol")
        require(self.projection_dimension == 8192 and self.projection_seed == 42,
                "Framework NICE projection identity differs from EXP001")
        require(self.sample_aggregation == "max" and self.batch_reduction == "mean_of_sample_max",
                "Framework NICE reductions are frozen")
        require(abs(self.adam_epsilon - 1e-8) < 1e-15 and self.beta1 == 0.9
                and self.beta2 == 0.999 and self.epsilon_inside_sqrt
                and not self.bias_correction and not self.gradient_clipping,
                "Framework NICE Adam/generation fixed hyperparameters were changed")

    def identity(self):
        return digest(self.__dict__)


@dataclass
class FrameworkNICESample:
    sample_id: str
    supervised_token_gradients: list


@dataclass
class FrameworkNICETarget:
    task_id: str
    rollout_rewards: list
    generated_token_gradients: list


@dataclass
class FrameworkNICEAsset:
    """Explicit read-only scoring checkpoint and named Adam identity."""

    scoring_model_ref: dict
    adam_state: dict
    adam_identity: str
    coordinates: str
    step: int = 1
    receipt: dict | None = None
    synthetic: bool = False
    parameter_order: tuple = ()


def _as_array(value, *, flatten=False):
    import numpy as np
    try:
        import torch
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
    except ModuleNotFoundError:
        pass
    array = np.asarray(value, dtype=np.float64)
    if flatten:
        array = array.reshape(-1)
    require(array.ndim == 1 and np.isfinite(array).all(), "NICE vector must be finite 1-D")
    return array


def _moments(value):
    """Flatten a canonical named Adam state; a single moments dict stays as-is."""
    if isinstance(value, dict) and "exp_avg" in value and "exp_avg_sq" in value:
        return value
    import numpy as np
    if not isinstance(value, dict) or not value:
        raise FrameworkNICEInvalid("Named Adam state is empty")
    means, squares = [], []
    for name in sorted(value):
        item = value[name]
        if not isinstance(item, dict) or "exp_avg" not in item or "exp_avg_sq" not in item:
            raise FrameworkNICEInvalid("Incomplete named Adam state: " + str(name))
        means.append(_as_array(item["exp_avg"], flatten=True))
        squares.append(_as_array(item["exp_avg_sq"], flatten=True))
    return {"exp_avg": np.concatenate(means), "exp_avg_sq": np.concatenate(squares)}


def _state_equal(left, right):
    import numpy as np
    if isinstance(left, dict) and "exp_avg" in left:
        return (np.array_equal(np.asarray(left.get("exp_avg")).reshape(-1),
                               np.asarray(right.get("exp_avg")).reshape(-1))
                and np.array_equal(np.asarray(left.get("exp_avg_sq")).reshape(-1),
                                   np.asarray(right.get("exp_avg_sq")).reshape(-1)))
    if set(left) != set(right):
        return False
    for name in left:
        if not _state_equal(left[name], right[name]):
            return False
    return True


def _adam_transform(values, moments, config):
    import numpy as np
    gradient = _as_array(values)
    moments = _moments(moments)
    m = _as_array(moments.get("exp_avg"))
    v = _as_array(moments.get("exp_avg_sq"))
    require(m.shape == v.shape == gradient.shape, "Adam moments/vector shapes differ")
    denominator = np.sqrt(config.beta2 * v + (1 - config.beta2) * gradient ** 2
                          + config.adam_epsilon)
    transformed = (config.beta1 * m + (1 - config.beta1) * gradient) / denominator
    if config.bias_correction:
        step = int(moments.get("step", 1))
        transformed = transformed / (1 - config.beta1 ** step)
    if config.gradient_clipping:
        norm = float(np.linalg.norm(transformed))
        transformed = transformed * min(1.0, 1.0 / (norm + 1e-6))
    require(np.isfinite(transformed).all(), "Nonfinite named-Adam transform")
    return transformed


def load_readonly_adam(receipt, model_identity, *, parameters=None,
                       data_sha256=None, config_hash=None):
    """Reuse the EXP001 named-Adam receipt verifier; no fresh/zero fallback."""
    from self_curate.experiments.ordinary.nice_optimizer import verify
    state = verify(receipt, model_identity, parameters=parameters,
                   data_sha256=data_sha256, config_hash=config_hash)
    order = tuple(sorted(state))
    coordinates = digest({
        "order": list(order),
        "parameters": {
            name: {"shape": list(value["exp_avg"].shape),
                   "dtype": str(value["exp_avg"].dtype),
                   "numel": int(value["exp_avg"].numel())}
            for name, value in sorted(state.items())
        },
    })
    return state, coordinates


def _validate_asset(asset, config):
    if asset.synthetic:
        return
    if not asset.receipt:
        raise FrameworkNICEResourceError(
            "Formal NICE requires a verified named-Adam receipt",
            missing=["adam_receipt"],
        )
    state, coordinates = load_readonly_adam(
        asset.receipt, asset.scoring_model_ref.get("weights_hash")
        or asset.scoring_model_ref.get("model_hash"),
    )
    if coordinates != asset.coordinates:
        raise FrameworkNICEInvalid("Adam named-coordinate identity changed")
    if asset.adam_identity != asset.receipt.get("identity"):
        raise FrameworkNICEInvalid("Adam identity differs from the verified receipt")
    steps = {item.get("step") for item in (asset.receipt.get("parameters") or {}).values()}
    if not steps or steps != {asset.step}:
        raise FrameworkNICEInvalid("Adam named step identity differs from the asset")
    expected_order = tuple(sorted(state))
    if asset.parameter_order and tuple(asset.parameter_order) != expected_order:
        raise FrameworkNICEInvalid("Adam parameter coordinate order differs from the receipt")
    asset.parameter_order = expected_order
    asset.adam_state = state


def _dimension(asset):
    return len(_as_array(_moments(asset.adam_state).get("exp_avg")))


def target_vector(targets, *, config, asset):
    """Raw reward-weighted SUM-NLL per task, then divided by fixed M=20. No Adam."""
    import numpy as np
    require(len(targets) == config.tasks, "Framework NICE needs exactly 20 task directions")
    ids = [t.task_id for t in targets]
    require(len(set(ids)) == len(ids), "Duplicate NICE task IDs")
    dimension = _dimension(asset)
    result = []
    for target in targets:
        rewards = list(target.rollout_rewards or [])
        grads = list(target.generated_token_gradients or [])
        require(len(rewards) == config.rollouts_per_task
                and len(grads) == config.rollouts_per_task,
                "Each target task needs exactly 20 reward/gradient rollouts")
        require(all(isinstance(r, (int, float)) and math.isfinite(float(r)) for r in rewards),
                "Reward must be finite")
        total = np.zeros(dimension, dtype=np.float64)
        for reward, gradient in zip(rewards, grads):
            vector = _as_array(gradient)
            require(len(vector) == dimension, "Target gradient coordinate length differs")
            if float(reward) != 0.0:
                total += float(reward) * vector
        result.append(total / config.rollouts_per_task)
    return result


def candidate_vector(sample, *, config, asset):
    """MEAN-NLL supervised-token gradient, then read-only named Adam."""
    import numpy as np
    require(sample.supervised_token_gradients, "Candidate has no supervised token gradients")
    dimension = _dimension(asset)
    stacked = np.zeros(dimension, dtype=np.float64)
    for gradient in sample.supervised_token_gradients:
        vector = _as_array(gradient)
        require(len(vector) == dimension, "Candidate gradient coordinate length differs")
        stacked += vector
    return _adam_transform(stacked / len(sample.supervised_token_gradients),
                           asset.adam_state, config)


def evaluate_actual_batch(*, batch_id: str, training_order, samples, targets, asset, config):
    require(training_order, "NICE cannot evaluate an empty batch")
    require(list(training_order) == [s.sample_id for s in samples],
            "NICE samples must preserve the exact BatchManifest training order")
    require(len(samples) > 0, "NICE cannot evaluate an empty batch")
    if not asset.adam_state or not asset.adam_identity:
        raise FrameworkNICEResourceError(
            "missing_scoring_checkpoint_or_adam: a read-only named Adam state is required",
            missing=["scoring_checkpoint_or_adam"],
        )
    require(asset.coordinates, "Adam parameter coordinates are required")
    _validate_asset(asset, config)
    import copy
    adam_before = copy.deepcopy(asset.adam_state)
    target_vectors = target_vector(targets, config=config, asset=asset)
    sample_vectors = [candidate_vector(sample, config=config, asset=asset) for sample in samples]
    import numpy as np
    nonzero = [bool(np.any(v != 0.0)) for v in target_vectors]
    comparable = any(nonzero)
    if not comparable:
        return {
            "schema": "framework-nice-report-v1", "config_identity": config.identity(),
            "batch_id": batch_id, "training_order": list(training_order),
            "task_ids": [t.task_id for t in targets], "denominator": 20,
            "sample_ids": [s.sample_id for s in samples], "sample_scores": {},
            "batch_surrogate": None, "batch_reduction": config.batch_reduction,
            "scoring_model_ref": asset.scoring_model_ref, "adam_identity": asset.adam_identity,
            "coordinates": asset.coordinates, "zero_target": config.zero_target,
            "comparable": False, "reason": "ALL_VALIDATION_DIRECTIONS_ZERO",
            "optimizer_step_called": False, "weights_updated": False,
            "real_reward_gain_verified": False, "unit": "dimensionless_proxy",
        }
    projected_targets = [count_sketch(v, config.projection_dimension, config.projection_seed)
                         for v in target_vectors]
    projected_samples = [count_sketch(v, config.projection_dimension, config.projection_seed)
                         for v in sample_vectors]
    matrix = score_matrix(projected_samples, projected_targets)
    per_sample = [max(row) for row in matrix]
    batch_value = math.fsum(per_sample) / len(per_sample)
    if not _state_equal(adam_before, asset.adam_state):
        raise FrameworkNICEInvalid("Read-only Adam state changed during evaluation")
    return {
        "schema": "framework-nice-report-v1", "config_identity": config.identity(),
        "batch_id": batch_id, "training_order": list(training_order),
        "task_ids": [t.task_id for t in targets], "denominator": 20,
        "sample_ids": [s.sample_id for s in samples],
        "sample_scores": {
            sample.sample_id: {
                "task_scores": {target.task_id: float(matrix[i][j])
                                for j, target in enumerate(targets)},
                "max": float(per_sample[i]),
            }
            for i, sample in enumerate(samples)
        },
        "batch_surrogate": float(batch_value), "batch_reduction": config.batch_reduction,
        "scoring_model_ref": asset.scoring_model_ref, "adam_identity": asset.adam_identity,
        "coordinates": asset.coordinates, "zero_target": config.zero_target,
        "comparable": True, "reason": None,
        "optimizer_step_called": False, "weights_updated": False,
        "real_reward_gain_verified": False, "unit": "dimensionless_proxy",
    }
