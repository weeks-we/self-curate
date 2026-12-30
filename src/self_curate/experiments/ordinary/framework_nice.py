"""Framework-internal NICE estimator for the skill-conditioned protocol.

This is an estimator for the *already selected* BatchManifest, not a selector.
It keeps the experiment-1 NICE math (reward-weighted SUM-NLL target divided by
a fixed per-task rollout count, MEAN-NLL candidate, named read-only Adam,
CountSketch 8192/seed 42, cosine) and adds the protocol's per-skill aggregation.

Two aggregation modes are explicit and versioned:

* ``overall_max_v1`` - historical EXP001 semantics (sample max over all task
  directions, mean over samples).  Kept for old runs only.
* ``skill_conditioned_v1`` - for each sample and each frozen policy skill in
  the intersection with its labels, take the max cosine over that skill's 20
  task directions; average per skill over selected samples; then take the
  equal-weight macro mean over the frozen skill set.  Missing coverage or an
  all-zero skill is ``comparable=False``; it is never filled with zero.

Rollout counts are protocol profile values: LoRA M=1 and full M=4.  M=2/M=20
remain readable as historical engineering values, but the production profile
mapping is explicit and the cache identity includes M.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from self_curate.contracts import digest
from self_curate.contracts.types import require
from self_curate.valuation.nice import count_sketch, score_matrix

PROFILE_ROLLOUTS = {"lora": 1, "full": 4}
HISTORICAL_ROLLOUTS = (2, 20)
ALLOWED_ROLLOUTS = (1, 2, 4, 20)
TASKS_PER_SKILL = 20
AGGREGATIONS = ("overall_max_v1", "skill_conditioned_v1")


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
    aggregation: str = "overall_max_v1"
    main_skills: tuple = ()
    version: str = "framework-nice-v2"

    def __post_init__(self):
        require(self.rollouts_per_task in ALLOWED_ROLLOUTS,
                "Framework NICE rollout count must be M=1/2/4/20")
        require(self.tasks >= TASKS_PER_SKILL and self.tasks % TASKS_PER_SKILL == 0,
                "Framework NICE needs 20 task directions per skill")
        require(self.projection_dimension == 8192 and self.projection_seed == 42,
                "Framework NICE projection identity differs from EXP001")
        require(self.sample_aggregation == "max",
                "Framework NICE sample aggregation is frozen at max")
        require(self.aggregation in AGGREGATIONS,
                "Unknown framework NICE aggregation")
        if self.aggregation == "skill_conditioned_v1":
            require(self.main_skills and len(set(self.main_skills)) == len(self.main_skills),
                    "Skill-conditioned NICE needs a unique frozen skill set")
            require(self.batch_reduction == "skill_conditioned_macro_v1",
                    "Skill-conditioned NICE must use the equal-weight macro reduction")
            require(self.tasks == TASKS_PER_SKILL * len(self.main_skills),
                    "Skill-conditioned NICE needs exactly 20 tasks per frozen skill")
        else:
            require(self.tasks == TASKS_PER_SKILL,
                    "Overall-max NICE uses exactly 20 task directions")
            require(self.batch_reduction == "mean_of_sample_max",
                    "Overall-max NICE keeps mean_of_sample_max")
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
    skill: str | None = None
    source_data_id: str | None = None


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
    adam_model_identity: str | None = None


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
    adam_identity = (asset.adam_model_identity
                     or asset.scoring_model_ref.get("adam_model_identity"))
    if not adam_identity:
        raise FrameworkNICEInvalid(
            "Adam receipt needs an explicit base/adapter model identity")
    state, coordinates = load_readonly_adam(asset.receipt, adam_identity)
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
    """Raw reward-weighted SUM-NLL per task, divided by the fixed M. No Adam."""
    import numpy as np
    require(len(targets) == config.tasks,
            "Framework NICE needs one task direction per configured task")
    ids = [t.task_id for t in targets]
    require(len(set(ids)) == len(ids), "Duplicate NICE task IDs")
    dimension = _dimension(asset)
    result = []
    for target in targets:
        rewards = list(target.rollout_rewards or [])
        grads = list(target.generated_token_gradients or [])
        require(len(rewards) == config.rollouts_per_task
                and len(grads) == config.rollouts_per_task,
                "Each target task needs exactly M reward/gradient rollouts")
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


def _skill_task_index(targets, main_skills):
    """Map each frozen skill to its contiguous 20 configured task positions."""
    index = {}
    ordered = list(main_skills)
    for position, target in enumerate(targets):
        skill = target.skill
        if skill is None:
            skill = ordered[position // TASKS_PER_SKILL]
        if skill not in ordered:
            raise FrameworkNICEInvalid(
                "NICE target skill is outside the frozen round skill set: " + str(skill))
        index.setdefault(skill, []).append(position)
    missing = [skill for skill in ordered if len(index.get(skill, ())) != TASKS_PER_SKILL]
    if missing:
        raise FrameworkNICEInvalid(
            "Each frozen skill needs exactly 20 NICE task directions; bad=" + str(missing))
    return index


def _skill_conditioned(matrix, *, targets, samples, main_skills, skill_by_sample):
    """Per-skill sample max, then equal-weight macro over the frozen skills."""
    require(skill_by_sample is not None, "Skill-conditioned NICE needs sample->skill labels")
    ordered = list(main_skills)
    skill_tasks = _skill_task_index(targets, ordered)
    per_skill = {skill: [] for skill in ordered}
    memberships = {}
    outside = []
    all_zero = []
    for row_index, sample in enumerate(samples):
        labels = set(skill_by_sample.get(sample.sample_id, ()))
        if not labels:
            raise FrameworkNICEInvalid(
                "Sample has no skill label and cannot enter a skill-conditioned batch: "
                + sample.sample_id)
        overlap = [skill for skill in ordered if skill in labels]
        if not overlap:
            outside.append(sample.sample_id)
            continue
        memberships[sample.sample_id] = list(overlap)
        for skill in overlap:
            positions = skill_tasks[skill]
            values = [float(matrix[row_index][position]) for position in positions]
            maximum = max(values)
            if maximum != 0.0:
                per_skill[skill].append(maximum)
            else:
                all_zero.append((sample.sample_id, skill))
    if outside:
        raise FrameworkNICEInvalid(
            "Batch contains samples outside the frozen skill set: " + str(sorted(outside)))
    missing = [skill for skill in ordered if not per_skill[skill]]
    if missing:
        return {
            "comparable": False,
            "reason": "MISSING_SKILL_COVERAGE_OR_ALL_ZERO",
            "missing_skills": missing,
            "skill_scores": {}, "batch_value": None,
            "memberships": memberships, "zero_pairs": list(all_zero),
            "skill_denominators": {skill: len(per_skill[skill]) for skill in ordered},
        }
    scores = {skill: math.fsum(per_skill[skill]) / len(per_skill[skill])
              for skill in ordered}
    macro = math.fsum(scores.values()) / len(ordered)
    return {
        "comparable": True, "skill_scores": scores, "batch_value": macro,
        "memberships": memberships, "zero_pairs": list(all_zero),
        "skill_denominators": {skill: len(per_skill[skill]) for skill in ordered},
        "aggregation": "per_skill_mean_then_equal_macro_v1",
    }


def _finish_projected_batch(*, batch_id, training_order, samples, targets, asset,
                            config, skill_by_sample, projected_samples,
                            projected_targets, nonzero):
    """Shared NICE report/aggregation for already-projected coordinates.

    The projection is linear on raw target directions and is applied to the
    Adam-transformed candidate vector before projection by the caller.  This
    keeps the production evaluator from materializing full LoRA gradients per
    rollout/task while preserving the exact EXP001 NICE formulas.
    """
    import numpy as np
    def _rewards(target):
        values = getattr(target, "rollout_rewards", None)
        if values is None:
            values = getattr(target, "rewards", ())
        return list(values or ())
    zero_reward_counts = [sum(1 for value in _rewards(t)
                              if float(value) == 0.0) for t in targets]
    skill_to_task = {}
    for target in targets:
        skill = getattr(target, "skill", None)
        if skill:
            skill_to_task.setdefault(str(skill), []).append(target.task_id)
    reward_counts = [len(_rewards(t)) for t in targets]
    base = {
        "schema": "framework-nice-report-v2", "config_identity": config.identity(),
        "batch_id": batch_id, "training_order": list(training_order),
        "task_ids": [t.task_id for t in targets],
        "skill_to_task": skill_to_task,
        "denominator": config.rollouts_per_task,
        "rollouts_per_task": config.rollouts_per_task,
        "actual_total_rollouts": int(sum(reward_counts)),
        "reward_count": int(sum(reward_counts)),
        "zero_reward_count": int(sum(zero_reward_counts)),
        "valid_direction_count": int(sum(any(float(x) != 0.0 for x in _rewards(t))
                                         for t in targets)),
        "aggregation": config.aggregation,
        "sample_ids": [s.sample_id for s in samples],
        "scoring_model_ref": asset.scoring_model_ref, "adam_identity": asset.adam_identity,
        "coordinates": asset.coordinates, "zero_target": config.zero_target,
        "optimizer_step_called": False, "weights_updated": False,
        "real_reward_gain_verified": False, "unit": "dimensionless_proxy",
    }
    if not any(nonzero):
        return {**base, "sample_scores": {}, "batch_surrogate": None,
                "batch_reduction": config.batch_reduction,
                "comparable": False, "reason": "ALL_VALIDATION_DIRECTIONS_ZERO"}
    matrix = score_matrix(projected_samples, projected_targets)
    per_sample = [max(row) for row in matrix]
    from self_curate.experiments.ordinary.observability import progress as _progress
    progress_task = _progress("NICE ?????", len(samples), unit="??")
    sample_scores = {}
    for i, sample in enumerate(samples):
        sample_scores[sample.sample_id] = {
            "task_scores": {target.task_id: float(matrix[i][j])
                            for j, target in enumerate(targets)},
            "max": float(per_sample[i]),
        }
        progress_task.advance()
    if config.aggregation == "skill_conditioned_v1":
        aggregate = _skill_conditioned(
            matrix, targets=targets, samples=samples,
            main_skills=config.main_skills, skill_by_sample=skill_by_sample)
        if not aggregate["comparable"]:
            progress_task.finish("completed")
            return {**base, "sample_scores": sample_scores,
                    "batch_surrogate": None, "batch_reduction": config.batch_reduction,
                    "comparable": False, "reason": aggregate["reason"],
                    "missing_skills": aggregate["missing_skills"],
                    "skill_denominators": aggregate["skill_denominators"],
                    "memberships": aggregate["memberships"],
                    "zero_pairs": aggregate["zero_pairs"]}
        batch_value = aggregate["batch_value"]
        extra = {
            "skill_scores": aggregate["skill_scores"],
            "memberships": aggregate["memberships"],
            "skill_denominators": aggregate["skill_denominators"],
            "zero_pairs": aggregate["zero_pairs"],
            "aggregation_detail": aggregate["aggregation"],
            "batch_reduction": config.batch_reduction,
        }
    else:
        batch_value = math.fsum(per_sample) / len(per_sample)
        extra = {"batch_reduction": config.batch_reduction}
    progress_task.finish("completed")
    return {**base, "sample_scores": sample_scores, "batch_surrogate": float(batch_value),
            **extra, "comparable": True, "reason": None}


def evaluate_actual_batch(*, batch_id: str, training_order, samples, targets, asset,
                          config, skill_by_sample=None):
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
    projected_targets = [count_sketch(v, config.projection_dimension, config.projection_seed)
                         for v in target_vectors]
    projected_samples = [count_sketch(v, config.projection_dimension, config.projection_seed)
                         for v in sample_vectors]
    report = _finish_projected_batch(
        batch_id=batch_id, training_order=training_order, samples=samples,
        targets=targets, asset=asset, config=config, skill_by_sample=skill_by_sample,
        projected_samples=projected_samples, projected_targets=projected_targets,
        nonzero=nonzero)
    if not _state_equal(adam_before, asset.adam_state):
        raise FrameworkNICEInvalid("Read-only Adam state changed during evaluation")
    return report


def evaluate_projected_batch(*, batch_id: str, training_order, samples, targets, asset,
                             config, projected_samples, projected_targets,
                             skill_by_sample=None, target_nonzero=None):
    """Evaluate already projected NICE coordinates with identical math.

    Callers must produce projected target vectors by the same linear
    CountSketch applied to the reward-weighted SUM-NLL target and projected
    sample vectors by applying the same CountSketch *after* the read-only named
    Adam transform.  Full raw per-task/per-sample gradients then need not be
    materialized; projection streams directly from live autograd gradients.
    """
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
    import numpy as np
    require(len(targets) == config.tasks, "NICE target count differs from config")
    require(len(projected_samples) == len(samples), "Projected sample count differs")
    require(len(projected_targets) == len(targets), "Projected target count differs")
    dimension = config.projection_dimension
    def _projected(value, label):
        array = np.asarray(value, dtype=np.float64)
        require(array.ndim == 1 and len(array) == dimension
                and np.isfinite(array).all(),
                label + " must be a finite projected vector")
        return array
    projected_samples = [_projected(v, "Projected sample") for v in projected_samples]
    projected_targets = [_projected(v, "Projected target") for v in projected_targets]
    for target in targets:
        rewards = list(getattr(target, "rollout_rewards", None)
                       or getattr(target, "rewards", ()) or ())
        require(len(rewards) == config.rollouts_per_task,
                "Each target task needs exactly M reward vectors")
        require(all(isinstance(float(r), float) and math.isfinite(float(r))
                    for r in rewards), "Reward must be finite")
    for sample in samples:
        require(sample.supervised_token_gradients,
                "Candidate has no supervised token gradients")
    adam_before = copy.deepcopy(asset.adam_state)
    if target_nonzero is None:
        nonzero = [bool(np.any(v != 0.0)) for v in projected_targets]
    else:
        require(len(target_nonzero) == len(targets), "Target nonzero flags differ")
        nonzero = [bool(v) for v in target_nonzero]
    report = _finish_projected_batch(
        batch_id=batch_id, training_order=training_order, samples=samples,
        targets=targets, asset=asset, config=config, skill_by_sample=skill_by_sample,
        projected_samples=projected_samples, projected_targets=projected_targets,
        nonzero=nonzero)
    if not _state_equal(adam_before, asset.adam_state):
        raise FrameworkNICEInvalid("Read-only Adam state changed during evaluation")
    return report
