"""Formal EXP002 preparation/planning/dispatch (local CPU; no model launch).

This module is the single server-facing entry for the formal EXP002 ablation and
baseline matrix.  It keeps the historical EXP001/EXP002/EXP003 entry points
untouched; scope, datasets and selection fraction come only from the opt-in
config (``configs/ordinary/exp002_formal.json`` or an explicit copy).

Unresolved user choices (``datasets``, ``selection_fraction``,
``subset_epochs``, ``approved``) are null placeholders, never defaults.  Preview
and inventory work with those placeholders; actual plan generation and
execution refuse them with an explicit list.  All tiny/local checks must be
explicitly synthetic.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import uuid
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, run_id, sha, write

PROJECT = Path(__file__).resolve().parents[4]
FORMAL_SCHEMA = "ordinary-exp002-formal-v1"
PLAN_SCHEMA = "ordinary-exp002-formal-plan-v1"
SUMMARY_SCHEMA = "ordinary-exp002-formal-summary-v1"
ABLATION_VARIANTS = ("v0", "v1", "v3_no_trace", "v3")
BASELINE_METHODS = (
    "length", "superfiltering", "less", "nice", "gip_sc", "uds",
    "autoselection_k", "claude_code_fixed_pool",
)
FIXED_TRAINING = {
    "method": "full",
    "parameter_scope": "all_parameters_including_embeddings_and_lm_head",
    "master_parameter_dtype": "float32",
    "forward_dtype": "bfloat16",
    "bf16": True,
    "weight_decay": 0.01,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "max_grad_norm": 1.0,
    "global_batch_size": 32,
    "max_length": 8192,
    "supervision_policy": "last_assistant_only_v1",
}
RESERVED_DATASET_FIELDS = (
    "source_revision", "split", "pool_receipt", "label_mapping", "dev",
    "checker", "benchmarks",
)
SELECTION_SCOPES = {
    "length": "model",
    "superfiltering": "dataset",
    "gip_sc": "dataset",
    "claude_code_fixed_pool": "dataset",
    "less": "model",
    "nice": "model",
    "autoselection_k": "model_lr",
    "uds": "online_job",
}


class FormalError(ValueError):
    """Blocked/invalid formal configuration or plan."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


# --------------------------------------------------------------------------- config

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_selection_fraction(value, unit=None):
    """Parse an explicit high-precision selection fraction in (0, 1].

    Accepted forms: ``{"value": "0.1", "unit": "fraction"}`` or
    ``{"value": "10", "unit": "percent"}``; a bare number/string is treated as
    an explicit fraction only when it matches a decimal and is inside (0, 1].
    A decimal string with a ``%`` suffix is rejected: unit must be explicit.
    """
    if isinstance(value, dict):
        unknown = set(value) - {"value", "unit"}
        if unknown:
            raise FormalError("selection_fraction has unknown keys: " + str(sorted(unknown)))
        if "value" not in value or "unit" not in value:
            raise FormalError("selection_fraction object needs value and unit")
        raw_value, input_unit = value["value"], value["unit"]
    else:
        if unit is None:
            unit = "fraction"
        raw_value, input_unit = value, unit
    if isinstance(raw_value, bool) or raw_value is None:
        raise FormalError("selection_fraction value must be numeric/string decimal")
    if input_unit not in ("fraction", "ratio", "percent"):
        raise FormalError("selection_fraction unit must be 'fraction'/'ratio' or 'percent'",
                          input_unit)
    text = str(raw_value).strip()
    if not text or "%" in text:
        raise FormalError("selection_fraction uses explicit unit, not a percent suffix")
    try:
        decimal = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise FormalError("selection_fraction is not a decimal value: " + text) from exc
    if not decimal.is_finite():
        raise FormalError("selection_fraction must be finite")
    if input_unit == "percent":
        decimal = decimal / Decimal(100)
    if decimal <= 0 or decimal > 1:
        raise FormalError("selection_fraction must lie in (0,1]", value=text, unit=input_unit)
    canonical = format(decimal.normalize(), "f")
    if canonical == "-0":
        canonical = "0"
    return {
        "input_value": text,
        "input_unit": input_unit,
        "value": canonical,
        "unit": "fraction",
        "decimal_places": (
            len(canonical.split(".")[1]) if "." in canonical else 0),
    }


def _fraction_decimal(record):
    return Decimal(record["value"])


def _dataset_epochs(config, entry):
    """Resolve per-dataset epochs, falling back to the global subset_epochs."""
    value = entry.get("epochs") if isinstance(entry, dict) else None
    source = "dataset"
    if value is None:
        value = config.get("subset_epochs")
        source = "global_subset_epochs"
    if type(value) is not int or value < 1:
        raise FormalError("Dataset %s has no explicit positive integer epochs" %
                          (entry.get("name") if isinstance(entry, dict) else entry),
                          value=value)
    return value, source


def _contract_epochs(config, contract):
    value = contract.get("epochs") if isinstance(contract, dict) else None
    if value is None:
        value = config.get("subset_epochs")
    if type(value) is not int or value < 1:
        raise FormalError("Dataset contract has no explicit positive integer epochs",
                          dataset=(contract or {}).get("name") if isinstance(contract, dict) else None)
    return int(value)


def _framework_epochs(config, contract):
    """New formal runs inherit domain epochs; legacy smoke configs stay frozen."""
    policy = config.get("framework_epoch_policy", "legacy_per_round")
    if policy == "dataset_epochs":
        return _contract_epochs(config, contract)
    if policy != "legacy_per_round":
        raise FormalError("Unknown framework epoch policy", policy=policy)
    value = config.get("framework_epochs_per_round", 1)
    if type(value) is not int or value < 1:
        raise FormalError("Framework epochs per round must be a positive integer")
    return value


def _smallest_ratio_for_fraction(fraction_record, *, max_candidate=64):
    """Find the smallest integer candidate/selected pair for a selection fraction."""
    dec = _fraction_decimal(fraction_record)
    for selected in range(1, max_candidate + 1):
        candidate_dec = Decimal(selected) / dec
        if candidate_dec == candidate_dec.to_integral_value() and int(candidate_dec) <= max_candidate:
            candidate = int(candidate_dec)
            if candidate >= selected:
                return candidate, selected
    raise FormalError("UDS selection fraction has no small exact integer candidate/selected ratio",
                      fraction=str(dec), max_candidate=max_candidate)


def _uds_protocol(config, contract, epochs):
    """Freeze the explicit 10%-style online selected-count protocol for UDS.

    The selection fraction is the dataset contract's explicit formal fraction
    (10% for all three EXP002 domains).  Template defaults such as 2-of-2 are
    never mislabeled as 10%; they are overridden by the requested rate.
    """
    fraction = contract.get("selection_fraction")
    if not isinstance(fraction, dict) or fraction.get("value") is None:
        raise FormalError("UDS requires an explicit dataset selection fraction")
    block = copy.deepcopy(config.get("uds_budget_protocol") or {})
    dec = _fraction_decimal(fraction)
    selected = block.get("selected_per_microbatch")
    candidate = block.get("candidate_batch")
    if selected is None or candidate is None:
        candidate, selected = _smallest_ratio_for_fraction(fraction)
    if type(candidate) is not int or type(selected) is not int or candidate < 1 or selected < 1:
        raise FormalError("UDS candidate_batch/selected_per_microbatch must be positive integers",
                          candidate=candidate, selected=selected)
    if selected > candidate:
        raise FormalError("UDS selected_per_microbatch cannot exceed candidate_batch")
    ratio = Decimal(selected) / Decimal(candidate)
    if abs(ratio - dec) > Decimal("1e-15"):
        raise FormalError("UDS candidate/selected ratio differs from explicit selection fraction",
                          ratio=str(ratio), fraction=str(dec))
    if block.get("selection_rate") is not None:
        configured_rate = parse_rate_fraction(block.get("selection_rate"))
        if abs(configured_rate - dec) > Decimal("1e-15"):
            raise FormalError("UDS config selection_rate differs from dataset selection_fraction")
    if block.get("global_k_policy") not in (None, "floor_n_times_rate"):
        raise FormalError("Unsupported UDS global_k_policy",
                          value=block.get("global_k_policy"))
    if type(epochs) is not int or epochs < 1:
        raise FormalError("UDS epochs must be positive integer")
    return {
        "protocol_schema": "uds-online-count-budget-protocol-v1",
        "adaptation": "engineering_global_selected_count_gate_relative_to_upstream_uds",
        "selection_rate": str(dec),
        "selection_rate_float": float(dec),
        "candidate_batch": int(candidate),
        "selected_per_microbatch": int(selected),
        "global_k_policy": "floor_n_times_rate",
        "global_k_formula": "floor(N * selection_rate)",
        "passes": int(epochs),
        "global_selected_count_gate": True,
        "require_complete_candidate_coverage": True,
        "per_pass_candidate_policy": "complete_unique_shards_every_pass",
        "math_two_pass_policy": "each pass target K; unique ID union reported, not claimed static K",
        "token_budget_gate": False,
        "token_accounting": "recorded_not_gating; global selected exposure count is the gate",
        "tail_policy": "retain short tail; inert zero-loss sentinel steps; never add research samples",
        "candidate_batch_is_not_update_batch": True,
        "max_logits_bytes": block.get("max_logits_bytes"),
        "candidate_chunk_rows": block.get("candidate_chunk_rows"),
        "chunked_scoring_equivalence_required": True,
        "stop_reason_required": True,
    }


def parse_rate_fraction(value):
    if isinstance(value, dict):
        if value.get("unit") not in (None, "fraction") or value.get("value") is None:
            raise FormalError("Rate fraction object must be unit=fraction with explicit value")
        value = value.get("value")
    if isinstance(value, bool) or value is None:
        raise FormalError("Invalid UDS selection rate", value=repr(value))
    try:
        dec = Decimal(str(value))
    except InvalidOperation as exc:
        raise FormalError("Invalid UDS selection rate", value=repr(value)) from exc
    if dec <= 0 or dec > 1:
        raise FormalError("UDS selection rate must be in (0,1]", value=str(value))
    return dec


def _all_dataset_epochs_explicit(config):
    raw = config.get("datasets")
    registry = config.get("dataset_registry") or {}
    if not isinstance(raw, list) or not raw:
        return False
    for item in raw:
        if isinstance(item, dict):
            if item.get("epochs") is None:
                return False
        else:
            spec = registry.get(item)
            if not isinstance(spec, dict) or spec.get("epochs") is None:
                return False
    return True


def normalize_model_name(name, config):
    if not isinstance(name, str) or not name:
        raise FormalError("Model name must be a non-empty string")
    aliases = config.get("model_aliases") or {}
    canonical = aliases.get(name, name)
    if canonical not in (config.get("model_registry") or {}):
        raise FormalError("Unknown model or unnamed alias: " + str(name))
    return canonical


def validate_config(config, *, source="<memory>"):
    if not isinstance(config, dict):
        raise FormalError("Formal config root must be an object: " + source)
    if config.get("schema") != FORMAL_SCHEMA:
        raise FormalError("Unsupported formal config schema: " + str(config.get("schema")))
    for key in ("approved", "synthetic"):
        if type(config.get(key)) is not bool:
            raise FormalError("Config field %s must be boolean" % key)
    if config.get("approved") and config.get("synthetic"):
        raise FormalError("Synthetic configuration cannot be approved as formal")
    models = config.get("models")
    if not isinstance(models, list) or not models or len(set(models)) != len(models):
        raise FormalError("models must be a non-empty unique list")
    registry = config.get("model_registry")
    if not isinstance(registry, dict):
        raise FormalError("model_registry must be an object")
    for model in models:
        normalize_model_name(model, config)
    aliases = config.get("model_aliases") or {}
    if not isinstance(aliases, dict):
        raise FormalError("model_aliases must be an object")
    for alias, target in aliases.items():
        if not isinstance(alias, str) or not isinstance(target, str):
            raise FormalError("model alias mapping must be strings")
        if target not in registry:
            raise FormalError("model alias targets unknown model: " + alias)
        if alias in registry and alias != target:
            raise FormalError("model alias collides with canonical model: " + alias)
    variants = config.get("ablation_variants")
    if variants is not None:
        if not isinstance(variants, list) or len(set(variants)) != len(variants):
            raise FormalError("ablation_variants must be a unique list")
        unknown = sorted(set(variants) - set(ABLATION_VARIANTS))
        if unknown:
            raise FormalError("Unknown ablation variants: " + str(unknown))
    methods = config.get("baseline_methods")
    if methods is not None:
        if not isinstance(methods, list) or len(set(methods)) != len(methods):
            raise FormalError("baseline_methods must be a unique list")
        unknown = sorted(set(methods) - set(BASELINE_METHODS))
        if unknown:
            raise FormalError("Unknown baseline methods: " + str(unknown))
    rates = config.get("learning_rates")
    if not isinstance(rates, list) or not rates:
        raise FormalError("learning_rates must be a non-empty list")
    for rate in rates:
        if isinstance(rate, bool) or not _is_number(rate) or float(rate) <= 0:
            raise FormalError("learning rate must be positive: " + repr(rate))
    if len({float(r) for r in rates}) != len(rates):
        raise FormalError("Duplicate learning rates")
    if type(config.get("seed")) is not int:
        raise FormalError("seed must be an integer")
    if config.get("seed") != 42:
        raise FormalError("EXP002 formal configuration fixes seed=42")
    subset = config.get("subset_epochs")
    if subset is not None and (type(subset) is not int or subset < 1):
        raise FormalError("subset_epochs must be null or a positive integer")
    if type(config.get("framework_rounds")) is not int or config.get("framework_rounds") != 3:
        raise FormalError("framework_rounds must be 3")
    if (config.get("subset_epochs") is None
            and config.get("status") == "approved"
            and not _all_dataset_epochs_explicit(config)):
        raise FormalError("Approved configuration requires explicit subset_epochs or per-dataset epochs")
    training = config.get("training")
    if not isinstance(training, dict):
        raise FormalError("training block must be an object")
    for key, expected in FIXED_TRAINING.items():
        if key not in training:
            raise FormalError("training block missing fixed field: " + key)
        actual = training[key]
        if isinstance(expected, float):
            if isinstance(actual, bool) or not _is_number(actual) or abs(float(actual) - expected) > 1e-15:
                raise FormalError("training.%s must equal %r" % (key, expected), actual)
        elif actual != expected:
            raise FormalError("training.%s must equal %r" % (key, expected), actual)
    if training.get("seed") not in (None, 42):
        raise FormalError("training.seed must be 42 when present")
    # Geometry must multiply to global 32 for the declared default topology.
    micro = training.get("micro_batch_size")
    accum = training.get("gradient_accumulation_steps")
    world = training.get("world_size")
    if not all(type(v) is int and v >= 1 for v in (micro, accum, world)):
        raise FormalError("training micro/accumulation/world_size must be positive integers")
    if micro * accum * world != training["global_batch_size"]:
        raise FormalError("training micro*accumulation*world must equal global_batch_size")
    if world not in (4, 8):
        raise FormalError("Formal SFT world_size must be 4 or 8")
    if training.get("save_strategy") not in ("epoch", "no"):
        raise FormalError("training.save_strategy must be epoch or no")
    if training.get("supervision_policy") != "last_assistant_only_v1":
        raise FormalError("Formal EXP002 uses the experiment-one supervision policy")
    resources = config.get("resources") or {}
    for count, option in (resources.get("topology_options") or {}).items():
        if int(count) not in (4, 8):
            raise FormalError("Only 4/8 GPU topology options are supported")
        if (option.get("micro_batch_size", 0) * option.get("gradient_accumulation_steps", 0)
                * option.get("world_size", 0) != 32):
            raise FormalError("Topology option does not multiply to global 32: " + str(count))
    registry = config.get("dataset_registry")
    if registry is not None and not isinstance(registry, dict):
        raise FormalError("dataset_registry must be an object")
    datasets = config.get("datasets")
    if datasets is not None:
        if not isinstance(datasets, list) or not datasets:
            raise FormalError("datasets must be null or a non-empty list")
        names = []
        for item in datasets:
            name = item.get("name") if isinstance(item, dict) else item
            names.append(name)
        if any(not isinstance(name, str) or not name for name in names):
            raise FormalError("Every dataset entry needs a non-empty name")
        if len(set(names)) != len(names):
            raise FormalError("Duplicate dataset name in datasets")
    fraction = config.get("selection_fraction")
    if fraction is not None:
        parse_selection_fraction(fraction)
    if isinstance(registry, dict):
        for name, spec in registry.items():
            if not isinstance(spec, dict):
                raise FormalError("dataset_registry entry must be an object: " + str(name))
            if spec.get("selection_fraction") is not None:
                parse_selection_fraction(spec["selection_fraction"])
            if spec.get("epochs") is not None and (type(spec.get("epochs")) is not int
                                                   or spec.get("epochs") < 1):
                raise FormalError("dataset_registry.%s.epochs must be a positive integer" % name)
    policy = config.get("framework_epoch_policy", "legacy_per_round")
    if policy not in ("legacy_per_round", "dataset_epochs"):
        raise FormalError("Unknown framework_epoch_policy: " + repr(policy))
    revision = config.get("protocol_revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise FormalError("protocol_revision must be a non-empty string when present")
    if policy == "dataset_epochs":
        if revision != "exp002-domain-epochs-20261230-v2":
            raise FormalError("dataset_epochs policy requires protocol_revision "
                              "exp002-domain-epochs-20261230-v2", actual=revision)
        if config.get("framework_epochs_per_round") is not None:
            raise FormalError("dataset_epochs policy cannot be overridden by framework_epochs_per_round scalar")
        raw_datasets = config.get("datasets")
        if not isinstance(raw_datasets, list) or not raw_datasets:
            raise FormalError("dataset_epochs policy requires explicit datasets")
        for item in raw_datasets:
            if isinstance(item, dict):
                name = item.get("name")
                value = item.get("epochs")
            else:
                name = item
                value = (registry.get(name) or {}).get("epochs") if isinstance(registry, dict) else None
            if type(value) is not int or value not in (1, 2):
                raise FormalError("dataset_epochs policy requires explicit epochs 1 or 2 per dataset",
                                  dataset=name, value=value)
        if isinstance(registry, dict):
            for ds_name, ds_spec in registry.items():
                if ds_name in [x.get("name") if isinstance(x, dict) else x for x in raw_datasets]:
                    continue
                if ds_spec.get("epochs") is not None and (type(ds_spec.get("epochs")) is not int
                                                          or ds_spec.get("epochs") not in (1, 2)):
                    raise FormalError("dataset_registry.%s.epochs must be 1 or 2 under dataset_epochs policy" % ds_name)
    elif config.get("framework_epochs_per_round") is not None:
        scalar = config.get("framework_epochs_per_round")
        if type(scalar) is not int or scalar < 1:
            raise FormalError("framework_epochs_per_round must be a positive integer")
    if config.get("guided_forms") is not None:
        from self_curate.agents.knowledge_forms import guided_block_from_config
        try:
            block = guided_block_from_config({"guided_forms": config["guided_forms"]})
        except Exception as exc:
            raise FormalError("guided_forms configuration is invalid: " + str(exc)) from exc
        if not block or not block.get("enabled"):
            raise FormalError("guided_forms must be explicitly enabled with the new protocol")
    return config


def load_config(path):
    return validate_config(read(path), source=str(path))


def config_pending(config):
    """Explicit unresolved fields that block plan/approval/execution."""
    missing = []
    if config.get("datasets") is None:
        missing.append({"path": "datasets", "reason": "null: user must select registered datasets"})
    if config.get("selection_fraction") is None:
        covered = False
        raw_datasets = config.get("datasets")
        registry = config.get("dataset_registry") or {}
        if isinstance(raw_datasets, list) and raw_datasets:
            covered = True
            for item in raw_datasets:
                if isinstance(item, dict):
                    if item.get("selection_fraction") is None:
                        covered = False
                        break
                elif not isinstance(registry.get(item), dict) or \
                        registry.get(item, {}).get("selection_fraction") is None:
                    covered = False
                    break
        if not covered:
            missing.append({"path": "selection_fraction", "reason": "null: no default 10% or fraction"})
    if config.get("subset_epochs") is None and not _all_dataset_epochs_explicit(config):
        missing.append({"path": "subset_epochs", "reason": "null: user must choose 1 or 2 epochs"})
    if config.get("approved") is not True:
        missing.append({"path": "approved", "reason": "false: formal execution requires explicit approval"})
    if config.get("synthetic") is True:
        missing.append({"path": "synthetic", "reason": "true: cannot be used as formal approved config"})
    return missing


def _dataset_spec(config, name, override_path=None):
    registry = config.get("dataset_registry") or {}
    spec = copy.deepcopy(registry.get(name, {}))
    if not spec and override_path is None:
        raise FormalError("Dataset is not registered in dataset_registry: " + str(name))
    spec.setdefault("name", name)
    if override_path is not None:
        spec["pool"] = override_path
    return spec


def _dataset_entries(config, datasets_override=None, dataset_paths=None):
    raw = datasets_override if datasets_override is not None else config.get("datasets")
    if raw is None and dataset_paths:
        raw = list(dataset_paths)
    if raw is None:
        raise FormalError("datasets is unresolved; formal plan cannot inherit a default domain")
    if not isinstance(raw, list) or not raw:
        raise FormalError("datasets must be a non-empty list")
    entries = []
    names = set()
    for item in raw:
        if isinstance(item, dict):
            item = copy.deepcopy(item)
            name = item.get("name")
            if not name:
                raise FormalError("Dataset object needs a name")
            base = copy.deepcopy((config.get("dataset_registry") or {}).get(name, {}))
            base.update(item)
            if dataset_paths and name in dataset_paths:
                base["pool"] = dataset_paths[name]
            spec = base
        else:
            name = item
            if not isinstance(name, str) or not name:
                raise FormalError("Dataset entry must be a registered name or object")
            spec = _dataset_spec(config, name,
                                 (dataset_paths or {}).get(name))
        if name in names:
            raise FormalError("Duplicate dataset entry: " + name)
        names.add(name)
        if not spec.get("domain"):
            raise FormalError("Dataset %s has no explicit domain" % name)
        if not spec.get("pool") and not spec.get("pool_by_model"):
            raise FormalError("Dataset %s has no explicit frozen pool path" % name)
        entries.append(spec)
    return entries


def _quota_plan_exact(n_rows, fraction_record, reference_rows=None):
    if type(n_rows) is not int or n_rows < 1:
        raise FormalError("Pool denominator N must be positive")
    if not isinstance(fraction_record, dict) or fraction_record.get("unit") != "fraction":
        raise FormalError("selection_fraction must be parsed with explicit unit")
    decimal = _fraction_decimal(fraction_record)
    if reference_rows is not None and (type(reference_rows) is not int or reference_rows < n_rows):
        raise FormalError("Original pool reference count must be an integer >= eligible count")
    basis = n_rows if reference_rows is None else reference_rows
    k = int((decimal * Decimal(basis)).to_integral_value(rounding=ROUND_FLOOR))
    if k > n_rows:
        raise FormalError("Insufficient eligible data for fixed original-pool quota; never shrink K",
                          eligible=n_rows, reference_N=basis, K=k, blocked=True)
    if k < 3:
        raise FormalError(
            "K cannot support three non-empty rounds (K=%d, N=%d, fraction=%s); "
            "choose a larger pool/fraction" % (k, n_rows, fraction_record["value"]),
            k=k, N=n_rows, fraction=fraction_record["value"],
        )
    q = k // 3
    quotas = [q, q, k - 2 * q]
    result = {
        "denominator": "frozen_train_pool_after_dev_test_quality_and_common_training_admission",
        "N": n_rows,
        "selection_fraction": fraction_record,
        "fraction_decimal": fraction_record["value"],
        "K": k,
        "q": q,
        "quotas": quotas,
        "rounds": 3,
        "rounding": "floor_then_head_remainder",
        "remainder_policy": "third_round_takes_K_minus_2q",
        "three_rounds_nonempty": all(v > 0 for v in quotas),
        "identity": digest({"N": n_rows, "fraction": fraction_record["value"],
                            "K": k, "quotas": quotas}),
    }
    if reference_rows is not None:
        result.update(denominator="original_frozen_pool_before_eligibility_exclusions",
                      reference_N=reference_rows, eligible_N=n_rows)
        result["identity"] = digest({"N": n_rows, "reference_N": reference_rows,
                                     "fraction": fraction_record["value"], "K": k,
                                     "quotas": quotas})
    return result


# --------------------------------------------------------------------------- dataset/pool

def _read_pool_rows(pool_dir, manifest):
    path = Path(pool_dir) / "pool.jsonl"
    if not path.is_file():
        raise FormalError("Frozen pool.jsonl is missing: " + str(path))
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    ids = [row.get("id") for row in rows]
    if any(not isinstance(i, str) or not i for i in ids):
        raise FormalError("Pool row has invalid id: " + str(pool_dir))
    if len(ids) != len(set(ids)):
        raise FormalError("Duplicate pool IDs: " + str(pool_dir))
    expected = manifest.get("pool_sha256") or (manifest.get("files") or {}).get("pool.jsonl")
    if expected and sha(path) != expected:
        raise FormalError("Pool manifest checksum mismatch: " + str(path))
    if not expected:
        # A formal frozen pool must carry an explicit content hash.
        raise FormalError("Pool manifest lacks pool_sha256: " + str(path))
    return rows, ids, path


def _final_pool_ids(rows, ids, manifest, entry):
    excluded = set()
    counts = {}
    for field in ("dev_ids", "final_test_ids", "test_ids", "quality_excluded_ids",
                  "common_training_excluded_ids", "not_admitted_ids", "excluded_ids"):
        values = manifest.get(field)
        if values is not None:
            if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
                raise FormalError("Pool manifest %s must be a list of string IDs" % field)
            counts[field] = len(values)
            unknown = [x for x in values if x not in set(ids)]
            if unknown:
                raise FormalError("Pool manifest %s has unknown IDs: %s" % (field, unknown[:3]))
            excluded.update(values)
    explicit = manifest.get("training_pool_ids")
    if explicit is not None:
        if not isinstance(explicit, list) or len(set(explicit)) != len(explicit):
            raise FormalError("training_pool_ids must be a unique list")
        if any(x not in set(ids) for x in explicit):
            raise FormalError("training_pool_ids has IDs outside the pool")
        final_ids = list(explicit)
    else:
        final_ids = [i for i in ids if i not in excluded]
    if not final_ids:
        raise FormalError("Frozen training pool is empty after exclusions")
    row_by_id = {row["id"]: row for row in rows}
    final_rows = [row_by_id[i] for i in final_ids]
    content_hash = digest({r["id"]: digest(r) for r in final_rows})
    order_hash = digest(final_ids)
    return final_ids, final_rows, {
        "pool_rows": len(rows),
        "excluded_counts": counts,
        "N": len(final_ids),
        "final_ids_sha256": order_hash,
        "final_content_hash": content_hash,
        "final_order": "original_frozen_pool_order",
    }


def _resolve_dataset_pool(entry, model, config):
    pool_by_model = entry.get("pool_by_model") or {}
    if pool_by_model:
        if model not in pool_by_model:
            raise FormalError("Dataset %s has no pool for model %s" % (entry["name"], model))
        value = pool_by_model[model]
    else:
        value = entry.get("pool")
    if not isinstance(value, str) or not value:
        raise FormalError("Dataset %s pool path must be a string for %s" %
                          (entry["name"], model))
    path = Path(value)
    if path.is_dir() and (path / "pool.jsonl").is_file():
        return path.resolve()
    # Allow pool.jsonl path or a directory containing pool.jsonl.
    if path.is_file() and path.name == "pool.jsonl":
        return path.parent.resolve()
    raise FormalError("Frozen pool directory is missing pool.jsonl: " + str(path))


def _dataset_fraction(config, entry, override_fraction=None):
    value = entry.get("selection_fraction")
    if value is None:
        value = override_fraction if override_fraction is not None else config.get("selection_fraction")
    if value is None:
        raise FormalError("Dataset %s has no selection_fraction and global value is null" % entry["name"])
    return parse_selection_fraction(value)


def _dataset_benchmarks(config, entry):
    benchmarks = entry.get("benchmarks")
    if benchmarks is None:
        benchmarks = (config.get("benchmarks") or {}).get(entry["domain"])
    if not benchmarks or not isinstance(benchmarks, list):
        raise FormalError("Dataset %s has no explicit benchmarks/domain benchmark mapping" % entry["name"])
    return list(benchmarks)


def _dataset_metadata(entry):
    metadata = {}
    gaps = []
    for field in RESERVED_DATASET_FIELDS:
        if field == "benchmarks":
            continue
        if field in entry and entry.get(field) not in (None, "", [], {}):
            metadata[field] = entry[field]
        else:
            gaps.append(field)
    return metadata, sorted(gaps)


def resolve_dataset_contract(config, entry, models, selection_fraction_override=None):
    """Resolve denominator, K/quotas and model pool sharing for one dataset."""
    domain = entry["domain"]
    benchmarks = _dataset_benchmarks(config, entry)
    fraction_record = _dataset_fraction(config, entry, selection_fraction_override)
    dataset_epochs, epochs_source = _dataset_epochs(config, entry)
    metadata, gaps = _dataset_metadata(entry)
    from self_curate.experiments.ordinary.exp002_label_linkage import (
        validate_merged_contract,
    )
    label_contract = validate_merged_contract(
        config, entry, allow_synthetic=bool(config.get("synthetic")))
    if label_contract is not None and label_contract.get("status") == "blocked":
        gaps = list(gaps) + [
            "label_contract:" + reason for reason in label_contract.get("reasons") or ()]
    pool_records = {}
    model_pool = {}
    unavailable_models = {}
    for model in models:
        try:
            pool_path = _resolve_dataset_pool(entry, model, config)
        except FormalError as exc:
            unavailable_models[model] = str(exc)
            continue
        model_pool[model] = str(pool_path)
        if str(pool_path) not in pool_records:
            pool_dir = Path(pool_path)
            manifest_path = pool_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FormalError("Frozen pool manifest is missing: " + str(manifest_path))
            manifest = read(manifest_path)
            if not isinstance(manifest, dict):
                raise FormalError("Pool manifest must be an object: " + str(manifest_path))
            if not config.get("synthetic"):
                if manifest.get("synthetic") or manifest.get("preview") or entry.get("synthetic"):
                    raise FormalError("Formal plan cannot inherit a synthetic/preview pool: " + pool_path)
            else:
                explicit_synthetic = (manifest.get("synthetic") is True
                                      or manifest.get("test_profile") is True
                                      or entry.get("synthetic") is True)
                if not explicit_synthetic:
                    raise FormalError("Synthetic plan requires an explicitly synthetic pool marker: " + pool_path)
            rows, ids, data_path = _read_pool_rows(pool_dir, manifest)
            final_ids, final_rows, denominator = _final_pool_ids(rows, ids, manifest, entry)
            quota = _quota_plan_exact(denominator["N"], fraction_record,
                                      entry.get("selection_reference_count"))
            # Validate optional pool receipt if provided.
            if entry.get("pool_receipt"):
                receipt_path = Path(entry["pool_receipt"])
                if not receipt_path.is_file():
                    gaps.append("pool_receipt")
            pool_records[str(pool_path)] = {
                "pool": str(pool_dir),
                "pool_jsonl": str(data_path),
                "pool_sha256": sha(data_path),
                "manifest_path": str(manifest_path.resolve()),
                "manifest_hash": digest(manifest),
                "synthetic_manifest": bool(manifest.get("synthetic")),
                "domain": manifest.get("domain") or domain,
                "denominator": denominator,
                "quota": quota,
                "final_ids": final_ids,
                "final_rows_count": len(final_rows),
                "final_rows": final_rows,
            }
    groups = {}
    for model, path in model_pool.items():
        groups.setdefault(path, []).append(model)
    pools = []
    for path, members in groups.items():
        record = pool_records[path]
        record_out = {k: v for k, v in record.items()
                      if k not in ("final_rows", "final_ids")}
        record_out["models"] = sorted(members)
        record_out["shared_selection_group"] = len(members) > 1
        record_out["common_legal_ids_verified"] = True
        record_out["common_content_order_verified"] = True
        record_out["common_content_hash"] = record["denominator"]["final_content_hash"]
        record_out["common_order_hash"] = record["denominator"]["final_ids_sha256"]
        pools.append(record_out)
    if not model_pool:
        raise FormalError("Dataset %s has no compatible model pool: %s" %
                          (entry["name"], unavailable_models))
    differences = []
    if len(groups) > 1:
        differences = {
            "dataset": entry["name"],
            "reason": "models receive different frozen pool paths; selections must stay per pool",
            "model_pools": model_pool,
            "pool_hashes": {p: pool_records[p]["denominator"]["final_content_hash"]
                            for p in sorted(groups)},
            "N_by_pool": {p: pool_records[p]["denominator"]["N"] for p in sorted(groups)},
            "K_by_pool": {p: pool_records[p]["quota"]["K"] for p in sorted(groups)},
        }
    return {
        "name": entry["name"],
        "domain": domain,
        "benchmarks": benchmarks,
        "selection_fraction": fraction_record,
        "epochs": dataset_epochs,
        "epochs_source": epochs_source,
        "metadata": metadata,
        "adaptation_gaps": gaps,
        "label_contract": label_contract,
        "unavailable_models": unavailable_models,
        "model_pools": model_pool,
        "pools": pools,
        "pool_differences": differences,
        "synthetic": bool(config.get("synthetic")),
        "contract_hash": digest({
            "name": entry["name"], "domain": domain,
            "pools": [(p["pool_sha256"], p["quota"]["identity"]) for p in pools],
            "benchmarks": benchmarks, "selection_fraction": fraction_record,
            "epochs": dataset_epochs, "metadata": metadata,
            "label_contract": label_contract,
        }),
    }


# --------------------------------------------------------------------------- training

def normalize_training(config, *, learning_rate, epochs, topology=None,
                       uds=None, method=None):
    base = copy.deepcopy(config["training"])
    option = copy.deepcopy(topology or (config.get("resources") or {}).get("topology_options", {}).get("4")
                          or {"world_size": 4, "micro_batch_size": 1,
                              "gradient_accumulation_steps": 8, "global_batch_size": 32})
    base.update(option)
    base["learning_rate"] = float(learning_rate)
    base["epochs"] = int(epochs)
    base["seed"] = int(config["seed"])
    if method:
        base["method"] = "full"
    if uds is not None:
        base["uds"] = copy.deepcopy(uds)
        selected = int(uds.get("selected_per_microbatch") or 1)
        if selected < 1 or base["global_batch_size"] % (base["world_size"] * selected):
            raise FormalError("UDS topology cannot satisfy global batch 32")
        base["gradient_accumulation_steps"] = base["global_batch_size"] // (base["world_size"] * selected)
        base["micro_batch_size"] = max(int(uds.get("candidate_batch") or selected), selected)
    from self_curate.training.supervision import training_config
    result = training_config(base)
    try:
        from self_curate.training.ordinary import validate_batch_geometry
        geometry = validate_batch_geometry(result, int(result.get("world_size", 1)))
    except Exception as exc:
        raise FormalError("Invalid formal training geometry: " + str(exc)) from exc
    return result, geometry


def topology_options(config):
    resources = config.get("resources") or {}
    options = copy.deepcopy(resources.get("topology_options") or {})
    if not options:
        options = {
            "4": {"world_size": 4, "micro_batch_size": 1,
                  "gradient_accumulation_steps": 8, "global_batch_size": 32},
            "8": {"world_size": 8, "micro_batch_size": 1,
                  "gradient_accumulation_steps": 4, "global_batch_size": 32},
        }
    for name, option in options.items():
        world = int(option.get("world_size", 0))
        micro = int(option.get("micro_batch_size", 0))
        accum = int(option.get("gradient_accumulation_steps", 0))
        if micro * accum * world != 32:
            raise FormalError("Topology option does not multiply to 32: " + str(name))
    return options


def training_diff(config):
    """Diff the formal training contract against latest experiment-one files."""
    references = config.get("references") or {}
    exp3_path = PROJECT / references.get("experiment_one_config",
                                         "configs/ordinary/exp003_three_models.json")
    runtime_ref = config.get("evaluation_protocol_ref") or {}
    runtime_path = PROJECT / (config.get("references") or {}).get(
        "runtime_template", "configs/ordinary/exp003_runtime.example.json")
    runtime_training = {}
    if runtime_path.is_file():
        runtime_training = (read(runtime_path).get("training") or {})
    rows = []
    if exp3_path.is_file():
        exp3 = read(exp3_path)
        exp3_training = exp3.get("training") or {}
        for key, expected in FIXED_TRAINING.items():
            source_value = exp3_training.get(key)
            rows.append({
                "key": "exp3_config." + key,
                "experiment_one": source_value,
                "formal": config["training"].get(key),
                "match": (source_value == config["training"].get(key)
                          or (isinstance(expected, float)
                              and _is_number(source_value)
                              and abs(float(source_value) - config["training"].get(key, 0)) < 1e-15)),
            })
        rows.append({
            "key": "exp3_config.learning_rates / formal.learning_rates",
            "experiment_one": exp3.get("training", {}).get("learning_rates"),
            "formal": config.get("learning_rates"),
            "match": list(exp3.get("training", {}).get("learning_rates") or [])
                     == list(config.get("learning_rates") or []),
        })
        rows.append({
            "key": "exp3_config.sampling_metrics / formal.sampling_metrics",
            "experiment_one": exp3.get("sampling_metrics"),
            "formal": config.get("sampling_metrics"),
            "match": exp3.get("sampling_metrics") == config.get("sampling_metrics"),
        })
    runtime_eval = runtime_ref.get("evaluation") or {}
    for key in ("micro_batch_size", "gradient_accumulation_steps", "world_size",
                "global_batch_size", "max_length", "weight_decay", "warmup_ratio",
                "lr_scheduler_type", "adam_beta1", "adam_beta2", "adam_epsilon",
                "max_grad_norm", "parameter_scope", "master_parameter_dtype",
                "forward_dtype", "supervision_policy"):
        reference_value = runtime_training.get(key)
        formal_value = config["training"].get(key)
        match = (reference_value == formal_value
                 or (isinstance(reference_value, float) and _is_number(formal_value)
                     and abs(float(reference_value) - float(formal_value)) < 1e-15))
        rows.append({
            "key": "runtime_example.training." + key,
            "experiment_one": reference_value,
            "formal": formal_value,
            "match": match,
        })
    registry = config.get("dataset_registry") or {}
    dataset_epochs = {}
    for item in config.get("datasets") or []:
        if isinstance(item, dict) and item.get("name"):
            dataset_epochs[item["name"]] = item.get("epochs", config.get("subset_epochs"))
        elif isinstance(item, str):
            dataset_epochs[item] = (registry.get(item) or {}).get("epochs", config.get("subset_epochs"))
    epochs_resolved = (config.get("subset_epochs") is not None
                       or _all_dataset_epochs_explicit(config))
    rows.append({
        "key": "epochs_policy",
        "experiment_one": {"random_subset": 2, "full": 1,
                           "framework_rounds": 3,
                           "framework_epochs_per_round": 1,
                           "total_unique_ids_per_framework_branch": "K"},
        "formal": {"subset_epochs": config.get("subset_epochs"),
                   "dataset_epochs": dataset_epochs,
                   "framework_rounds": config.get("framework_rounds"),
                   "framework_epochs_per_round": config.get("framework_epochs_per_round", 1),
                   "pending_user_choice": not epochs_resolved,
                   "never_auto_runs_both": True},
        "match": epochs_resolved,
        "note": "subset_epochs/per-dataset epochs are explicit; no silent default or two-run launch",
    })
    rows.append({
        "key": "schema/learning_rates",
        "experiment_one": {"schema": "ordinary-exp003-three-model-v1",
                           "learning_rates": [5e-06, 1e-05]},
        "formal": {"schema": FORMAL_SCHEMA,
                   "learning_rates": config.get("learning_rates")},
        "match": list(config.get("learning_rates") or []) == [5e-06, 1e-05],
    })
    return rows


def verify_experiment_one_receipt(config, contract, model, kind, receipt,
                                  *, protocol_hash):
    """Strictly verify a read-only experiment-one reuse receipt.

    Missing receipts stay missing; malformed/different model/pool/K/seed/
    training/epoch/eval/grader identities are reported as non-comparable and
    never silently reused.  This function never runs a training or evaluation.
    """
    source_path = None
    if isinstance(receipt, str):
        source_path = receipt
        path = Path(receipt)
        if not path.is_file():
            return {"status": "missing", "reason": "receipt path missing",
                    "path": str(path), "verified_reusable": False}
        try:
            body = read(path)
        except Exception as exc:
            return {"status": "non_comparable", "reason": "receipt unreadable: " + str(exc),
                    "path": str(path), "verified_reusable": False}
    elif isinstance(receipt, dict):
        body = copy.deepcopy(receipt)
        source_path = body.get("path")
    else:
        return {"status": "non_comparable", "reason": "unsupported receipt object",
                "verified_reusable": False}
    problems = []
    if kind == "initial" and body.get("schema") == "ordinary-exp002-formal-initial-v1":
        # Formal EXP002 Initial receipt (no pool-independent experiment-one
        # re-render fields).  Verify its own strict identity/hash/synthetic
        # markers here; execution-time gate re-verifies result bytes/backend.
        if body.get("receipt_hash") != digest({k: v for k, v in body.items()
                                               if k != "receipt_hash"}):
            problems.append("receipt_hash_changed")
        try:
            rmodel = normalize_model_name(str(body.get("model") or ""), config)
        except FormalError:
            rmodel = None
        if rmodel != model:
            problems.append("model_mismatch")
        if body.get("benchmark") != (receipt.get("benchmark") if isinstance(receipt, dict) else None) and \
                isinstance(receipt, dict) and receipt.get("benchmark") not in (None, body.get("benchmark")):
            problems.append("benchmark_mismatch")
        if body.get("protocol_hash") != protocol_hash:
            problems.append("protocol_hash_mismatch")
        if body.get("complete") is not True:
            problems.append("receipt_not_completed")
        if body.get("synthetic") is True and not config.get("synthetic"):
            problems.append("synthetic_initial_in_formal_config")
        result = body.get("result") or {}
        if not isinstance(result, dict) or not result.get("path") or not Path(result["path"]).is_file():
            problems.append("initial_result_missing")
        elif sha(result["path"]) != result.get("sha256"):
            problems.append("initial_result_changed")
        return {"status": "reuse_verified" if not problems else "non_comparable",
                "verified_reusable": not problems, "problems": problems,
                "path": str(path), "kind": kind, "model": model,
                "dataset": contract.get("name")}
    # model + alias identity
    try:
        receipt_model = normalize_model_name(str(body.get("model") or body.get("model_name") or ""), config)
    except FormalError:
        receipt_model = None
    if receipt_model != model:
        problems.append("model_mismatch:%s!=%s" % (receipt_model, model))
    # pool identity (accept explicit pool sha or manifest-final hash)
    pool_hashes = set()
    for pool in contract.get("pools") or []:
        if "pool_sha256" in pool:
            pool_hashes.add(pool["pool_sha256"])
        if "manifest_hash" in pool:
            pool_hashes.add(pool["manifest_hash"])
        if "common_content_hash" in pool:
            pool_hashes.add(pool["common_content_hash"])
        if "common_order_hash" in pool:
            pool_hashes.add(pool["common_order_hash"])
    declared_pool = body.get("pool_sha256") or body.get("pool_hash") or body.get("pool_fingerprint")
    if not declared_pool:
        problems.append("missing_pool_identity")
    elif declared_pool not in pool_hashes:
        problems.append("pool_mismatch")
    # seed
    if body.get("seed") != int(config["seed"]):
        problems.append("seed_mismatch:%r" % body.get("seed"))
    # ratio / quota / K / ids
    if body.get("selection_fraction") not in (None, contract["selection_fraction"]["value"]):
        problems.append("selection_fraction_mismatch")
    if body.get("selection_ratio") is not None:
        try:
            ratio = Decimal(str(body["selection_ratio"]))
        except InvalidOperation:
            ratio = None
        if ratio != _fraction_decimal(contract["selection_fraction"]):
            problems.append("selection_ratio_mismatch")
    pool_quota = (contract.get("pools") or [{}])[0].get("quota") or {}
    if kind == "random":
        if body.get("K") not in (None, pool_quota.get("K")):
            problems.append("K_mismatch:%r!=%s" % (body.get("K"), pool_quota.get("K")))
        if body.get("K") is None:
            problems.append("missing_K")
        contract_epochs = int(contract.get("epochs", config.get("subset_epochs")))
        if body.get("epochs") not in (None, contract_epochs):
            problems.append("epochs_mismatch:%r!=%s" % (body.get("epochs"), contract_epochs))
        if body.get("epochs") is None:
            problems.append("missing_epochs")
    elif kind == "full":
        # Full is the all-pool reference: must state full pool, K=N and its own epochs.
        pool_n = (contract.get("pools") or [{}])[0].get("denominator", {}).get("N")
        if body.get("K") not in (None, pool_n):
            problems.append("full_K_not_pool_size")
        if body.get("K") is None:
            problems.append("missing_K")
        if body.get("epochs") not in (None, 1):
            problems.append("full_epochs_mismatch")
    # training recipe / epoch policy if supplied
    training = body.get("training") or {}
    expected_training = {
        "global_batch_size": 32, "max_length": 8192, "weight_decay": 0.01,
        "warmup_ratio": 0.03, "lr_scheduler_type": "cosine",
        "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
        "max_grad_norm": 1.0, "supervision_policy": "last_assistant_only_v1",
    }
    for key, expected in expected_training.items():
        if key in training and training[key] != expected:
            problems.append("training_mismatch:" + key)
    if kind in ("random", "full"):
        if not isinstance(training, dict) or not training:
            problems.append("missing_training_recipe")
    rates = list(config.get("learning_rates") or [])
    if body.get("learning_rate") is not None:
        if not any(abs(float(body["learning_rate"]) - float(r)) < 1e-15 for r in rates):
            problems.append("learning_rate_mismatch")
    if kind in ("random", "full") and body.get("learning_rate") is None:
        if not body.get("learning_rates"):
            problems.append("missing_learning_rate")
    # evaluation/grader versions and protocol identity
    if body.get("protocol_hash") != protocol_hash:
        problems.append("protocol_hash_mismatch_or_missing")
    if not (body.get("grader_version") or body.get("checker_version")):
        problems.append("missing_grader_or_checker_version")
    if body.get("completed") is not True and body.get("complete") is not True:
        problems.append("receipt_not_completed")
    # actual IDs when supplied must match quota and be unique
    ids = body.get("ids") or body.get("selected_ids")
    if kind in ("random", "full"):
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            problems.append("missing_or_invalid_actual_ids")
        elif kind == "random" and len(ids) != pool_quota.get("K"):
            problems.append("actual_ids_count_not_K")
        elif kind == "full":
            pool_n = (contract.get("pools") or [{}])[0].get("denominator", {}).get("N")
            if len(ids) != pool_n:
                problems.append("actual_ids_count_not_full_pool")
    result = {
        "status": "reuse_verified" if not problems else "non_comparable",
        "verified_reusable": not problems,
        "problems": problems,
        "path": source_path,
        "kind": kind,
        "model": model,
        "dataset": contract["name"],
    }
    return result


# --------------------------------------------------------------------------- readiness/baselines

def _model_metadata_blockers(model, config):
    meta = (config.get("model_registry") or {}).get(model) or {}
    missing = [key for key in ("hf", "revision", "family", "tool_parser")
               if meta.get(key) in (None, "")]
    if meta.get("thinking") not in (True, False):
        missing.append("thinking")
    return ["model_metadata_missing:" + key for key in missing]


def _length_asset_candidates(config, dataset_contract, model, assets, method_cfg):
    """Return explicit length-asset paths for this model/dataset, never a default."""
    dataset = (dataset_contract or {}).get("name")
    values = []
    for container in (
        (assets or {}).get("length_assets"),
        (config.get("selection_assets") or {}),
        ((config.get("dataset_registry") or {}).get(dataset) or {}).get("length_assets"),
    ):
        if not isinstance(container, dict):
            continue
        for key in (dataset + ":" + model, model, dataset, "length"):
            if key in container:
                values.append(container[key])
    if method_cfg.get("length_asset") not in (None, ""):
        values.append(method_cfg["length_asset"])
    paths = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("path") or value.get("length_asset") or value.get("asset")
        if isinstance(value, (str, Path)) and str(value) not in paths:
            paths.append(str(value))
    return paths


def _resolve_length_asset(config, dataset_contract, model, assets, method_cfg):
    """Resolve and validate the target-model length asset for planning."""
    from self_curate.baselines.data import PoolView
    from self_curate.baselines.length_identity import load_length_asset
    if not dataset_contract.get("pools"):
        return None, "length_asset_missing_for_target_model"
    pool_record = dataset_contract["pools"][0]
    legal_pool = pool_record.get("legal_pool") or pool_record.get("pool")
    if not legal_pool:
        return None, "length_asset_pool_missing"
    meta = (config.get("model_registry") or {}).get(model) or {}
    target_meta = {"hf": meta.get("hf"), "revision": meta.get("revision"),
                   "family": meta.get("family")}
    paths = _length_asset_candidates(config, dataset_contract, model, assets, method_cfg)
    if not paths:
        return None, "length_asset_missing_for_target_model"
    errors = []
    for value in paths:
        try:
            view = PoolView.load(legal_pool)
            loaded = load_length_asset(
                value, view, target_model_key=model, target_meta=target_meta,
                allow_synthetic=bool(config.get("synthetic")))
            return loaded, None
        except Exception as exc:
            errors.append(value + ":" + type(exc).__name__ + ":" + str(exc)[:160])
    return None, "length_asset_identity_invalid:" + str(errors[0])[:240]


def _method_blockers(method, config, template_methods, model, dataset_contract, assets=None):
    assets = assets or {}
    blockers = list(_model_metadata_blockers(model, config))
    label_contract = (dataset_contract or {}).get("label_contract")
    if isinstance(label_contract, dict) and label_contract.get("status") == "blocked":
        blockers.extend("label_contract_" + str(r) for r in label_contract.get("reasons") or ())
    method_cfg = copy.deepcopy((template_methods or {}).get(method) or {})
    # selection_assets template overrides are applied by the caller for methods
    # that need explicit assets; merge a method-level entry when present.
    selection_assets = config.get("selection_assets") or {}
    if isinstance(selection_assets.get(method), dict):
        # Explicit site/selection asset values override template placeholders,
        # but template nulls must not erase concrete configured values.
        merged = copy.deepcopy(method_cfg)
        for _k, _v in copy.deepcopy(selection_assets[method]).items():
            if isinstance(_v, dict) and isinstance(merged.get(_k), dict):
                merged[_k] = {**merged[_k], **{kk: vv for kk, vv in _v.items() if vv is not None}}
            elif _v is not None:
                merged[_k] = _v
        method_cfg = merged
    if method == "gip_sc" and isinstance(assets.get("gip_encoder"), dict):
        method_cfg.setdefault("encoder", {}).update(copy.deepcopy(assets["gip_encoder"]))
    if method == "superfiltering" and isinstance(assets.get("superfiltering_scorer"), dict):
        method_cfg.setdefault("scorer", {}).update(copy.deepcopy(assets["superfiltering_scorer"]))
    if method == "length":
        # Length requires a per-target-model tokenizer/template/pool-bound asset.
        # Existence of a shared answer_tokens column is not identity proof.
        _loaded, length_error = _resolve_length_asset(
            config, dataset_contract, model, assets, method_cfg)
        if length_error:
            blockers.append(length_error)
    elif method == "superfiltering":
        scorer = method_cfg.get("scorer") or {}
        model_path = scorer.get("model_path")
        if not model_path or not Path(str(model_path)).is_dir():
            blockers.append("gpt2_proxy_model_path_unresolved")
        if not scorer.get("revision"):
            blockers.append("gpt2_proxy_revision_missing")
        if not (isinstance(assets.get("superfiltering_scorer"), dict)
                and assets["superfiltering_scorer"].get("model_path")
                and Path(str(assets["superfiltering_scorer"]["model_path"])).is_dir()
                or (model_path and Path(str(model_path)).is_dir())):
            blockers.append("superfiltering_coverage_and_scorer_asset_missing")
    elif method in ("less", "nice"):
        supplied_checkpoints = assets.get("warmup_checkpoints")
        has_checkpoints = isinstance(supplied_checkpoints, (list, dict)) and bool(supplied_checkpoints)
        if not (method_cfg.get("checkpoints") and has_checkpoints):
            blockers.append("shared_warmup_checkpoints_unresolved")
        supplied_features = assets.get("gradient_features")
        if not (isinstance(supplied_features, (str, Path)) and Path(supplied_features).exists()):
            blockers.append("candidate_train_dev_gradient_features_missing")
        if method == "nice":
            reward = assets.get("reward_executor")
            if not (isinstance(reward, (str, Path)) and Path(reward).exists()):
                blockers.append("nice_reward_executor_or_task_checker_missing")
        supplied_state = assets.get("warmup_optimizer_state")
        if not (isinstance(supplied_state, (str, Path)) and Path(supplied_state).exists()):
            blockers.append("warmup_optimizer_state_missing")
    elif method == "gip_sc":
        encoder = method_cfg.get("encoder") or {}
        if not encoder.get("revision") or len(str(encoder.get("revision"))) != 40:
            blockers.append("modernbert_actual_commit_not_frozen")
        for key in ("weights_sha256", "tokenizer_sha256", "config_sha256", "tree_sha256"):
            if not encoder.get(key):
                blockers.append("modernbert_" + key + "_missing")
        if not assets.get("gip_encoder") and not encoder.get("weights_sha256"):
            blockers.append("modernbert_encoder_asset_missing")
    elif method == "uds":
        # UDS is online and does not require a static selection artifact.
        if not method_cfg.get("stop_protocol"):
            blockers.append("uds_stop_protocol_missing")
    elif method == "autoselection_k":
        from self_curate.baselines import api_config as baseline_api_config
        try:
            service = baseline_api_config.resolve_service_profile(config)
            if not service.get("approved_for_use"):
                blockers.append("controller_api_usage_not_approved")
            method_cfg.setdefault("controller_model_id", service["model_id"])
            method_cfg.setdefault("controller_base_url", service["base_url"])
        except Exception:
            blockers.append("controller_api_service_policy_unresolved")
        if not method_cfg.get("controller_model_id"):
            blockers.append("autoselection_controller_model_missing")
        if not method_cfg.get("controller_base_url"):
            blockers.append("autoselection_controller_base_url_missing")
        expected_controller = ((config.get("external_services") or {}).get("autoselection_k") or {})
        for field, method_field in (("controller_model_id", "model_id"),
                                    ("controller_base_url", "base_url")):
            expected = expected_controller.get(method_field)
            if expected and method_cfg.get(field) not in (None, expected):
                blockers.append("autoselection_controller_identity_mismatch:" + field)
        features_manifest = (assets.get("autoselection_features_manifest")
                             or (assets.get("selection_assets") or {}).get(
                                 "features_manifest"))
        if not (isinstance(features_manifest, (str, Path))
                and Path(features_manifest).is_file()):
            blockers.append("autoselection_feature_manifest_missing")
        upstream = assets.get("autoselection_upstream")
        if not (isinstance(upstream, (str, Path)) and Path(upstream).is_file() or
                (PROJECT / str(method_cfg.get("upstream_lock") or
                               "configs/baselines/autoselection_upstream.lock.json")).is_file()):
            blockers.append("autoselection_upstream_lock_missing")
        evaluator = assets.get("dev_evaluator")
        if not (isinstance(evaluator, (str, Path)) and Path(evaluator).exists() or
                isinstance(evaluator, dict) and evaluator.get("module")):
            blockers.append("candidate_sft_broker_dev_evaluator_missing")
        capability = assets.get("controller_api_verified")
        if not (isinstance(capability, dict) and capability.get("receipt") and
                Path(str(capability["receipt"])).is_file()):
            blockers.append("controller_service_capability_pending_validation")
        sae = assets.get("sae_if_required")
        if not (isinstance(sae, dict) and sae.get("receipt") and
                Path(str(sae["receipt"])).is_file() or sae is False):
            blockers.append("sae_mona_requirement_unresolved_no_cross_model_substitution")
    elif method == "claude_code_fixed_pool":
        if not method_cfg.get("cli_version"):
            blockers.append("claude_cli_version_unverified")
        cli = assets.get("claude_cli")
        if not (isinstance(cli, (str, Path)) and Path(cli).exists()):
            blockers.append("claude_cli_missing")
        capability = assets.get("claude_api_verified")
        if not (isinstance(capability, dict) and capability.get("receipt") and
                Path(str(capability["receipt"])).is_file()):
            blockers.append("claude_service_capability_pending_validation")
        block_merge = assets.get("claude_full_pool_block_merge_resume_verified")
        if not (isinstance(block_merge, dict) and block_merge.get("receipt") and
                Path(str(block_merge["receipt"])).is_file()):
            blockers.append("full_pool_block_merge_resume_not_verified")
        if method_cfg.get("selection_scope") not in (None, "per_dataset_once"):
            blockers.append("claude_single_search_scope_unresolved")
    else:
        blockers.append("unknown_method")
    return sorted(set(blockers))


def _build_baseline_config(config, dataset_contract, model, method, selection_fraction,
                           benchmarks, synthetic, pool_record=None, assets=None,
                           selection_dir=None):
    assets = assets or {}
    # Resolve the template method block first: output fields (API policy refs,
    # scorer/encoder metadata) are attached to this object below.
    _method_blocks = {k: copy.deepcopy(v) for k, v in
                      (((read(PROJECT / (config.get("references") or {}).get(
                          "baseline_template", "configs/baselines/exp-baselines.json")))
                        if (PROJECT / (config.get("references") or {}).get(
                            "baseline_template", "configs/baselines/exp-baselines.json")).is_file()
                        else {}).get("methods") or {}).items()}
    cfg_method = copy.deepcopy(_method_blocks.get(method) or {})
    references = config.get("references") or {}
    template_path = PROJECT / references.get("baseline_template",
                                             "configs/baselines/exp-baselines.json")
    template = read(template_path) if template_path.is_file() else {}
    base = copy.deepcopy(template)
    if not base:
        raise FormalError("Baseline config template is missing: " + str(template_path))
    model_meta = (config.get("model_registry") or {}).get(model, {})
    registry_models = {}
    for name, meta in (config.get("model_registry") or {}).items():
        item = {
            "model_id": meta.get("hf") or meta.get("model_id"),
            "revision": meta.get("revision"),
            "variant": "instruct" if meta.get("family") else None,
            "family": meta.get("family"),
            "model_key": name,
        }
        if isinstance(meta, dict) and meta.get("model_hash"):
            item["model_hash"] = meta["model_hash"]
        registry_models[name] = item
    if model not in registry_models:
        registry_models[model] = {"model_id": model_meta.get("hf"),
                                  "revision": model_meta.get("revision"),
                                  "variant": "instruct"}
    base["models"] = registry_models
    base["experiment"] = {
        **(base.get("experiment") or {}),
        "name": "exp002_formal_" + dataset_contract["name"],
        "profile": (base.get("experiment") or {}).get("profile", "transferred_core"),
        "primary_model": model,
        "seeds": [config["seed"]],
        "status": "formal_prepared_not_approved" if not synthetic else "synthetic_only",
        "reused_results": [],
    }
    pool = pool_record or dataset_contract["pools"][0]
    legal_pool = pool.get("legal_pool") or pool["pool"]
    base["data"] = {
        **(base.get("data") or {}),
        "domains": [dataset_contract["domain"]],
        "selection_ratio": float(Decimal(selection_fraction["value"])),
        "selection_fraction_exact": selection_fraction,
        "quota_unit": "canonical_training_record",
        "split_seed": int(config["seed"]),
        "dedup_policy_version": "v1",
        "selection_dev_per_skill": int((config.get("ablation") or {}).get("dev_per_skill", 20)),
        "accept_dev_per_skill": 0,
        "pool_manifest": str((Path(legal_pool) / "manifest.json").resolve()),
        "final_benchmarks": list(benchmarks),
        "selection_ratio_status": "explicit_formal_config",
    }
    dataset_epochs = int(dataset_contract.get("epochs", config["subset_epochs"]))
    default_topology_key = str((config.get("resources") or {}).get("default_gpu_count", 4))
    top = topology_options(config).get(default_topology_key) or topology_options(config).get("4")
    normalized_training, _geometry = normalize_training(
        config, learning_rate=float(config["learning_rates"][0]),
        epochs=dataset_epochs, topology=top)
    base["training"] = {
        **(base.get("training") or {}),
        **copy.deepcopy(normalized_training),
        "init": "original_checkpoint",
        "finetuning_type": "full",
        "epochs_static": dataset_epochs,
        "response_only_loss": True,
        "packing": False,
        "max_seq_length": int(config["training"]["max_length"]),
        "learning_rate": float(config["learning_rates"][0]),
        "effective_update_batch": int(config["training"]["global_batch_size"]),
        "dtype": "bf16",
        "training_seed": int(config["seed"]),
        "learning_rates": list(config["learning_rates"]),
        "learning_rate_policy": "independent runs; no benchmark-based LR selection",
        "parameter_scope": config["training"]["parameter_scope"],
        "master_parameter_dtype": config["training"]["master_parameter_dtype"],
        "forward_dtype": config["training"]["forward_dtype"],
        "supervision_policy": config["training"]["supervision_policy"],
        "weight_decay": config["training"]["weight_decay"],
        "warmup_ratio": config["training"]["warmup_ratio"],
        "lr_scheduler_type": config["training"]["lr_scheduler_type"],
        "adam_beta1": config["training"]["adam_beta1"],
        "adam_beta2": config["training"]["adam_beta2"],
        "adam_epsilon": config["training"]["adam_epsilon"],
        "max_grad_norm": config["training"]["max_grad_norm"],
    }
    base["budget"] = {
        **(base.get("budget") or {}),
        "static_unique_quota": "exact_k",
        "online_budget": "trained_response_tokens",
        "count_failed_runs": True,
        "count_warmup_and_precompute": True,
        "online_reference": "not_auto_substituted",
    }
    base["runtime"] = {
        **(base.get("runtime") or {}),
        "launch": "manual",
        "devices": 0,
        "offline": True,
        "output_root": "runs/exp002-formal",
    }
    if method == "autoselection_k":
        ext_api = ((config.get("external_services") or {}).get("autoselection_k") or {})
        if ext_api.get("api_policy_file"):
            cfg_method["api_policy_file"] = ext_api["api_policy_file"]
        if ext_api.get("api_service_profile"):
            cfg_method["api_service_profile"] = ext_api["api_service_profile"]
        if ext_api.get("api_policy_file") or cfg_method.get("api_policy_file"):
            cfg_method["approved_for_call"] = False
            cfg_method["usage_confirmation_status"] = "pending"
        for key, value in (
            ("bindings", assets.get("broker_bindings") or assets.get("bindings")),
            ("dev_evaluator_module", assets.get("dev_evaluator_module") or assets.get("dev_evaluator")),
            ("ordinary_config", assets.get("ordinary_config")),
            ("candidate_output", str(Path(selection_dir) / "candidates") if selection_dir else None),
        ):
            if value not in (None, ""):
                base["runtime"][key] = value
        if assets.get("controller_session_id"):
            base["runtime"]["controller_session_id"] = assets["controller_session_id"]
    base["approvals"] = {
        "approved": bool(synthetic is False and config.get("approved") is True),
        "benchmarks_locked": False,
        "auto_launch_full_matrix": False,
    }
    methods = base.get("methods") or {}
    if method == "gip_sc" and isinstance(assets.get("gip_encoder"), dict):
        cfg_method.setdefault("encoder", {}).update(copy.deepcopy(assets["gip_encoder"]))
    if method == "superfiltering" and isinstance(assets.get("superfiltering_scorer"), dict):
        cfg_method.setdefault("scorer", {}).update(copy.deepcopy(assets["superfiltering_scorer"]))
    if method == "uds":
        uds_proto = _uds_protocol(config, dataset_contract, dataset_epochs)
        pool_rec = pool_record or dataset_contract["pools"][0]
        from self_curate.baselines.uds.budget import resolve_budget
        fixed_reference = pool_rec["quota"].get("reference_N") is not None
        budget_info = resolve_budget(int(pool_rec["denominator"]["N"]),
                                     rate=None if fixed_reference else uds_proto["selection_rate"],
                                     global_k=pool_rec["quota"]["K"])
        cfg_method.update({
            "max_seq_length": int(config["training"]["max_length"]),
            "candidate_batch": int(uds_proto["candidate_batch"]),
            "selected_per_microbatch": int(uds_proto["selected_per_microbatch"]),
            "selection_rate": None if fixed_reference else uds_proto["selection_rate"],
            "global_k": int(budget_info["K"]),
            "global_k_policy": "floor_n_times_rate",
            "passes": int(dataset_epochs),
            "global_selected_count_gate": True,
            "require_complete_candidate_coverage": True,
            "stop_protocol": "explicit_global_selected_count_budget_per_pass",
            "token_budget_gate": False,
            "token_accounting": "recorded_not_gating; selected count is the gate",
            "max_logits_bytes": uds_proto.get("max_logits_bytes"),
            "candidate_chunk_rows": uds_proto.get("candidate_chunk_rows"),
            "epochs": dataset_epochs,
            "adaptation_note": "engineering global selected-count budget relative to upstream UDS",
        })
    if method == "superfiltering":
        # Preserve the formal template definition and expose its coverage scope.
        cfg_method.setdefault("coverage_report_required", True)
        cfg_method.setdefault("direct_span_policy", cfg_method.get("direct_span_policy"))
        cfg_method.setdefault("prompt_template", cfg_method.get("prompt_template"))
    methods[method] = cfg_method
    methods["enabled"] = ["base", method] if method != "uds" else ["base", "uds"]
    base["methods"] = methods
    # Validate the generated config with the existing baseline config loader.
    from self_curate.baselines.config import validate as validate_baseline
    try:
        validate_baseline(base)
    except Exception:
        # For external/unresolved method dependencies the validation still must
        # hold structurally; keep the same formal config without hiding errors.
        raise
    return base


def _dataset_scoped_selection_extra(config, template_methods, assets, method):
    """Producer identity for dataset-scoped selections.

    Superfiltering and GIP+SC are shared across target models only when the
    same frozen pool, scorer/vector identity, template and rule are used.  The
    identity enters the selection key so a config change cannot silently hit a
    stale shared cache.
    """
    if method not in ("superfiltering", "gip_sc"):
        return None
    method_cfg = copy.deepcopy((template_methods or {}).get(method) or {})
    selection_assets = config.get("selection_assets") or {}
    if isinstance(selection_assets.get(method), dict):
        # Explicit site/selection asset values override template placeholders,
        # but template nulls must not erase concrete configured values.
        merged = copy.deepcopy(method_cfg)
        for _k, _v in copy.deepcopy(selection_assets[method]).items():
            if isinstance(_v, dict) and isinstance(merged.get(_k), dict):
                merged[_k] = {**merged[_k], **{kk: vv for kk, vv in _v.items() if vv is not None}}
            elif _v is not None:
                merged[_k] = _v
        method_cfg = merged
    if method == "gip_sc":
        if isinstance(assets.get("gip_encoder"), dict):
            method_cfg.setdefault("encoder", {}).update(copy.deepcopy(assets["gip_encoder"]))
        encoder = method_cfg.get("encoder") or {}
        return {
            "producer_identity": {
                "kind": "gip_sc",
                "encoder": {k: encoder.get(k) for k in (
                    "model_id", "revision", "model_type", "hidden_size",
                    "max_position_embeddings", "vocab_size", "weights_sha256",
                    "tokenizer_sha256", "config_sha256", "tree_sha256")},
                "algorithm": method_cfg.get("algorithm"),
                "lambda": method_cfg.get("lambda", 1.0),
                "tie_break": method_cfg.get("tie_break"),
                "numeric_policy": method_cfg.get("numeric_policy"),
                "input_view": method_cfg.get("input_view"),
                "pooling": method_cfg.get("pooling"),
                "max_length": method_cfg.get("max_length"),
            }
        }
    if isinstance(assets.get("superfiltering_scorer"), dict):
        method_cfg.setdefault("scorer", {}).update(copy.deepcopy(assets["superfiltering_scorer"]))
    scorer = method_cfg.get("scorer") or {}
    return {
        "producer_identity": {
            "kind": "superfiltering",
            "scorer": {k: scorer.get(k) for k in (
                "kind", "model_id", "revision", "revision_source",
                "max_length", "context_limit", "over_length_policy",
                "dtype", "local_files_only")},
            "ifd_threshold": method_cfg.get("ifd_threshold", 1.0),
            "prompt_template": method_cfg.get("prompt_template", "pool_user"),
            "direct_span_policy": method_cfg.get("direct_span_policy", "full_answer"),
            "max_token_count_delta": int(method_cfg.get("max_token_count_delta", 1)),
            "max_proxy_length": method_cfg.get("max_proxy_length"),
        }
    }


def _selection_key(method, dataset, pool_hash, model, lr, quota, *, extra=None):
    scope = SELECTION_SCOPES[method]
    if scope == "dataset":
        parts = {"method": method, "dataset": dataset, "pool_hash": pool_hash,
                 "K": quota["K"]}
    elif scope == "model":
        parts = {"method": method, "dataset": dataset, "pool_hash": pool_hash,
                 "model": model, "K": quota["K"]}
    elif scope == "model_lr":
        parts = {"method": method, "dataset": dataset, "pool_hash": pool_hash,
                 "model": model, "learning_rate": lr, "K": quota["K"]}
    else:
        parts = {"method": method, "dataset": dataset, "pool_hash": pool_hash,
                 "model": model, "learning_rate": lr, "K": quota["K"],
                 "online_job": True}
    if extra:
        parts.update(copy.deepcopy(extra))
    return digest(parts), scope, parts


def _job_id(*, dataset, model, method, lr, variant=None):
    rate = ("%g" % float(lr)).replace(".", "p").replace("-", "m")
    parts = [dataset, model, method if variant is None else ("ablation-" + variant),
             "lr" + rate]
    return "-".join(_safe_name(p) for p in parts)


def _rate_key(rate):
    return ("%g" % float(rate)).replace(".", "p").replace("-", "m")


def _safe_name(value):
    text = str(value)
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in text)


def _branch_identity(plan, job):
    return digest({
        "schema": "ordinary-exp002-formal-branch-v1",
        "plan_hash": plan["plan_hash"],
        "job_id": job["job_id"],
        "job": job,
        "synthetic": bool(plan.get("synthetic")),
    })


def framework_job_identity(job):
    """Path-independent job identity used to detect duplicate framework V3 work.

    Two jobs with the same identity (model/dataset/pool/quota/seed/epochs/
    training recipe/protocol/variant) may share one executed result regardless
    of which config/plan root produced the job entry.  Output paths, bundle
    roots and plan hashes are deliberately excluded from this identity.
    """
    fields = (
        "kind", "method", "variant", "family", "scope", "model", "dataset",
        "domain", "pool_sha256", "pool_final_ids_sha256", "pool_final_content_hash",
        "legal_pool_fingerprint", "selection_fraction", "quota", "learning_rate",
        "epochs", "round_epochs", "rounds", "round_quotas", "rounds_nonempty",
        "unique_ids_total", "benchmarks", "training", "protocol", "inner_mode",
        "trace_enabled", "max_inner_attempts", "fixed_program", "selection_rule",
        "nice_rollouts", "dev_per_skill", "acceptance", "resume_scope",
        "outer_optimizer_policy", "warmup_policy", "tail_batch_policy",
        "exposure_policy", "ablation_profile", "ablation_variant",
    )
    payload = {k: job.get(k) for k in fields if k in job}
    # Normalize list-like benchmark order only when explicitly a list (order is
    # part of frozen protocol, so keep it intact).
    payload["schema"] = "ordinary-exp002-framework-job-identity-v1"
    return digest(payload)


def apply_framework_v3_reuse(target_plan, source_plan, *, receipts=None):
    """Mark matching target V3 jobs as reuse of source V3 jobs (no duplicate launch).

    Only full ablation rows are deduplicated.  Identity equality is required;
    absence of a source match leaves the target untouched.  Receipts are
    optional and verified by path/hash when supplied.
    """
    receipts = receipts or []
    source_jobs = [j for j in source_plan.get("jobs") or []
                   if j.get("kind") == "ablation"]
    by_identity = {}
    for job in source_jobs:
        ident = job.get("framework_identity") or framework_job_identity(job)
        by_identity.setdefault(ident, []).append(job)
    marked = []
    for job in target_plan.get("jobs") or []:
        if job.get("kind") != "ablation" or job.get("variant") != "v3":
            continue
        ident = job.get("framework_identity") or framework_job_identity(job)
        candidates = [src for src in by_identity.get(ident, [])
                      if not (src.get("model") == job.get("model")
                              and src.get("dataset") == job.get("dataset")
                              and Path(src.get("run_dir", "")).resolve() ==
                              Path(job.get("run_dir", "")).resolve()
                              and src.get("plan_hash") == target_plan.get("plan_hash"))]
        if not candidates:
            continue
        src = candidates[0]
        receipt_info = None
        for rec in receipts:
            if rec.get("framework_identity") != ident:
                continue
            path = rec.get("receipt") or rec.get("path")
            if not path or not Path(path).is_file():
                raise FormalError("V3 reuse receipt is missing or invalid", path=path)
            body = read(path)
            if "sha256" in rec and sha(path) != rec["sha256"]:
                raise FormalError("V3 reuse receipt checksum differs", path=path)
            if body.get("complete") is not True:
                raise FormalError("V3 reuse receipt is not complete", path=path)
            if body.get("framework_identity") not in (None, ident):
                raise FormalError("V3 reuse receipt identity differs", path=path)
            receipt_info = {"path": str(Path(path).resolve()), "sha256": sha(path),
                            "complete": True}
            break
        job["framework_identity"] = ident
        job["reuse_of_job_id"] = src.get("job_id")
        job["reuse_source_model"] = src.get("model")
        job["reuse_source_dataset"] = src.get("dataset")
        job["reuse_source_run_dir"] = src.get("run_dir")
        job["reuse_source_identity"] = ident
        job["reuse_verified"] = bool(receipt_info)
        job["blockers"] = []
        job["status"] = "reuse_prepared_identity_match"
        if receipt_info:
            job["reuse_receipt"] = receipt_info
            job["reuse_status"] = "reuse_verified_identity_match_no_launch"
        else:
            job["reuse_status"] = "identity_match_pending_source_completion_no_duplicate_launch"
        marked.append({"target_job_id": job.get("job_id"),
                       "source_job_id": src.get("job_id"),
                       "framework_identity": ident,
                       "reuse_verified": bool(receipt_info),
                       "status": job["reuse_status"]})
    if marked:
        # Keep plan_hash self-consistent after marking reuse entries; target
        # identity fields are preserved so source matching remains auditable.
        target_plan["plan_hash"] = digest({k: v for k, v in target_plan.items()
                                           if k != "plan_hash"})
        for row in marked:
            row["target_plan_hash_after_mark"] = target_plan["plan_hash"]
    return {"schema": "exp002-framework-v3-reuse-v1",
            "target_plan_hash": target_plan.get("plan_hash"),
            "source_plan_hash": source_plan.get("plan_hash"),
            "marked": marked,
            "duplicate_launches_removed": len(marked)}


def _method_display_status(job):
    return "blocked" if job.get("blockers") else "prepared"


# --------------------------------------------------------------------------- plan

def _apply_overrides(config, *, datasets=None, selection_fraction=None,
                     subset_epochs=None, models=None, baseline_methods=None,
                     ablation_variants=None, learning_rates=None,
                     dataset_paths=None, synthetic=None, approved=None):
    result = copy.deepcopy(config)
    if synthetic is not None:
        if type(synthetic) is not bool:
            raise FormalError("synthetic override must be boolean")
        result["synthetic"] = synthetic
    if approved is not None:
        if type(approved) is not bool:
            raise FormalError("approved override must be boolean")
        result["approved"] = approved
    if datasets is not None:
        result["datasets"] = copy.deepcopy(datasets)
    if dataset_paths:
        registry = result.setdefault("dataset_registry", {})
        for name, path in dataset_paths.items():
            registry.setdefault(name, {})
            registry[name]["pool"] = str(path)
        if result.get("datasets") is None:
            result["datasets"] = list(dataset_paths)
    if selection_fraction is not None:
        result["selection_fraction"] = copy.deepcopy(selection_fraction)
    if subset_epochs is not None:
        result["subset_epochs"] = subset_epochs
    if models is not None:
        result["models"] = list(models)
    if baseline_methods is not None:
        result["baseline_methods"] = list(baseline_methods)
    if ablation_variants is not None:
        result["ablation_variants"] = list(ablation_variants)
    if learning_rates is not None:
        result["learning_rates"] = list(learning_rates)
    return validate_config(result)


def preview(config_path, *, overrides=None):
    """Unexpanded preview: allowed with null user parameters, no job expansion."""
    config = _apply_overrides(load_config(config_path), **(overrides or {}))
    pending = config_pending(config)
    # Report dataset/model contract gaps without expanding/executing jobs.
    models = []
    for model in config["models"]:
        canonical = normalize_model_name(model, config)
        meta = (config.get("model_registry") or {}).get(canonical, {})
        models.append({
            "model": canonical,
            "requested": model,
            "alias_used": canonical != model,
            "hf": meta.get("hf"),
            "revision": meta.get("revision"),
            "family": meta.get("family"),
            "thinking": meta.get("thinking"),
            "tool_parser": meta.get("tool_parser"),
            "metadata_complete": all(meta.get(k) not in (None, "") for k in
                                     ("hf", "revision", "family", "tool_parser")),
        })
    methods = list(config.get("baseline_methods") or [])
    variants = list(config.get("ablation_variants") or [])
    rates = list(config.get("learning_rates") or [])
    datasets = config.get("datasets")
    expansion_preview = None
    if datasets is not None and config.get("data"):
        expansion_preview = {
            "models": len(models),
            "datasets": len(datasets),
            "baseline_methods": len(methods),
            "ablation_variants": len(variants),
            "learning_rates": len(rates),
            "static_selection_jobs_upper_bound": len(models) * len(datasets) * len(methods) * len(rates),
            "ablation_branches_upper_bound": len(models) * len(datasets) * len(variants) * len(rates),
            "note": "Un-expanded preview only; actual sharing/registry assets are resolved by plan.",
        }
    return {
        "schema": "ordinary-exp002-formal-preview-v1",
        "status": "preview_pending_user_parameters" if pending else "ready_for_plan",
        "config_schema": config["schema"],
        "approved": bool(config.get("approved")),
        "synthetic": bool(config.get("synthetic")),
        "pending": pending,
        "missing": [row["path"] for row in pending],
        "user_parameters": {
            "datasets": datasets,
            "selection_fraction": config.get("selection_fraction"),
            "subset_epochs": config.get("subset_epochs"),
            "learning_rates": rates,
        },
        "models": models,
        "baseline_methods": methods,
        "ablation_variants": variants,
        "unexpanded": expansion_preview,
        "training_diff": training_diff(config),
        "explicit_note": (
            "Null values are unresolved user decisions. A formal plan cannot "
            "inherit IF/Coding/10%/short-test values or a test pool."
        ),
    }


def inventory(config_path, *, bindings_path=None, overrides=None):
    """Local CPU environment/resource inventory; never downloads or calls APIs."""
    config = _apply_overrides(load_config(config_path), **(overrides or {}))
    modules = ["torch", "transformers", "datasets", "accelerate", "tokenizers",
               "safetensors", "huggingface_hub", "numpy", "scipy", "sklearn",
               "vllm", "trl", "peft"]
    env_check = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "modules_present": {m: importlib.util.find_spec(m) is not None for m in modules},
        "executables": {name: shutil.which(name) is not None
                        for name in ("claude", "docker", "nvidia-smi")},
        "env_var_presence_only": {
            name: bool(os.environ.get(name)) for name in
            ("HF_TOKEN", "OPENAI_API_KEY", "OPENAI_BASE_URL",
             "AUTOSELECTION_CONTROLLER_MODEL", "LLM_MODEL", "THINKING_MODEL",
             "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
        },
        "note": "Presence booleans only; never prints or stores credential values.",
    }
    assets = {}
    bindings = read(bindings_path) if bindings_path and Path(bindings_path).is_file() else {}
    if bindings:
        for model in config["models"]:
            canonical = normalize_model_name(model, config)
            canonical_item = (bindings.get("models") or {}).get(canonical) or {}
            alias_item = ((bindings.get("models") or {}).get(model) or {}
                          if model != canonical else {})
            item = canonical_item or alias_item
            path = item.get("path")
            meta = (config["model_registry"] or {}).get(canonical) or {}
            assets.setdefault("models", {})[canonical] = {
                "requested": model,
                "alias_used": model != canonical,
                "registered": bool(item),
                "alias_only_binding": bool(alias_item and not canonical_item),
                "alias_identity_conflict": bool(
                    canonical_item and alias_item and any(
                        canonical_item.get(k) != alias_item.get(k)
                        for k in ("path", "model_hash", "repo", "revision")
                        if canonical_item.get(k) is not None or alias_item.get(k) is not None)),
                "path_exists": bool(path and Path(path).is_dir()),
                "repo_matches": item.get("repo") == meta.get("hf"),
                "revision_matches": item.get("revision") == meta.get("revision"),
                "model_hash_present": bool(item.get("model_hash")),
            }
            if assets["models"][canonical]["alias_identity_conflict"]:
                assets["models"][canonical]["status"] = "alias_weight_identity_conflict"
        for benchmark, item in (bindings.get("benchmarks") or {}).items():
            assets.setdefault("benchmarks", {})[benchmark] = {
                "path_exists": bool(item.get("path") and Path(item["path"]).is_file()),
                "sha_present": bool(item.get("sha256")),
            }
        assets["asset_seal_hash_present"] = bool(bindings.get("asset_seal_hash"))
        assets["server_smoke_passed"] = bool(bindings.get("server_smoke_passed"))
    registry = config.get("dataset_registry") or {}
    assets["dataset_registry"] = {}
    for name, spec in registry.items():
        pool = (spec or {}).get("pool")
        assets["dataset_registry"][name] = {
            "pool_configured": bool(pool),
            "pool_exists": bool(pool and Path(pool).is_dir() and (Path(pool) / "pool.jsonl").is_file()),
            "manifest_exists": bool(pool and (Path(pool) / "manifest.json").is_file()),
            "metadata_fields_present": sorted(k for k in RESERVED_DATASET_FIELDS
                                             if (spec or {}).get(k) not in (None, "", [], {})),
        }
    pending = config_pending(config)
    # Static readiness summary is based on config only; venue assets are separate.
    readiness = {
        "ready_without_external_assets": ["length", "uds", "v0", "v1",
                                          "base (initial reference)", "ours (v3 reference)"],
        "needs_method_assets": {
            "superfiltering": ["gpt2 proxy path/revision", "coverage report"],
            "less": ["shared warmup checkpoints/optimizer state", "gradient features"],
            "nice": ["shared warmup checkpoints/optimizer state", "rollout/reward executor",
                     "gradient features"],
            "gip_sc": ["frozen ModernBERT-base revision/weights/tokenizer/config/tree SHA"],
            "autoselection_k": ["upstream lock", "controller API capability/key env",
                                "candidate SFT broker/dev evaluator", "SAE/MONA if operator requires"],
            "claude_code_fixed_pool": ["verified CLI version", "ANTHROPIC_API_KEY env",
                                       "full-pool block/merge/resume evidence"],
            "v3_no_trace/v3": ["site scoring Adam asset bound to model/coordinates"],
        },
    }
    report = {
        "schema": "ordinary-exp002-formal-inventory-v1",
        "status": "inventory_only_not_ready_for_formal" if pending else "inventory_complete",
        "config_schema": config["schema"],
        "synthetic": bool(config.get("synthetic")),
        "pending": pending,
        "environment": env_check,
        "assets": assets,
        "external_services": config.get("external_services"),
        "readiness": readiness,
        "note": "Local CPU inventory only; no downloads, API calls, GPU/container starts or secret writes.",
    }
    return report


def build_plan(config_path, output, *, datasets=None, selection_fraction=None,
               subset_epochs=None, models=None, baseline_methods=None,
               ablation_variants=None, learning_rates=None,
               dataset_paths=None, synthetic=None, approved=None,
               assets=None, reuse_receipts=None, expand_ablation=True):
    """Build a frozen formal plan or synthetic test plan; reject unresolved fields."""
    raw = load_config(config_path)
    config = _apply_overrides(
        raw, datasets=datasets, selection_fraction=selection_fraction,
        subset_epochs=subset_epochs, models=models,
        baseline_methods=baseline_methods,
        ablation_variants=ablation_variants, learning_rates=learning_rates,
        dataset_paths=dataset_paths, synthetic=synthetic, approved=approved,
    )
    if config.get("synthetic") and config.get("approved"):
        raise FormalError("Synthetic plan cannot be approved as formal execution")
    pending = []
    if config.get("datasets") is None:
        pending.append({"path": "datasets", "reason": "null/ unresolved user parameter"})
        if config.get("selection_fraction") is None:
            pending.append({"path": "selection_fraction",
                            "reason": "null/ unresolved user parameter"})
    if config.get("subset_epochs") is None and not _all_dataset_epochs_explicit(config):
        pending.append({"path": "subset_epochs", "reason": "null/ unresolved user parameter"})
    entries = None
    if config.get("datasets") is not None:
        entries = _dataset_entries(config, dataset_paths=dataset_paths)
        if config.get("selection_fraction") is None and any(
                entry.get("selection_fraction") is None for entry in entries):
            pending.append({"path": "selection_fraction",
                            "reason": "null/ unresolved user parameter"})
    if pending:
        raise FormalError("Formal plan blocked by unresolved fields: " +
                          ", ".join(row["path"] for row in pending), pending=pending)
    model_names = []
    model_normalization = []
    for requested in config["models"]:
        canonical = normalize_model_name(requested, config)
        meta = (config.get("model_registry") or {}).get(canonical) or {}
        model_normalization.append({
            "requested": requested,
            "canonical": canonical,
            "alias_used": requested != canonical,
            "hf": meta.get("hf"),
            "revision": meta.get("revision"),
            "family": meta.get("family"),
            "tool_parser": meta.get("tool_parser"),
            "weight_identity_note": (
                "Alias normalized at boundary; server bindings must match canonical repo/revision/model_hash."
                if requested != canonical else
                "Canonical model identity; server bindings must match repo/revision/model_hash."),
        })
        if canonical not in model_names:
            model_names.append(canonical)
    baseline = list(config.get("baseline_methods") or [])
    variants = list(config.get("ablation_variants") or [])
    rates = [float(r) for r in config["learning_rates"]]
    if not baseline and not variants:
        raise FormalError("Formal plan has no selected methods or ablation variants")
    if baseline and not variants:
        entries = _dataset_entries(config, dataset_paths=dataset_paths)
    elif entries is None:
        entries = _dataset_entries(config, dataset_paths=dataset_paths)
    assets = copy.deepcopy(assets or {})
    references = config.get("references") or {}
    template_path = PROJECT / references.get("baseline_template",
                                             "configs/baselines/exp-baselines.json")
    template = read(template_path) if template_path.is_file() else {}
    template_methods = template.get("methods") or {}
    output = Path(output)
    if output.exists():
        if (output / "plan.json").exists():
            raise FormalError("Plan output already exists; use a new frozen output root")
        raise FormalError("Plan output exists and is not empty/new: " + str(output))
    output.mkdir(parents=True)
    run_id_value = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_root = output / "runs"
    selection_root = output / "selections"
    baseline_root = output / "baseline-configs"
    ablation_root = output / "ab"
    for folder in (run_root, selection_root, baseline_root, ablation_root):
        folder.mkdir(parents=True, exist_ok=True)
    resources = config.get("resources") or {}
    topology_by_key = topology_options(config)
    default_topology_key = str(resources.get("default_gpu_count", 4))
    default_topology = topology_by_key.get(default_topology_key) or topology_by_key.get("4")

    # Resolve datasets and pool identities first, then materialize the final
    # legal training pool (dev/test/quality/common-training exclusions applied)
    # once as an immutable read-only subpool.  Selectors must see this legal pool,
    # never the original unfiltered pool.
    from self_curate.baselines.integration import make_subpool
    from self_curate.baselines.data import PoolView
    dataset_contracts = []
    for entry in entries:
        contract = resolve_dataset_contract(config, entry, model_names,
                                            selection_fraction_override=None)
        dataset_contracts.append(contract)
    for contract in dataset_contracts:
        for pool in contract["pools"]:
            original = Path(pool["pool"])
            manifest = read(pool["manifest_path"])
            raw_rows = [json.loads(line) for line in
                        Path(pool["pool_jsonl"]).read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            final_ids, _final_rows, _den = _final_pool_ids(
                raw_rows, [row["id"] for row in raw_rows], manifest, {})
            legal_short = digest({"dataset": contract["name"],
                                  "pool": pool["pool_sha256"],
                                  "ids": final_ids})[:12]
            ids_path = output / "legal-pool-ids" / (legal_short + ".jsonl")
            ids_path.parent.mkdir(parents=True, exist_ok=True)
            ids_path.write_text("".join(json.dumps({"sample_id": item}) + "\n"
                                        for item in final_ids), encoding="utf-8")
            legal_dir = output / "legal-pools" / legal_short
            if legal_dir.exists():
                raise FormalError("Legal pool already exists: " + str(legal_dir))
            make_subpool(original, ids_path, legal_dir)
            legal_view = PoolView.load(legal_dir)
            if len(legal_view) != len(final_ids):
                raise FormalError("Legal subpool row count differs from denominator",
                                  pool=str(original))
            legal_manifest = read(legal_dir / "manifest.json")
            pool.update({
                "source_pool": str(original.resolve()),
                "source_pool_sha256": pool["pool_sha256"],
                "legal_pool": str(legal_dir.resolve()),
                "legal_pool_sha256": legal_manifest.get("pool_sha256"),
                "legal_pool_fingerprint": legal_view.fingerprint(),
                "legal_pool_count": len(legal_view),
                "legal_ids_sha256": digest(final_ids),
                "legal_content_hash": pool["denominator"]["final_content_hash"],
                "legal_order_sha256": pool["denominator"]["final_ids_sha256"],
            })

    # Build initial jobs deduped by model+benchmark+protocol.
    protocol_hash = digest({
        "benchmarks": config.get("benchmarks"),
        "sampling_metrics": config.get("sampling_metrics"),
        "evaluation": (config.get("evaluation_protocol_ref") or {}).get("evaluation"),
    })
    initial_jobs = {}
    initial_by_model_benchmark = {}
    reuse_initial = (reuse_receipts or {}).get("initial") if isinstance(reuse_receipts, dict) else (config.get("reuse_receipts") or {}).get("initial")
    initial_reuse_checked = {}
    for row in (reuse_initial or []):
        if not isinstance(row, dict) and not isinstance(row, str):
            continue
        if isinstance(row, str):
            continue
        try:
            row_model = normalize_model_name(str(row.get("model") or ""), config)
        except FormalError:
            row_model = row.get("model")
        benchmark = row.get("benchmark")
        if not row_model or not benchmark:
            continue
        contract = next((c for c in dataset_contracts if benchmark in c["benchmarks"]), None)
        if contract is None:
            initial_reuse_checked[(row_model, benchmark)] = {
                "status": "non_comparable", "verified_reusable": False,
                "problems": ["benchmark_not_in_formal_contract"]}
            continue
        checked = verify_experiment_one_receipt(
            config, contract, row_model, "initial",
            row.get("receipt") if row.get("receipt") else row,
            protocol_hash=protocol_hash)
        initial_reuse_checked[(row_model, benchmark)] = checked
    for contract in dataset_contracts:
        for model in model_names:
            if model not in contract["model_pools"]:
                continue
            for benchmark in contract["benchmarks"]:
                key = model + "/" + benchmark
                if key not in initial_by_model_benchmark:
                    reuse = initial_reuse_checked.get((model, benchmark))
                    reuse_ok = bool(reuse and reuse.get("verified_reusable") is True)
                    reuse_path = reuse.get("path") if isinstance(reuse, dict) else None
                    reuse_hash = (sha(reuse_path) if isinstance(reuse_path, str)
                                  and Path(reuse_path).is_file() else None)
                    iid = "initial-" + _safe_name(model) + "-" + _safe_name(benchmark) + "-" + protocol_hash[:8]
                    initial_jobs[iid] = {
                        "job_id": iid, "model": model, "benchmark": benchmark,
                        "domain": contract["domain"],
                        "protocol_hash": protocol_hash,
                        "datasets": [contract["name"]],
                        "reuse_receipt": reuse_path,
                        "reuse_receipt_hash": reuse_hash,
                        "reuse_status": reuse.get("status") if isinstance(reuse, dict) else "missing",
                        "reuse_problems": reuse.get("problems", []) if isinstance(reuse, dict) else [],
                        "status": ("reuse_verified" if reuse_ok else
                                   "blocked_reuse_required" if config.get("initial_policy") == "reuse_only"
                                   else "missing_reuse_supplement_scheduled"),
                        "scheduled": not reuse_ok and config.get("initial_policy") != "reuse_only",
                        "synthetic": bool(config.get("synthetic")),
                        "run_dir": str((run_root / "initial" / _safe_name(model) / _safe_name(benchmark)).resolve()),
                        "note": ("Existing experiment-one Initial receipt verified; no rerun."
                                 if reuse_ok else
                                 "Initial reuse required; no new evaluation authorized."
                                 if config.get("initial_policy") == "reuse_only" else
                                 "No matching experiment-one Initial receipt; schedule only this missing supplement."),
                    }
                    initial_by_model_benchmark[key] = iid
                else:
                    initial_jobs[initial_by_model_benchmark[key]]["datasets"].append(contract["name"])

    all_jobs = []
    baseline_jobs = []
    ablation_jobs = []
    ablation_shared = {}
    ablation_plans_manifest = []
    selection_records = {}
    method_jobs = {m: [] for m in baseline + variants + ["base", "ours"]}
    for contract in dataset_contracts:
        for pool in contract["pools"]:
            pool_hash = pool["denominator"]["final_content_hash"]
            group_key = digest({"dataset": contract["name"],
                                "pool": pool["pool_sha256"]})[:10]
            shared_root = ablation_root / group_key / "s"
            ablation_by_lr = {}
            if variants:
                from self_curate.experiments.ordinary.exp002_ablation import expand as expand_ablation
                for lr in rates:
                    lr_key = _rate_key(lr) + "-" + digest({"lr": lr})[:4]
                    ablation_plan_root = ablation_root / group_key / lr_key
                    ablation_plan_path = ablation_plan_root / "plan.json"
                    ablation_plan = expand_ablation(
                        models=list(pool["models"]), variants=variants,
                        root=ablation_plan_root, profile="full", seed=int(config["seed"]),
                        epochs=_framework_epochs(config, contract),
                        dataset=contract["name"],
                        framework_epoch_policy=config.get("framework_epoch_policy", "legacy_per_round"),
                        protocol_revision=config.get("protocol_revision"),
                        benchmark_policy=config.get("benchmark_policy", "initial_and_final"))
                    ablation_plans_manifest.append({
                        "path": str(ablation_plan_path.resolve()),
                        "plan_hash": ablation_plan["plan_hash"],
                        "dataset": contract["name"], "pool_hash": pool_hash,
                        "models": list(pool["models"]), "learning_rate": lr,
                        "shared_root": str(shared_root.resolve()),
                        "variants": list(variants),
                    })
                    ablation_by_lr[lr] = (
                        ablation_plan_path,
                        {e["key"]: e for e in ablation_plan["entries"]},
                        lr_key,
                        ablation_plan["plan_hash"],
                    )
            for model in pool["models"]:
                if model not in model_names:
                    continue
                quota = pool["quota"]
                initial_ids = [initial_by_model_benchmark[model + "/" + b]
                               for b in contract["benchmarks"]]
                # Baseline methods.
                for method in baseline:
                    method_cfg = copy.deepcopy(template_methods.get(method) or {})
                    if method == "autoselection_k":
                        try:
                            from self_curate.baselines import api_config as baseline_api_config
                            _svc = baseline_api_config.resolve_service_profile(config)
                            method_cfg.setdefault("controller_model_id", _svc["model_id"])
                            method_cfg.setdefault("controller_base_url", _svc["base_url"])
                        except Exception:
                            pass
                    if method == "uds":
                        _uds_proto = _uds_protocol(config, contract, _contract_epochs(config, contract))
                        method_cfg.update({
                            "max_seq_length": int(config["training"]["max_length"]),
                            "candidate_batch": int(_uds_proto["candidate_batch"]),
                            "selected_per_microbatch": int(_uds_proto["selected_per_microbatch"]),
                            "selection_rate": _uds_proto["selection_rate"],
                            "epochs": _contract_epochs(config, contract),
                        })
                    length_loaded = None
                    if method == "length":
                        length_method_cfg = copy.deepcopy(template_methods.get("length") or {})
                        if isinstance((config.get("selection_assets") or {}).get("length"), dict):
                            length_method_cfg = {
                                **copy.deepcopy(config["selection_assets"]["length"]),
                                **length_method_cfg}
                        length_loaded, _length_error = _resolve_length_asset(
                            config, contract, model, assets, length_method_cfg)
                    for rate in rates:
                        job_id = _job_id(dataset=contract["name"], model=model,
                                         method=method, lr=rate)
                        sel_extra = None
                        if method == "length" and length_loaded is not None:
                            sel_extra = {
                                "length_identity_hash": length_loaded["binding"]["binding_hash"]}
                        elif method in ("superfiltering", "gip_sc"):
                            sel_extra = _dataset_scoped_selection_extra(
                                config, template_methods, assets, method)
                        sel_key, scope, sel_parts = _selection_key(
                            method, contract["name"], pool_hash, model, rate, quota,
                            extra=sel_extra)
                        blockers = _method_blockers(method, config, template_methods,
                                                    model, contract, assets)
                        initial_ids = [initial_by_model_benchmark[model + "/" + b]
                                       for b in contract["benchmarks"]]
                        if method == "uds":
                            uds_epochs = _contract_epochs(config, contract)
                            uds_proto = _uds_protocol(config, contract, uds_epochs)
                            uds_block = copy.deepcopy(template_methods.get("uds") or {})
                            uds_block.update({
                                "max_seq_length": int(config["training"]["max_length"]),
                                "candidate_batch": int(uds_proto["candidate_batch"]),
                                "selected_per_microbatch": int(uds_proto["selected_per_microbatch"]),
                                "selection_rate": (None if pool["quota"].get("reference_N") is not None
                                                   else uds_proto["selection_rate"]),
                                "global_k": int(pool["quota"]["K"]),
                                "passes": int(uds_epochs),
                                "global_selected_count_gate": True,
                                "require_complete_candidate_coverage": True,
                                "stop_protocol": "explicit_global_selected_count_budget_per_pass",
                                "token_budget_gate": False,
                                "token_accounting": "recorded_not_gating; selected count is the gate",
                                "max_logits_bytes": uds_proto.get("max_logits_bytes"),
                                "candidate_chunk_rows": uds_proto.get("candidate_chunk_rows"),
                            })
                            topology = copy.deepcopy(default_topology)
                            # UDS uses method-specific selected*batch geometry; global 32 preserved.
                            selected = int(uds_block["selected_per_microbatch"])
                            world = int(topology["world_size"])
                            if 32 % (world * selected):
                                raise FormalError("UDS selected_per_microbatch/world cannot make global 32")
                            topology.update({
                                "gradient_accumulation_steps": 32 // (world * selected),
                                "micro_batch_size": int(uds_block["candidate_batch"]),
                            })
                            training, geometry = normalize_training(
                                config, learning_rate=rate, epochs=uds_epochs,
                                topology=topology, uds=uds_block)
                            from self_curate.baselines.uds.planning import effective_update_batch
                            update = effective_update_batch(
                                int(topology["world_size"]), selected,
                                int(topology["gradient_accumulation_steps"]))
                            from self_curate.baselines.uds.budget import resolve_budget
                            uds_budget_info = resolve_budget(int(pool["denominator"]["N"]),
                                                             rate=uds_block["selection_rate"],
                                                             global_k=pool["quota"]["K"])
                            online_budget = {
                                "candidate_pool_rows": int(pool["denominator"]["N"]),
                                "selection_rate": uds_block["selection_rate"],
                                "selection_reference_count": pool["quota"].get("reference_N"),
                                "global_K": int(uds_budget_info["K"]),
                                "global_K_per_pass": int(uds_budget_info["K"]),
                                "global_K_formula": ("floor(original_pool_N * configured_fraction)"
                                                     if pool["quota"].get("reference_N") is not None
                                                     else "floor(N * selection_rate)"),
                                "global_selected_count_gate": True,
                                "selected_per_microbatch": selected,
                                "candidate_batch": int(uds_block["candidate_batch"]),
                                "effective_update_batch": update,
                                "configured_global_batch_size": 32,
                                "candidate_batch_is_not_update_batch": True,
                                "stop_protocol": "explicit_global_selected_count_budget_per_pass",
                                "stop_reason_required": True,
                                "epochs": uds_epochs,
                                "passes": uds_epochs,
                                "target_selected_exposures": int(uds_budget_info["K"] * uds_epochs),
                                "math_two_pass_policy": "each pass K; unique union measured",
                                "token_budget_gate": False,
                                "token_accounting": "recorded_not_gating; selected count is the gate",
                                "response_token_budget": None,
                                "planned_updates_estimate": int(math.ceil(
                                    pool["denominator"]["N"] * uds_epochs / 32)),
                                "unique_coverage_bound": int(pool["denominator"]["N"]),
                                "require_complete_candidate_coverage": True,
                                "tail_policy": "retain short tail; inert sentinel steps; no extra research sample",
                                "chunked_scoring_equivalence_required": True,
                                "max_logits_bytes": uds_proto.get("max_logits_bytes"),
                                "candidate_chunk_rows": uds_proto.get("candidate_chunk_rows"),
                                "static_exact_k": False,
                                "no_second_sft": True,
                                "adaptation_note": "engineering global selected-count budget relative to upstream UDS; "
                                                   "online utility/diversity/queue semantics unchanged",
                                "cost_scope": "online_branch_incremental_only",
                                "uds_config": {k: v for k, v in uds_block.items()
                                               if k in ("queue_size", "projection_dim1", "projection_dim2",
                                                        "alpha", "selected_per_microbatch", "start_sampling_step",
                                                        "stop_protocol", "token_budget_gate",
                                                        "token_accounting", "candidate_batch",
                                                        "max_seq_length", "selection_rate", "global_k",
                                                        "passes", "global_selected_count_gate",
                                                        "require_complete_candidate_coverage",
                                                        "max_logits_bytes", "candidate_chunk_rows")},
                            }
                            job = {
                                "job_id": job_id, "kind": "uds", "method": "uds",
                                "family": "online", "scope": "online_job",
                                "model": model, "dataset": contract["name"],
                                "domain": contract["domain"],
                                "pool": pool["pool"], "pool_sha256": pool["pool_sha256"],
                                "pool_final_ids_sha256": pool["denominator"]["final_ids_sha256"],
                                "pool_final_content_hash": pool["denominator"]["final_content_hash"],
                                "selection_fraction": contract["selection_fraction"],
                                "quota": quota, "selection_key": sel_key,
                                "selection_scope": scope, "learning_rate": rate,
                                "epochs": _contract_epochs(config, contract),
                                "benchmarks": contract["benchmarks"],
                                "initial_job_ids": initial_ids,
                                "training": training, "geometry": geometry,
                                "online_budget": online_budget,
                                "blockers": blockers,
                                "status": "blocked" if blockers else "prepared",
                                "synthetic": bool(config.get("synthetic")),
                                "run_dir": str((run_root / _safe_name(contract["name"]) /
                                                job_id).resolve()),
                                "evidence_dir": str((run_root / _safe_name(contract["name"]) /
                                                     job_id / "evidence").resolve()),
                                "selection_artifact": None,
                                "frozen_selection_at_execution": False,
                                "final_benchmark_visible_to_selection": False,
                                "final_training_only_online": True,
                                "exposure_policy": "online_stepwise_no_static_quota",
                                "cost_scope": "online_branch_incremental_only",
                                "init_from_m0": True,
                            }
                        elif method in ("autoselection_k", "claude_code_fixed_pool",
                                        "superfiltering", "gip_sc", "less", "nice", "length"):
                            # Static subset selections are shared across LRs by selection_key.
                            selection_dir = selection_root / sel_key
                            if sel_key not in selection_records:
                                selection_command = {
                                    "baseline": "python -m self_curate.baselines select",
                                    "method": method,
                                    "pool": pool["pool"],
                                    "expected_k": quota["K"],
                                }
                                if method == "length" and length_loaded is not None:
                                    selection_command["length_asset"] = length_loaded["path"]
                                    selection_command["length_binding_hash"] = (
                                        length_loaded["binding"]["binding_hash"])
                                if sel_extra and sel_extra.get("producer_identity"):
                                    selection_command["producer_identity"] = copy.deepcopy(
                                        sel_extra["producer_identity"])
                                if method == "autoselection_k":
                                    selection_command = {
                                        "baseline": "python -m self_curate.baselines run-autoselection",
                                        "method": method,
                                        "pool": pool["pool"],
                                        "expected_k": quota["K"],
                                        "engine": "upstream",
                                        "controller_provider": "opencode_go",
                                        "controller_model_id": method_cfg.get("controller_model_id"),
                                        "controller_base_url": method_cfg.get("controller_base_url"),
                                        "features_manifest": assets.get("autoselection_features_manifest"),
                                        "broker_module": assets.get("broker_module") or
                                        "self_curate.baselines.autoselection.broker_entry",
                                        "max_evaluations": int(method_cfg.get("max_evaluations", 15)),
                                        "n_lhs_seeds": int(method_cfg.get("n_lhs_seeds", 3)),
                                        "stagnation_patience": int(method_cfg.get("stagnation_patience", 4)),
                                    }
                                selection_records[sel_key] = {
                                    "selection_key": sel_key, "method": method,
                                    "scope": scope,
                                    "reuse_parts": sel_parts,
                                    "shared_across_lrs": True,
                                    "model_dependent": scope in ("model", "model_lr"),
                                    "selection_dir": str(selection_dir.resolve()),
                                    "artifact_required": True,
                                    "compiled_once": True,
                                    "quota": quota,
                                    "pool": pool["pool"],
                                    "pool_sha256": pool["pool_sha256"],
                                    "status": "planned_not_run",
                                    "synthetic": bool(config.get("synthetic")),
                                    "command_contract": selection_command,
                                    **({
                                        "length_asset": length_loaded["path"],
                                        "length_identity": copy.deepcopy(length_loaded["binding"]),
                                    } if method == "length" and length_loaded is not None else {}),
                                }
                            training, geometry = normalize_training(
                                config, learning_rate=rate,
                                epochs=_contract_epochs(config, contract),
                                topology=default_topology)
                            job = {
                                "job_id": job_id, "kind": "baseline_static",
                                "method": method,
                                "family": "static" if method not in ("autoselection_k",) else "search",
                                "scope": scope,
                                "model": model, "dataset": contract["name"],
                                "domain": contract["domain"],
                                "pool": pool["pool"], "pool_sha256": pool["pool_sha256"],
                                "pool_final_ids_sha256": pool["denominator"]["final_ids_sha256"],
                                "pool_final_content_hash": pool["denominator"]["final_content_hash"],
                                "selection_fraction": contract["selection_fraction"],
                                "quota": quota, "selection_key": sel_key,
                                "selection_scope": scope,
                                "selection_dir": str(selection_dir.resolve()),
                                "selection_frozen_manifest": True,
                                "selection_reselect_on_lr": False,
                                "selection_shared_with_jobs": [],
                                "learning_rate": rate,
                                "epochs": _contract_epochs(config, contract),
                                "benchmarks": contract["benchmarks"],
                                "initial_job_ids": initial_ids,
                                "training": training, "geometry": geometry,
                                "blockers": blockers,
                                "status": "blocked" if blockers else "prepared",
                                "synthetic": bool(config.get("synthetic")),
                                "run_dir": str((run_root / _safe_name(contract["name"]) /
                                                job_id).resolve()),
                                "evidence_dir": str((run_root / _safe_name(contract["name"]) /
                                                     job_id / "evidence").resolve()),
                                "final_benchmark_visible_to_selection": False,
                                "baseline_config": None,
                                "selection_pipeline": (
                                    "uds" if False else "static_artifact_then_common_full_sft"),
                                "cost_scope": "shared_selection_once_plus_branch_sft",
                                "init_from_m0": True,
                                "gip_training_gate_required": method == "gip_sc",
                                "selection_is_model_independent": scope == "dataset",
                                **({
                                    "length_asset": length_loaded["path"],
                                    "length_identity": copy.deepcopy(length_loaded["binding"]),
                                } if method == "length" and length_loaded is not None else {}),
                            }
                            if method == "superfiltering":
                                job["adaptation_scope"] = {
                                    "ifd_threshold": method_cfg.get("ifd_threshold"),
                                    "prompt_template": method_cfg.get("prompt_template"),
                                    "direct_span_policy": method_cfg.get("direct_span_policy"),
                                    "coverage_report_required": True,
                                }
                            if method in ("less", "nice"):
                                job["method_protocol"] = {
                                    "shared_warmup": True,
                                    "shared_candidate_gradients": True,
                                    "target_gradient_reward_rank_separated": True,
                                    "independent_nice_settings": method == "nice",
                                    "framework_M4_not_used": True,
                                    "reset_to_m0_for_subset_sft": True,
                                }
                            if method == "autoselection_k":
                                method_assets = copy.deepcopy(
                                    (config.get("selection_assets") or {}).get(method) or {})
                                method_assets.update(copy.deepcopy(
                                    (config.get("selection_assets") or {}).get(
                                        "%s:%s:%s" % (method, contract["name"], model)) or {}))
                                method_assets.update(copy.deepcopy(
                                    assets.get("selection_assets", {}).get(method, {})
                                    if isinstance(assets.get("selection_assets"), dict) else {}))
                                features_manifest = (
                                    assets.get("autoselection_features_manifest")
                                    or method_assets.get("features_manifest"))
                                job["features_manifest"] = features_manifest
                                job["broker_module"] = (
                                    assets.get("broker_module")
                                    or method_assets.get("broker_module")
                                    or "self_curate.baselines.autoselection.broker_entry")
                                from self_curate.baselines import api_config as baseline_api_config
                                try:
                                    service = baseline_api_config.resolve_service_profile(config)
                                except Exception:
                                    service = {"model_id": method_cfg.get("controller_model_id"),
                                               "base_url": method_cfg.get("controller_base_url"),
                                               "provider": method_cfg.get("provider"),
                                               "profile_name": None,
                                               "approved_for_use": False}
                                job["autoselection"] = {
                                    "controller_model_id": service.get("model_id") or method_cfg.get("controller_model_id"),
                                    "controller_base_url": service.get("base_url") or method_cfg.get("controller_base_url"),
                                    "controller_provider": service.get("provider") or "unconfigured",
                                    "api_service_profile": service.get("profile_name"),
                                    "api_usage_approved": bool(service.get("approved_for_use")),
                                    "max_evaluations": int(method_cfg.get("max_evaluations", 15)),
                                    "n_lhs_seeds": int(method_cfg.get("n_lhs_seeds", 3)),
                                    "stagnation_patience": int(method_cfg.get("stagnation_patience", 4)),
                                    "k_exploration": 1.5,
                                    "engine": "upstream",
                                    "seed": int(config["seed"]),
                                }
                                job["method_protocol"] = {
                                    "candidate_training_resets_to_same_m0": True,
                                    "publish_actually_evaluated_best_selection": True,
                                    "final_sft_starts_from_m0": True,
                                    "candidate_cost_counted_separately": True,
                                    "no_cross_model_sae_substitution": True,
                                    "search_requires_evaluated_materialization": True,
                                    "sae_mona_status": (
                                        "verified_receipt_present" if isinstance(assets.get("sae_if_required"), dict)
                                        and assets.get("sae_if_required", {}).get("receipt")
                                        else "explicit_reduced_no_sae" if assets.get("sae_if_required") is False
                                        else "blocked_missing_full_sae_mona_assets"),
                                    "formal_controller_authority": (
                                        str(service.get("profile_name")) + ":"
                                        + str(job["autoselection"]["controller_model_id"])),
                                    "api_service_policy_separate_from_algorithm": True,
                                }
                            if method == "claude_code_fixed_pool":
                                job["method_protocol"] = {
                                    "full_pool_interface_required": True,
                                    "exact_k": True,
                                    "block_merge_resume_evidence_required": True,
                                    "single_search_per_dataset": True,
                                    "budget_preflight_required": True,
                                }
                        else:
                            continue
                        # adapted baseline config per dataset/model/method
                        baseline_cfg = _build_baseline_config(
                            config, contract, model, method,
                            contract["selection_fraction"],
                            contract["benchmarks"], bool(config.get("synthetic")),
                            pool_record=pool, assets=assets,
                            selection_dir=job.get("selection_dir"))
                        cfg_path = baseline_root / _safe_name(contract["name"]) / _safe_name(model) / (method + ".json")
                        cfg_path.parent.mkdir(parents=True, exist_ok=True)
                        write(cfg_path, baseline_cfg)
                        job["baseline_config"] = str(cfg_path.resolve())
                        job["baseline_config_hash"] = digest(baseline_cfg)
                        if method == "uds":
                            job["baseline_config"] = None
                        all_jobs.append(job)
                        baseline_jobs.append(job)
                        method_jobs.setdefault(method, []).append(job["job_id"])

                # Four ablations: one common shared package per model/dataset/pool/seed,
                # branches isolated per variant and LR.
                if variants:
                    for lr in rates:
                        ablation_plan_path, entries_by_key, lr_key, ablation_plan_hash = ablation_by_lr[lr]
                        for variant in variants:
                            entry = entries_by_key[model + "-" + variant]
                            job_id = _job_id(dataset=contract["name"], model=model,
                                             method=variant, lr=lr, variant=variant)
                            protocol = entry["protocol"]
                            inner_mode = entry["inner_mode"]
                            search = variant in ("v3_no_trace", "v3")
                            special = []
                            if search and not (assets.get("scoring_adam") or
                                               assets.get("scoring_adam_by_model", {}).get(model)):
                                special.append("scoring_adam_missing_for_search_variant")
                            if search and not assets.get("site_bundle"):
                                special.append("formal_site_bundle_not_prepared")
                            blockers = sorted(set(_model_metadata_blockers(model, config) + special))
                            # fixed variants need only shared/bundle assets, not scoring Adam.
                            topology = copy.deepcopy(default_topology)
                            # New formal protocols use the same domain epochs as
                            # baseline SFT. Historical lab smoke keeps its frozen policy.
                            ablation_epochs = _framework_epochs(config, contract)
                            training, geometry = normalize_training(
                                config, learning_rate=lr,
                                epochs=ablation_epochs,
                                topology=topology, method=variant)
                            if search:
                                # search inner candidate SFT may use subset_epochs? outer round
                                # uses explicit round epochs in protocol.
                                pass
                            shared_key = _safe_name(contract["name"]) + "|" + _safe_name(pool["pool"]) \
                                + "|" + _safe_name(model) + "|full|" + str(config["seed"]) \
                                + "|K=" + str(quota["K"])
                            if shared_key not in ablation_shared:
                                ablation_shared[shared_key] = {
                                    "shared_key": shared_key,
                                    "model": model, "family": entry.get("family") or
                                    (config["model_registry"].get(model) or {}).get("family"),
                                    "profile": "full", "dataset": contract["name"],
                                    "pool": pool["pool"],
                                    "pool_sha256": pool["pool_sha256"],
                                    "pool_final_ids_sha256": pool["denominator"]["final_ids_sha256"],
                                    "pool_final_content_hash": pool["denominator"]["final_content_hash"],
                                    "seed": int(config["seed"]),
                                    "K": quota["K"], "quotas": quota["quotas"],
                                    "shared_root": str(shared_root.resolve()),
                                    "shared_key_legacy": model + "-full",
                                    "contains": ["M0", "S0", "initial_dev", "Lopt_policy",
                                                 "P0_program", "program_focus"],
                                    "shared_across_lrs": True,
                                    "shared_across_variants": True,
                                    "shared_count": 1,
                                    "used_by_jobs": [],
                                    "status": "planned_not_run",
                                    "synthetic": bool(config.get("synthetic")),
                                    "command_contract": "exp002_ablation shared-init",
                                }
                            ablation_shared[shared_key]["used_by_jobs"].append(job_id)
                            job = {
                                "job_id": job_id, "kind": "ablation",
                                "method": variant, "variant": variant,
                                "family": "ablation", "scope": "variant_lr",
                                "model": model, "dataset": contract["name"],
                                "domain": contract["domain"],
                                "pool": pool["pool"], "pool_sha256": pool["pool_sha256"],
                                "pool_final_ids_sha256": pool["denominator"]["final_ids_sha256"],
                                "pool_final_content_hash": pool["denominator"]["final_content_hash"],
                                "selection_fraction": contract["selection_fraction"],
                                "quota": quota,
                                "learning_rate": lr,
                                "epochs": ablation_epochs,
                                "round_epochs": ablation_epochs,
                                "rounds": 3,
                                "round_quotas": quota["quotas"],
                                "rounds_nonempty": all(q > 0 for q in quota["quotas"]),
                                "unique_ids_total": quota["K"],
                                "benchmarks": contract["benchmarks"],
                                "initial_job_ids": initial_ids,
                                "training": training, "geometry": geometry,
                                "protocol": protocol,
                                "inner_mode": inner_mode,
                                "trace_enabled": bool(entry["trace_enabled"]),
                                "max_inner_attempts": int(entry["max_inner_attempts"]),
                                "fixed_program": bool(entry["fixed_program"]),
                                "selection_rule": entry["selection_rule"],
                                "nice_rollouts": int((config.get("ablation") or {}).get("nice_rollouts", 4)),
                                "dev_per_skill": int((config.get("ablation") or {}).get("dev_per_skill", 20)),
                                "acceptance": (config.get("ablation") or {}).get("acceptance", "accept_completed"),
                                "resume_scope": "round_local_history_only",
                                "outer_optimizer_policy": "fresh_optimizer_and_scheduler_per_outer_round",
                                "warmup_policy": "per_outer_round_ratio_0.03_of_round_max_steps",
                                "tail_batch_policy": "retain_tail_dataloader_drop_last_false",
                                "exposure_policy": "round_quota_new_ids_no_repeat",
                                "ablation_plan": str(ablation_plan_path.resolve()),
                                "ablation_plan_hash": ablation_plan_hash,
                                "ablation_entry_key": entry["key"],
                                "bundles_root": str((output / "bd" / digest(run_id_value)[:8] /
                                                     group_key / lr_key).resolve()),
                                "shared_root": str(shared_root.resolve()),
                                "shared_key": shared_key,
                                "run_dir": entry["run_dir"],
                                "bundle_dir": str((output / "bd" / digest(run_id_value)[:8] /
                                                   group_key / lr_key / entry["key"] / "bundle").resolve()),
                                "bundle_path": str((output / "bd" / digest(run_id_value)[:8] /
                                                    group_key / lr_key / entry["key"] /
                                                    "bundle" / "bundle.json").resolve()),
                                "ablation_output": str((output / "orch" / digest(run_id_value)[:8] /
                                                        group_key / lr_key / job_id).resolve()),
                                "blockers": sorted(set(blockers)),
                                "status": "blocked" if blockers else "prepared",
                                "synthetic": bool(config.get("synthetic")),
                                "final_benchmark_visible_to_selection": False,
                                "baseline_config": None,
                                "cost_scope": "shared_init_once_plus_variant_lr_cost",
                                "method_requirements": {
                                    "fixed_no_inner_eval": not search,
                                    "fixed_no_revision": not search,
                                    "search_requires_scoring_adam": search,
                                    "zero_optimizer_steps_nice": search,
                                    "history_only_current_round": True,
                                },
                            }
                            job["framework_identity"] = framework_job_identity(job)
                            all_jobs.append(job)
                            ablation_jobs.append(job)
                            method_jobs.setdefault(variant, []).append(job_id)

    # Ablation bundle/output paths must be isolated per frozen job identity.
    _abl_bundle_dirs = [j["bundle_dir"] for j in ablation_jobs]
    _abl_bundle_paths = [j["bundle_path"] for j in ablation_jobs]
    _abl_bundle_roots = [(j["bundles_root"], j["ablation_entry_key"]) for j in ablation_jobs]
    _abl_run_dirs = [j["run_dir"] for j in ablation_jobs]
    if (len(set(_abl_bundle_dirs)) != len(ablation_jobs)
            or len(set(_abl_bundle_paths)) != len(ablation_jobs)
            or len(set(_abl_bundle_roots)) != len(ablation_jobs)
            or len(set(_abl_run_dirs)) != len(ablation_jobs)):
        raise FormalError("Ablation branch bundle/output paths are not unique per frozen job")

    # Bind every job to the final legal training pool, keeping the original
    # source pool only as provenance.  This is the pool selectors actually see.
    for contract in dataset_contracts:
        for pool in contract["pools"]:
            for job in [j for j in all_jobs if j.get("source_pool") == pool["pool"] or
                        (j.get("pool") == pool["pool"])]:
                job["source_pool"] = pool["pool"]
                job["source_pool_sha256"] = pool["pool_sha256"]
                job["pool"] = pool["legal_pool"]
                job["pool_sha256"] = pool.get("legal_pool_sha256") or pool["pool_sha256"]
                job["legal_pool_fingerprint"] = pool["legal_pool_fingerprint"]
                job["pool_final_ids_sha256"] = pool["denominator"]["final_ids_sha256"]
                job["pool_final_content_hash"] = pool["denominator"]["final_content_hash"]
    for sel in selection_records.values():
        pool_match = next((p for c in dataset_contracts for p in c["pools"]
                           if p.get("legal_pool") and
                           (p["pool"] == sel.get("source_pool") or
                            p["pool"] == sel.get("pool"))), None)
        if pool_match:
            sel["source_pool"] = pool_match["pool"]
            sel["pool"] = pool_match["legal_pool"]
            sel["legal_pool_fingerprint"] = pool_match["legal_pool_fingerprint"]
            sel["command_contract"]["pool"] = pool_match["legal_pool"]
    # link selection shared jobs and method references.
    selection_jobs = {}
    for job in all_jobs:
        if job["kind"] == "baseline_static":
            selection_jobs.setdefault(job["selection_key"], []).append(job["job_id"])
    for job in all_jobs:
        if job["kind"] == "baseline_static":
            job["selection_shared_with_jobs"] = sorted(selection_jobs[job["selection_key"]])
    for sel in selection_records.values():
        sel["jobs"] = sorted(selection_jobs.get(sel["selection_key"], []))
        sel["job_count"] = len(sel["jobs"])
        sel["reselect_for_other_lr"] = False
        sel["shared_cost_counted_once"] = True

    # Ours and base are references only; never duplicate jobs.
    ours_reference = (config.get("ablation") or {}).get("ours_reference", "v3")
    references_out = {
        "base": {
            "method": "base", "reference": "initial",
            "initial_job_ids": sorted(initial_jobs),
            "note": "Base is M0 Initial evaluation; no duplicate Initial training job.",
        },
        "ours": {
            "method": "ours", "reference": ours_reference,
            "job_ids": method_jobs.get(ours_reference, []),
            "note": "Ours is the full V3 branch; no fifth Ours job or duplicate branch.",
        },
    }
    # Full / Random / experiment-one reuse references, never auto-run.
    reuse_cfg = reuse_receipts if reuse_receipts is not None else (config.get("reuse_receipts") or {})
    reference_results = []
    for contract in dataset_contracts:
        for model in contract["model_pools"]:
            if model not in model_names:
                continue
            for kind in ("initial", "full", "random"):
                supplied = (reuse_cfg.get(kind) if isinstance(reuse_cfg, dict) else None) or []
                matches = []
                for item in supplied:
                    if isinstance(item, dict):
                        item_dataset = item.get("dataset")
                        if item_dataset not in (None, contract["name"]):
                            continue
                        try:
                            item_model = normalize_model_name(
                                str(item.get("model") or ""), config) \
                                if item.get("model") else model
                        except FormalError:
                            item_model = item.get("model")
                        if item_model != model:
                            continue
                        if kind == "initial" and item.get("benchmark"):
                            # Initial receipts are represented in initial_jobs;
                            # record a verified reference row per matching one.
                            bench = item.get("benchmark")
                            checked = initial_reuse_checked.get((model, bench))
                            if checked is None:
                                checked = verify_experiment_one_receipt(
                                    config, contract, model, kind,
                                    item.get("receipt") or item,
                                    protocol_hash=protocol_hash)
                            matches.append(checked)
                        else:
                            matches.append(verify_experiment_one_receipt(
                                config, contract, model, kind,
                                item.get("receipt") or item, protocol_hash=protocol_hash))
                    elif kind != "initial":
                        matches.append(verify_experiment_one_receipt(
                            config, contract, model, kind, item,
                            protocol_hash=protocol_hash))
                for checked in matches:
                    row = {
                        "kind": kind + "_reference",
                        "dataset": contract["name"], "model": model,
                        "status": checked["status"],
                        "verified_reusable": checked["verified_reusable"],
                        "problems": checked.get("problems", []),
                        "path": checked.get("path"),
                    }
                    if kind == "full" and checked["status"] == "reuse_verified":
                        row["note"] = "full-pool reference; marked full in results table, never rerun"
                    reference_results.append(row)
                if not matches:
                    if kind in ("initial", "full"):
                        reference_results.append({
                            "kind": kind + "_reference", "dataset": contract["name"],
                            "model": model, "status": "missing",
                            "verified_reusable": False,
                            "note": ("Initial receipt missing; initial_jobs schedules only missing supplement."
                                     if kind == "initial" else
                                     "Full-pool reference is not auto-run; attach/verify experiment-one full receipt."),
                            "supplement_optional": kind == "initial",
                        })
                    elif kind == "random":
                        pool_quota = contract["pools"][0]["quota"]
                        reference_results.append({
                            "kind": "random_reference", "dataset": contract["name"],
                            "model": model, "status": "missing",
                            "verified_reusable": False,
                            "reason": "no verified equal-budget experiment-one Random receipt; not auto-run",
                            "supplement_optional": True,
                            "supplement_plan": {
                                "model": model, "dataset": contract["name"],
                                "selection_fraction": contract["selection_fraction"],
                                "K": pool_quota["K"], "subset_epochs": _contract_epochs(config, contract),
                                "learning_rates": rates,
                                "scheduling": "manual approval only; never launched by formal plan",
                            },
                        })
                elif kind == "random" and all(m.get("status") == "non_comparable" for m in matches):
                    reference_results[-1]["reason"] = "non_equal_budget_or_non_comparable_random_receipt"
                    reference_results[-1]["supplement_optional"] = True
                    reference_results[-1]["supplement_plan"] = {
                        "model": model, "dataset": contract["name"],
                        "selection_fraction": contract["selection_fraction"],
                        "K": contract["pools"][0]["quota"]["K"],
                        "subset_epochs": _contract_epochs(config, contract),
                        "learning_rates": rates,
                        "scheduling": "manual approval only; never launched by formal plan",
                    }

    # Results table skeleton (all missing values explicit; statuses distinguish).
    result_rows = []
    all_method_names = (["base"] + baseline
                        + variants + (["ours"] if variants else [])
                        + ["full", "random_static"])
    for contract in dataset_contracts:
        for model in model_names:
            if model not in contract["model_pools"]:
                continue
            for method in all_method_names:
                for rate in rates:
                    matching = [j for j in all_jobs
                                if j["dataset"] == contract["name"] and j["model"] == model
                                and j["method"] == method and abs(j["learning_rate"] - rate) < 1e-15]
                    if method == "ours":
                        matching = [j for j in all_jobs
                                    if j["dataset"] == contract["name"] and j["model"] == model
                                    and j["method"] == ours_reference and abs(j["learning_rate"] - rate) < 1e-15]
                    if method in ("full", "random_static"):
                        kind_key = "full_reference" if method == "full" else "random_reference"
                        ref = next((r for r in reference_results
                                    if r.get("kind") == kind_key
                                    and r.get("dataset") == contract["name"]
                                    and r.get("model") == model), None)
                        ref_status = (ref or {}).get("status", "missing")
                        evidence = (ref or {}).get("path")
                        if ref_status == "reuse_verified":
                            status = "reuse_verified"
                        elif ref_status in ("missing",):
                            status = "missing"
                        elif ref_status == "non_comparable":
                            status = "missing" if method == "random_static" else "non_comparable"
                        else:
                            status = "missing"
                        blockers = [] if ref_status in ("reuse_verified", "missing") else (
                            (ref or {}).get("problems") or [])
                        job_id = None
                        benchmarks = {b: {"initial": "missing", "final": "missing", "delta": "missing"}
                                      for b in contract["benchmarks"]}
                        result_rows.append({
                            "model": model, "dataset": contract["name"],
                            "domain": contract["domain"],
                            "selection_fraction": (contract["selection_fraction"]["value"]
                                                   if method == "random_static" else "1.0"),
                            "method": method, "learning_rate": rate,
                            "benchmarks": benchmarks,
                            "cost": {"status": "not_run", "wall_seconds": "missing",
                                     "gpu_hours": "missing", "api_usage": "missing",
                                     "shared_cost": "missing", "incremental_cost": "missing",
                                     "total_cost": "missing"},
                            "status": status, "execution_status": "not_run",
                            "synthetic": bool(config.get("synthetic")),
                            "evidence_path": evidence, "job_id": job_id,
                            "blockers": blockers,
                            "reference_alias": ("full_pool_reference" if method == "full"
                                                else "random_equal_budget_reference"),
                            "full_reference": method == "full",
                            "reference_reason": (ref or {}).get("reason") or
                                                (ref or {}).get("note") or "receipt not attached",
                        })
                        continue
                    if method == "base":
                        evidence = None
                        status = "prepared_not_run" if not config.get("synthetic") else "prepared_synthetic"
                        blockers = []
                        job_id = None
                    elif matching:
                        job = matching[0]
                        evidence = job["run_dir"]
                        job_id = job["job_id"]
                        blockers = list(job.get("blockers") or [])
                        if blockers:
                            status = "blocked"
                        elif config.get("synthetic"):
                            status = "prepared_synthetic"
                        else:
                            status = "prepared_not_run"
                    else:
                        evidence = None
                        job_id = None
                        blockers = ["missing_job_for_method_or_configuration"]
                        status = "blocked"
                    benchmarks = {b: {"initial": "missing", "final": "missing", "delta": "missing"}
                                  for b in contract["benchmarks"]}
                    result_rows.append({
                        "model": model,
                        "dataset": contract["name"],
                        "domain": contract["domain"],
                        "selection_fraction": contract["selection_fraction"]["value"],
                        "method": method,
                        "learning_rate": rate,
                        "benchmarks": benchmarks,
                        "cost": {
                            "status": "not_run",
                            "wall_seconds": "missing",
                            "gpu_hours": "missing",
                            "api_usage": "missing",
                            "shared_cost": "missing",
                            "incremental_cost": "missing",
                            "total_cost": "missing",
                        },
                        "status": status,
                        "execution_status": "not_run",
                        "synthetic": bool(config.get("synthetic")),
                        "evidence_path": evidence,
                        "job_id": job_id,
                        "blockers": blockers,
                        "reference_alias": ("initial" if method == "base"
                                            else "v3" if method == "ours" else None),
                    })

    # Dependency / reuse table.
    dependency_rows = []
    for job in all_jobs:
        dependency_rows.append({
            "job_id": job["job_id"], "kind": job["kind"],
            "method": job["method"], "dataset": job["dataset"],
            "model": job["model"], "learning_rate": job["learning_rate"],
            "selection_key": job.get("selection_key"),
            "selection_shared_with": job.get("selection_shared_with_jobs", []),
            "shared_init_key": job.get("shared_key"),
            "dependencies": sorted({
                "dataset_pool:" + job["dataset"],
                "model:" + job["model"],
                "initial_gate:" + ",".join(job.get("initial_job_ids") or []),
                *([] if job["kind"] == "ablation" else
                  ["selection:" + str(job.get("selection_key"))]),
                *(["shared_init:" + str(job.get("shared_key"))] if job["kind"] == "ablation" else []),
                *(["scoring_adam:" + job["model"]] if job["kind"] == "ablation"
                  and job["variant"] in ("v3", "v3_no_trace") else []),
            }),
            "blockers": list(job.get("blockers") or []),
            "status": job["status"],
        })

    model_dataset_matrix = []
    for contract in dataset_contracts:
        for model in model_names:
            reasons = []
            if model not in contract["model_pools"]:
                reasons.append(contract.get("unavailable_models", {}).get(model, "pool_unavailable"))
            else:
                reasons.extend(_model_metadata_blockers(model, config))
            jobs_here = [j for j in all_jobs if j["dataset"] == contract["name"] and j["model"] == model]
            if not jobs_here and not reasons:
                reasons.append("no_selected_methods_or_variants")
            model_dataset_matrix.append({
                "model": model, "dataset": contract["name"], "domain": contract["domain"],
                "pool": contract["model_pools"].get(model),
                "status": "blocked" if reasons else "prepared",
                "blockers": sorted(set(reasons)),
                "K": (next((p["quota"]["K"] for p in contract["pools"]
                            if p["pool"] == contract["model_pools"].get(model)), None)),
                "job_ids": [j["job_id"] for j in jobs_here],
            })
    method_readiness = {}
    ready_methods = []
    blocked_methods = {}
    for method_name in baseline + variants:
        jobs_for_method = [j for j in all_jobs if j["method"] == method_name]
        if not jobs_for_method:
            method_readiness[method_name] = {"status": "not_generated", "blockers": []}
            continue
        all_blockers = sorted({b for j in jobs_for_method for b in (j.get("blockers") or [])})
        ready_jobs = [j["job_id"] for j in jobs_for_method if not j.get("blockers")]
        status = ("ready" if len(ready_jobs) == len(jobs_for_method)
                  else "partial" if ready_jobs else "blocked")
        method_readiness[method_name] = {
            "status": status, "jobs": len(jobs_for_method),
            "ready_jobs": len(ready_jobs), "blockers": all_blockers,
        }
        if ready_jobs:
            ready_methods.append(method_name)
        if status != "ready":
            blocked_methods[method_name] = all_blockers

    shared_baseline_resources = []
    for contract in dataset_contracts:
        for pool in contract["pools"]:
            for model in pool["models"]:
                shared_methods = [m for m in ("less", "nice") if m in baseline]
                if not shared_methods:
                    continue
                warmup_methods = [m for m in ("less", "nice") if m in baseline]
                key = digest({"kind": "shared_warmup_and_candidate_gradients",
                              "dataset": contract["name"], "model": model,
                              "pool_sha256": pool["pool_sha256"],
                              "seed": int(config["seed"]),
                              "K": pool["quota"]["K"], "methods": shared_methods})
                shared_baseline_resources.append({
                    "resource_key": key,
                    "kind": "shared_warmup_checkpoints_candidate_gradients",
                    "dataset": contract["name"], "model": model,
                    "pool": pool["pool"], "pool_sha256": pool["pool_sha256"],
                    "used_by_methods": warmup_methods,
                    "used_by_jobs": sorted(j["job_id"] for j in all_jobs
                                           if j.get("method") in warmup_methods
                                           and j.get("dataset") == contract["name"]
                                           and j.get("model") == model),
                    "shared_once_across_methods_and_lrs": True,
                    "identity_requirements": [
                        "model/checkpoint coordinates and parameter scope",
                        "loss/mask/reduction and gradient type",
                        "projector/projection dimension/seed/precision",
                        "optimizer state/checkpoint identity",
                        "frozen pool and candidate data identity",
                    ],
                    "target_gradient_reward_rank": "separate_per_method_and_never_merged",
                    "status": "planned_not_run",
                    "synthetic": bool(config.get("synthetic")),
                })
    # cross-method shared resources also include one selection artifact per key.
    selection_shared_cost = {
        "selection_cost_counted_once_per_selection_key": True,
        "branch_training_cost_counted_per_branch": True,
        "shared_init_cost_counted_once_per_model_dataset_pool_seed": True,
        "total_cost": "sum(unique shared resources + branch incremental costs); missing remains missing",
        "api_costs": "external API provider usage recorded separately and never merged into GPU-hours",
    }
    shared_inits = list(ablation_shared.values())
    from self_curate.experiments.ordinary.workflow import code_hash
    plan = {
        "schema": PLAN_SCHEMA,
        "run_id": run_id_value,
        "source_code_hash": code_hash(),
        "config_path": str(Path(config_path).resolve()),
        "config_hash": digest(config),
        "resolved_config": config,
        "synthetic": bool(config.get("synthetic")),
        "approved": bool(config.get("approved") and not config.get("synthetic")),
        "status": ("synthetic_plan_prepared" if config.get("synthetic")
                   else "formal_plan_prepared_not_approved" if not config.get("approved")
                   else "formal_plan_prepared_approved"),
        "missing": [],
        "models": model_names,
        "model_normalization": model_normalization,
        "baseline_methods": baseline,
        "ablation_variants": variants,
        "ablation_profile": "full",
        "learning_rates": rates,
        "subset_epochs": config.get("subset_epochs"),
        "dataset_epochs": {c["name"]: int(c.get("epochs", config.get("subset_epochs") or 0))
                           for c in dataset_contracts},
        "seed": int(config["seed"]),
        "run_root": str(run_root.resolve()),
        "datasets": dataset_contracts,
        "model_dataset_matrix": model_dataset_matrix,
        "initial_jobs": initial_jobs,
        "initial_protocol_hash": protocol_hash,
        "selection_records": selection_records,
        "shared_inits": shared_inits,
        "shared_baseline_resources": shared_baseline_resources,
        "shared_cost_policy": selection_shared_cost,
        "cleanup_policy": {
            "default": "retain every branch checkpoint and shared artifact",
            "allowed_only_when": [
                "all consumers of the branch have completed",
                "all required evaluations and cost receipts verified",
                "explicit branch-scoped retirement enabled in runtime",
                "existing checkpoint_lifecycle receipts published",
            ],
            "never_delete": ["M0/S0/P0 shared package", "selection artifacts",
                             "warmup/gradient shared caches", "datasets/benchmarks",
                             "old evidence", "base models"],
        },
        "isolation_policy": {
            "shared_read_only": ["model snapshots", "datasets", "benchmark manifests",
                                 "shared selections by selection_key",
                                 "shared init packages", "warmup/gradient caches"],
            "branch_private": ["run_dir", "training state/checkpoint",
                               "exposure/history", "cost ledger", "output locks",
                               "ports/models services", "GPU leases"],
            "global_batch_size": 32,
            "topology_flexible": True,
            "same_gpu_shared_between_training_and_inference_forbidden": True,
            "run_directory_policy": "UTC timestamp + short hash in fresh root; never overwrite old outputs",
        },
        "ablation_plans": ablation_plans_manifest,
        "jobs": all_jobs,
        "baseline_jobs": baseline_jobs,
        "ablation_jobs": ablation_jobs,
        "methods": {
            **{m: method_jobs.get(m, []) for m in baseline},
            **{v: method_jobs.get(v, []) for v in variants},
            "base": references_out["base"]["initial_job_ids"],
            "ours": references_out["ours"]["job_ids"],
        },
        "references": references_out,
        "reference_results": reference_results,
        "dependency_table": dependency_rows,
        "training_contract": {
            "formal_training": config["training"],
            "training_diff": training_diff(config),
            "subset_epochs": config.get("subset_epochs"),
            "dataset_epochs": {c["name"]: int(c.get("epochs", config.get("subset_epochs") or 0))
                               for c in dataset_contracts},
            "framework_protocol_preview": {
                "rounds": 3,
                "epochs_per_round": int(config.get("framework_epochs_per_round", 1)),
                "epoch_policy": config.get("framework_epoch_policy", "legacy_per_round"),
                "epochs_per_round_by_dataset": {c["name"]: _framework_epochs(config, c)
                                                for c in dataset_contracts},
                "scalar_epochs_is_legacy_fallback_only": config.get("framework_epoch_policy") == "dataset_epochs",
                "round_quotas": [p["quota"]["quotas"] for p in dataset_contracts[0]["pools"]] if dataset_contracts else [],
                "unique_ids_total_K": [p["quota"]["K"] for p in dataset_contracts[0]["pools"]] if dataset_contracts else [],
                "note": "Preview of existing framework protocol; fair static baseline trains K rows for subset_epochs epochs.",
            },
            "outer_round_semantics": {
                "optimizer": "fresh optimizer per outer round (BackendTrainer invokes a new training.ordinary job per round)",
                "scheduler": "fresh cosine scheduler and warmup per outer round",
                "warmup": "warmup_ratio=0.03 computed from each round's total optimizer steps",
                "tail_batch": "dataloader_drop_last=False; tail batch retained and recorded",
                "exposure": "each round selects its quota of never-exposed IDs; parent model continues across rounds",
                "static_difference": "static baselines train frozen exact-K manifest for subset_epochs in one job from M0",
            },
            "special_protocols": {
                "uds": "online stepwise candidate forward no_grad + selected backward; no static exact-K, no second SFT; own token accounting",
                "less_nice_warmup": "separate baseline shared warmup/feature collection cost, not outer SFT",
                "autoselection_candidate_sft": "each candidate resets to M0; candidate SFT/eval cost counted separately; final SFT starts from M0",
            },
        },
        "evaluation_contract": {
            "protocol_hash": protocol_hash,
            "benchmarks": config.get("benchmarks"),
            "sampling_metrics": config.get("sampling_metrics"),
            "evaluation_reference": config.get("evaluation_protocol_ref"),
            "initial_gate": "All selected model/dataset/benchmark Initial results must be verified or validly reused before formal SFT.",
            "per_round_dev": "After each outer round update, measure skill dev; acceptance is accept_completed regardless of gain (no early stop).",
            "final_eval": "Final checkpoints use the same domain benchmark/protocol as Initial; final tasks/scores never enter selection, role context or tuning.",
            "final_nodes_vs_exp1_intermediate": "Formal final node is last epoch/checkpoint after completing subset_epochs; experiment-one intermediate per-epoch logs remain separate historical records.",
            "math_protocol": "If math domain applies: AIME25/AIME26/HMMT pass@8 stochastic + independent greedy pass@1, avg@8 auxiliary; project Math-Verify, non-thinking.",
        },
        "resources": {
            "topology_options": topology_by_key,
            "default_gpu_count": resources.get("default_gpu_count", 4),
            "note": "Choose 4 or 8 GPUs in runtime mapping; 8-GPU host may run two independent 4-GPU lanes. Global batch is always 32.",
        },
        "result_table": result_rows,
        "external_services": config.get("external_services"),
        "method_readiness": method_readiness,
        "ready_methods": ready_methods,
        "blocked_methods": blocked_methods,
        "independent_startable_baselines": [m for m in baseline if m in ready_methods],
        "preparation_metadata": {
            "reused_framework": ["exp002_ablation", "ablation_shared", "V3Runner",
                                 "ServerV3BundleRuntime", "baselines.integration",
                                 "baselines.training", "exp003_execute.runtime_config"],
            "reference_files": config.get("references"),
            "dataset_metadata_gaps": {c["name"]: c["adaptation_gaps"] for c in dataset_contracts},
            "new_source_adapter_requirements": {
                "note": "A future unregistered source still needs an explicit pool builder/adapter.",
                "required": ["frozen source revision + split + checksum receipt",
                             "domain + dev/checker + label mapping contract",
                             "quality/common-training admission producing final training_pool_ids",
                             "benchmark task files + protocol/budgets",
                             "tokenizer answer-length fields for Length target model if using Length"],
            },
        },
    }
    plan["plan_hash"] = digest({k: v for k, v in plan.items() if k != "plan_hash"})
    write(output / "plan.json", plan)
    write(output / "dependency-table.json", dependency_rows)
    write(output / "results-table.json", result_rows)
    return plan


def load_plan(path):
    plan = read(path)
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise FormalError("Unsupported formal plan schema")
    if plan.get("plan_hash") != digest({k: v for k, v in plan.items() if k != "plan_hash"}):
        raise FormalError("Formal plan was modified")
    from self_curate.experiments.ordinary.workflow import code_hash
    if plan.get("source_code_hash") != code_hash():
        raise FormalError("Source code differs from frozen formal plan; use the original frozen checkout")
    return plan


# --------------------------------------------------------------------------- execution

INITIAL_RECEIPT_SCHEMA = "ordinary-exp002-formal-initial-v1"


def _contract_for_job(plan, job):
    dataset = job.get("dataset")
    for contract in plan.get("datasets") or []:
        if contract.get("name") == dataset:
            return contract
    raise FormalError("Formal job dataset is not in the frozen plan: " + str(dataset),
                      job_id=job.get("job_id"))


def _pool_contract_for_job(plan, job):
    contract = _contract_for_job(plan, job)
    for pool in contract.get("pools") or []:
        if pool.get("legal_pool") == job.get("pool"):
            return contract, pool
    raise FormalError("Formal job pool is not the frozen legal subpool", job_id=job.get("job_id"),
                      pool=job.get("pool"))


def _verify_legal_pool_job(plan, job):
    """Rebuild the frozen legal pool identity from disk and compare the job."""
    from self_curate.experiments.ordinary.common import sha
    contract, pool = _pool_contract_for_job(plan, job)
    legal = Path(pool["legal_pool"])
    manifest = read(legal / "pool.jsonl" if False else legal / "manifest.json")
    pool_file = legal / "pool.jsonl"
    if not pool_file.is_file() or sha(pool_file) != manifest.get("pool_sha256"):
        raise FormalError("Frozen legal pool bytes changed: " + str(legal))
    if manifest.get("pool_sha256") != pool.get("legal_pool_sha256"):
        raise FormalError("Legal pool manifest differs from frozen plan", job_id=job.get("job_id"))
    if job.get("pool_sha256") != pool.get("legal_pool_sha256"):
        raise FormalError("Job legal pool checksum differs from frozen plan", job_id=job.get("job_id"))
    rows = [json.loads(line) for line in pool_file.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = [row.get("id") for row in rows]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise FormalError("Frozen legal pool has invalid IDs", job_id=job.get("job_id"))
    order_hash = digest(ids)
    content_hash = digest({row["id"]: digest(row) for row in rows})
    denominator = pool.get("denominator") or {}
    if denominator.get("N") != len(rows):
        raise FormalError("Legal pool N differs from frozen denominator", job_id=job.get("job_id"))
    if denominator.get("final_ids_sha256") != order_hash or pool.get("legal_order_sha256") != order_hash:
        raise FormalError("Legal pool order differs from frozen denominator", job_id=job.get("job_id"))
    if denominator.get("final_content_hash") != content_hash or pool.get("legal_content_hash") != content_hash:
        raise FormalError("Legal pool content differs from frozen denominator", job_id=job.get("job_id"))
    for field, expected in (("pool_final_ids_sha256", order_hash),
                            ("pool_final_content_hash", content_hash)):
        if job.get(field) != expected:
            raise FormalError("Job is bound to another legal pool: " + field, job_id=job.get("job_id"))
    quota = pool.get("quota") or {}
    if quota.get("N") != len(rows):
        raise FormalError("Frozen quota N differs from legal pool", job_id=job.get("job_id"))
    if quota.get("K") != job.get("quota", {}).get("K") or quota.get("quotas") != job.get("quota", {}).get("quotas"):
        raise FormalError("Job quota differs from frozen legal pool quota", job_id=job.get("job_id"))
    if quota.get("identity") != job.get("quota", {}).get("identity"):
        raise FormalError("Job quota identity differs from frozen legal pool quota", job_id=job.get("job_id"))
    if contract.get("selection_fraction") != job.get("selection_fraction"):
        raise FormalError("Job selection fraction differs from frozen dataset contract",
                          job_id=job.get("job_id"))
    return contract, pool, rows, ids, content_hash, order_hash


def _training_contract_values(plan, job):
    config = plan.get("resolved_config") or {}
    expected = job.get("training") or {}
    if not expected:
        raise FormalError("Formal job has no frozen training block", job_id=job.get("job_id"))
    try:
        from self_curate.training.supervision import training_config
        from self_curate.training.ordinary import validate_batch_geometry
        normalized = training_config(copy.deepcopy(expected))
        validate_batch_geometry(normalized, int(normalized.get("world_size", 0)))
    except Exception as exc:
        raise FormalError("Frozen job training contract is invalid: " + str(exc),
                          job_id=job.get("job_id")) from exc
    if int(normalized.get("global_batch_size", 0)) != 32:
        raise FormalError("Formal training must use global batch 32", job_id=job.get("job_id"))
    if normalized.get("parameter_scope") != "all_parameters_including_embeddings_and_lm_head":
        raise FormalError("Formal training must be full-parameter SFT", job_id=job.get("job_id"))
    if normalized.get("supervision_policy") != "last_assistant_only_v1":
        raise FormalError("Formal supervision policy differs", job_id=job.get("job_id"))
    if int(normalized.get("max_length", 0)) != int((config.get("training") or {}).get("max_length", 8192)):
        raise FormalError("Formal max_length differs from frozen config", job_id=job.get("job_id"))
    contract = _contract_for_job(plan, job)
    if job.get("kind") == "ablation":
        expected_epochs = int(_framework_epochs(config, contract))
        epoch_source = "framework_epoch_policy:" + str(config.get("framework_epoch_policy", "legacy_per_round"))
    else:
        expected_epochs = int(contract.get("epochs", config.get("subset_epochs") or 0))
        epoch_source = "dataset_contract_epochs"
    if int(normalized.get("epochs", 0)) != expected_epochs:
        raise FormalError("Formal epochs differ from frozen epoch policy",
                          job_id=job.get("job_id"), expected=expected_epochs,
                          actual=normalized.get("epochs"), epoch_source=epoch_source)
    if job.get("kind") == "uds":
        uds = normalized.get("uds") or {}
        if uds.get("global_selected_count_gate") is not True:
            raise FormalError("UDS training block must enable explicit global selected-count gate",
                              job_id=job.get("job_id"))
        if int(uds.get("passes", 0)) != expected_epochs:
            raise FormalError("UDS training passes differ from epochs", job_id=job.get("job_id"))
    if abs(float(normalized.get("learning_rate", 0.0)) - float(job.get("learning_rate", 0.0))) > 1e-15:
        raise FormalError("Formal learning rate differs from frozen job", job_id=job.get("job_id"))
    topology = (config.get("resources") or {}).get("topology_options") or {}
    geometry = (int(normalized.get("world_size", 0)),
                int(normalized.get("micro_batch_size", 0)),
                int(normalized.get("gradient_accumulation_steps", 0)),
                int(normalized.get("global_batch_size", 0)))
    matches = any((int(opt.get("world_size", 0)), int(opt.get("micro_batch_size", 0)),
                   int(opt.get("gradient_accumulation_steps", 0)),
                   int(opt.get("global_batch_size", 0))) == geometry
                  for opt in topology.values())
    if not matches:
        raise FormalError("Frozen job topology does not match any allowed plan topology",
                          job_id=job.get("job_id"), geometry=geometry)
    return normalized


def _check_effective_training_matches(plan, job, config):
    actual = (config or {}).get("training") or {}
    expected = job.get("training") or {}
    for key in ("world_size", "micro_batch_size", "gradient_accumulation_steps",
                "global_batch_size", "max_length", "epochs", "learning_rate",
                "weight_decay", "warmup_ratio", "lr_scheduler_type",
                "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm",
                "parameter_scope", "master_parameter_dtype", "forward_dtype",
                "supervision_policy"):
        if key not in expected:
            continue
        ev, av = expected[key], actual.get(key)
        if isinstance(ev, float) or isinstance(av, float):
            if av is None or abs(float(av) - float(ev)) > 1e-15:
                raise FormalError("Runtime training setting differs from frozen job: " + key,
                                  expected=ev, actual=av, job_id=job.get("job_id"))
        elif av != ev:
            raise FormalError("Runtime training setting differs from frozen job: " + key,
                              expected=ev, actual=av, job_id=job.get("job_id"))
    expected_uds = expected.get("uds")
    if isinstance(expected_uds, dict):
        actual_uds = actual.get("uds")
        if not isinstance(actual_uds, dict):
            raise FormalError("Runtime training block lost frozen UDS protocol", job_id=job.get("job_id"))
        for key in ("candidate_batch", "selected_per_microbatch", "selection_rate",
                    "global_k", "passes", "global_selected_count_gate",
                    "require_complete_candidate_coverage", "alpha", "queue_size",
                    "projection_dim1", "projection_dim2", "start_sampling_step",
                    "token_budget_gate", "token_accounting", "candidate_chunk_rows",
                    "max_logits_bytes"):
            if key in expected_uds and actual_uds.get(key) != expected_uds.get(key):
                if isinstance(expected_uds.get(key), (int, float)) and isinstance(actual_uds.get(key), (int, float)):
                    if abs(float(expected_uds[key]) - float(actual_uds[key])) <= 1e-15:
                        continue
                raise FormalError("Runtime UDS protocol differs from frozen job: " + key,
                                  expected=expected_uds.get(key), actual=actual_uds.get(key),
                                  job_id=job.get("job_id"))
    if int(actual.get("global_batch_size", 0)) != 32:
        raise FormalError("Runtime global batch is not 32", job_id=job.get("job_id"))


def _effective_config(plan, job, runtime=None):
    """Reuse exp003_execute.runtime_config for the exact trainer protocol."""
    from self_curate.experiments.ordinary.exp003_execute import runtime_config
    config = copy.deepcopy(plan["resolved_config"])
    ref = config.get("evaluation_protocol_ref") or {}
    runtime = copy.deepcopy(runtime or {})
    if not runtime:
        if not plan.get("synthetic"):
            raise FormalError("Formal execution requires an explicit runtime mapping file")
        training_override = copy.deepcopy(job["training"])
        topology = training_override
        gpu_count = int(topology.get("world_size", 4))
        runtime = {
            "hardware": {"gpu_uuids": ["GPU-SYNTHETIC-%d" % i for i in range(gpu_count)]},
            "evaluation": copy.deepcopy(ref.get("evaluation") or {}),
            "runtime": copy.deepcopy(ref.get("runtime") or {}),
            "training": training_override,
        }
    else:
        runtime.setdefault("hardware", {"gpu_uuids": []})
        runtime.setdefault("evaluation", copy.deepcopy(ref.get("evaluation") or {}))
        runtime.setdefault("runtime", copy.deepcopy(ref.get("runtime") or {}))
        runtime_training = copy.deepcopy(runtime.get("training") or {})
        merged_training = copy.deepcopy(job["training"])
        merged_training.update(runtime_training)
        runtime["training"] = merged_training
    runtime["evaluation"] = copy.deepcopy(runtime.get("evaluation") or {})
    runtime["evaluation"].setdefault("sampling_metrics", copy.deepcopy(config.get("sampling_metrics") or {}))
    if plan.get("synthetic"):
        budgets = runtime["evaluation"].setdefault("benchmark_budgets", {})
        all_benchmarks = {b for contract in plan.get("datasets", [])
                          for b in contract.get("benchmarks", [])}
        for benchmark in sorted(all_benchmarks):
            budgets.setdefault(benchmark, {
                "max_output_tokens": 64, "context_tokens": 512,
                "output_basis": "explicit_synthetic_local_fixture",
                "note": "local tiny test only; not a formal benchmark budget",
            })
    config["models"] = copy.deepcopy(config["model_registry"])
    config["benchmarks"] = {c["domain"]: list(c["benchmarks"])
                            for c in plan["datasets"]}
    config["approved"] = bool(plan.get("approved"))
    config["synthetic"] = bool(plan.get("synthetic"))
    job_for_runtime = {**job, "epochs": int(job["training"]["epochs"]),
                       "learning_rate": float(job["training"]["learning_rate"]),
                       "data_kind": "formal"}
    effective = runtime_config(config, runtime, job["model"], job_for_runtime)
    _check_effective_training_matches(plan, job, effective)
    gpus = (effective.get("hardware") or {}).get("gpu_uuids") or []
    world = int(effective["training"].get("world_size", 0))
    if len(gpus) != world or len(set(gpus)) != world:
        raise FormalError("Runtime GPU UUID geometry differs from frozen topology",
                          expected=world, actual=len(gpus), job_id=job.get("job_id"))
    effective["synthetic"] = bool(plan.get("synthetic"))
    effective["approved"] = bool(plan.get("approved"))
    effective["retire_checkpoints"] = bool(runtime.get("retire_checkpoints", False))
    return effective


def _rows_by_id_from_pool(pool_dir):
    rows = {}
    for line in (Path(pool_dir) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def _materialize_dataset_rows(pool_record, ids, path):
    rows = _rows_by_id_from_pool(pool_record["pool"])
    missing = [i for i in ids if i not in rows]
    if missing:
        raise FormalError("Selected/online IDs missing from frozen pool: " + str(missing[:5]))
    selected_rows = [rows[i] for i in ids]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected_rows)
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FormalError("Frozen materialized training data changed: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return path, sha(path), selected_rows


def _rows_from_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


# --------------------------------------------------------------------------- initial gate

def _initial_receipt_path(initial_job):
    return Path(initial_job["run_dir"]) / "initial-receipt.json"


def _verify_formal_initial_receipt(plan, initial_job, *, receipt_path=None,
                                   backend=None, config=None):
    path = Path(receipt_path) if receipt_path else _initial_receipt_path(initial_job)
    if not path.is_file():
        return {"status": "missing", "verified": False, "problems": ["initial_receipt_missing"],
                "path": str(path)}
    problems = []
    try:
        body = read(path)
    except Exception as exc:
        return {"status": "tampered", "verified": False,
                "problems": ["initial_receipt_unreadable:" + str(exc)], "path": str(path)}
    required = ("schema", "plan_hash", "protocol_hash", "model", "benchmark", "dataset",
                "domain", "result", "model_identity", "complete", "synthetic", "formal",
                "receipt_hash")
    for field in required:
        if field not in body:
            problems.append("missing_field:" + field)
    if body.get("schema") != INITIAL_RECEIPT_SCHEMA:
        problems.append("schema_mismatch")
    if body.get("receipt_hash") != digest({k: v for k, v in body.items() if k != "receipt_hash"}):
        problems.append("receipt_hash_changed")
    if body.get("plan_hash") != plan.get("plan_hash"):
        problems.append("plan_hash_mismatch")
    if body.get("protocol_hash") != plan.get("initial_protocol_hash"):
        problems.append("protocol_hash_mismatch")
    if body.get("protocol_hash") != initial_job.get("protocol_hash"):
        problems.append("job_protocol_hash_mismatch")
    if body.get("model") != initial_job.get("model"):
        problems.append("model_mismatch")
    if body.get("benchmark") != initial_job.get("benchmark"):
        problems.append("benchmark_mismatch")
    if body.get("dataset") not in (None, initial_job.get("dataset")) and \
            initial_job.get("dataset") not in (initial_job.get("datasets") or []):
        problems.append("dataset_mismatch")
    if body.get("datasets") and initial_job.get("datasets") and \
            sorted(body.get("datasets")) != sorted(initial_job.get("datasets")):
        problems.append("datasets_mismatch")
    if body.get("domain") != initial_job.get("domain"):
        problems.append("domain_mismatch")
    if body.get("complete") is not True:
        problems.append("not_complete")
    expected_synthetic = bool(plan.get("synthetic"))
    if body.get("synthetic") is not expected_synthetic:
        problems.append("synthetic_marker_mismatch")
    if bool(body.get("formal")) != (not expected_synthetic):
        problems.append("formal_marker_mismatch")
    result = body.get("result")
    if not isinstance(result, dict) or not result.get("path") or not result.get("sha256"):
        problems.append("result_missing")
    else:
        result_path = Path(result["path"])
        if not result_path.is_file() or sha(result_path) != result.get("sha256"):
            problems.append("result_changed_or_missing")
        else:
            try:
                result_body = read(result_path)
                if result_body.get("synthetic") is True and not expected_synthetic:
                    problems.append("synthetic_result_in_formal_plan")
                if result_body.get("model_identity") and body.get("model_identity") and \
                        result_body.get("model_identity") != body.get("model_identity"):
                    problems.append("result_model_identity_mismatch")
            except Exception as exc:
                problems.append("result_unreadable:" + str(exc))
        if backend is not None and hasattr(backend, "verify_result"):
            try:
                backend.verify_result(result)
            except Exception as exc:
                problems.append("backend_result_verify_failed:" + str(exc))
    if body.get("model_identity") in (None, ""):
        problems.append("model_identity_missing")
    sampling = ((plan.get("resolved_config") or {}).get("sampling_metrics") or {}).get(
        initial_job.get("benchmark"))
    if sampling is not None:
        if body.get("sampling_protocol_hash") != digest(sampling):
            problems.append("sampling_protocol_hash_mismatch")
        metrics = body.get("metrics")
        if not isinstance(metrics, dict) or not metrics:
            problems.append("sampling_metrics_missing")
        else:
            samples = int(sampling.get("samples", 0))
            expected_components = samples + (1 if sampling.get("include_greedy") else 0)
            components = body.get("components") or result.get("components") or []
            if len(components) != expected_components:
                problems.append("sampling_component_count_mismatch")
            if sampling.get("include_greedy"):
                if "greedy_pass@1" not in metrics or "pass@1" not in metrics:
                    problems.append("independent_greedy_metric_missing")
            for k in sampling.get("pass_k") or []:
                if ("pass@" + str(k)) not in metrics:
                    problems.append("pass_k_metric_missing:" + str(k))
            if ("avg@" + str(samples)) not in metrics:
                problems.append("avg_metric_missing")
    if config is not None and backend is not None and hasattr(backend, "initial"):
        try:
            expected_identity = backend.initial(config).get("identity")
            if expected_identity and body.get("model_identity") != expected_identity:
                problems.append("base_model_identity_mismatch")
        except Exception as exc:
            problems.append("backend_initial_failed:" + str(exc))
    return {"status": "verified" if not problems else "tampered",
            "verified": not problems, "problems": problems, "path": str(path),
            "receipt": body if not problems else None}


def _verify_initial_dependency(plan, initial_job, *, backend=None, config=None, formal=None):
    if initial_job.get("status") == "reuse_verified" or initial_job.get("reuse_receipt"):
        config_obj = (plan.get("resolved_config") or {})
        contract = next((c for c in plan.get("datasets") or []
                         if c["name"] in (initial_job.get("datasets") or [])
                         or c["name"] == initial_job.get("dataset")), None)
        if contract is None:
            return {"status": "tampered", "verified": False,
                    "problems": ["reuse_dataset_not_in_plan"]}
        checked = verify_experiment_one_receipt(
            config_obj, contract, initial_job["model"], "initial",
            initial_job.get("reuse_receipt") or
            {"path": initial_job.get("reuse_receipt"),
             "model": initial_job.get("model"),
             "benchmark": initial_job.get("benchmark")},
            protocol_hash=plan.get("initial_protocol_hash"))
        problems = []
        if not checked.get("verified_reusable"):
            if initial_job.get("reuse_status") == "reuse_verified":
                problems.extend(checked.get("problems") or ["reuse_receipt_became_invalid"])
            else:
                problems.append("no_initial_receipt")
        if not plan.get("synthetic"):
            path = initial_job.get("reuse_receipt")
            if path and Path(path).is_file():
                try:
                    body = read(path)
                    if body.get("synthetic") is True:
                        problems.append("synthetic_reuse_in_formal_plan")
                except Exception as exc:
                    problems.append("reuse_unreadable:" + str(exc))
        # A formal receipt in the job run_dir may also satisfy a scheduled supplement.
        if problems and _initial_receipt_path(initial_job).is_file():
            formal_checked = _verify_formal_initial_receipt(
                plan, initial_job, backend=backend, config=config)
            if formal_checked.get("verified"):
                return formal_checked
        return {"status": "verified" if not problems else
                ("missing" if "no_initial_receipt" in problems else "tampered"),
                "verified": not problems, "problems": problems,
                "path": checked.get("path")}
    return _verify_formal_initial_receipt(plan, initial_job, backend=backend, config=config)


def _check_initial_gate(plan, job, *, backend=None, runtime=None, formal=None):
    ids = list(job.get("initial_job_ids") or [])
    if not ids:
        raise FormalError("Formal job has no Initial dependency records", job_id=job.get("job_id"))
    initial_jobs = plan.get("initial_jobs") or {}
    problems = []
    configs = {}
    for iid in ids:
        initial_job = initial_jobs.get(iid)
        if not isinstance(initial_job, dict):
            problems.append({"initial_job_id": iid, "problem": "initial_job_missing"})
            continue
        config = None
        if backend is not None:
            try:
                config = _initial_config(plan, initial_job, runtime)
            except Exception as exc:
                problems.append({"initial_job_id": iid, "problem": "initial_config_failed:" + str(exc)})
                continue
            configs[iid] = config
        checked = _verify_initial_dependency(plan, initial_job, backend=backend, config=config)
        if not checked.get("verified"):
            problems.append({"initial_job_id": iid, "initial_status": initial_job.get("status"),
                             "problems": checked.get("problems") or ["initial_unverified"],
                             "path": checked.get("path")})
    if problems:
        raise FormalError("Initial gate blocks formal training: " + json.dumps(problems, ensure_ascii=False)[:1200],
                          initial_problems=problems, job_id=job.get("job_id"))


def _initial_config(plan, initial_job, runtime=None):
    raw = plan.get("resolved_config") or {}
    config = copy.deepcopy(raw)
    ref = config.get("evaluation_protocol_ref") or {}
    runtime = copy.deepcopy(runtime or {})
    if not runtime:
        if not plan.get("synthetic"):
            raise FormalError("Formal Initial execution requires an explicit runtime mapping")
        default_key = str((raw.get("resources") or {}).get("default_gpu_count", 4))
        topology = topology_options(raw).get(default_key) or {"world_size": 4, "micro_batch_size": 1,
                                                              "gradient_accumulation_steps": 8,
                                                              "global_batch_size": 32}
        gpu_count = int(topology["world_size"])
        runtime = {
            "hardware": {"gpu_uuids": ["GPU-SYNTHETIC-%d" % i for i in range(gpu_count)]},
            "evaluation": copy.deepcopy(ref.get("evaluation") or {}),
            "runtime": copy.deepcopy(ref.get("runtime") or {}),
            "training": copy.deepcopy(topology),
        }
    else:
        runtime.setdefault("evaluation", copy.deepcopy(ref.get("evaluation") or {}))
        runtime.setdefault("runtime", copy.deepcopy(ref.get("runtime") or {}))
        if not runtime.get("hardware"):
            raise FormalError("Initial runtime mapping needs hardware.gpu_uuids")
    runtime["evaluation"] = copy.deepcopy(runtime.get("evaluation") or {})
    runtime["evaluation"].setdefault("sampling_metrics", copy.deepcopy(config.get("sampling_metrics") or {}))
    if plan.get("synthetic"):
        budgets = runtime["evaluation"].setdefault("benchmark_budgets", {})
        all_benchmarks = {b for contract in plan.get("datasets", [])
                          for b in contract.get("benchmarks", [])}
        for benchmark in sorted(all_benchmarks):
            budgets.setdefault(benchmark, {
                "max_output_tokens": 64, "context_tokens": 512,
                "output_basis": "explicit_synthetic_local_fixture",
                "note": "local tiny test only; not a formal benchmark budget",
            })
    config["models"] = copy.deepcopy(config["model_registry"])
    config["benchmarks"] = {c["domain"]: list(c["benchmarks"]) for c in plan["datasets"]}
    config["approved"] = bool(plan.get("approved"))
    config["synthetic"] = bool(plan.get("synthetic"))
    world = int((runtime.get("training") or {}).get("world_size") or
                len((runtime.get("hardware") or {}).get("gpu_uuids") or []))
    if world < 1:
        raise FormalError("Initial runtime has no GPU topology")
    from self_curate.experiments.ordinary.exp003_execute import runtime_config
    training = copy.deepcopy(config["training"])
    training.update(runtime.get("training") or {})
    training.update({"epochs": 1, "learning_rate": float((config.get("learning_rates") or [5e-6])[0]),
                     "data_kind": "initial", "method": "full",
                     "world_size": int((runtime.get("training") or {}).get("world_size", world)),
                     "micro_batch_size": int((runtime.get("training") or {}).get("micro_batch_size", 1)),
                     "gradient_accumulation_steps": int((runtime.get("training") or {}).get(
                         "gradient_accumulation_steps", 32 // max(1, world))),
                     "global_batch_size": 32})
    runtime["training"] = training
    pseudo_job = {"job_id": initial_job["job_id"], "model": initial_job["model"],
                  "training": training, "benchmarks": [initial_job["benchmark"]],
                  "epochs": 1, "learning_rate": training["learning_rate"],
                  "data_kind": "initial"}
    effective = runtime_config(config, runtime, initial_job["model"], pseudo_job)
    gpus = (effective.get("hardware") or {}).get("gpu_uuids") or []
    world = int(effective["training"].get("world_size", 0))
    if len(gpus) != world or len(set(gpus)) != world:
        raise FormalError("Initial GPU UUID geometry differs from world size")
    effective["synthetic"] = bool(plan.get("synthetic"))
    effective["approved"] = bool(plan.get("approved"))
    return effective


def _initial_pseudo_job(plan, initial_job):
    contract = next((c for c in plan.get("datasets") or []
                     if initial_job.get("dataset") in (None, c["name"])
                     and (not initial_job.get("datasets") or c["name"] in initial_job.get("datasets"))),
                    None)
    if contract is None:
        raise FormalError("Initial job dataset not in plan", job_id=initial_job.get("job_id"))
    pool = (contract.get("pools") or [{}])[0]
    data_dir = Path(pool.get("legal_pool") or pool.get("pool"))
    data_path = data_dir / "pool.jsonl"
    return {"job_id": initial_job["job_id"], "method": "initial",
            "model": initial_job["model"], "domain": initial_job["domain"],
            "benchmarks": [initial_job["benchmark"]],
            "data": str(data_path.resolve()), "data_sha256": sha(data_path),
            "seed": int(plan["seed"]), "count": int(pool.get("legal_pool_count") or
                                                   pool.get("denominator", {}).get("N", 0))}


def _result_metrics(result):
    if not isinstance(result, dict) or not result.get("path"):
        return "missing"
    path = Path(result["path"])
    if not path.is_file():
        raise FormalError("Evaluation result file is missing: " + str(path))
    try:
        body = read(path)
    except Exception:
        return "missing"
    if isinstance(body.get("metrics"), dict) and body["metrics"]:
        return copy.deepcopy(body["metrics"])
    return "missing"


def _build_backend(plan, runtime, backend, bindings=None):
    if backend is not None:
        return backend
    from self_curate.experiments.ordinary.backend import MockBackend, ServerBackend
    if plan.get("synthetic"):
        return MockBackend()
    binding_source = bindings or plan.get("bindings") or os.environ.get("SELF_CURATE_BINDINGS")
    if not binding_source:
        raise FormalError("Formal execution needs explicit server bindings")
    return ServerBackend(binding_source)


def execute_initial(plan_path, *, runtime=None, resume=False, allow_synthetic=False,
                    backend=None, branch_ids=None, models=None, benchmarks=None,
                    bindings=None):
    """Execute only missing formal Initial benchmark groups after validating reuse."""
    plan = load_plan(plan_path)
    if plan.get("synthetic"):
        if not allow_synthetic:
            raise FormalError("Synthetic plan needs explicit allow_synthetic; never a formal run")
    else:
        if not plan.get("approved") or not (plan.get("resolved_config") or {}).get("approved"):
            raise FormalError("Formal Initial execution blocked: plan/config is not approved")
        if config_pending(plan["resolved_config"]):
            raise FormalError("Formal Initial execution blocked by unresolved fields")
    initial_jobs = plan.get("initial_jobs") or {}
    selected = []
    for iid, job in initial_jobs.items():
        if branch_ids and iid not in set(branch_ids):
            continue
        if models and job.get("model") not in set(models):
            continue
        if benchmarks and job.get("benchmark") not in set(benchmarks):
            continue
        selected.append(job)
    if not selected:
        raise FormalError("No formal Initial jobs selected")
    if (plan.get("resolved_config") or {}).get("initial_policy") == "reuse_only":
        missing = [job["job_id"] for job in selected
                   if job.get("status") != "reuse_verified"]
        if missing:
            raise FormalError("Initial is reuse-only; import matching historical receipts, never rerun",
                              missing_initial=missing, blocked=True)
    backend = _build_backend(plan, runtime, backend, bindings)
    from self_curate.experiments.ordinary.sampling_metrics import evaluate as evaluate_samples
    from self_curate.training.recovery import lease
    results = []
    for initial_job in selected:
        iid = initial_job["job_id"]
        receipt_path = _initial_receipt_path(initial_job)
        run_dir = Path(initial_job["run_dir"])
        with lease(run_dir / "initial.lock"):
            if initial_job.get("status") == "reuse_verified" or initial_job.get("reuse_receipt"):
                config = _initial_config(plan, initial_job, runtime)
                checked = _verify_initial_dependency(plan, initial_job, backend=backend, config=config)
                if not checked.get("verified"):
                    raise FormalError("Frozen Initial reuse receipt is invalid: " + iid,
                                      problems=checked.get("problems"))
                results.append({"initial_job_id": iid, "status": "reused",
                                "evaluated": False, "receipt": checked.get("path")})
                continue
            if receipt_path.is_file():
                config = _initial_config(plan, initial_job, runtime)
                checked = _verify_formal_initial_receipt(
                    plan, initial_job, receipt_path=receipt_path, backend=backend, config=config)
                if checked.get("verified"):
                    if not resume:
                        raise FormalError("Initial output exists; request explicit resume: " + iid)
                    results.append({"initial_job_id": iid, "status": "already_complete",
                                    "evaluated": False, "receipt": str(receipt_path)})
                    continue
                if not resume:
                    raise FormalError("Existing Initial receipt is invalid: " + iid,
                                      problems=checked.get("problems"))
            state_path = run_dir / "initial-state.json"
            state = read(state_path) if state_path.is_file() else None
            if state is not None and not resume:
                raise FormalError("Initial state exists; request explicit resume: " + iid)
            config = _initial_config(plan, initial_job, runtime)
            # Base-model identity is re-verified before any evaluation; no role/final data.
            base = backend.initial(config)
            if hasattr(backend, "verify_model") and not plan.get("synthetic"):
                try:
                    backend.verify_model(base)
                except Exception as exc:
                    raise FormalError("Initial base model verification failed: " + str(exc))
            pseudo_job = _initial_pseudo_job(plan, initial_job)
            result = evaluate_samples(backend, pseudo_job, config, base,
                                      initial_job["benchmark"], run_dir / "evaluation",
                                      resume=resume)
            if hasattr(backend, "verify_result"):
                backend.verify_result(result)
            metrics = _result_metrics(result)
            sampling = ((plan.get("resolved_config") or {}).get("sampling_metrics") or {}).get(
                initial_job["benchmark"])
            body = {
                "schema": INITIAL_RECEIPT_SCHEMA,
                "plan_hash": plan["plan_hash"],
                "protocol_hash": plan.get("initial_protocol_hash"),
                "model": initial_job["model"],
                "benchmark": initial_job["benchmark"],
                "dataset": initial_job.get("dataset"),
                "datasets": list(initial_job.get("datasets") or []),
                "domain": initial_job.get("domain"),
                "model_identity": base.get("identity"),
                "result": result,
                "metrics": metrics,
                "components": result.get("components") or [],
                "sampling_protocol_hash": digest(sampling) if sampling is not None else None,
                "complete": True,
                "synthetic": bool(plan.get("synthetic")),
                "formal": not bool(plan.get("synthetic")),
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "final_benchmark_visible_to_roles": False,
            }
            body["receipt_hash"] = digest(body)
            write(receipt_path, body)
            if state is not None:
                state["complete"] = True
                state["receipt_hash"] = sha(receipt_path)
                write(state_path, state)
            results.append({"initial_job_id": iid, "status": "completed",
                            "evaluated": True, "receipt": str(receipt_path),
                            "receipt_hash": body["receipt_hash"]})
    return {"schema": "ordinary-exp002-formal-initial-result-v1",
            "plan_hash": plan["plan_hash"], "synthetic": bool(plan.get("synthetic")),
            "results": results,
            "completed": sum(1 for row in results if row["status"] in ("completed", "reused",
                                                                        "already_complete"))}


# --------------------------------------------------------------------------- selection

def _read_selected_ids(path):
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            sample = row.get("sample_id") or row.get("id") or row.get("data_id")
            if not isinstance(sample, str) or not sample:
                raise FormalError("Selected ID file has invalid row: " + str(path))
            ids.append(sample)
    return ids


def _validate_selection(plan, job, selection_dir, receipt_path, ids_path, allow_synthetic):
    receipt = read(receipt_path)
    complete_path = Path(selection_dir) / "complete.json"
    if not complete_path.is_file():
        raise FormalError("Selection publication lacks complete.json marker; partial output is not a completed asset",
                          job_id=job["job_id"], path=str(complete_path))
    complete = read(complete_path)
    if complete.get("schema") != "baseline-complete-v1":
        raise FormalError("Selection complete marker schema invalid", job_id=job["job_id"])
    complete_body = {k: v for k, v in complete.items() if k != "complete_hash"}
    if complete.get("complete_hash") != digest(complete_body):
        raise FormalError("Selection complete marker checksum changed", job_id=job["job_id"])
    if complete.get("method") != job["method"]:
        raise FormalError("Selection complete marker method differs", job_id=job["job_id"])
    for name, expected_sha in (complete.get("file_sha256") or {}).items():
        fp = Path(selection_dir) / name
        if not fp.is_file() or sha(fp) != expected_sha:
            raise FormalError("Selection complete marker file changed: " + str(name),
                              job_id=job["job_id"])
    manifest_path = Path(selection_dir) / "run_manifest.json"
    if not manifest_path.is_file() or sha(manifest_path) != complete.get("manifest_sha256"):
        raise FormalError("Selection run_manifest differs from complete marker", job_id=job["job_id"])
    if receipt.get("schema") and receipt.get("schema") != "baseline-selection-receipt-v1":
        # Existing baseline receipts use their contract schema; verify status/hash via contract.
        pass
    if receipt.get("status") != "completed":
        raise FormalError("Selection receipt is not completed", job_id=job["job_id"])
    try:
        from self_curate.baselines.contracts import verify_receipt
        verify_receipt(receipt)
    except FormalError:
        raise
    except Exception as exc:
        raise FormalError("Selection receipt integrity failed: " + str(exc),
                          job_id=job["job_id"]) from exc
    if receipt.get("method") != job["method"]:
        raise FormalError("Selection receipt method differs from frozen job", job_id=job["job_id"],
                          expected=job["method"], actual=receipt.get("method"))
    if not plan.get("synthetic") and receipt.get("synthetic") is True:
        raise FormalError("Synthetic selection receipt forbidden in formal plan", job_id=job["job_id"])
    ids = _read_selected_ids(ids_path)
    if receipt.get("ids") is not None and list(receipt.get("ids")) != list(ids):
        raise FormalError("Selection receipt IDs differ from selected_ids.jsonl order",
                          job_id=job["job_id"])
    if len(ids) != len(set(ids)):
        raise FormalError("Selected IDs contain duplicates", job_id=job["job_id"])
    quota = int(job["quota"]["K"])
    if len(ids) != quota:
        raise FormalError("Selected IDs do not fill formal K", expected=quota, actual=len(ids),
                          job_id=job["job_id"])
    if receipt.get("quota") is not None and int(receipt["quota"]) != quota:
        raise FormalError("Selection receipt quota differs from frozen K", job_id=job["job_id"],
                          expected=quota, actual=receipt.get("quota"))
    contract, pool, legal_rows, legal_ids, content_hash, order_hash = _verify_legal_pool_job(plan, job)
    legal_set = set(legal_ids)
    outside = [i for i in ids if i not in legal_set]
    if outside:
        raise FormalError("Selection includes IDs outside frozen legal training pool",
                          job_id=job["job_id"], ids=outside[:5])
    if job["method"] == "gip_sc":
        # GIP binds its canonical pool content/order and source pool; the formal
        # target-job builder/gate verifies the full binding below.
        from self_curate.baselines.data import PoolView
        source = job.get("source_pool") or job["pool"]
        try:
            pool_view = PoolView.load(source)
        except Exception as exc:
            raise FormalError("GIP source pool cannot be loaded: " + str(exc), job_id=job["job_id"])
        expected_pool_hashes = {pool_view.fingerprint(),
                                PoolView.load(job["pool"]).fingerprint()}
        if receipt.get("pool_hash") not in expected_pool_hashes:
            raise FormalError("GIP receipt pool hash does not match frozen pool", job_id=job["job_id"])
    else:
        from self_curate.baselines.data import PoolView
        view = PoolView.load(job["pool"])
        if receipt.get("pool_hash") != view.fingerprint():
            raise FormalError("Selection receipt pool hash differs from frozen legal pool",
                              job_id=job["job_id"])
        if receipt.get("pool_rows") is not None and int(receipt["pool_rows"]) != len(legal_ids):
            raise FormalError("Selection receipt pool rows differ from legal denominator",
                              job_id=job["job_id"])
    artifact_dir = Path(selection_dir) / "selection"
    loaded_artifact = None
    if artifact_dir.exists():
        from self_curate.baselines.gip_sc.binding import strict_synthetic
        from self_curate.baselines.selection_artifact import load_selection_artifact
        loaded = load_selection_artifact(artifact_dir)
        loaded_artifact = loaded
        if loaded["ids"] != ids:
            raise FormalError("Selection artifact order differs from selected_ids.jsonl",
                              job_id=job["job_id"])
        metadata = loaded.get("metadata") or {}
        if "synthetic" not in metadata:
            raise FormalError("Selection artifact lacks explicit synthetic marker",
                              job_id=job["job_id"])
        marker = strict_synthetic(metadata.get("synthetic"), field="selection artifact synthetic")
        if not plan.get("synthetic") and marker:
            raise FormalError("Synthetic selection artifact forbidden in formal plan",
                              job_id=job["job_id"])
        if job["method"] == "gip_sc":
            binding = receipt.get("selection_binding") or \
                (receipt.get("artifacts") or {}).get("selection_binding") or \
                ((receipt.get("artifacts") or {}).get("gip_sc") or {}).get("selection_binding")
            if not isinstance(binding, dict):
                raise FormalError("GIP receipt lacks frozen selection binding", job_id=job["job_id"])
            from self_curate.baselines.gip_sc.binding import verify_binding
            verify_binding(binding, loaded=loaded, formal=not plan.get("synthetic"))
    elif job["method"] in ("gip_sc", "length"):
        raise FormalError("Selection lacks immutable selection artifact",
                          job_id=job["job_id"], method=job["method"])
    if job["method"] == "autoselection_k":
        _validate_autoselection_selection(job, plan, selection_dir, receipt, ids)
    if job["method"] == "length":
        _validate_length_selection(job, plan, loaded_artifact, receipt, ids)
    return receipt, ids, legal_rows, legal_ids


def _validate_length_selection(job, plan, loaded_artifact, receipt, ids):
    """Consume-time strict validation of target-model Length identity/order."""
    if not isinstance(loaded_artifact, dict):
        raise FormalError("Length selection lacks immutable selection artifact",
                          job_id=job["job_id"])
    from self_curate.baselines.data import PoolView
    from self_curate.baselines.length_identity import (
        load_length_asset, verify_length_selection_identity,
    )
    asset_path = job.get("length_asset")
    if not asset_path or not Path(asset_path).is_file():
        raise FormalError("Length target-model asset is missing at consumption",
                          job_id=job["job_id"], asset=asset_path, blocked=True)
    model_meta = ((plan.get("resolved_config") or {}).get("model_registry") or {}).get(
        job["model"]) or {}
    target_meta = {"hf": model_meta.get("hf"), "revision": model_meta.get("revision"),
                   "family": model_meta.get("family")}
    view = PoolView.load(job["pool"])
    try:
        loaded = load_length_asset(
            asset_path, view, target_model_key=job["model"], target_meta=target_meta,
            allow_synthetic=bool(plan.get("synthetic")))
    except Exception as exc:
        raise FormalError("Length asset identity/checksum failed at consumption: " + str(exc),
                          job_id=job["job_id"], blocked=True) from exc
    expected_binding = job.get("length_identity")
    if expected_binding is not None and loaded["binding"] != expected_binding:
        raise FormalError("Length asset binding differs from frozen job identity",
                          job_id=job["job_id"], blocked=True)
    metadata = loaded_artifact.get("metadata") or {}
    if metadata.get("length_identity") != loaded["binding"]:
        raise FormalError("Length selection artifact metadata differs from current asset binding",
                          job_id=job["job_id"], blocked=True)
    try:
        verified = verify_length_selection_identity(
            identity=loaded_artifact["identity"], binding=loaded["binding"],
            receipt=receipt, selected_ids=ids, rows_by_id=loaded["rows_by_id"],
            quota=int(job["quota"]["K"]), allow_synthetic=bool(plan.get("synthetic")))
    except Exception as exc:
        raise FormalError("Length selection identity/order verification failed: " + str(exc),
                          job_id=job["job_id"], blocked=True) from exc
    # Persist the exact ordered consumption binding inside selection output so
    # materialization/resume can revalidate without re-tokenizing.
    consumption = {
        "schema": "length-consumption-v1",
        "binding": loaded["binding"],
        "asset_sha256": loaded["file_sha256"],
        "selected_ids": list(ids),
        "selected_lengths": verified["selected_lengths"],
        "selected_answer_tokens": verified["selected_answer_tokens"],
        "ordered_ids_sha256": verified["ordered_ids_sha256"],
        "selection_identity_hash": loaded_artifact["identity"]["identity_hash"],
    }
    consumption["consumption_hash"] = digest(consumption)
    path = Path(job["selection_dir"]) / "length-consumption.json"
    if path.exists():
        if read(path) != consumption:
            raise FormalError("Length consumption evidence changed on disk",
                              job_id=job["job_id"], blocked=True)
    else:
        write(path, consumption)
    return consumption


def _selection_lock_path(selection_dir):
    return Path(str(selection_dir).rstrip("\\/") + ".selection.lock")


def _autoselection_selection_argv(plan, job, method_assets, config_path):
    """Build the dedicated formal AutoSelection CLI command (no mock path)."""
    selection_dir = Path(job["selection_dir"])
    features_manifest = job.get("features_manifest") or method_assets.get(
        "autoselection_features_manifest") or method_assets.get("features_manifest")
    if not (isinstance(features_manifest, (str, Path))
            and Path(features_manifest).is_file()):
        raise FormalError(
            "AutoSelection dedicated CLI/broker requires a versioned --features-manifest; "
            "missing asset blocks only this method", job_id=job["job_id"], blocked=True)
    broker_module = (job.get("broker_module") or method_assets.get("broker_module")
                     or "self_curate.baselines.autoselection.broker_entry")
    if not isinstance(broker_module, str) or not broker_module:
        raise FormalError("AutoSelection broker module is missing", job_id=job["job_id"],
                          blocked=True)
    search = copy.deepcopy(job.get("autoselection") or {})
    search.update({k: v for k, v in method_assets.items()
                   if k in ("max_evaluations", "n_lhs_seeds", "stagnation_patience",
                            "k_exploration", "engine") and v is not None})
    max_evaluations = int(search.get("max_evaluations", 15))
    n_lhs_seeds = int(search.get("n_lhs_seeds", 3))
    stagnation = int(search.get("stagnation_patience", 4))
    k_exploration = float(search.get("k_exploration", 1.5))
    if min(max_evaluations, n_lhs_seeds, stagnation) < 1:
        raise FormalError("AutoSelection search budgets must be positive",
                          job_id=job["job_id"], blocked=True)
    if search.get("engine") not in (None, "upstream"):
        raise FormalError("Formal AutoSelection only accepts the locked upstream engine",
                          job_id=job["job_id"], engine=search.get("engine"), blocked=True)
    argv = [
        "run-autoselection",
        "--config", str(config_path),
        "--pool", str(job["pool"]),
        "--features-manifest", str(features_manifest),
        "--broker-module", broker_module,
        "--out", str(selection_dir),
        "--engine", "upstream",
        "--seed", str(int(plan["seed"])),
        "--max-evaluations", str(max_evaluations),
        "--n-lhs-seeds", str(n_lhs_seeds),
        "--stagnation-patience", str(stagnation),
        "--k-exploration", str(k_exploration),
    ]
    return argv


def _validate_autoselection_selection(job, plan, selection_dir, receipt, ids):
    """Strict cross-check of the AutoSelection receipt and immutable artifact."""
    if receipt.get("model") != job["model"]:
        raise FormalError("AutoSelection receipt model differs from frozen job",
                          job_id=job["job_id"], expected=job["model"],
                          actual=receipt.get("model"))
    if receipt.get("profile") not in (None, "transferred_core"):
        raise FormalError("AutoSelection receipt profile differs", job_id=job["job_id"],
                          actual=receipt.get("profile"))
    if receipt.get("selection_mode") != "static_searched":
        raise FormalError("AutoSelection receipt is not a static searched selection",
                          job_id=job["job_id"])
    if receipt.get("synthetic") is not None and type(receipt.get("synthetic")) is not bool:
        raise FormalError("AutoSelection receipt synthetic marker must be boolean",
                          job_id=job["job_id"])
    artifact_dir = Path(selection_dir) / "selection"
    if not artifact_dir.exists():
        raise FormalError("AutoSelection receipt lacks immutable selection artifact",
                          job_id=job["job_id"])
    from self_curate.baselines.data import PoolView
    from self_curate.baselines.selection_artifact import load_selection_artifact
    from self_curate.baselines.reuse import pool_tokenization_identity
    loaded = load_selection_artifact(artifact_dir)
    view = PoolView.load(job["pool"])
    identity = loaded["identity"]
    metadata = loaded.get("metadata") or {}
    if loaded["ids"] != list(ids):
        raise FormalError("AutoSelection artifact order differs from selected_ids.jsonl",
                          job_id=job["job_id"])
    if identity.get("method") != "autoselection_k":
        raise FormalError("AutoSelection artifact method differs", job_id=job["job_id"])
    if identity.get("pool_sha256") != view.fingerprint() or receipt.get("pool_hash") != view.fingerprint():
        raise FormalError("AutoSelection artifact/receipt pool identity differs from frozen legal pool",
                          job_id=job["job_id"])
    if int(identity.get("quota", -1)) != int(job["quota"]["K"]):
        raise FormalError("AutoSelection artifact quota differs from frozen K",
                          job_id=job["job_id"])
    if identity.get("candidate_ids_sha256") != digest(sorted(ids)):
        raise FormalError("AutoSelection artifact selected-set hash differs", job_id=job["job_id"])
    tokenizer_hashes, template_hash = pool_tokenization_identity(view)
    if identity.get("tokenizer_hashes") != sorted(tokenizer_hashes):
        raise FormalError("AutoSelection artifact tokenizer identity differs from frozen pool",
                          job_id=job["job_id"])
    if template_hash is not None and identity.get("template_hash") != template_hash:
        raise FormalError("AutoSelection artifact template identity differs from frozen pool",
                          job_id=job["job_id"])
    if "synthetic" in metadata:
        from self_curate.baselines.gip_sc.binding import strict_synthetic
        marker = strict_synthetic(metadata.get("synthetic"), field="selection artifact synthetic")
        if plan.get("synthetic") is not True and marker:
            raise FormalError("Synthetic AutoSelection artifact forbidden in formal plan",
                              job_id=job["job_id"])
        if receipt.get("synthetic") is not None and marker != bool(receipt.get("synthetic")):
            raise FormalError("AutoSelection receipt/artifact synthetic markers disagree",
                              job_id=job["job_id"])
    extra = identity.get("extra") or {}
    expected = job.get("autoselection") or {}
    if expected.get("max_evaluations") is not None and extra.get("max_evaluations") is not None \
            and int(extra["max_evaluations"]) != int(expected["max_evaluations"]):
        raise FormalError("AutoSelection artifact evaluation budget differs from frozen job",
                          job_id=job["job_id"])
    if expected.get("seed") is not None and extra.get("seed") is not None \
            and int(extra["seed"]) != int(expected["seed"]):
        raise FormalError("AutoSelection artifact seed differs from frozen job",
                          job_id=job["job_id"])
    features_manifest = job.get("features_manifest")
    if features_manifest:
        path = Path(features_manifest)
        if not path.is_file():
            raise FormalError("Frozen AutoSelection features manifest is missing",
                              job_id=job["job_id"])
        manifest_body = read(path)
        features_id = manifest_body.get("features_id")
        if extra.get("features_identity") and features_id and extra["features_identity"] != features_id:
            raise FormalError("AutoSelection artifact feature identity differs from frozen manifest",
                              job_id=job["job_id"])
    if extra.get("evaluated_ids_sha256") is not None and \
            extra["evaluated_ids_sha256"] != digest(list(ids)):
        raise FormalError("AutoSelection evaluated artifact ID hash differs from published IDs",
                          job_id=job["job_id"])
    return loaded


def _ensure_selection(job, plan, allow_synthetic):
    """Consume a frozen baseline selection; generate via existing CLI only when absent."""
    selection_dir = Path(job["selection_dir"])
    receipt_path = selection_dir / "selection_receipt.json"
    ids_path = selection_dir / "selected_ids.jsonl"
    method = job["method"]
    config_path = job.get("baseline_config")
    resolved = plan.get("resolved_config") or {}
    selection_assets = resolved.get("selection_assets") or {}
    asset_key = method + ":" + str(job.get("dataset")) + ":" + str(job.get("model"))
    method_assets = copy.deepcopy(selection_assets.get(asset_key) or
                                  selection_assets.get(method) or {})

    def _asset_ready(path):
        return bool(path and Path(path).is_file())

    def _build_argv(resume=False):
        if not config_path:
            raise FormalError("Baseline job has no adapted config", job_id=job["job_id"])
        if method == "autoselection_k":
            argv = _autoselection_selection_argv(plan, job, method_assets, config_path)
            if resume:
                argv = argv + ["--resume"]
            return argv
        argv = ["select", "--config", str(config_path), "--pool", str(job["pool"]),
                "--method", method, "--out", str(selection_dir)]
        if method == "gip_sc":
            vector_manifest = job.get("vector_manifest") or method_assets.get("vector_manifest")
            vector_path = Path(vector_manifest) if vector_manifest else None
            if vector_path is None or not (
                    vector_path.is_file() or
                    (vector_path.is_dir() and (vector_path / "manifest.json").is_file())):
                raise FormalError(
                    "GIP+SC formal selection needs a prepared --vector-manifest; "
                    "missing vector/encoder assets", job_id=job["job_id"], blocked=True)
            argv += ["--vector-manifest", str(vector_manifest)]
        elif method in ("less", "nice"):
            features_manifest = job.get("features_manifest") or method_assets.get("features_manifest")
            if not _asset_ready(features_manifest):
                raise FormalError(
                    method + " needs a frozen --features-manifest with cached warmup "
                    "checkpoints and candidate gradients; missing assets",
                    job_id=job["job_id"], blocked=True)
            argv += ["--features-manifest", str(features_manifest)]
            if method_assets.get("expected_model_hash"):
                argv += ["--expected-model-hash", str(method_assets["expected_model_hash"])]
        elif method == "autoselection_k":
            # Handled by the dedicated run-autoselection entry above; generic
            # select with --mock is intentionally never used here.
            raise FormalError("Unreachable AutoSelection generic select branch",
                              job_id=job["job_id"], blocked=True)
        elif method == "claude_code_fixed_pool":
            raise FormalError(
                "Claude Code selection requires the verified Claude CLI receipt or an "
                "imported completed immutable selection; assets=true is not a resource",
                job_id=job["job_id"], blocked=True)
        elif method == "length":
            length_asset = job.get("length_asset")
            if not (isinstance(length_asset, (str, Path))
                    and Path(length_asset).is_file()):
                raise FormalError(
                    "Length selection requires the frozen target-model length asset",
                    job_id=job["job_id"], blocked=True)
            argv += ["--length-asset", str(length_asset)]
        elif method == "superfiltering":
            scorer = method_assets.get("superfiltering_scorer")
            if scorer is not None:
                adapted = read(config_path)
                adapted.setdefault("methods", {}).setdefault("superfiltering", {}).setdefault(
                    "scorer", {}).update(copy.deepcopy(scorer))
                tmp_cfg = selection_dir.parent / (
                    ".selection-config-" + _safe_name(job["job_id"]) + ".json")
                write(tmp_cfg, adapted)
                argv[argv.index("--config") + 1] = str(tmp_cfg)
        return argv

    def _validate_complete():
        if not receipt_path.is_file() or not ids_path.is_file():
            raise FormalError("Frozen selection directory is incomplete: " + str(selection_dir),
                              job_id=job["job_id"])
        receipt, ids, legal_rows, legal_ids = _validate_selection(
            plan, job, selection_dir, receipt_path, ids_path, allow_synthetic)
        return selection_dir, receipt_path, ids_path, receipt, ids

    def _mark_synthetic_context():
        if plan.get("synthetic") and receipt_path.is_file():
            receipt = read(receipt_path)
            if receipt.get("synthetic") is False:
                write(selection_dir / "formal-synthetic-context.json",
                      {"synthetic": True, "plan_phase": "synthetic_local_fixture"})

    if method == "gip_sc":
        # GIP+SC publishing lock is owned exactly once by the existing CLI
        # (_cmd_select_gip).  Only the CLI's final complete marker means the
        # output is published; partial files are never rejected or inspected
        # here.  Calling the CLI with a missing complete marker is safe under
        # concurrency: the CLI blocks on its own process lock, recovers a valid
        # partial publish or cache-hits the completed artifact.
        complete_marker = selection_dir / "complete.json"
        if complete_marker.is_file():
            if not receipt_path.is_file() or not ids_path.is_file():
                raise FormalError("GIP selection complete marker exists without receipt/IDs",
                                  job_id=job["job_id"], path=str(selection_dir))
            return _validate_complete()
        if job.get("blockers"):
            raise FormalError("Baseline selection blocked: " + ", ".join(job["blockers"]),
                              job_id=job["job_id"], blocked=True)
        if not config_path:
            raise FormalError("Baseline job has no adapted config", job_id=job["job_id"])
        from self_curate.baselines.cli import main as baseline_main
        argv = _build_argv()
        code = baseline_main(argv)
        if code != 0:
            raise FormalError("Baseline selection failed: " + str(method), job_id=job["job_id"],
                              exit_code=code)
        _mark_synthetic_context()
        if not complete_marker.is_file() or not receipt_path.is_file() or not ids_path.is_file():
            raise FormalError("GIP selection CLI did not publish a complete output",
                              job_id=job["job_id"], path=str(selection_dir))
        return _validate_complete()

    # Other methods keep the outer exclusive publisher lock; a waiter acquires
    # the lock first, then validates the completed artifact (never partial files).
    selection_dir.parent.mkdir(parents=True, exist_ok=True)
    from self_curate.baselines.cli import _selection_process_lock
    with _selection_process_lock(selection_dir):
        complete_marker = selection_dir / "complete.json"
        if complete_marker.is_file() and receipt_path.is_file() and ids_path.is_file():
            return _validate_complete()
        partial_markers = [receipt_path, ids_path, selection_dir / "selection", complete_marker]
        if method == "autoselection_k":
            partial_markers.extend([
                selection_dir / "search-state.json",
                selection_dir / "search-stop.json",
                selection_dir / "search_log.jsonl",
                selection_dir / "search-summary.json",
                selection_dir / "api-ledger.jsonl",
            ])
        has_partial = any(path.exists() for path in partial_markers)
        resume_arg = False
        if has_partial:
            if method == "autoselection_k" and (
                    (selection_dir / "search-state.json").is_file() or
                    (selection_dir / "search_log.jsonl").is_file()):
                # Persistent search state/log + API ledger: resume without resetting
                # action/budget/correction history; never reuse partial as completed.
                resume_arg = True
            else:
                # Preserve any partial non-complete directory as an attempt snapshot;
                # content-addressed score/gradient caches remain reusable.
                attempt_dir = selection_dir.parent / "attempts" / (
                    selection_dir.name + "-interrupted-" + run_id())
                attempt_dir.parent.mkdir(parents=True, exist_ok=True)
                selection_dir.rename(attempt_dir)
                write(selection_dir.parent / "attempts" / (attempt_dir.name + ".json"), {
                    "schema": "baseline-selection-interrupted-attempt-v1",
                    "selection_dir": str(selection_dir.resolve()),
                    "preserved_attempt_dir": str(attempt_dir.resolve()),
                    "method": method, "job_id": job["job_id"],
                    "reason": "incomplete_pre_complete_publication_preserved_not_used_as_asset",
                    "resume_uses_content_addressed_score_gradient_caches": True,
                })
                selection_dir.mkdir(parents=True, exist_ok=True)
        if job.get("blockers"):
            raise FormalError("Baseline selection blocked: " + ", ".join(job["blockers"]),
                              job_id=job["job_id"], blocked=True)
        if not config_path:
            raise FormalError("Baseline job has no adapted config", job_id=job["job_id"])
        from self_curate.baselines.cli import main as baseline_main
        argv = _build_argv(resume=resume_arg)
        code = baseline_main(argv)
        if code != 0:
            raise FormalError("Baseline selection failed: " + str(method), job_id=job["job_id"],
                              exit_code=code)
        _mark_synthetic_context()
        if not (selection_dir / "complete.json").is_file():
            raise FormalError("Baseline selection CLI did not publish complete marker",
                              job_id=job["job_id"], path=str(selection_dir))
        return _validate_complete()


# --------------------------------------------------------------------------- final evaluation / branch state

def _extract_final_model(trained):
    if isinstance(trained, dict) and trained.get("epoch_checkpoints"):
        last = trained["epoch_checkpoints"][-1]
        if isinstance(last, dict):
            model = last.get("model") or last
            if isinstance(model, dict) and model.get("identity"):
                return copy.deepcopy(model)
    if isinstance(trained, dict) and trained.get("identity"):
        return copy.deepcopy(trained)
    if isinstance(trained, dict) and trained.get("model_ref"):
        ref = trained["model_ref"]
        if isinstance(ref, dict) and ref.get("model_hash"):
            merged = copy.deepcopy(ref)
            merged.setdefault("identity", merged.get("model_hash"))
            return merged
    return None


def _wrap_eval_state(value):
    if isinstance(value, dict) and isinstance(value.get("result"), dict):
        return value
    return {"result": value, "metrics": _result_metrics(value) if isinstance(value, dict) else "missing"}


def _verify_saved_evaluation(backend, entry):
    wrapped = _wrap_eval_state(entry)
    result = wrapped["result"]
    if hasattr(backend, "verify_result"):
        backend.verify_result(result)
    elif result.get("path") and Path(result["path"]).is_file():
        if sha(result["path"]) != result.get("sha256"):
            raise FormalError("Saved evaluation result changed: " + str(result["path"]))
    return wrapped


def _evaluate_final_benchmark(plan, job, backend, config, final_model, benchmark, output,
                              *, resume):
    from self_curate.experiments.ordinary.sampling_metrics import evaluate as evaluate_samples
    if final_model is None:
        raise FormalError("Branch has no final model to evaluate", job_id=job["job_id"])
    train_job = {
        "job_id": job["job_id"], "method": job.get("method", "baseline"),
        "model": job["model"], "domain": job.get("domain"),
        "dataset": job.get("dataset"), "seed": int(plan["seed"]),
        "data": job.get("_data_path"), "data_sha256": job.get("_data_sha256"),
        "ids": list(job.get("_data_ids") or ()), "count": len(job.get("_data_ids") or ()),
        "benchmarks": [benchmark],
    }
    result = evaluate_samples(backend, train_job, config, final_model, benchmark, output,
                              resume=resume)
    if hasattr(backend, "verify_result"):
        backend.verify_result(result)
    metrics = _result_metrics(result)
    sampling = ((plan.get("resolved_config") or {}).get("sampling_metrics") or {}).get(benchmark)
    if sampling is not None:
        if not isinstance(metrics, dict):
            raise FormalError("Repeated-sampling benchmark produced no metrics receipt: " + benchmark,
                              job_id=job["job_id"])
        samples = int(sampling.get("samples", 0))
        expected_components = samples + (1 if sampling.get("include_greedy") else 0)
        if len(result.get("components") or []) != expected_components:
            raise FormalError("Repeated-sampling evaluation did not execute all independent draws",
                              benchmark=benchmark, expected=expected_components,
                              actual=len(result.get("components") or []))
        if sampling.get("include_greedy"):
            if "greedy_pass@1" not in metrics or "pass@1" not in metrics:
                raise FormalError("Independent greedy evaluation metric missing", benchmark=benchmark)
            greedy_result = None
            body = read(result["path"])
            for component in body.get("components") or []:
                # Components order corresponds to greedy first when enabled.
                greedy_result = component
                break
            if greedy_result is None:
                raise FormalError("Independent greedy component was not recorded", benchmark=benchmark)
        for k in sampling.get("pass_k") or []:
            if ("pass@" + str(k)) not in metrics:
                raise FormalError("pass@k metric missing", benchmark=benchmark, k=k)
        if ("avg@" + str(samples)) not in metrics:
            raise FormalError("avg@n metric missing", benchmark=benchmark)
    return {"result": result, "metrics": metrics}


def _branch_cost(trained, plan, round_costs=None):
    missing = {"status": "missing", "wall_seconds": "missing", "gpu_hours": "missing",
               "api_usage": "missing", "monetary_cost": "missing",
               "shared_cost": "missing", "incremental_cost": "missing", "total_cost": "missing"}
    cost = copy.deepcopy(missing)
    if round_costs is not None:
        # Ablation branches execute multiple independent outer SFT rounds.  Each
        # round's committed checkpoint cost receipt already accumulates any
        # resume time inside that round, so take exactly one final cost per
        # round and never add earlier checkpoints from the same round.
        if not isinstance(round_costs, (list, tuple)) or not round_costs:
            raise FormalError("Ablation branch round cost receipts are missing")
        seen_rounds = []
        total_gpu_hours = 0.0
        for item in round_costs:
            if not isinstance(item, dict):
                raise FormalError("Ablation round cost receipt entry is invalid")
            round_no = item.get("round")
            if isinstance(round_no, bool) or not isinstance(round_no, int):
                raise FormalError("Ablation round cost receipt lacks an integer round")
            if round_no in seen_rounds:
                raise FormalError("Ablation round cost receipt repeats a round", round=round_no)
            seen_rounds.append(round_no)
            raw_path = item.get("cost_receipt")
            expected_sha = item.get("cost_receipt_hash")
            if not isinstance(raw_path, str) or not raw_path or \
                    not isinstance(expected_sha, str) or not expected_sha:
                raise FormalError("Ablation round cost receipt path/hash is missing",
                                  round=round_no)
            path = Path(raw_path)
            if path.is_symlink() or not path.is_file():
                raise FormalError("Ablation round cost receipt is missing",
                                  round=round_no, path=str(path))
            if sha(path) != expected_sha:
                raise FormalError("Ablation round cost receipt changed",
                                  round=round_no, path=str(path))
            body = read(path)
            if not isinstance(body, dict):
                raise FormalError("Ablation round cost receipt must be an object",
                                  round=round_no)
            gpu_hours = body.get("gpu_hours")
            if not _is_number(gpu_hours) or not math.isfinite(float(gpu_hours)):
                raise FormalError("Ablation round cost receipt has invalid gpu_hours",
                                  round=round_no)
            total_gpu_hours += float(gpu_hours)
        if sorted(seen_rounds) != list(range(1, len(round_costs) + 1)):
            raise FormalError("Ablation round cost receipts are not a complete round sequence",
                              rounds=sorted(seen_rounds))
        cost["status"] = "recorded"
        cost["scope"] = "outer_sft_training_rounds_only"
        cost["gpu_hours"] = total_gpu_hours
        cost["incremental_cost"] = total_gpu_hours
        # Shared/search/evaluation/monetary costs are not verified here, so a
        # branch all-in total remains explicitly missing rather than reusing
        # the final round's training cost.
        cost["shared_cost"] = "missing"
        cost["search_cost"] = "missing"
        cost["evaluation_cost"] = "missing"
        cost["total_cost"] = "missing"
        return cost
    found = False
    if isinstance(trained, dict):
        candidates = []
        model = trained
        if trained.get("epoch_checkpoints"):
            last = trained["epoch_checkpoints"][-1]
            if isinstance(last, dict):
                model = last.get("model") or last
        if isinstance(model, dict):
            if isinstance(model.get("training_cost"), dict):
                candidates.append(model["training_cost"])
            for key in ("training_cost_path", "cost_path"):
                if model.get(key) and Path(model[key]).is_file():
                    candidates.append(read(model[key]))
    for body in candidates:
        if not isinstance(body, dict):
            continue
        found = True
        for key in ("wall_seconds", "gpu_hours", "api_usage", "monetary_cost"):
            if key in body and body[key] is not None:
                cost[key] = body[key]
    if found:
        cost["status"] = "recorded"
        if isinstance(cost.get("gpu_hours"), (int, float)) and not isinstance(cost.get("gpu_hours"), bool):
            cost["incremental_cost"] = cost["gpu_hours"]
            cost["total_cost"] = cost["gpu_hours"]
        if cost.get("shared_cost") == "missing":
            cost["shared_cost"] = "unavailable_for_invariant_shared_package"
    return cost


def _write_branch_receipt(plan, job, branch_dir, state, state_path, *, trained=None,
                          final_model=None, extra=None, round_costs=None):
    frozen_job = {key: value for key, value in job.items() if not key.startswith("_")}
    body = {
        "schema": "ordinary-exp002-formal-branch-v1",
        "plan_hash": plan["plan_hash"],
        "job_id": job["job_id"],
        "job_hash": digest(frozen_job),
        "kind": job.get("kind"),
        "model": job["model"],
        "dataset": job["dataset"],
        "domain": job.get("domain"),
        "method": job.get("method"),
        "variant": job.get("variant"),
        "learning_rate": job.get("learning_rate"),
        "epochs": job.get("training", {}).get("epochs"),
        "round_epochs": job.get("round_epochs"),
        "framework_epoch_policy": (plan.get("resolved_config") or {}).get(
            "framework_epoch_policy", "legacy_per_round"),
        "protocol_revision": (plan.get("resolved_config") or {}).get("protocol_revision"),
        "dataset_epochs": plan.get("dataset_epochs"),
        "framework_identity": job.get("framework_identity"),
        "reuse_of_job_id": job.get("reuse_of_job_id"),
        "reuse_status": job.get("reuse_status"),
        "training_contract": state.get("training"),
        "selection_key": job.get("selection_key"),
        "selection_receipt_hash": state.get("selection_receipt_hash"),
        "manifest_ids": state.get("manifest_ids"),
        "manifest_order_hash": state.get("manifest_order_hash"),
        "data_sha256": state.get("data_sha256"),
        "final_model": final_model,
        "evaluations": state.get("evaluations") or {},
        "evaluation_errors": state.get("evaluation_errors") or {},
        "pending_benchmark": state.get("pending_benchmark"),
        "training_complete": bool(state.get("training_complete")),
        "evaluation_complete": bool(state.get("evaluation_complete")),
        "complete": bool(state.get("training_complete") and state.get("evaluation_complete")),
        "cost": state.get("cost") or _branch_cost(trained, plan, round_costs=round_costs),
        "exposure": state.get("exposure"),
        "synthetic": bool(plan.get("synthetic")),
        "formal": not bool(plan.get("synthetic")),
        "final_benchmark_visible_to_selection": False,
        "final_benchmark_visible_to_roles": False,
    }
    if extra:
        body.update(copy.deepcopy(extra))
    body["receipt_hash"] = digest(body)
    receipt_path = Path(branch_dir) / "branch-receipt.json"
    write(receipt_path, body)
    state["receipt"] = str(receipt_path.resolve())
    state["receipt_hash"] = sha(receipt_path)
    state["complete"] = body["complete"]
    state["training_complete"] = body["training_complete"]
    state["evaluation_complete"] = body["evaluation_complete"]
    write(state_path, state)
    return receipt_path, body


def _finalize_branch(plan, job, *, backend, config, trained, branch_dir, state_path,
                     state, resume, runtime=None, extra_state=None, extra_receipt=None,
                     round_costs=None):
    branch_dir = Path(branch_dir)
    final_model = _extract_final_model(trained)
    if final_model is None:
        state["training_complete"] = False
        state["evaluation_complete"] = False
        state["complete"] = False
        write(state_path, state)
        return {"job_id": job["job_id"], "status": "incomplete",
                "error": "trainer returned no explicit final model identity",
                "evidence_path": str(branch_dir.resolve())}
    if hasattr(backend, "verify_model") and backend.kind == "real":
        try:
            backend.verify_model(final_model)
        except Exception as exc:
            state["training_complete"] = False
            write(state_path, state)
            return {"job_id": job["job_id"], "status": "failed",
                    "error": "final model verification failed: " + str(exc),
                    "evidence_path": str(branch_dir.resolve())}
    model_identity = final_model.get("identity") or final_model.get("weights_hash")
    if not model_identity:
        return {"job_id": job["job_id"], "status": "incomplete",
                "error": "final model lacks identity", "evidence_path": str(branch_dir.resolve())}
    state["final_model_identity"] = model_identity
    state["final_model_path"] = final_model.get("base_path") or final_model.get("adapter")
    state["training_complete"] = True
    if extra_state:
        state.update(copy.deepcopy(extra_state))
    state["cost"] = _branch_cost(trained, plan, round_costs=round_costs)
    write(state_path, state)
    evaluations = state.setdefault("evaluations", {})
    for benchmark in job.get("benchmarks", []):
        if benchmark in evaluations:
            try:
                wrapped = _verify_saved_evaluation(backend, evaluations[benchmark])
                evaluations[benchmark] = wrapped
            except Exception as exc:
                state["evaluation_complete"] = False
                write(state_path, state)
                return {"job_id": job["job_id"], "status": "failed",
                        "error": "saved evaluation receipt changed: " + str(exc),
                        "evidence_path": str(branch_dir.resolve())}
            continue
        output = branch_dir / "benchmarks" / _safe_name(benchmark)
        try:
            wrapped = _evaluate_final_benchmark(
                plan, job, backend, config, final_model, benchmark, output, resume=resume)
        except Exception as exc:
            state["evaluation_complete"] = False
            state["complete"] = False
            state["pending_benchmark"] = benchmark
            errors = state.setdefault("evaluation_errors", {})
            errors[benchmark] = {
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "resumable": True,
                "partial_results_preserved": True,
                "timestamp_run_id": run_id(),
            }
            write(state_path, state)
            _write_branch_receipt(plan, job, branch_dir, state, state_path,
                                  trained=trained, final_model=final_model, extra=extra_receipt,
                                  round_costs=round_costs)
            return {"job_id": job["job_id"], "status": "incomplete",
                    "error": "final benchmark evaluation failed/bocked at " + benchmark + ": " + str(exc),
                    "pending_benchmark": benchmark,
                    "evidence_path": str(branch_dir.resolve())}
        evaluations[benchmark] = wrapped
        if isinstance(state.get("evaluation_errors"), dict):
            state["evaluation_errors"].pop(benchmark, None)
        write(state_path, state)
    state["evaluation_complete"] = True
    state["complete"] = True
    state.pop("pending_benchmark", None)
    receipt_path, receipt = _write_branch_receipt(
        plan, job, branch_dir, state, state_path, trained=trained,
        final_model=final_model, extra=extra_receipt, round_costs=round_costs)
    return {"job_id": job["job_id"], "status": "completed",
            "evidence_path": str(branch_dir.resolve()),
            "receipt_hash": sha(receipt_path),
            "final_model_identity": model_identity,
            "evaluation_metrics": {b: v.get("metrics") for b, v in evaluations.items()}}


# --------------------------------------------------------------------------- ablation bundles

def _find_job(plan, job_or_id):
    if isinstance(job_or_id, dict):
        job = job_or_id
        match = next((j for j in plan.get("jobs") or [] if j.get("job_id") == job.get("job_id")), None)
        if match is None:
            raise FormalError("Job is not in frozen plan", job_id=job.get("job_id"))
        if digest(job) != digest(match):
            raise FormalError("Job differs from frozen plan", job_id=job.get("job_id"))
        return match
    for job in plan.get("jobs") or []:
        if job.get("job_id") == job_or_id:
            return job
    raise FormalError("Unknown formal job: " + str(job_or_id))


def _validate_ablation_bundle(plan, job, *, runtime=None, backend=None, draft=False):
    if job.get("kind") != "ablation":
        raise FormalError("Not an ablation job", job_id=job.get("job_id"))
    _verify_legal_pool_job(plan, job)
    _training_contract_values(plan, job)
    # Path isolation from the frozen job.
    expected_bundle_path = (Path(job["bundles_root"]) / job["ablation_entry_key"] /
                            "bundle" / "bundle.json").resolve()
    actual_bundle_path = Path(job["bundle_path"]).resolve()
    if actual_bundle_path != expected_bundle_path:
        raise FormalError("Ablation job bundle_path is not isolated under its frozen root",
                          job_id=job["job_id"], expected=str(expected_bundle_path),
                          actual=str(actual_bundle_path))
    expected_bundle_dir = expected_bundle_path.parent
    if Path(job["bundle_dir"]).resolve() != expected_bundle_dir:
        raise FormalError("Ablation bundle_dir differs from frozen path", job_id=job["job_id"])
    peers = [j for j in plan.get("jobs") or [] if j.get("kind") == "ablation"
             and j.get("job_id") != job.get("job_id")]
    for peer in peers:
        if Path(peer["bundle_path"]).resolve() == actual_bundle_path or \
                Path(peer["bundle_dir"]).resolve() == expected_bundle_dir or \
                Path(peer["run_dir"]).resolve() == Path(job["run_dir"]).resolve():
            raise FormalError("Ablation job shares bundle/run path with another frozen job",
                              job_id=job["job_id"], peer=peer["job_id"])
        if peer.get("bundles_root") == job.get("bundles_root") and \
                peer.get("ablation_entry_key") == job.get("ablation_entry_key"):
            raise FormalError("Ablation bundles_root/entry_key is not isolated per frozen job",
                              job_id=job["job_id"], peer=peer["job_id"])
    ablation_plan_path = Path(job["ablation_plan"])
    if not ablation_plan_path.is_file():
        raise FormalError("Ablation plan is missing: " + str(ablation_plan_path))
    from self_curate.experiments.ordinary import exp002_ablation as ablation
    ablation_plan = ablation.load_plan(ablation_plan_path)
    if ablation_plan.get("plan_hash") != job.get("ablation_plan_hash"):
        raise FormalError("Ablation plan hash differs from frozen job", job_id=job.get("job_id"))
    entry = next((e for e in ablation_plan.get("entries") or []
                  if e.get("key") == job.get("ablation_entry_key")), None)
    if entry is None or entry.get("model") != job["model"] or \
            entry.get("variant") != job.get("variant"):
        raise FormalError("Ablation entry identity differs from frozen job", job_id=job.get("job_id"))
    if entry.get("profile") != "full" or entry.get("inner_mode") != job.get("inner_mode") or \
            bool(entry.get("trace_enabled")) != bool(job.get("trace_enabled")):
        raise FormalError("Ablation entry protocol differs from frozen job", job_id=job.get("job_id"))
    if actual_bundle_path.is_file() is False:
        raise FormalError("Ablation bundle is missing: " + str(actual_bundle_path),
                          job_id=job["job_id"], blocked=True)
    bundle = read(actual_bundle_path)
    if bundle.get("ablation_variant") != job["variant"] or \
            bundle.get("ablation_profile") != "full":
        raise FormalError("Ablation bundle variant/profile differs from frozen job",
                          job_id=job["job_id"])
    if bundle.get("inner_mode") != job.get("inner_mode") or \
            bool(bundle.get("trace_enabled")) != bool(job.get("trace_enabled")):
        raise FormalError("Ablation bundle inner protocol differs from frozen job",
                          job_id=job["job_id"])
    if bundle.get("plan_hash") != job.get("ablation_plan_hash") or \
            bundle.get("plan_entry_key") != job.get("ablation_entry_key"):
        raise FormalError("Ablation bundle belongs to another frozen plan/entry",
                          job_id=job["job_id"])
    if bundle.get("after_training_model") is not True:
        raise FormalError("Ablation bundle is not after-training-model protocol",
                          job_id=job["job_id"])
    if not plan.get("synthetic"):
        if bundle.get("test_profile") or bundle.get("synthetic"):
            raise FormalError("Synthetic ablation bundle on a formal plan")
        if not draft and (not plan.get("approved") or bundle.get("approved") is not True or
                          not bundle.get("site_approval")):
            raise FormalError("Formal ablation bundle requires plan/site approval",
                              job_id=job["job_id"])
    else:
        if bundle.get("test_profile") is not True:
            raise FormalError("Synthetic plan requires explicitly test-profile ablation bundle",
                              job_id=job["job_id"])
    block = bundle.get("shared_init")
    if not isinstance(block, dict):
        raise FormalError("Ablation bundle has no shared initialization consumer block",
                          job_id=job["job_id"])
    if Path(block.get("root", "")).resolve() != Path(job["shared_root"]).resolve():
        raise FormalError("Ablation bundle consumes another shared_root", job_id=job["job_id"])
    from self_curate.experiments.ordinary.ablation_shared import (
        load_shared, validate_bundle_shared,
    )
    try:
        shared = validate_bundle_shared(bundle)
    except Exception as exc:
        raise FormalError("Ablation bundle shared_init validation failed: " + str(exc),
                          job_id=job["job_id"]) from exc
    model_meta = (plan.get("resolved_config", {}).get("model_registry") or {}).get(job["model"]) or {}
    if shared.get("model") != job["model"]:
        raise FormalError("Shared package model differs from frozen job", job_id=job["job_id"])
    if shared.get("profile") != "full" or int(shared.get("seed", -1)) != int(plan["seed"]):
        raise FormalError("Shared package profile/seed differs from frozen job", job_id=job["job_id"])
    if shared.get("family") and model_meta.get("family") and shared["family"] != model_meta["family"]:
        raise FormalError("Shared package family differs from frozen model registry",
                          job_id=job["job_id"])
    contract, pool, legal_rows, legal_ids, content_hash, order_hash = _verify_legal_pool_job(plan, job)
    if int(shared["pool"]["train_size"]) != len(legal_rows):
        raise FormalError("Shared package training pool size differs from legal N",
                          job_id=job["job_id"], shared=shared["pool"]["train_size"],
                          legal=len(legal_rows))
    shared_root_model = Path(shared["_root"])
    manifest = read(shared_root_model / "manifest.json")
    if not plan.get("synthetic"):
        if manifest.get("synthetic") or bundle.get("missing_assets"):
            raise FormalError("Incomplete or synthetic formal ablation assets")
        _formal_framework_assets(bundle, job)
    train_path = shared_root_model / manifest["pool"]["path"] / "train.jsonl"
    if not train_path.is_file() or sha(train_path) != manifest["pool"]["train_hash"]:
        raise FormalError("Shared package train.jsonl changed or missing", job_id=job["job_id"])
    train_rows = _rows_from_jsonl(train_path)
    if [r.get("id") for r in train_rows] != legal_ids or \
            digest({r["id"]: digest(r) for r in train_rows}) != content_hash:
        raise FormalError("Shared package training rows differ from legal pool content/order",
                          job_id=job["job_id"])
    quota = job.get("quota") or {}
    if bundle.get("quota") != quota or bundle.get("round_budgets") != quota.get("quotas"):
        raise FormalError("Ablation bundle quota/round budgets differ from frozen job",
                          job_id=job["job_id"])
    if int(bundle.get("pool_size", -1)) != len(legal_rows):
        raise FormalError("Ablation bundle pool_size differs from legal N", job_id=job["job_id"])
    if (bundle.get("epoch_policy") or {}).get("epochs") != int(job["training"]["epochs"]):
        raise FormalError("Ablation bundle epoch_policy differs from frozen job epochs",
                          job_id=job["job_id"])
    if int(job.get("round_epochs", job["training"]["epochs"])) != int(job["training"]["epochs"]):
        raise FormalError("Ablation job round_epochs differs from training epochs",
                          job_id=job["job_id"])
    job_policy = (plan.get("resolved_config") or {}).get("framework_epoch_policy", "legacy_per_round")
    if bundle.get("epoch_policy", {}).get("framework_epoch_policy", job_policy) != job_policy:
        raise FormalError("Ablation bundle epoch policy differs from frozen job policy",
                          job_id=job["job_id"])
    if bundle.get("nice_rollouts") is not None and int(bundle["nice_rollouts"]) != int(job["nice_rollouts"]):
        raise FormalError("Ablation bundle nice_rollouts differs from frozen job", job_id=job["job_id"])
    if bundle.get("dev_per_skill") is not None and int(bundle["dev_per_skill"]) != int(job["dev_per_skill"]):
        raise FormalError("Ablation bundle dev_per_skill differs from frozen job", job_id=job["job_id"])
    bundle_config = bundle.get("config")
    if not isinstance(bundle_config, dict):
        raise FormalError("Ablation bundle config is not embedded object", job_id=job["job_id"])
    if bundle_config.get("model") != job["model"]:
        raise FormalError("Ablation bundle config model differs from frozen job", job_id=job["job_id"])
    from .framework_three_model import validate_bundle_route
    if bundle.get("model_profile") != job["model"] or \
            bundle.get("model_family") != model_meta.get("family"):
        raise FormalError("Ablation bundle model profile/family differs from frozen job",
                          job_id=job["job_id"])
    try:
        validate_bundle_route(bundle, model_key=job["model"])
    except Exception as exc:
        raise FormalError("Ablation bundle agent route validation failed: " + str(exc),
                          job_id=job["job_id"]) from exc
    resolved_guided = (plan.get("resolved_config") or {}).get("guided_forms")
    if resolved_guided is not None:
        from self_curate.agents.knowledge_forms import (
            guided_block_from_config, resolve_domain, GUIDED_FORMS_PROTOCOL,
            KNOWLEDGE_FORMS_VERSION,
        )
        try:
            expected_guided = guided_block_from_config({"guided_forms": resolved_guided})
            actual_guided = guided_block_from_config(
                {"guided_forms": bundle.get("guided_forms")})
            cfg_guided = guided_block_from_config(
                {"guided_forms": bundle_config.get("guided_forms")})
            canonical_domain = resolve_domain(config_domain=job["domain"])
        except Exception as exc:
            raise FormalError("Ablation guided_forms block is invalid: " + str(exc),
                              job_id=job["job_id"]) from exc
        if not expected_guided or not expected_guided.get("enabled") or                 not actual_guided or not actual_guided.get("enabled") or                 not cfg_guided or not cfg_guided.get("enabled"):
            raise FormalError("Ablation guided_forms must be enabled consistently",
                              job_id=job["job_id"])
        if expected_guided.get("domain") not in (None, canonical_domain):
            raise FormalError("Formal guided_forms domain differs from job domain",
                              job_id=job["job_id"])
        for key in ("protocol", "knowledge_forms_version"):
            if not (expected_guided.get(key) == actual_guided.get(key) == cfg_guided.get(key)):
                raise FormalError("Ablation guided_forms " + key + " differs across config/bundle",
                                  job_id=job["job_id"])
        if actual_guided.get("domain") != canonical_domain or cfg_guided.get("domain") != canonical_domain:
            raise FormalError("Ablation guided_forms domain binding differs from job",
                              job_id=job["job_id"])
        if bundle.get("interaction_protocol") != GUIDED_FORMS_PROTOCOL or                 bundle_config.get("interaction_protocol") not in (None, GUIDED_FORMS_PROTOCOL) or                 bundle.get("knowledge_forms_version") != KNOWLEDGE_FORMS_VERSION:
            raise FormalError("Ablation bundle new guided protocol fields are inconsistent",
                              job_id=job["job_id"])
    elif bundle.get("guided_forms") is not None or bundle.get("interaction_protocol") == "guided-knowledge-forms-v1":
        raise FormalError("Old frozen plan cannot consume a guided_forms bundle",
                          job_id=job["job_id"])
    if int(bundle_config.get("seed", plan["seed"])) != int(plan["seed"]):
        raise FormalError("Ablation bundle config seed differs from frozen plan", job_id=job["job_id"])
    bundle_training = bundle_config.get("training") or {}
    job_training = _training_contract_values(plan, job)
    for key in ("world_size", "micro_batch_size", "gradient_accumulation_steps",
                "global_batch_size", "max_length", "epochs", "learning_rate",
                "weight_decay", "warmup_ratio", "lr_scheduler_type",
                "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm",
                "parameter_scope", "master_parameter_dtype", "forward_dtype",
                "supervision_policy", "seed"):
        ev, av = job_training.get(key), bundle_training.get(key)
        if isinstance(ev, float) or isinstance(av, float):
            if av is None or abs(float(av) - float(ev)) > 1e-15:
                raise FormalError("Ablation bundle training setting differs: " + key,
                                  job_id=job["job_id"], expected=ev, actual=av)
        elif key == "seed":
            if av is not None and int(av) != int(plan["seed"]):
                raise FormalError("Ablation bundle training seed differs", job_id=job["job_id"])
        elif av != ev:
            raise FormalError("Ablation bundle training setting differs: " + key,
                              job_id=job["job_id"], expected=ev, actual=av)
    from self_curate.training.ordinary import validate_batch_geometry
    try:
        if validate_batch_geometry(bundle_training, int(bundle_training.get("world_size", 0))) != 32:
            raise ValueError("global batch is not 32")
    except Exception as exc:
        raise FormalError("Ablation bundle training geometry invalid: " + str(exc),
                          job_id=job["job_id"]) from exc
    if runtime:
        gpus = ((runtime.get("hardware") or {}).get("gpu_uuids") or [])
        world = int(job_training["world_size"])
        if not plan.get("synthetic") and list(gpus) != list(
                (bundle_config.get("hardware") or {}).get("gpu_uuids") or []):
            raise FormalError("Runtime GPU UUID order differs from the frozen ablation bundle")
        if len(gpus) != world or len(set(gpus)) != world:
            raise FormalError("Runtime devices differ from ablation frozen topology",
                              job_id=job["job_id"], expected=world, actual=len(gpus))
        rt_training = runtime.get("training") or {}
        if rt_training.get("world_size") is not None and int(rt_training["world_size"]) != world:
            raise FormalError("Runtime topology world_size differs from frozen ablation bundle",
                              job_id=job["job_id"])
    if backend is not None and getattr(backend, "kind", None) == "real":
        bindings = getattr(backend, "bindings", None)
        if isinstance(bindings, dict):
            asset = (bindings.get("models") or {}).get(job["model"])
            if isinstance(asset, dict) and asset.get("path"):
                if bundle.get("model_path") and \
                        Path(asset["path"]).resolve() != Path(bundle["model_path"]).resolve():
                    raise FormalError("Backend target model asset differs from ablation bundle",
                                      job_id=job["job_id"])
    return bundle, shared, legal_rows, legal_ids


def _formal_framework_assets(assets, job):
    required = ["role_model_id", "role_identity_check", "tokenizer", "bindings"]
    if assets.get("dev_evaluator_module", "builtin_if") == "builtin_if":
        required.extend(["if_generator_module", "if_checker_module", "if_dev_usage"])
    if job["inner_mode"] == "nice":
        required.extend(["scoring_assets", "nice_evaluator_module"])
        if str(assets.get("nice_evaluator_module", "")).endswith(
                ("framework_nice_evaluator", "framework_nice_evaluator.py")):
            raise FormalError("Full NICE requires a Full evaluator; the lab evaluator only accepts LoRA")
    missing = [k for k in required if not assets.get(k) or
               any(marker in str(assets[k]).lower() for marker in
                   ("tiny-served", "tiny-fixture", "tiny_lora_site"))]
    if missing:
        raise FormalError("Formal framework assets missing or synthetic: " + ", ".join(missing))
    if not Path(assets["tokenizer"]).is_dir() or not Path(assets["bindings"]).is_file():
        raise FormalError("Formal tokenizer or bindings not found")
    if not read(assets["bindings"]):
        raise FormalError("Empty formal bindings")
    if "if_dev_usage" in required and (not Path(assets["if_dev_usage"]).is_file()
                                       or not read(assets["if_dev_usage"])):
        raise FormalError("Formal IF dev usage not found")


def materialize_ablation_bundle(plan_or_path, job_or_id, *, assets=None, output=None):
    """Materialize one isolated ablation bundle from the frozen job via existing generator."""
    plan = plan_or_path if isinstance(plan_or_path, dict) else load_plan(plan_or_path)
    job = _find_job(plan, job_or_id)
    if job.get("kind") != "ablation":
        raise FormalError("materialize_ablation_bundle only accepts ablation jobs")
    _verify_legal_pool_job(plan, job)
    _training_contract_values(plan, job)
    bundle_path = Path(job["bundle_path"])
    if bundle_path.is_file():
        bundle, shared, _, _ = _validate_ablation_bundle(plan, job, draft=True)
        return {"status": "validated", "bundle_path": str(bundle_path),
                "bundle_identity": bundle.get("bundle_identity")}
    from self_curate.experiments.ordinary.ablation_shared import (
        bundle_block, load_shared,
    )
    shared_root = Path(job["shared_root"])
    shared = load_shared(shared_root, job["model"], profile="full",
                         family=((plan.get("resolved_config") or {}).get("model_registry") or {})
                         .get(job["model"], {}).get("family"),
                         model_identity=job["model"])
    manifest = read(Path(shared["_root"]) / "manifest.json")
    m0_path = Path(shared["m0"]["path"])
    if not m0_path.is_absolute():
        m0_path = Path(shared["_root"]) / m0_path
    program_path = Path(shared["p0"]["program_path"])
    if not program_path.is_absolute():
        program_path = Path(shared["_root"]) / program_path
    shared_pool = Path(manifest["pool"]["path"])
    if not shared_pool.is_absolute():
        shared_pool = Path(shared["_root"]) / shared_pool
    assets = copy.deepcopy(assets if assets is not None else
                           ((plan.get("resolved_config") or {}).get("ablation_bundle_assets") or {}))
    bundle_dir = Path(job["bundle_dir"])
    if bundle_dir.exists():
        raise FormalError("Ablation bundle output already exists but is invalid: " + str(bundle_dir))
    stage = bundle_dir.parent / "materialization"
    stage.mkdir(parents=True, exist_ok=True)
    resolved_guided_plan = (plan.get("resolved_config") or {}).get("guided_forms")
    guided_model_configs = {
        "qwen3_4b": "exp002_agent_qwen3_4b.json",
        "llama8b": "exp002_agent_llama8b.json",
        "mistral7b": "exp002_agent_mistral7b.json",
    }
    if resolved_guided_plan is not None and job["model"] not in guided_model_configs:
        raise FormalError("No guided agent profile for requested model",
                          model=job["model"])
    if resolved_guided_plan is None and job["model"] != "qwen3_4b" and not assets.get("config_path"):
        raise FormalError("Non-Qwen agent materialization requires an explicit model config",
                          model=job["model"])
    default_config_name = (
        guided_model_configs[job["model"]]
        if resolved_guided_plan is not None else "exp003_framework_full_smoke.json")
    config_path = Path(assets.get("config_path") or
                       (PROJECT / "configs" / "ordinary" / default_config_name))
    if not config_path.is_absolute():
        config_path = PROJECT / config_path
    if resolved_guided_plan is not None and not assets.get("config_path"):
        material_config = read(config_path)
        if isinstance(material_config.get("guided_forms"), dict):
            material_config = copy.deepcopy(material_config)
            material_config["guided_forms"]["domain"] = job["domain"]
            material_config_path = stage / "materialize-guided-config.json"
            write(material_config_path, material_config)
            config_path = material_config_path
        else:
            raise FormalError(
                "Guided formal plan materialization requires a config with an explicit "
                "guided_forms block", job_id=job["job_id"])
    model_meta = ((plan.get("resolved_config") or {}).get("model_registry") or {}).get(job["model"]) or {}
    profile_model = read(config_path).get("model") or {}
    for identity_key in ("hf", "revision", "family"):
        if not model_meta.get(identity_key) or profile_model.get(identity_key) != model_meta[identity_key]:
            raise FormalError("Agent config differs from requested target model",
                              model=job["model"], field=identity_key)
    role_endpoint = assets.get("role_endpoint")
    if not role_endpoint:
        raise FormalError("Ablation bundle materialization needs explicit role_endpoint asset",
                          job_id=job["job_id"])
    tokenizer_dir = Path(assets.get("tokenizer") or (stage / "tokenizer"))
    synthetic = bool(plan.get("synthetic"))
    if synthetic:
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        bindings_path = stage / "bindings.json"
        write(bindings_path, {"models": {job["model"]: {
            "model_hash": shared["m0"]["fingerprint"], "path": str(m0_path),
            "loader": "AutoModelForCausalLM"}}})
        if_dev_rows = stage / "if-dev.jsonl"
        if_dev_usage = stage / "if-usage.json"
        if_dev_rows.write_text("", encoding="utf-8")
        if_dev_usage.write_text("{}", encoding="utf-8")
        scoring_receipt = stage / "scoring-receipt.json"
        scoring_receipt.write_text("{}", encoding="utf-8")
    else:
        _formal_framework_assets(assets, job)
        if shared.get("synthetic") or not shared["dev"].get("file_hash"):
            raise FormalError("Formal shared assets require a content-bound development split")
        bindings_path = Path(assets["bindings"])
        if_dev_rows = Path(shared["_root"]) / shared["dev"]["path"]
        if_dev_usage = assets.get("if_dev_usage")
        train_only = stage / "train-only"
        train_only.mkdir(exist_ok=True)
        shutil.copyfile(shared_pool / "train.jsonl", train_only / "pool.jsonl")
        shared_pool = train_only
    skills = list(shared.get("dev", {}).get("skills") or [])
    if not skills:
        skills = sorted({skill for row in _rows_from_jsonl(shared_pool / "pool.jsonl")
                         for skill in (row.get("skills") or ())})
    family = model_meta.get("family") or shared.get("family")
    bundle_family = "llama3" if family == "llama" else family
    revision = assets.get("revision") or model_meta.get("revision")
    if not revision:
        raise FormalError("Ablation bundle materialization needs a pinned revision")
    world = int(job["training"]["world_size"])
    gen_assets = {
        "pool": str(shared_pool), "program": str(program_path),
        "bindings": str(bindings_path), "model_path": str(m0_path),
        "tokenizer": str(tokenizer_dir), "role_endpoint": str(role_endpoint),
        "role_model_id": assets.get("role_model_id", "tiny-served"),
        "role_identity_check": assets.get(
            "role_identity_check",
            "self_curate.experiments.ordinary.site_builder:default_identity_check"),
        "site_module": assets.get("site_module") or (
            str((PROJECT / "runs" / "tiny_lora_site.py").resolve())
            if plan.get("synthetic") else "self_curate.experiments.ordinary.site_builder"),
        "model_family": bundle_family, "revision": str(revision),
        "skill_catalog": skills,
        "refresh_module": assets.get("refresh_module") or ("runs.tiny_lora_site" if synthetic
            else "self_curate.experiments.ordinary.framework_production_site"),
        "dev_evaluator_module": assets.get("dev_evaluator_module", "builtin_if"),
        "nice_evaluator_module": assets.get("nice_evaluator_module") if job["inner_mode"] == "nice" else None,
        "gpu_uuids": assets.get("gpu_uuids"),
        "if_generator_module": assets.get("if_generator_module", "runs.tiny_lora_site" if synthetic else None),
        "if_checker_module": assets.get("if_checker_module", "runs.tiny_lora_site" if synthetic else None),
        "if_dev_rows": str(if_dev_rows), "if_dev_usage": str(if_dev_usage) if if_dev_usage else None,
        "model_key": job["model"], "pool_size": int(job["quota"]["N"]),
        "world_size": world,
        "scoring_assets": assets.get("scoring_assets") or ({
            "scoring_model_ref": {"adam_model_identity": shared["m0"]["fingerprint"]},
            "adam_receipt": str(scoring_receipt), "adam_identity": "tiny-fixture",
            "coordinates": "tiny-fixture", "adam_state": {"fixture": True},
        } if synthetic else {}),
    }
    from self_curate.experiments.ordinary.exp003_bundle import make_bundle
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=stage) as tmp:
        bundle = make_bundle(str(config_path), Path(tmp) / "generated", assets=gen_assets,
                             test_profile=synthetic)
    bundle_file = bundle_dir / "bundle.json"
    config = bundle.get("config")
    if not isinstance(config, dict):
        raise FormalError("Generated ablation bundle lacks embedded config")
    config["model"] = job["model"]
    config["seed"] = int(plan["seed"])
    config["domains"] = [job["domain"]]
    config["training"] = {**config.get("training", {}), **copy.deepcopy(job["training"])}
    config["training"].update({"method": "full", "parameterization": "full",
                               "learning_rate": float(job["learning_rate"]),
                               "epochs": int(job["training"]["epochs"]),
                               "seed": int(plan["seed"])})
    config["model_metadata"] = {"hf": model_meta.get("hf"), "family": family,
                                "revision": model_meta.get("revision"),
                                "thinking": model_meta.get("thinking")}
    ablation_cfg = (plan.get("resolved_config") or {}).get("ablation") or {}
    bundle.update({
        "config": config,
        "domain": job["domain"],
        "model_path": str(m0_path), "pool": str(shared_pool),
        "program": str(program_path), "bindings": str(bindings_path),
        "tokenizer": str(tokenizer_dir), "role_endpoint": str(role_endpoint),
        "role_model_id": gen_assets["role_model_id"],
        "revision": str(revision), "model_family": bundle_family,
        "skill_catalog": skills,
        "site_module": gen_assets.get("site_module"),
        "protocol": ablation_cfg.get("protocol", "skill_conditioned_v1"),
        "history_protocol": ablation_cfg.get("history_protocol", "structured_round_v1"),
        "epoch_policy": {
            "epochs": int(job["training"]["epochs"]),
            "round_epochs": int(job.get("round_epochs", job["training"]["epochs"])),
            "framework_epoch_policy": ((plan.get("resolved_config") or {}).get(
                "framework_epoch_policy", "legacy_per_round")),
            "protocol_revision": ((plan.get("resolved_config") or {}).get("protocol_revision")),
            "source_dataset": job.get("dataset"),
        },
        "quota": copy.deepcopy(job["quota"]),
        "round_budgets": list(job["quota"]["quotas"]),
        "budget": {**(bundle.get("budget") or {}),
                   "token_target": int(config["training"]["max_length"]),
                   "max_samples": max(int(v) for v in job["quota"]["quotas"]),
                   **({"token_tolerance": 0.9,
                       "token_target": max(10, 2 * max(int(v) for v in job["quota"]["quotas"])),
                       "effective_batch": 1}
                      if plan.get("synthetic") else {})},
        "pool_size": int(job["quota"]["N"]),
        "nice_rollouts": int(job["nice_rollouts"]),
        "dev_per_skill": int(job["dev_per_skill"]),
        "dev_count": int(job["dev_per_skill"]),
        "parameterization": "full",
        "inner_mode": job["inner_mode"],
        "trace_enabled": bool(job["trace_enabled"]),
        "fixed_program": bool(job.get("fixed_program")),
        "selection_rule": job.get("selection_rule"),
        "ablation_variant": job["variant"],
        "ablation_profile": "full",
        "after_training_model": True,
        "plan_hash": job["ablation_plan_hash"],
        "plan_entry_key": job["ablation_entry_key"],
        "shared_init": bundle_block(shared, root=shared_root),
        "test_profile": bool(plan.get("synthetic")),
        "approved": False,
        "site_approval": None,
        "missing_assets": [],
    })
    resolved_guided = (plan.get("resolved_config") or {}).get("guided_forms")
    if resolved_guided is not None:
        from self_curate.agents.knowledge_forms import (
            guided_block_from_config, resolve_domain, GuidedFormsConfigError,
            GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
        )
        try:
            guided_block = guided_block_from_config({"guided_forms": resolved_guided})
            canonical_domain = resolve_domain(config_domain=job["domain"])
        except (GuidedFormsConfigError, Exception) as exc:
            raise FormalError("Formal guided_forms configuration is invalid: " + str(exc),
                              job_id=job["job_id"]) from exc
        if not guided_block or not guided_block.get("enabled"):
            raise FormalError("Formal guided_forms must be explicitly enabled",
                              job_id=job["job_id"])
        if guided_block.get("domain") not in (None, canonical_domain):
            raise FormalError("Formal guided_forms domain differs from job domain",
                              job_id=job["job_id"])
        guided_block["domain"] = canonical_domain
        config["guided_forms"] = copy.deepcopy(guided_block)
        config["interaction_protocol"] = GUIDED_FORMS_PROTOCOL
        config["knowledge_forms_version"] = KNOWLEDGE_FORMS_VERSION
        bundle.update({
            "config": config,
            "guided_forms": copy.deepcopy(guided_block),
            "interaction_protocol": GUIDED_FORMS_PROTOCOL,
            "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
        })
        bundle["bundle_identity"] = digest({k: v for k, v in bundle.items()
                                            if k != "bundle_identity"})
    if not synthetic:
        from .site_builder import missing
        bundle["missing_assets"] = missing(bundle)
        if bundle["missing_assets"]:
            raise FormalError("Missing formal site assets: " + str(bundle["missing_assets"]))
    bundle["bundle_identity"] = digest({k: v for k, v in bundle.items() if k != "bundle_identity"})
    bundle_dir.mkdir()
    write(bundle_file, bundle)
    validated, _shared, _rows, _ids = _validate_ablation_bundle(plan, job, draft=True)
    return {"status": "materialized", "bundle_path": str(bundle_file),
            "bundle_identity": validated.get("bundle_identity")}


# --------------------------------------------------------------------------- branch executors

def _prepare_branch_state(job, branch_dir, state_path, identity_keys, resume):
    branch_dir.mkdir(parents=True, exist_ok=True)
    state = read(state_path) if state_path.is_file() else None
    super_complete = False
    if state is not None:
        if not resume:
            raise FormalError("Branch output exists; request explicit resume: " + job["job_id"])
        for key, expected in identity_keys.items():
            if state.get(key) != expected:
                raise FormalError("Branch state identity changed: " + key, job_id=job["job_id"])
        if state.get("complete") is True:
            receipt_path = Path(state.get("receipt") or (branch_dir / "branch-receipt.json"))
            if not receipt_path.is_file() or sha(receipt_path) != state.get("receipt_hash"):
                raise FormalError("Completed branch receipt changed or missing: " + job["job_id"])
            receipt = read(receipt_path)
            if receipt.get("receipt_hash") != digest({k: v for k, v in receipt.items()
                                                      if k != "receipt_hash"}):
                raise FormalError("Completed branch receipt hash changed: " + job["job_id"])
            super_complete = True
    return state, super_complete


def _execute_baseline_job(plan, job, *, resume, backend, allow_synthetic, config):
    if job["method"] == "gip_sc":
        raise FormalError(
            "GIP+SC formal branches must be consumed through the dedicated GIP target "
            "job/gate dispatch; the generic static executor refuses to bypass it",
            job_id=job["job_id"], blocked=True)
    branch_dir = Path(job["run_dir"])
    state_path = branch_dir / "state.json"
    base_identity = digest({"branch": _branch_identity(plan, job)})
    state, already = _prepare_branch_state(
        job, branch_dir, state_path,
        {"base_identity": base_identity, "job_id": job["job_id"]}, resume)
    if already:
        selection_dir = Path(job["selection_dir"])
        if not ((selection_dir / "selection_receipt.json").is_file()
                and (selection_dir / "selected_ids.jsonl").is_file()):
            raise FormalError("Completed branch selection evidence is missing; refusing regeneration",
                              job_id=job["job_id"], evidence_path=str(selection_dir))
    selection_dir, receipt_path, ids_path, receipt, selected_ids = _ensure_selection(
        job, plan, allow_synthetic)
    contract, pool, legal_rows, legal_ids, content_hash, order_hash = _verify_legal_pool_job(plan, job)
    # Materialize the exact ordered legal records for the common trainer.
    from self_curate.baselines.data import PoolView
    legal_view = PoolView.load(job["pool"])
    index = {row["id"]: row for row in legal_rows}
    if any(i not in index for i in selected_ids):
        raise FormalError("Selected IDs missing from frozen legal pool", job_id=job["job_id"])
    selected_rows = [index[i] for i in selected_ids]
    selection_identity = None
    length_identity = None
    length_consumption_hash = None
    if (selection_dir / "selection" / "identity.json").is_file():
        selection_identity = read(selection_dir / "selection" / "identity.json")
    if job.get("method") == "length":
        consumption_path = selection_dir / "length-consumption.json"
        if not consumption_path.is_file():
            raise FormalError("Length branch lacks frozen length-consumption evidence",
                              job_id=job["job_id"], blocked=True)
        length_consumption = read(consumption_path)
        if length_consumption.get("selected_ids") != list(selected_ids):
            raise FormalError("Length consumption selected ID order differs from selection",
                              job_id=job["job_id"], blocked=True)
        if (length_consumption.get("binding") or {}).get("binding_hash") != \
                (job.get("length_identity") or {}).get("binding_hash"):
            raise FormalError("Length consumption binding differs from frozen job",
                              job_id=job["job_id"], blocked=True)
        length_identity = copy.deepcopy(job.get("length_identity"))
        length_consumption_hash = length_consumption.get("consumption_hash")
        if selection_identity is None or selection_identity.get("extra", {}).get("length", {}).get(
                "binding_hash") != length_identity.get("binding_hash"):
            raise FormalError("Length selection identity binding differs from frozen job",
                              job_id=job["job_id"], blocked=True)
    data_path = selection_dir / "formal-selected-data.jsonl"
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected_rows)
    if data_path.exists():
        if data_path.read_text(encoding="utf-8") != text:
            raise FormalError("Frozen materialized training data changed: " + str(data_path))
    else:
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_text(text, encoding="utf-8", newline="\n")
    data_sha = sha(data_path)
    local_config = copy.deepcopy(config)
    local_config["model"] = job["model"]
    local_config["training"] = copy.deepcopy(job["training"])
    local_config["training"]["learning_rate"] = float(job["learning_rate"])
    local_config["training"]["epochs"] = int(job["training"]["epochs"])
    local_config["seed"] = int(plan["seed"])
    _check_effective_training_matches(plan, job, local_config)
    from self_curate.training.ordinary import validate_batch_geometry
    validate_batch_geometry(local_config["training"], int(local_config["training"]["world_size"]))
    identity = digest({"branch": _branch_identity(plan, job),
                       "selection_receipt_sha": sha(receipt_path),
                       "selection_identity_hash": (selection_identity or {}).get("identity_hash"),
                       "length_consumption_hash": length_consumption_hash,
                       "selected_ids_sha256": digest(selected_ids),
                       "data_sha256": data_sha,
                       "training": local_config["training"]})
    if state is not None and state.get("identity") not in (None, identity):
        raise FormalError("Branch state identity changed after selection", job_id=job["job_id"])
    if already:
        if list(state.get("manifest_ids") or []) != list(selected_ids):
            raise FormalError("Completed branch manifest IDs differ from frozen selection",
                              job_id=job["job_id"])
        if state.get("manifest_order_hash") != digest(selected_ids):
            raise FormalError("Completed branch manifest order hash changed",
                              job_id=job["job_id"])
        if state.get("data_sha256") != data_sha or state.get("data") != str(data_path.resolve()):
            raise FormalError("Completed branch training data identity changed",
                              job_id=job["job_id"])
        if state.get("selection_receipt_hash") != (receipt.get("receipt_hash") or sha(receipt_path)):
            raise FormalError("Completed branch selection receipt identity changed",
                              job_id=job["job_id"])
        if state.get("selection_identity_hash") != (selection_identity or {}).get("identity_hash"):
            raise FormalError("Completed branch selection identity changed",
                              job_id=job["job_id"])
        if job.get("method") == "length":
            if state.get("length_identity") != length_identity or \
                    state.get("length_consumption_hash") != length_consumption_hash:
                raise FormalError("Completed length branch binding changed",
                                  job_id=job["job_id"])
        return {"job_id": job["job_id"], "status": "already_complete",
                "evidence_path": str(branch_dir.resolve())}
    train_job = {
        "job_id": job["job_id"], "method": job["method"], "model": job["model"],
        "domain": job["domain"], "dataset": job["dataset"], "seed": int(plan["seed"]),
        "data": str(data_path.resolve()), "data_sha256": data_sha,
        "count": len(selected_ids), "ids": selected_ids,
        "benchmarks": list(job["benchmarks"]),
        "epochs": int(job["training"]["epochs"]),
        "learning_rate": float(job["learning_rate"]),
        "supervised_tokens": sum(int(r.get("supervised_tokens") or r.get("answer_tokens") or 0)
                                 for r in selected_rows),
        "pool_max_length": int(local_config["training"]["max_length"]),
        "preview": False, "tokenized": True,
        "selection_identity": copy.deepcopy(selection_identity),
        "length_identity": copy.deepcopy(length_identity),
        "length_consumption_hash": length_consumption_hash,
    }
    write(branch_dir / "training-job.json", train_job)
    if state is None:
        state = {"identity": identity, "base_identity": base_identity,
                 "run_id": run_id(), "complete": False, "training_complete": False,
                 "evaluation_complete": False, "evaluations": {}, "model": None,
                 "synthetic": bool(plan.get("synthetic")), "job_id": job["job_id"]}
    state.update({"identity": identity, "base_identity": base_identity,
                  "manifest_ids": selected_ids, "manifest_order_hash": digest(selected_ids),
                  "selection_receipt_hash": receipt.get("receipt_hash") or sha(receipt_path),
                  "selection_receipt_path": str(receipt_path.resolve()),
                  "selection_identity": copy.deepcopy(selection_identity),
                  "selection_identity_hash": (selection_identity or {}).get("identity_hash"),
                  "length_identity": copy.deepcopy(length_identity),
                  "length_consumption_hash": length_consumption_hash,
                  "selection_key": job.get("selection_key"),
                  "data": str(data_path.resolve()), "data_sha256": data_sha,
                  "training": local_config["training"],
                  "learning_rate": float(job["learning_rate"]),
                  "benchmarks": list(job["benchmarks"]),
                  "dataset": job["dataset"], "model_name": job["model"],
                  "method": job["method"], "legal_pool_content_hash": content_hash,
                  "legal_pool_order_hash": order_hash})
    write(state_path, state)
    effective_job = dict(job)
    effective_job.update({"_data_path": str(data_path.resolve()),
                          "_data_sha256": data_sha, "_data_ids": selected_ids})
    if state.get("model") is None:
        if not allow_synthetic and backend.kind == "mock":
            raise FormalError("Formal plan cannot train on synthetic mock backend",
                              job_id=job["job_id"], blocked=True)
        try:
            trained = backend.train(train_job, local_config, branch_dir, resume=resume)
        except Exception as exc:
            state["training_error"] = type(exc).__name__ + ": " + str(exc)
            write(state_path, state)
            return {"job_id": job["job_id"], "status": "failed",
                    "error": state["training_error"], "evidence_path": str(branch_dir.resolve())}
        state["model"] = trained
        write(state_path, state)
    trained = state.get("model")
    order_evidence = _validate_baseline_trained_order(
        job, trained, selected_ids, plan, require_consumption=job.get("method") == "length")
    state["training_order_verified"] = order_evidence["training_order_verified"]
    state["training_consumption_hash"] = order_evidence.get("consumption_hash")
    write(state_path, state)
    extra_receipt = {
        "selection_identity": copy.deepcopy(selection_identity),
        "selection_identity_hash": (selection_identity or {}).get("identity_hash"),
        "length_identity": copy.deepcopy(length_identity),
        "length_consumption_hash": length_consumption_hash,
        "training_order": list(selected_ids),
        "training_order_sha256": digest(list(selected_ids)),
        "training_consumption_hash": order_evidence.get("consumption_hash"),
        "training_order_verified": True,
    }
    return _finalize_branch(plan, effective_job, backend=backend, config=local_config,
                            trained=trained, branch_dir=branch_dir, state_path=state_path,
                            state=state, resume=resume, extra_receipt=extra_receipt)


def _validate_baseline_trained_order(job, trained, selected_ids, plan, *, require_consumption):
    """Bind trainer-consumed order/evidence to the published selection order."""
    if not isinstance(trained, dict):
        raise FormalError("Trainer returned no result object", job_id=job["job_id"])
    order = list(selected_ids)
    claimed = trained.get("training_order")
    if claimed is None:
        if require_consumption:
            raise FormalError("Length branch trainer result lacks explicit training_order evidence",
                              job_id=job["job_id"], blocked=True)
        return {"training_order_verified": False, "consumption_hash": None}
    if list(claimed) != order:
        raise FormalError("Trainer training_order differs from published selection order",
                          job_id=job["job_id"], expected_prefix=order[:5],
                          actual_prefix=list(claimed)[:5], blocked=True)
    consumption = trained.get("training_consumption")
    consumption_hash = None
    if consumption is not None:
        from self_curate.experiments.ordinary.training_consumption import (
            validate_training_consumption,
        )
        try:
            checked = validate_training_consumption(
                trained, expected_order=order,
                expected_epochs=int((job.get("training") or {}).get("epochs", 1)))
        except Exception as exc:
            raise FormalError("Trainer training-consumption evidence is invalid: " + str(exc),
                              job_id=job["job_id"], blocked=True) from exc
        consumption_hash = checked.get("evidence_hash")
    elif require_consumption:
        raise FormalError("Length branch trainer result lacks independent training-consumption evidence",
                          job_id=job["job_id"], blocked=True)
    return {"training_order_verified": True, "consumption_hash": consumption_hash}


def _execute_gip_job(plan, job, *, resume, backend, allow_synthetic, config):
    from self_curate.baselines.data import PoolView
    from self_curate.baselines.training import build_job as build_target_job
    from self_curate.baselines.selection_artifact import verify_training_job
    from self_curate.baselines.gip_sc.training_gate import enforce_plan_job_gate
    branch_dir = Path(job["run_dir"])
    state_path = branch_dir / "state.json"
    base_identity = digest({"branch": _branch_identity(plan, job), "gip": True})
    state, already = _prepare_branch_state(
        job, branch_dir, state_path,
        {"base_identity": base_identity, "job_id": job["job_id"]}, resume)
    if already:
        return {"job_id": job["job_id"], "status": "already_complete",
                "evidence_path": str(branch_dir.resolve())}
    selection_dir, receipt_path, ids_path, receipt, selected_ids = _ensure_selection(
        job, plan, allow_synthetic)
    _verify_legal_pool_job(plan, job)
    # Use the existing GIP selection -> target job builder -> standalone plan gate.
    if receipt.get("method") != "gip_sc" or receipt.get("status") != "completed":
        raise FormalError("GIP receipt is not a completed gip_sc selection", job_id=job["job_id"])
    if not allow_synthetic and (receipt.get("synthetic") is True or
                                not (selection_dir / "selection").is_dir()):
        raise FormalError("Formal GIP branch needs a non-synthetic immutable selection",
                          job_id=job["job_id"], blocked=True)
    local_config = copy.deepcopy(config)
    local_config["model"] = job["model"]
    local_config["training"] = copy.deepcopy(job["training"])
    local_config["seed"] = int(plan["seed"])
    _check_effective_training_matches(plan, job, local_config)
    from self_curate.training.ordinary import validate_batch_geometry
    validate_batch_geometry(local_config["training"], int(local_config["training"]["world_size"]))
    contract, pool, legal_rows, legal_ids, content_hash, order_hash = _verify_legal_pool_job(plan, job)
    model_meta = ((plan.get("resolved_config") or {}).get("model_registry") or {}).get(job["model"]) or {}
    target_assets = ((plan.get("resolved_config") or {}).get("target_assets") or {}).get(job["model"]) or {}
    # The site model/tokenizer assets are explicit runtime inputs, never implied
    # by booleans in the preparation config.
    model_path = job.get("target_model_path") or target_assets.get("model_path")
    tokenizer_path = job.get("target_tokenizer_path") or target_assets.get(
        "tokenizer_path", model_path)
    if not model_path or not tokenizer_path or not Path(model_path).is_dir() or \
            not Path(tokenizer_path).exists():
        raise FormalError("GIP target model/tokenizer assets are missing; assets=true is not "
                          "a formal resource", job_id=job["job_id"], blocked=True)
    from self_curate.training.artifacts import checkpoint_fingerprint
    try:
        initial_hash = checkpoint_fingerprint(Path(model_path))[0]
    except Exception:
        # Tiny synthetic target fixtures may only carry a model_asset config file.
        initial_hash = digest({"synthetic_target_model": str(Path(model_path).resolve()),
                               "model": job["model"]})
    baseline_config = read(job["baseline_config"])
    training_out = branch_dir / "training"
    trainer_job = {
        "execution": "server", "approved": True, "model_path": str(Path(model_path).resolve()),
        "seed": int(plan["seed"]),
        "data": str(ids_path.resolve()), "data_sha256": sha(ids_path),
        "output": str(training_out.resolve()),
        "training": copy.deepcopy(local_config["training"]),
        "pool_max_length": int(local_config["training"]["max_length"]),
        "protocol_hash": digest({"branch": _branch_identity(plan, job)}),
        "formal": not bool(plan.get("synthetic")),
        "synthetic": bool(plan.get("synthetic")),
        "model": job["model"], "method": "gip_sc", "job_id": job["job_id"],
    }
    try:
        target_job = build_target_job(
            baseline_config, selection_dir=selection_dir, trainer_job=trainer_job,
            initial_model_hash=initial_hash,
            initial_revision=str(model_meta.get("revision") or "synthetic"),
            initial_checkpoint=str(Path(model_path).resolve()),
            epochs=int(job["training"]["epochs"]),
            output_dir=str(training_out.resolve()),
            pool=job["pool"], target_model=job["model"],
            tokenizer_path=str(Path(tokenizer_path).resolve()),
            target_spec={"pool": job["pool"], "model_path": str(Path(model_path).resolve()),
                         "tokenizer_path": str(Path(tokenizer_path).resolve()),
                         "formal": not bool(plan.get("synthetic")),
                         "training": copy.deepcopy(local_config["training"])},
            formal=not bool(plan.get("synthetic")),
            supervision_policy=local_config["training"]["supervision_policy"],
        )
        # Independent plan gate (standalone) plus selection-artifact verification.
        enforce_plan_job_gate(target_job, plan=None)
        verify_training_job(target_job)
    except Exception as exc:
        raise FormalError("GIP target builder/plan gate blocked branch: " + str(exc),
                          job_id=job["job_id"], blocked=True) from exc
    if target_job.get("ids") != selected_ids or target_job.get("method") != "gip_sc":
        raise FormalError("GIP target job differs from frozen selection/job identity",
                          job_id=job["job_id"], blocked=True)
    if target_job.get("model") != job["model"] or target_job.get("domain") != job["domain"]:
        raise FormalError("GIP target job model/domain differs from frozen job",
                          job_id=job["job_id"], blocked=True)
    tjob_training = target_job.get("training") or {}
    for key in ("world_size", "micro_batch_size", "gradient_accumulation_steps",
                "global_batch_size", "max_length", "epochs", "learning_rate",
                "supervision_policy"):
        if tjob_training.get(key) != local_config["training"].get(key):
            raise FormalError("GIP target job training differs from frozen job: " + key,
                              job_id=job["job_id"], blocked=True)
    data_path = Path(target_job["data"])
    data_sha = target_job["data_sha256"]
    identity = digest({"branch": _branch_identity(plan, job),
                       "selection_receipt_sha": sha(receipt_path),
                       "selected_ids_sha256": digest(selected_ids),
                       "data_sha256": data_sha,
                       "target_verification_hash": (target_job.get("target_model_verification") or {}).get("verification_hash"),
                       "training": local_config["training"]})
    if state is not None and state.get("identity") not in (None, identity):
        raise FormalError("GIP branch state identity changed after selection", job_id=job["job_id"])
    if state is None:
        state = {"identity": identity, "base_identity": base_identity,
                 "run_id": run_id(), "complete": False, "training_complete": False,
                 "evaluation_complete": False, "evaluations": {}, "model": None,
                 "synthetic": bool(plan.get("synthetic")), "job_id": job["job_id"]}
    state.update({
        "identity": identity, "base_identity": base_identity,
        "manifest_ids": selected_ids, "manifest_order_hash": digest(selected_ids),
        "selection_receipt_hash": receipt.get("receipt_hash") or sha(receipt_path),
        "selection_key": job.get("selection_key"),
        "data": str(data_path.resolve()), "data_sha256": data_sha,
        "training": local_config["training"],
        "learning_rate": float(job["learning_rate"]),
        "benchmarks": list(job["benchmarks"]),
        "dataset": job["dataset"], "model_name": job["model"], "method": "gip_sc",
        "legal_pool_content_hash": content_hash, "legal_pool_order_hash": order_hash,
        "target_verification_hash": (target_job.get("target_model_verification") or {}).get("verification_hash"),
    })
    write(state_path, state)
    write(branch_dir / "gip-target-training-job.json", target_job)
    effective_job = dict(job)
    effective_job.update({"_data_path": str(data_path.resolve()), "_data_sha256": data_sha,
                          "_data_ids": selected_ids})
    if state.get("model") is None:
        if not allow_synthetic and backend.kind == "mock":
            raise FormalError("Formal plan cannot train on synthetic mock backend",
                              job_id=job["job_id"], blocked=True)
        try:
            trained = backend.train(target_job, local_config, branch_dir, resume=resume)
        except Exception as exc:
            state["training_error"] = type(exc).__name__ + ": " + str(exc)
            write(state_path, state)
            return {"job_id": job["job_id"], "status": "failed",
                    "error": state["training_error"], "evidence_path": str(branch_dir.resolve())}
        state["model"] = trained
        write(state_path, state)
    trained = state.get("model")
    return _finalize_branch(plan, effective_job, backend=backend, config=local_config,
                            trained=trained, branch_dir=branch_dir, state_path=state_path,
                            state=state, resume=resume)


def _execute_uds_job(plan, job, *, resume, backend, allow_synthetic, config):
    branch_dir = Path(job["run_dir"])
    state_path = branch_dir / "state.json"
    identity = _branch_identity(plan, job)
    state, already = _prepare_branch_state(
        job, branch_dir, state_path,
        {"identity": identity, "job_id": job["job_id"]}, resume)
    if already:
        return {"job_id": job["job_id"], "status": "already_complete",
                "evidence_path": str(branch_dir.resolve())}
    contract, pool, legal_rows, legal_ids, content_hash, order_hash = _verify_legal_pool_job(plan, job)
    if job["online_budget"]["candidate_pool_rows"] != len(legal_rows):
        raise FormalError("UDS candidate pool denominator changed", job_id=job["job_id"])
    from self_curate.baselines.uds.budget import (
        resolve_budget, candidate_shards, UDSBudgetError,
    )
    ob = job["online_budget"]
    if ob.get("global_selected_count_gate") is not True:
        raise FormalError("UDS job lacks explicit global selected-count gate", job_id=job["job_id"])
    rate = ob.get("selection_rate")
    k_field = ob.get("global_K_per_pass", ob.get("global_K"))
    budget_info = resolve_budget(len(legal_ids), rate=rate, global_k=k_field)
    if budget_info["K"] != int(ob.get("global_K_per_pass", ob.get("global_K"))):
        raise FormalError("UDS online budget K differs from floor(N*selection_rate)")
    if int(ob.get("passes", ob.get("epochs", 0))) != int(job["training"]["epochs"]):
        raise FormalError("UDS online budget passes differ from frozen epochs")
    if int(ob.get("target_selected_exposures", 0)) != int(budget_info["K"] * int(job["training"]["epochs"])):
        raise FormalError("UDS online budget target exposures differ from K*passes")
    if int(ob.get("selected_per_microbatch", 0)) != int(job["training"]["uds"].get("selected_per_microbatch", 0)):
        raise FormalError("UDS online budget selected_per_microbatch differs from training uds")
    if int(ob.get("candidate_batch", 0)) != int(job["training"]["micro_batch_size"]):
        raise FormalError("UDS online budget candidate_batch differs from training micro_batch_size")
    try:
        shards = candidate_shards(legal_ids,
                                  world_size=int(job["training"]["world_size"]),
                                  candidate_batch=int(ob["candidate_batch"]),
                                  passes=int(ob["passes"]))
    except UDSBudgetError as exc:
        raise FormalError("UDS candidate shard construction failed: " + str(exc),
                          job_id=job["job_id"]) from exc
    if shards["N"] != len(legal_rows):
        raise FormalError("UDS candidate shard N differs from legal pool")
    if not allow_synthetic and backend.kind == "mock":
        raise FormalError("Formal plan cannot train UDS on synthetic mock backend",
                          job_id=job["job_id"], blocked=True)
    protocol_payload = {
        "schema": "uds-online-count-budget-protocol-v1",
        "job_id": job["job_id"],
        "adaptation": ob.get("adaptation_note"),
        "online_budget": copy.deepcopy(ob),
        "budget_info": budget_info,
        "shards": shards,
        "synthetic": bool(plan.get("synthetic")),
        "note": "Explicit engineering global selected-count gate added relative to upstream UDS; "
                "online utility/diversity/queue algorithm unchanged.",
    }
    write(branch_dir / "uds-budget-protocol.json", protocol_payload)
    data_path = branch_dir / "uds-candidate-data.jsonl"
    data_path, data_sha, rows_ordered = _materialize_dataset_rows(
        {"pool": job["pool"]}, legal_ids, data_path)
    local_config = copy.deepcopy(config)
    local_config["model"] = job["model"]
    local_config["training"] = copy.deepcopy(job["training"])
    local_config["seed"] = int(plan["seed"])
    local_config["training"]["uds"] = copy.deepcopy(job["training"].get("uds") or {})
    _check_effective_training_matches(plan, job, local_config)
    from self_curate.training.ordinary import validate_batch_geometry
    validate_batch_geometry(local_config["training"], int(local_config["training"]["world_size"]))
    train_job = {
        "job_id": job["job_id"], "method": "uds", "model": job["model"],
        "domain": job["domain"], "dataset": job["dataset"], "seed": int(plan["seed"]),
        "data": str(data_path.resolve()), "data_sha256": data_sha,
        "count": len(legal_ids), "ids": list(legal_ids),
        "benchmarks": list(job["benchmarks"]),
        "epochs": int(job["training"]["epochs"]),
        "learning_rate": float(job["learning_rate"]),
        "supervised_tokens": sum(int(r.get("supervised_tokens") or r.get("answer_tokens") or 0)
                                 for r in rows_ordered),
        "preview": False, "tokenized": True,
    }
    if state is None:
        state = {"identity": identity, "run_id": run_id(), "complete": False,
                 "training_complete": False, "evaluation_complete": False,
                 "evaluations": {}, "model": None, "synthetic": bool(plan.get("synthetic")),
                 "job_id": job["job_id"]}
    state.update({
        "identity": identity, "data": str(data_path.resolve()), "data_sha256": data_sha,
        "manifest_ids": list(legal_ids), "manifest_order_hash": digest(legal_ids),
        "training": local_config["training"], "learning_rate": float(job["learning_rate"]),
        "benchmarks": list(job["benchmarks"]), "dataset": job["dataset"],
        "model_name": job["model"], "method": "uds",
        "online_budget": job["online_budget"],
        "legal_pool_content_hash": content_hash, "legal_pool_order_hash": order_hash,
        "exposure": {"candidate_rows": len(legal_ids),
                     "unique_coverage_bound": len(legal_ids),
                     "static_exact_k": False, "post_hoc_second_sft": False,
                     "online_budget": copy.deepcopy(job["online_budget"])},
    })
    write(state_path, state)
    effective_job = dict(job)
    effective_job.update({"_data_path": str(data_path.resolve()), "_data_sha256": data_sha,
                          "_data_ids": list(legal_ids)})
    if state.get("model") is None:
        try:
            trained = backend.train(train_job, local_config, branch_dir, resume=resume)
        except Exception as exc:
            state["training_error"] = type(exc).__name__ + ": " + str(exc)
            write(state_path, state)
            return {"job_id": job["job_id"], "status": "failed",
                    "error": state["training_error"], "evidence_path": str(branch_dir.resolve())}
        state["model"] = trained
        write(state_path, state)
    trained = state.get("model")
    budget_summary = None
    summary_path = branch_dir / "uds-budget-summary.json"
    if summary_path.is_file():
        budget_summary = read(summary_path)
        if budget_summary.get("schema") != "uds-global-count-budget-summary-v1":
            raise FormalError("Unsupported UDS budget summary schema", job_id=job["job_id"])
        if budget_summary.get("passed_exact_global_K") is not True:
            raise FormalError("UDS global count budget did not finish at exact target K",
                              job_id=job["job_id"], summary=budget_summary.get("stop_reason"))
        if budget_summary.get("boundary_error_total") != 0:
            raise FormalError("UDS global count budget boundary error is nonzero", job_id=job["job_id"])
        state["exposure"] = {
            **copy.deepcopy(state.get("exposure") or {}),
            "online_budget": copy.deepcopy(job["online_budget"]),
            "selected_exposures": budget_summary.get("selected_exposures"),
            "target_exposures": budget_summary.get("target_exposures"),
            "boundary_error_total": budget_summary.get("boundary_error_total"),
            "unique_selected_ids": budget_summary.get("unique_selected_ids"),
            "unique_selected_id_count": budget_summary.get("unique_selected_id_count"),
            "candidate_rows": budget_summary.get("candidate_rows"),
            "response_tokens": budget_summary.get("response_tokens"),
            "stop_reason": budget_summary.get("stop_reason"),
            "per_pass": budget_summary.get("per_pass"),
            "budget_summary_path": str(summary_path.resolve()),
            "budget_summary_hash": sha(summary_path),
            "protocol_path": str((branch_dir / "uds-budget-protocol.json").resolve()),
            "protocol_hash": sha(branch_dir / "uds-budget-protocol.json"),
        }
        write(state_path, state)
    elif not plan.get("synthetic"):
        raise FormalError("Formal UDS branch produced no global count budget summary",
                          job_id=job["job_id"])
    return _finalize_branch(plan, effective_job, backend=backend, config=local_config,
                            trained=trained, branch_dir=branch_dir, state_path=state_path,
                            state=state, resume=resume,
                            extra_receipt={"online_budget": job["online_budget"],
                                           "exposure": state.get("exposure"),
                                           "budget_summary": budget_summary,
                                           "budget_protocol": {
                                               "schema": protocol_payload["schema"],
                                               "path": str((branch_dir / "uds-budget-protocol.json").resolve()),
                                               "sha256": sha(branch_dir / "uds-budget-protocol.json"),
                                               "shards_hash": shards["shards_hash"],
                                               "N": shards["N"], "passes": shards["passes"],
                                           }})


def _ablation_model_identity(value):
    if not isinstance(value, dict):
        return None
    return value.get("identity") or value.get("model_hash") or value.get("weights_hash")


def _production_round_checkpoint(plan, job, branch_dir, index, round_row, order, trained,
                                 before, model_ref, backend):
    """Resolve one committed production stage's real checkpoint and cost receipt."""
    from self_curate.training.artifacts import checkpoint_fingerprint
    missing = [key for key in ("identity", "base_path", "adapter", "base_identity",
                               "parent_identity", "full_checkpoint", "training_cost")
               if key not in model_ref]
    if missing:
        raise FormalError("Production ablation model_ref lacks ServerBackend fields: " + str(missing),
                          job_id=job["job_id"], round=index)
    if model_ref.get("full_checkpoint") is not True or model_ref.get("adapter") is not None:
        raise FormalError("Production ablation checkpoint must be full_checkpoint with adapter=null",
                          job_id=job["job_id"], round=index)
    if trained.get("model_hash") != model_ref.get("identity"):
        raise FormalError("Committed stage model_hash differs from model_ref identity",
                          job_id=job["job_id"], round=index)
    round_dir = Path(branch_dir) / ("round-%d" % index)
    base_path_raw = model_ref.get("base_path")
    if not isinstance(base_path_raw, str) or not Path(base_path_raw).is_absolute():
        raise FormalError("Production checkpoint base_path must be an explicit absolute path",
                          job_id=job["job_id"], round=index, base_path=base_path_raw)
    base_path = Path(base_path_raw)
    if base_path.is_symlink() or not base_path.is_dir():
        raise FormalError("Production checkpoint base_path is missing or unsafe",
                          job_id=job["job_id"], round=index, path=str(base_path))
    base_resolved = base_path.resolve()
    try:
        relative = base_resolved.relative_to(round_dir.resolve())
    except ValueError as exc:
        raise FormalError("Production checkpoint base_path is outside its authorized round dir",
                          job_id=job["job_id"], round=index, path=str(base_resolved)) from exc
    if (not relative.parts or relative.parts[0] != "training" or len(relative.parts) < 2
            or not relative.parts[-1].startswith("checkpoint-")
            or not relative.parts[-1][len("checkpoint-"):].isdigit()):
        raise FormalError("Production checkpoint path is not round-N/training/checkpoint-<step>",
                          job_id=job["job_id"], round=index, path=str(relative))
    manifest_raw = trained.get("batch_manifest_path")
    manifest_hash = trained.get("batch_manifest_hash")
    if not isinstance(manifest_raw, str) or not manifest_raw or not Path(manifest_raw).is_absolute():
        raise FormalError("Production trainer result lacks explicit batch_manifest_path",
                          job_id=job["job_id"], round=index)
    manifest_path = Path(manifest_raw)
    try:
        manifest_path.resolve().relative_to(round_dir.resolve())
    except ValueError as exc:
        raise FormalError("Production batch manifest path is outside authorized round dir",
                          job_id=job["job_id"], round=index, path=str(manifest_path)) from exc
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FormalError("Production batch manifest file is missing",
                          job_id=job["job_id"], round=index, path=str(manifest_path))
    if manifest_hash != sha(manifest_path):
        raise FormalError("Production batch_manifest_hash differs from actual batch manifest",
                          job_id=job["job_id"], round=index)
    manifest_body = read(manifest_path)
    if not isinstance(manifest_body, dict) or             list(manifest_body.get("training_order") or []) != order:
        raise FormalError("Production batch manifest training_order differs from round order",
                          job_id=job["job_id"], round=index)
    if not isinstance(round_row.get("batch_id"), str) or not round_row.get("batch_id"):
        raise FormalError("Production v3-state round lacks batch_id",
                          job_id=job["job_id"], round=index)
    if manifest_body.get("batch_id") != round_row.get("batch_id"):
        raise FormalError("Production batch manifest batch_id differs from v3-state round",
                          job_id=job["job_id"], round=index)
    cost_raw = trained.get("cost_receipt")
    if not isinstance(cost_raw, str) or not cost_raw or not Path(cost_raw).is_absolute():
        raise FormalError("Production trainer result lacks explicit cost_receipt path",
                          job_id=job["job_id"], round=index)
    cost_path = Path(cost_raw)
    expected_cost = (base_resolved / "training-cost.json").resolve()
    if cost_path.resolve() != expected_cost:
        raise FormalError("Production cost_receipt is not the trained checkpoint's cost receipt",
                          job_id=job["job_id"], round=index, path=str(cost_path))
    if cost_path.is_symlink() or not cost_path.is_file():
        raise FormalError("Production checkpoint training cost receipt is missing",
                          job_id=job["job_id"], round=index, path=str(cost_path))
    cost_sha = sha(cost_path)
    if trained.get("cost_receipt_hash") != cost_sha:
        raise FormalError("Production trainer cost_receipt_hash differs from actual cost file",
                          job_id=job["job_id"], round=index)
    cost_body = read(cost_path)
    if not isinstance(cost_body, dict):
        raise FormalError("Production training cost receipt must be an object",
                          job_id=job["job_id"], round=index)
    if cost_body.get("schema") != "checkpoint-training-cost-v1":
        raise FormalError("Unsupported production training cost receipt schema",
                          job_id=job["job_id"], round=index,
                          schema=cost_body.get("schema"))
    if type(cost_body.get("synthetic")) is not bool:
        raise FormalError("Production training cost receipt lacks boolean synthetic marker",
                          job_id=job["job_id"], round=index)
    if cost_body.get("synthetic") is not bool(plan.get("synthetic")):
        raise FormalError("Training cost receipt synthetic marker differs from frozen plan",
                          job_id=job["job_id"], round=index,
                          receipt=cost_body.get("synthetic"), plan=plan.get("synthetic"))
    gpu_hours = cost_body.get("gpu_hours")
    if (isinstance(gpu_hours, bool) or not isinstance(gpu_hours, (int, float))
            or not math.isfinite(float(gpu_hours))):
        raise FormalError("Production training cost receipt has invalid gpu_hours",
                          job_id=job["job_id"], round=index)
    if model_ref.get("training_cost") != cost_body:
        raise FormalError("model_ref.training_cost differs from actual checkpoint cost receipt",
                          job_id=job["job_id"], round=index)
    if "gpu_hours" in trained and trained.get("gpu_hours") != gpu_hours:
        raise FormalError("stage trained gpu_hours differs from checkpoint cost receipt",
                          job_id=job["job_id"], round=index)
    if "cost_usd" in trained and trained.get("cost_usd") != cost_body.get("monetary_cost"):
        raise FormalError("stage trained cost_usd differs from checkpoint cost receipt",
                          job_id=job["job_id"], round=index)
    if not round_row.get("cost_receipt") or not round_row.get("cost_receipt_hash"):
        raise FormalError("v3-state round lacks cost_receipt/cost_receipt_hash",
                          job_id=job["job_id"], round=index)
    if Path(round_row["cost_receipt"]).resolve() != cost_path.resolve():
        raise FormalError("v3-state round cost_receipt differs from committed stage cost receipt",
                          job_id=job["job_id"], round=index)
    if round_row["cost_receipt_hash"] != cost_sha:
        raise FormalError("v3-state round cost_receipt_hash differs from actual cost file",
                          job_id=job["job_id"], round=index)
    before_id = _ablation_model_identity(before)
    expected_base = (before.get("root_identity") or before.get("base_identity") or before_id)
    if model_ref.get("base_identity") != expected_base:
        raise FormalError("Production base_identity differs from model_before chain",
                          job_id=job["job_id"], round=index)
    if model_ref.get("parent_identity") != before_id:
        raise FormalError("Production parent_identity differs from model_before identity",
                          job_id=job["job_id"], round=index)
    # Handle an explicitly defined weights_hash without confusing it with the
    # ServerBackend composite identity.  Only compute a checkpoint fingerprint
    # when that field is actually present.
    weights_hash = model_ref.get("weights_hash")
    checkpoint_fp = None
    if weights_hash not in (None, ""):
        nested = before.get("model_ref") if isinstance(before.get("model_ref"), dict) else {}
        known = {model_ref.get("base_identity"), before_id,
                 model_ref.get("parent_identity"), nested.get("weights_hash")}
        if weights_hash not in known:
            checkpoint_fp = checkpoint_fingerprint(base_resolved)[0]
            if weights_hash != checkpoint_fp:
                raise FormalError("Production weights_hash is neither a base identity nor the final checkpoint fingerprint",
                                  job_id=job["job_id"], round=index)
    return {
        "round": index, "model_ref": model_ref, "model_ref_copy": copy.deepcopy(model_ref),
        "checkpoint_path": str(base_resolved), "cost_path": str(cost_path.resolve()),
        "cost_sha": cost_sha, "cost_body": cost_body,
        "checkpoint_fingerprint": checkpoint_fp,
    }


def _legacy_synthetic_round(plan, job, branch_dir, index, round_row, order, trained,
                            before, model_ref, backend):
    """Preserve the explicit synthetic-only tiny layout used by earlier checks."""
    if not plan.get("synthetic"):
        raise FormalError(
            "Ablation committed stage lacks production full checkpoint fields; "
            "tiny/synthetic layout is only allowed for explicit synthetic plans",
            job_id=job["job_id"], round=index)
    from self_curate.training.artifacts import checkpoint_fingerprint
    round_dir = Path(branch_dir) / ("round-%d" % index)
    cost_path = round_dir / "training-cost.json"
    if not cost_path.is_file():
        raise FormalError("Synthetic ablation round training cost receipt is missing",
                          job_id=job["job_id"], round=index)
    cost_body = read(cost_path)
    cost_sha = sha(cost_path)
    if round_row.get("cost_receipt") and Path(round_row["cost_receipt"]).resolve() != cost_path.resolve():
        raise FormalError("Synthetic round cost_receipt path differs from round cost receipt",
                          job_id=job["job_id"], round=index)
    if round_row.get("cost_receipt_hash") and round_row["cost_receipt_hash"] != cost_sha:
        raise FormalError("Synthetic round cost_receipt_hash differs from actual cost file",
                          job_id=job["job_id"], round=index)
    if trained.get("cost_receipt") and Path(trained["cost_receipt"]).resolve() != cost_path.resolve():
        raise FormalError("Synthetic trained cost_receipt path differs from round cost receipt",
                          job_id=job["job_id"], round=index)
    if trained.get("cost_receipt_hash") and trained["cost_receipt_hash"] != cost_sha:
        raise FormalError("Synthetic trained cost_receipt_hash differs from actual cost file",
                          job_id=job["job_id"], round=index)
    consumed_path = round_dir / "trainer-consumption.json"
    if consumed_path.is_file():
        consumed = read(consumed_path)
        if int(consumed.get("round", index)) != index or \
                list(consumed.get("training_order") or []) != order:
            raise FormalError("Trainer consumption order differs from round best manifest",
                              job_id=job["job_id"], round=index)
    expected_fp = (trained.get("weights_hash") or model_ref.get("weights_hash")
                   or (round_row.get("model_after") or {}).get("weights_hash"))
    if not expected_fp:
        raise FormalError("Synthetic ablation round lacks weights_hash checkpoint identity",
                          job_id=job["job_id"], round=index)
    checkpoint_root = round_dir / "full"
    if not checkpoint_root.is_dir():
        raise FormalError("Synthetic ablation final checkpoint directory is missing",
                          job_id=job["job_id"], round=index, path=str(checkpoint_root))
    observed_fp, files = checkpoint_fingerprint(checkpoint_root)
    if observed_fp != expected_fp:
        raise FormalError("Synthetic ablation checkpoint fingerprint differs from weights_hash",
                          job_id=job["job_id"], round=index)
    if trained.get("weights_hash") and model_ref.get("weights_hash") and \
            trained["weights_hash"] != model_ref["weights_hash"]:
        raise FormalError("Synthetic ablation trained/model weights_hash conflict",
                          job_id=job["job_id"], round=index)
    if round_row.get("model_after", {}).get("weights_hash") and \
            round_row["model_after"]["weights_hash"] != expected_fp:
        raise FormalError("Synthetic ablation v3-state weights_hash differs from checkpoint",
                          job_id=job["job_id"], round=index)
    return {
        "round": index, "model_ref": model_ref, "model_ref_copy": copy.deepcopy(model_ref),
        "checkpoint_path": str(checkpoint_root.resolve()),
        "cost_path": str(cost_path.resolve()), "cost_sha": cost_sha,
        "cost_body": cost_body, "checkpoint_fingerprint": observed_fp,
        "checkpoint_files": files,
    }


def _resolve_ablation_context(plan, job, branch_dir, vstate, *, legal_ids=None,
                              backend=None, verify_backend_model=False):
    from self_curate.experiments.ordinary.v3_experiment import validate_snapshot_history_state
    if not isinstance(vstate, dict) or vstate.get("complete") is not True:
        raise FormalError("Ablation v3-state is not complete", job_id=job["job_id"])
    if vstate.get("ablation_variant") != job["variant"]:
        raise FormalError("Ablation v3-state variant differs from frozen job", job_id=job["job_id"])
    if vstate.get("plan_hash") != job["ablation_plan_hash"]:
        raise FormalError("Ablation v3-state plan_hash differs from frozen job", job_id=job["job_id"])
    if vstate.get("branch_key") != job["ablation_entry_key"]:
        raise FormalError("Ablation v3-state branch_key differs from frozen job", job_id=job["job_id"])
    try:
        validate_snapshot_history_state(vstate, variant=job["variant"])
    except Exception as exc:
        raise FormalError("Ablation snapshot history verification failed: " + str(exc),
                          job_id=job["job_id"]) from exc
    rounds = list(vstate.get("rounds") or [])
    expected_rounds = int(job.get("rounds", 3))
    if len(rounds) != expected_rounds:
        raise FormalError("Ablation v3-state rounds are incomplete", job_id=job["job_id"],
                          expected=expected_rounds, actual=len(rounds))
    quotas = list((job.get("quota") or {}).get("quotas") or [])
    if len(quotas) != expected_rounds:
        raise FormalError("Frozen ablation quotas do not match rounds", job_id=job["job_id"])
    attempts = list(vstate.get("attempts") or [])
    max_attempts = int(job.get("max_inner_attempts", 5))
    if job["variant"] == "v3":
        if len(attempts) != expected_rounds * max_attempts:
            raise FormalError("V3 ablation attempts do not match the 3x5 protocol",
                              job_id=job["job_id"], actual=len(attempts))
        revisions = sum(1 for item in attempts if item.get("revision_no_change") is not None)
        if revisions != expected_rounds * (max_attempts - 1):
            raise FormalError("V3 ablation revision count does not match 3x4 protocol",
                              job_id=job["job_id"], actual=revisions)
    if job["variant"] == "v1":
        history = [int(item.get("round", 0))
                   for item in (vstate.get("snapshot_history") or [])]
        if history != list(range(1, expected_rounds + 1)):
            raise FormalError("V1 ablation snapshot history is not three rounds",
                              job_id=job["job_id"], actual=history)
    if legal_ids is None:
        _contract, _pool, _rows, legal_ids, _content, _order = _verify_legal_pool_job(plan, job)
    legal_set = set(legal_ids)
    exposed = set()
    orders = []
    previous_after = None
    final_model = None
    final_context = None
    round_receipts = []
    formats = set()
    for index, round_row in enumerate(rounds, start=1):
        if int(round_row.get("round", 0)) != index:
            raise FormalError("Ablation round numbering is not contiguous", job_id=job["job_id"])
        order = list(round_row.get("training_order") or [])
        if len(order) != int(quotas[index - 1]) or len(set(order)) != len(order):
            raise FormalError("Ablation round training_order differs from frozen quota",
                              job_id=job["job_id"], round=index)
        if set(order) & exposed:
            raise FormalError("Ablation round repeats exposed IDs", job_id=job["job_id"],
                              round=index)
        if not set(order) <= legal_set:
            raise FormalError("Ablation round selected IDs outside legal pool",
                              job_id=job["job_id"], round=index)
        verification = round_row.get("best_verification") or {}
        if verification.get("manifest_order_hash") != digest(order):
            raise FormalError("Ablation round best manifest hash differs from training_order",
                              job_id=job["job_id"], round=index)
        if verification.get("consumed_order_hash") != digest(order):
            raise FormalError("Ablation round consumed order differs from best manifest",
                              job_id=job["job_id"], round=index)
        if not isinstance(round_row.get("batch_id"), str) or not round_row.get("batch_id"):
            raise FormalError("Ablation round lacks its best batch_id", job_id=job["job_id"], round=index)
        if not isinstance(round_row.get("program_hash"), str) or not round_row.get("program_hash"):
            raise FormalError("Ablation round lacks its best program_hash", job_id=job["job_id"], round=index)
        if not isinstance(round_row.get("best_attempt"), int):
            raise FormalError("Ablation round lacks its best_attempt", job_id=job["job_id"], round=index)
        row_attempts = [item for item in attempts if int(item.get("round", 0)) == index]
        best_no = int(round_row.get("best_attempt") or 0)
        best_row = next((item for item in row_attempts
                         if int(item.get("attempt", 0)) == best_no), None)
        if best_row is None:
            raise FormalError("Ablation best attempt is absent from v3-state attempts",
                              job_id=job["job_id"], round=index)
        candidate_batch = ((best_row.get("candidate") or {}).get("batch") or {})
        if list(candidate_batch.get("training_order") or []) != order:
            raise FormalError("Ablation best attempt batch order differs from round training_order",
                              job_id=job["job_id"], round=index)
        if candidate_batch.get("batch_id") != round_row.get("batch_id"):
            raise FormalError("Ablation best attempt batch_id differs from round batch_id",
                              job_id=job["job_id"], round=index)
        if (best_row.get("program_hash") != round_row.get("program_hash")
                or not isinstance(best_row.get("program_hash"), str)):
            raise FormalError("Ablation best attempt program_hash differs from round",
                              job_id=job["job_id"], round=index)
        if best_row.get("attempt") != round_row.get("best_attempt"):
            raise FormalError("Ablation round best_attempt differs from selected best row",
                              job_id=job["job_id"], round=index)
        stage_path = Path(branch_dir) / ("round-%d" % index) / "v3-stage.json"
        if not stage_path.is_file():
            raise FormalError("Ablation round stage receipt is missing",
                              job_id=job["job_id"], round=index)
        stage = read(stage_path)
        if stage.get("stage") != "committed":
            raise FormalError("Ablation round stage is not committed",
                              job_id=job["job_id"], round=index, stage=stage.get("stage"))
        stage_identity = stage.get("identity") or {}
        if int(stage_identity.get("round", 0)) != index or \
                list(stage_identity.get("training_order") or []) != order:
            raise FormalError("Ablation round stage identity differs from v3-state manifest",
                              job_id=job["job_id"], round=index)
        if stage_identity.get("batch_id") != round_row.get("batch_id"):
            raise FormalError("Ablation round stage batch_id differs from v3-state",
                              job_id=job["job_id"], round=index)
        if stage_identity.get("program_hash") != round_row.get("program_hash"):
            raise FormalError("Ablation round stage program_hash differs from v3-state",
                              job_id=job["job_id"], round=index)
        trained = stage.get("trained")
        if not isinstance(trained, dict):
            raise FormalError("Ablation committed stage lacks trained receipt",
                              job_id=job["job_id"], round=index)
        if trained.get("training_complete") is not True:
            raise FormalError("Ablation committed stage trained receipt is incomplete",
                              job_id=job["job_id"], round=index)
        if list(trained.get("training_order") or []) != order:
            raise FormalError("Ablation committed stage training_order differs from manifest",
                              job_id=job["job_id"], round=index)
        from self_curate.experiments.ordinary.training_consumption import (
            validate_training_consumption,
        )
        try:
            validate_training_consumption(
                trained, expected_order=order,
                expected_batch_id=round_row.get("batch_id"),
                expected_manifest_hash=digest(candidate_batch))
        except ValueError as exc:
            raise FormalError(
                "Ablation committed stage lacks valid independent training-consumption evidence: "
                + str(exc), job_id=job["job_id"], round=index) from exc
        evidence = trained.get("evidence")
        if (not isinstance(evidence, dict)
                or evidence.get("round") != index
                or evidence.get("attempt") != "best"
                or evidence.get("program_hash") != round_row.get("program_hash")):
            raise FormalError("Ablation committed stage round/attempt/program evidence differs",
                              job_id=job["job_id"], round=index)
        if (not trained.get("cost_receipt") or not trained.get("cost_receipt_hash")
                or trained.get("cost_receipt") != round_row.get("cost_receipt")
                or trained.get("cost_receipt_hash") != round_row.get("cost_receipt_hash")):
            raise FormalError("Ablation committed stage cost receipt differs from v3-state round",
                              job_id=job["job_id"], round=index)
        before = trained.get("model_before")
        if not isinstance(before, dict) or digest(before) != digest(round_row.get("model_before")):
            raise FormalError("Ablation stage model_before differs from v3-state round",
                              job_id=job["job_id"], round=index)
        decision = stage.get("decision") or {}
        outcome = decision.get("outcome") or round_row.get("decision")
        if outcome not in ("accept", "reject"):
            raise FormalError("Ablation round decision outcome is invalid",
                              job_id=job["job_id"], round=index)
        if round_row.get("decision") not in (None, outcome):
            raise FormalError("Ablation stage decision differs from v3-state",
                              job_id=job["job_id"], round=index)
        model_ref = trained.get("model_ref")
        if not isinstance(model_ref, dict):
            raise FormalError("Ablation committed stage lacks model_ref",
                              job_id=job["job_id"], round=index)
        expected_after = model_ref if outcome == "accept" else before
        if digest(expected_after) != digest(round_row.get("model_after")):
            raise FormalError("Ablation round model_after differs from committed stage/model_before",
                              job_id=job["job_id"], round=index)
        before_id = _ablation_model_identity(before)
        if not before_id:
            raise FormalError("Ablation stage model_before lacks identity",
                              job_id=job["job_id"], round=index)
        if index == 1:
            if before_id != vstate.get("initial_model_hash"):
                raise FormalError("Ablation round-1 model_before differs from initial_model_hash",
                                  job_id=job["job_id"])
        else:
            if previous_after is None or before_id != _ablation_model_identity(previous_after):
                raise FormalError("Ablation model_before identity breaks current chain",
                                  job_id=job["job_id"], round=index)
            if digest(before) != digest(previous_after):
                raise FormalError("Ablation model_before object differs from previous model_after",
                                  job_id=job["job_id"], round=index)
        production = (
            model_ref.get("full_checkpoint") is True
            and all(key in model_ref for key in ("base_path", "identity", "base_identity",
                                                 "parent_identity", "training_cost")))
        if production:
            info = _production_round_checkpoint(
                plan, job, branch_dir, index, round_row, order, trained, before, model_ref,
                None)
            formats.add("production")
            model_out = copy.deepcopy(model_ref)
            model_out["final_cost_receipt"] = info["cost_path"]
            model_out["final_cost_receipt_hash"] = info["cost_sha"]
            model_out["final_checkpoint_round"] = index
            if info.get("checkpoint_fingerprint"):
                model_out["final_checkpoint_fingerprint"] = info["checkpoint_fingerprint"]
        else:
            info = _legacy_synthetic_round(
                plan, job, branch_dir, index, round_row, order, trained, before, model_ref,
                backend if verify_backend_model else None)
            formats.add("synthetic_tiny")
            base_identity = vstate.get("initial_model_hash")
            if backend is not None and getattr(backend, "kind", None) == "real":
                bindings = getattr(backend, "bindings", None)
                models = bindings.get("models") if isinstance(bindings, dict) else None
                asset = models.get(job["model"]) if isinstance(models, dict) else None
                if isinstance(asset, dict) and asset.get("model_hash"):
                    if base_identity and str(base_identity) != str(asset["model_hash"]):
                        raise FormalError("Synthetic ablation initial model hash differs from backend binding",
                                          job_id=job["job_id"])
                    base_identity = asset["model_hash"]
            if not base_identity:
                raise FormalError("Synthetic ablation final model lacks base identity",
                                  job_id=job["job_id"])
            parent_identity = base_identity
            if index > 1:
                previous = rounds[index - 2].get("model_after") or {}
                parent_identity = (previous.get("weights_hash") or previous.get("model_hash")
                                   or previous.get("identity") or base_identity)
            checkpoint_root = Path(info["checkpoint_path"])
            adapter_files = {str(path.relative_to(checkpoint_root)): sha(path)
                             for path in sorted(checkpoint_root.rglob("*")) if path.is_file()}
            observed_identity = digest({
                "base_identity": base_identity,
                "parent_identity": parent_identity,
                "adapter_files": adapter_files,
            })
            model_out = {
                **copy.deepcopy(model_ref),
                "model_ref": copy.deepcopy(model_ref),
                "identity": observed_identity,
                "weights_hash": info["checkpoint_fingerprint"],
                "base_path": str(checkpoint_root.resolve()),
                "adapter": None,
                "full_checkpoint": True,
                "base_identity": base_identity,
                "parent_identity": parent_identity,
                "final_checkpoint_round": index,
                "final_checkpoint_fingerprint": info["checkpoint_fingerprint"],
                "final_checkpoint_files": info.get("checkpoint_files") or {},
            }
            if info.get("cost_body") is not None:
                model_out["training_cost"] = info["cost_body"]
                model_out["training_cost_path"] = info["cost_path"]
        round_receipts.append({
            "round": index, "cost_receipt": info["cost_path"],
            "cost_receipt_hash": info["cost_sha"],
            "checkpoint_path": info["checkpoint_path"],
            "model_identity": info["model_ref"].get("identity"),
        })
        if index == expected_rounds:
            final_model = model_out
            final_context = info
        exposed.update(order)
        orders.append(order)
        previous_after = round_row.get("model_after")
    if set(vstate.get("exposed_ids") or []) != exposed or \
            len(exposed) != int((job.get("quota") or {}).get("K", -1)):
        raise FormalError("Ablation exposed IDs differ from frozen K/quota",
                          job_id=job["job_id"], actual=len(exposed))
    last_after = rounds[-1].get("model_after")
    if digest(vstate.get("current_model")) != digest(last_after):
        raise FormalError("Ablation v3-state current_model differs from final model_after",
                          job_id=job["job_id"])
    if len(formats) != 1:
        raise FormalError("Ablation stages mix production and synthetic checkpoint layouts",
                          job_id=job["job_id"])
    if final_model is None:
        raise FormalError("Ablation context produced no final model", job_id=job["job_id"])
    if verify_backend_model:
        if backend is not None and hasattr(backend, "verify_model"):
            try:
                backend.verify_model(final_model)
            except Exception as exc:
                raise FormalError("Final ablation model failed ServerBackend.verify_model: "
                                  + str(exc), job_id=job["job_id"]) from exc
        elif backend is not None and getattr(backend, "kind", None) == "real":
            raise FormalError("Real backend lacks verify_model for final ablation model",
                              job_id=job["job_id"])
        elif "production" in formats:
            base_path = Path(final_model["base_path"])
            adapter_files = {str(path.relative_to(base_path)): sha(path)
                             for path in sorted(base_path.rglob("*")) if path.is_file()}
            observed = digest({"base_identity": final_model["base_identity"],
                               "parent_identity": final_model["parent_identity"],
                               "adapter_files": adapter_files})
            if observed != final_model["identity"]:
                raise FormalError("Final production ablation checkpoint files changed",
                                  job_id=job["job_id"])
    return {
        "vstate": vstate, "orders": orders, "exposed": exposed,
        "final_model": final_model, "round_receipts": round_receipts,
        "format": next(iter(formats)),
        "final_checkpoint_fingerprint": final_context.get("checkpoint_fingerprint"),
        "final_cost_receipt": final_context.get("cost_path"),
        "final_cost_receipt_hash": final_context.get("cost_sha"),
    }


def _validate_ablation_v3_state(plan, job, branch_dir, legal_ids):
    """Verify committed framework stages, manifests, checkpoint/cost chains."""
    vstate_path = Path(branch_dir) / "v3-state.json"
    if not vstate_path.is_file():
        raise FormalError("Ablation v3-state.json is missing", job_id=job["job_id"])
    vstate = read(vstate_path)
    context = _resolve_ablation_context(plan, job, branch_dir, vstate, legal_ids=legal_ids,
                                        backend=None, verify_backend_model=False)
    return context["vstate"], context["orders"], context["exposed"]


def _ablation_final_model(plan, job, branch_dir, vstate, backend):
    """Recover the final full-parameter model from verified committed stages."""
    context = _resolve_ablation_context(plan, job, branch_dir, vstate, legal_ids=None,
                                        backend=backend, verify_backend_model=True)
    return context["final_model"]


def _execute_ablation_job(plan, job, *, resume, backend, allow_synthetic, config, runtime=None):
    if not plan.get("synthetic") and getattr(backend, "kind", None) == "mock":
        raise FormalError("Formal ablation tasks always forbid the mock backend",
                          job_id=job.get("job_id"), blocked=True)
    branch_dir = Path(job["run_dir"])
    state_path = branch_dir / "state.json"
    base_identity = digest({"branch": _branch_identity(plan, job)})
    state, already = _prepare_branch_state(
        job, branch_dir, state_path,
        {"base_identity": base_identity, "job_id": job["job_id"]}, resume)
    # Never train or evaluate before validating the exact frozen/isolated bundle.
    bundle, shared, legal_rows, legal_ids = _validate_ablation_bundle(
        plan, job, runtime=runtime, backend=backend)
    vstate_path = branch_dir / "v3-state.json"
    vstate = None
    if vstate_path.is_file():
        try:
            candidate = read(vstate_path)
        except Exception as exc:
            raise FormalError("Ablation v3-state is unreadable: " + str(exc),
                              job_id=job["job_id"]) from exc
        if isinstance(candidate, dict) and candidate.get("complete") is True:
            vstate = candidate
    if already:
        context = _resolve_ablation_context(
            plan, job, branch_dir, vstate, legal_ids=legal_ids, backend=backend,
            verify_backend_model=True)
        final_model = context["final_model"]
        if state.get("final_model_identity") not in (None, final_model["identity"]):
            raise FormalError("Completed ablation state final model differs from checkpoint",
                              job_id=job["job_id"])
        expected_cost = _branch_cost(None, plan, round_costs=context.get("round_receipts"))
        receipt_path = Path(state.get("receipt") or (branch_dir / "branch-receipt.json"))
        receipt_body = read(receipt_path)
        if state.get("cost") != expected_cost or receipt_body.get("cost") != expected_cost:
            raise FormalError("Completed ablation branch cost differs from verified round receipts",
                              job_id=job["job_id"])
        return {"job_id": job["job_id"], "status": "already_complete",
                "evidence_path": str(branch_dir.resolve())}
    if vstate is None:
        # Both formal and synthetic CPU integration use the existing framework
        # runtime (V3Runner/ServerV3BundleRuntime, roles, NICE, site trainer).
        from self_curate.experiments.ordinary import exp002_ablation as ablation
        try:
            result = ablation.execute(
                job["ablation_plan"], bundle_root=job["bundles_root"],
                shared_root=job["shared_root"], output=job["ablation_output"], resume=resume,
                models=[job["model"]], variants=[job["variant"]])
        except Exception as exc:
            raise FormalError("Ablation framework runtime failed: " + str(exc),
                              job_id=job["job_id"]) from exc
        row = next((item for item in result.get("results", [])
                    if item.get("key") == job["ablation_entry_key"]), None)
        if row is None:
            return {"job_id": job["job_id"], "status": "failed",
                    "error": "Ablation runtime produced no matching branch result",
                    "evidence_path": str(branch_dir.resolve())}
        if row.get("status") not in ("completed", "already_complete"):
            return {"job_id": job["job_id"],
                    "status": "blocked" if row.get("status") == "blocked"
                    else str(row.get("status") or "incomplete"),
                    "error": str(row.get("blocked") or row.get("status")),
                    "evidence_path": str(branch_dir.resolve())}
        if not vstate_path.is_file():
            raise FormalError("Ablation runtime produced no v3-state.json",
                              job_id=job["job_id"])
        candidate = read(vstate_path)
        if not isinstance(candidate, dict) or candidate.get("complete") is not True:
            raise FormalError("Ablation v3-state is not complete", job_id=job["job_id"])
        vstate = candidate
    context = _resolve_ablation_context(
        plan, job, branch_dir, vstate, legal_ids=legal_ids, backend=backend,
        verify_backend_model=True)
    round_orders = context["orders"]
    exposed = context["exposed"]
    final_model = context["final_model"]
    local_config = copy.deepcopy(config) if config else _effective_config(
        plan, job, runtime=runtime)
    local_config["model"] = job["model"]
    local_config["seed"] = int(plan["seed"])
    _check_effective_training_matches(plan, job, local_config)
    state_identity = digest({
        "branch": _branch_identity(plan, job),
        "bundle_identity": bundle.get("bundle_identity"),
        "shared_manifest_hash": shared.get("manifest_hash"),
        "v3_state_hash": sha(vstate_path),
        "training": local_config["training"],
    })
    if state is not None:
        if state.get("identity") not in (None, state_identity):
            raise FormalError("Ablation branch state identity changed after verification",
                              job_id=job["job_id"])
        if state.get("training_complete") and \
                state.get("final_model_identity") not in (None, final_model["identity"]):
            raise FormalError("Ablation branch final model identity differs from checkpoint",
                              job_id=job["job_id"])
        if state.get("final_model_path") and \
                Path(state["final_model_path"]).resolve() != Path(final_model["base_path"]).resolve():
            raise FormalError("Ablation branch final model path differs from checkpoint",
                              job_id=job["job_id"])
    else:
        state = {"identity": state_identity, "base_identity": base_identity,
                 "run_id": run_id(), "complete": False, "training_complete": False,
                 "evaluation_complete": False, "evaluations": {}, "model": None,
                 "synthetic": bool(plan.get("synthetic")), "job_id": job["job_id"]}
    last_round = len(round_orders)
    last_order = list(round_orders[-1])
    rows_by_id = {row["id"]: row for row in legal_rows}
    selected_path = branch_dir / ("round-%d" % last_round) / "selected.jsonl"
    text = "".join(json.dumps(rows_by_id[sample_id], ensure_ascii=False) + "\n"
                   for sample_id in last_order)
    if selected_path.exists():
        try:
            existing_rows = _rows_from_jsonl(selected_path)
        except Exception as exc:
            raise FormalError("Ablation final round selected rows are unreadable: " + str(exc),
                              job_id=job["job_id"]) from exc
        expected_rows = [rows_by_id[sample_id] for sample_id in last_order]
        if existing_rows != expected_rows:
            raise FormalError("Ablation final round selected rows changed",
                              job_id=job["job_id"])
    else:
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(text, encoding="utf-8", newline="\n")
    data_sha = sha(selected_path)
    state.update({
        "identity": state_identity,
        "training": local_config["training"],
        "learning_rate": float(job["learning_rate"]),
        "benchmarks": list(job["benchmarks"]),
        "dataset": job["dataset"], "model_name": job["model"], "method": job["variant"],
        "bundle_identity": bundle.get("bundle_identity"),
        "shared_manifest_hash": shared.get("manifest_hash"),
        "quota": copy.deepcopy(job["quota"]),
        "manifest_ids": sorted(exposed), "manifest_order_hash": digest(sorted(exposed)),
        "data": str(selected_path.resolve()), "data_sha256": data_sha,
        "v3_state_hash": sha(vstate_path),
        "round_training_orders": round_orders,
        "exposure": {
            "rounds": [{"round": index, "ids": list(order), "quota": len(order)}
                       for index, order in enumerate(round_orders, start=1)],
            "unique_ids": sorted(exposed), "unique_count": len(exposed),
            "quota_sum": sum(len(order) for order in round_orders),
        },
    })
    write(state_path, state)
    effective_job = dict(job)
    effective_job.update({"_data_path": str(selected_path.resolve()),
                          "_data_sha256": data_sha, "_data_ids": last_order})
    trained = {"identity": final_model["identity"],
               "epoch_checkpoints": [{"epoch": int(local_config["training"]["epochs"]),
                                      "global_step": None, "model": final_model}]}
    if final_model.get("weights_hash") is not None:
        trained["weights_hash"] = final_model["weights_hash"]
    extra_receipt = {
        "bundle_identity": bundle.get("bundle_identity"),
        "shared_manifest_hash": shared.get("manifest_hash"),
        "ablation_plan_hash": job["ablation_plan_hash"],
        "v3_state_hash": sha(vstate_path),
        "final_checkpoint_fingerprint": (final_model.get("final_checkpoint_fingerprint")
                                         if final_model.get("final_checkpoint_fingerprint") is not None
                                         else final_model.get("weights_hash")),
        "final_checkpoint_path": final_model.get("base_path") or final_model.get("adapter"),
        "final_cost_receipt": context.get("final_cost_receipt"),
        "final_cost_receipt_hash": context.get("final_cost_receipt_hash"),
        "round_costs": context.get("round_receipts"),
        "round_training_orders": round_orders,
        "exposure": state.get("exposure"),
    }
    return _finalize_branch(
        plan, effective_job, backend=backend, config=local_config, trained=trained,
        branch_dir=branch_dir, state_path=state_path, state=state, resume=resume,
        extra_receipt=extra_receipt, round_costs=context.get("round_receipts"))


# --------------------------------------------------------------------------- plan execution

def _reuse_framework_job(plan, job):
    """Reuse a previously executed identical V3 job without training/eval."""
    branch_dir = Path(job["run_dir"])
    branch_dir.mkdir(parents=True, exist_ok=True)
    identity = job.get("framework_identity") or framework_job_identity(job)
    source_receipt_path = None
    source_body = None
    reuse_info = job.get("reuse_receipt")
    if reuse_info and reuse_info.get("path"):
        path = Path(reuse_info["path"])
        if not path.is_file() or sha(path) != reuse_info.get("sha256"):
            raise FormalError("Reuse receipt missing or checksum changed", job_id=job["job_id"])
        source_body = read(path)
        source_receipt_path = str(path.resolve())
    elif job.get("reuse_source_run_dir"):
        path = Path(job["reuse_source_run_dir"]) / "branch-receipt.json"
        if path.is_file():
            source_body = read(path)
            if source_body.get("receipt_hash") != digest(
                    {k: v for k, v in source_body.items() if k != "receipt_hash"}):
                raise FormalError("Source branch receipt tampered before reuse", job_id=job["job_id"])
            if source_body.get("framework_identity") not in (None, identity):
                raise FormalError("Source branch receipt framework identity differs", job_id=job["job_id"])
            source_receipt_path = str(path.resolve())
    if not isinstance(source_body, dict) or source_body.get("complete") is not True:
        return {"job_id": job["job_id"], "status": "blocked",
                "blockers": ["reuse_source_not_complete"],
                "error": "Identical V3 source job is not complete; do not duplicate launch",
                "evidence_path": str(branch_dir.resolve())}
    body = {
        "schema": "ordinary-exp002-formal-branch-v1",
        "plan_hash": plan["plan_hash"],
        "job_id": job["job_id"],
        "job_hash": digest({k: v for k, v in job.items() if not k.startswith("_")}),
        "kind": job.get("kind"), "model": job["model"], "dataset": job["dataset"],
        "domain": job.get("domain"), "method": job.get("method"),
        "variant": job.get("variant"), "learning_rate": job.get("learning_rate"),
        "epochs": job.get("training", {}).get("epochs"),
        "round_epochs": job.get("round_epochs"),
        "framework_epoch_policy": (plan.get("resolved_config") or {}).get(
            "framework_epoch_policy", "legacy_per_round"),
        "protocol_revision": (plan.get("resolved_config") or {}).get("protocol_revision"),
        "dataset_epochs": plan.get("dataset_epochs"),
        "framework_identity": identity,
        "reuse_of_job_id": job.get("reuse_of_job_id"),
        "reuse_status": "reuse_verified_identity_match_no_launch",
        "reuse_source_receipt": source_receipt_path,
        "reuse_source_receipt_sha256": (sha(source_receipt_path)
                                        if source_receipt_path else None),
        "manifest_ids": source_body.get("manifest_ids"),
        "manifest_order_hash": source_body.get("manifest_order_hash"),
        "data_sha256": source_body.get("data_sha256"),
        "final_model": source_body.get("final_model"),
        "evaluations": source_body.get("evaluations") or {},
        "training_complete": True,
        "evaluation_complete": True,
        "complete": True,
        "cost": source_body.get("cost"),
        "exposure": source_body.get("exposure"),
        "synthetic": bool(plan.get("synthetic")),
        "formal": not bool(plan.get("synthetic")),
        "final_benchmark_visible_to_selection": False,
        "final_benchmark_visible_to_roles": False,
        "reused_no_training_or_evaluation_executed": True,
    }
    body["receipt_hash"] = digest(body)
    receipt_path = branch_dir / "branch-receipt.json"
    write(receipt_path, body)
    state = {
        "identity": digest({"reuse": identity, "job_id": job["job_id"]}),
        "run_id": run_id(), "complete": True, "training_complete": True,
        "evaluation_complete": True, "evaluations": body["evaluations"],
        "model": body.get("final_model"), "synthetic": bool(plan.get("synthetic")),
        "job_id": job["job_id"], "reuse_of_job_id": job.get("reuse_of_job_id"),
        "framework_identity": identity, "receipt": str(receipt_path.resolve()),
        "receipt_hash": sha(receipt_path), "cost": body.get("cost"),
        "exposure": body.get("exposure"),
    }
    write(branch_dir / "state.json", state)
    write(branch_dir / "reuse-receipt.json", {
        "schema": "exp002-framework-v3-reuse-receipt-v1",
        "target_job_id": job["job_id"], "source_job_id": job.get("reuse_of_job_id"),
        "framework_identity": identity, "source_receipt": source_receipt_path,
        "source_receipt_sha256": body["reuse_source_receipt_sha256"],
        "no_training": True, "no_evaluation": True,
    })
    return {"job_id": job["job_id"], "status": "reused_identity_match",
            "evidence_path": str(branch_dir.resolve())}


def execute_plan(plan_path, *, runtime=None, resume=False, allow_synthetic=False,
                 branch_ids=None, models=None, methods=None, datasets=None,
                 backend=None, output=None, bindings=None):
    """Execute selected formal branches through existing runtimes/backends."""
    plan = load_plan(plan_path)
    if plan.get("synthetic"):
        if not allow_synthetic:
            raise FormalError("Synthetic plan needs explicit allow_synthetic; never a formal run")
    else:
        if not plan.get("approved"):
            raise FormalError("Formal execution blocked: plan/config is not approved")
        if not (plan.get("resolved_config") or {}).get("approved"):
            raise FormalError("Formal execution blocked: frozen config is not approved")
        if config_pending(plan["resolved_config"]):
            raise FormalError("Formal execution blocked by unresolved fields: " +
                              ", ".join(r["path"] for r in config_pending(plan["resolved_config"])))
    if output is not None and Path(output).resolve() != Path(plan["run_root"]).resolve():
        raise FormalError("Execution output root differs from frozen plan run_root")
    selected = []
    for job in plan["jobs"]:
        if branch_ids and job["job_id"] not in set(branch_ids):
            continue
        if models and job["model"] not in set(models):
            continue
        if methods and job["method"] not in set(methods):
            continue
        if datasets and job["dataset"] not in set(datasets):
            continue
        selected.append(job)
    if not selected:
        raise FormalError("No formal branches selected")
    backend = _build_backend(plan, runtime, backend, bindings)
    if backend.kind == "real" and not runtime:
        raise FormalError("Real formal execution requires an explicit runtime mapping")
    from self_curate.training.recovery import lease
    from contextlib import nullcontext
    lease_context = (nullcontext() if backend.kind != "real" else
                     __import__("self_curate.experiments.ordinary.exp003_execute",
                                fromlist=["worker_gpu_lease"]).worker_gpu_lease(
                         backend, runtime, bindings or plan.get("bindings")
                         or os.environ.get("SELF_CURATE_BINDINGS")))
    def _selection_assets_only(job):
        if job.get("kind") != "baseline_static":
            return False
        allowed_prefixes = (
            "modernbert_", "gpt2_proxy_", "shared_warmup_", "candidate_train_dev_gradient",
            "nice_reward_", "warmup_optimizer_", "superfiltering_", "autoselection_",
            "controller_", "sae_", "claude_", "full_pool_block",
        )
        blockers = list(job.get("blockers") or [])
        return bool(blockers) and all(str(b).startswith(allowed_prefixes) for b in blockers)

    def _imported_selection_ready(job):
        selection_dir = Path(job.get("selection_dir") or "")
        return ((selection_dir / "selection_receipt.json").is_file() and
                (selection_dir / "selected_ids.jsonl").is_file())

    results = []
    with lease_context:
        for job in selected:
            if job.get("blockers"):
                imported_ok = (_selection_assets_only(job) and _imported_selection_ready(job))
                if not imported_ok:
                    results.append({"job_id": job["job_id"], "status": "blocked",
                                    "blockers": list(job["blockers"]),
                                    "evidence_path": job.get("run_dir")})
                    continue
            branch_lock = lease(Path(job["run_dir"]) / "branch.lock")
            try:
                with branch_lock:
                    if job.get("reuse_of_job_id"):
                        result = _reuse_framework_job(plan, job)
                        results.append(result)
                        continue
                    # Every ready branch must pass its complete Initial dependency
                    # gate before a trainer or selection can run.
                    _check_initial_gate(plan, job, backend=backend, runtime=runtime)
                    if job["kind"] == "ablation":
                        result = _execute_ablation_job(
                            plan, job, resume=resume, backend=backend,
                            allow_synthetic=allow_synthetic, config=None, runtime=runtime)
                    else:
                        cfg = _effective_config(plan, job, runtime=runtime)
                        if job["kind"] == "uds":
                            result = _execute_uds_job(
                                plan, job, resume=resume, backend=backend,
                                allow_synthetic=allow_synthetic, config=cfg)
                        elif job["method"] == "gip_sc":
                            result = _execute_gip_job(
                                plan, job, resume=resume, backend=backend,
                                allow_synthetic=allow_synthetic, config=cfg)
                        else:
                            result = _execute_baseline_job(
                                plan, job, resume=resume, backend=backend,
                                allow_synthetic=allow_synthetic, config=cfg)
            except FormalError as exc:
                result = {"job_id": job["job_id"],
                          "status": "blocked" if exc.details.get("blocked") else "failed",
                          "error": str(exc), "details": exc.details,
                          "evidence_path": job.get("run_dir")}
            except Exception as exc:
                result = {"job_id": job["job_id"], "status": "failed",
                          "error": type(exc).__name__ + ": " + str(exc),
                          "evidence_path": job.get("run_dir")}
            results.append(result)
    # Never overwrite one shared execution-summary.json across parallel workers:
    # each invocation publishes its own immutable result file; summarize rebuilds
    # from per-branch receipts/states.
    result_root = Path(plan["run_root"]) / "execution-results"
    result_root.mkdir(parents=True, exist_ok=True)
    invocation_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    summary = {
        "schema": "ordinary-exp002-formal-execution-result-v2",
        "invocation_id": invocation_id,
        "plan_hash": plan["plan_hash"], "synthetic": bool(plan.get("synthetic")),
        "results": results,
        "completed": sum(1 for r in results if r["status"] in ("completed", "already_complete")),
        "already_complete": sum(1 for r in results if r["status"] == "already_complete"),
        "blocked": sum(1 for r in results if r["status"] == "blocked"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "incomplete": sum(1 for r in results if r["status"] == "incomplete"),
    }
    result_path = result_root / (invocation_id + ".json")
    write(result_path, summary)
    summary["result_path"] = str(result_path.resolve())
    return summary


# --------------------------------------------------------------------------- summarize

def _branch_status_from_disk(plan, job):
    branch_dir = Path(job["run_dir"])
    state_path = branch_dir / "state.json"
    receipt_path = branch_dir / "branch-receipt.json"
    state = read(state_path) if state_path.is_file() else None
    receipt = read(receipt_path) if receipt_path.is_file() else None
    if receipt is not None:
        if receipt.get("receipt_hash") != digest({k: v for k, v in receipt.items()
                                                  if k != "receipt_hash"}):
            receipt = {"_invalid": "receipt_hash_changed"}
    if state is None and receipt is None:
        return {"training_status": "missing", "evaluation_status": "missing",
                "status": "missing", "receipt": None, "state": None}
    if receipt is not None and receipt.get("_invalid"):
        return {"training_status": "failed", "evaluation_status": "failed",
                "status": "tampered", "receipt": None, "state": state}
    training_complete = bool((state or {}).get("training_complete") or
                             (receipt or {}).get("training_complete"))
    eval_complete = bool((state or {}).get("evaluation_complete") or
                         (receipt or {}).get("evaluation_complete"))
    if receipt is not None:
        if receipt.get("plan_hash") != plan["plan_hash"] or \
                receipt.get("job_hash") != digest(job):
            return {"training_status": "failed", "evaluation_status": "failed",
                    "status": "tampered", "receipt": None, "state": state}
        if bool(receipt.get("synthetic")) != bool(plan.get("synthetic")):
            return {"training_status": "failed", "evaluation_status": "failed",
                    "status": "tampered", "receipt": None, "state": state}
    if receipt_path.is_file() and state is None:
        training_complete = bool(receipt.get("training_complete"))
        eval_complete = bool(receipt.get("evaluation_complete"))
    training_status = "training_complete" if training_complete else (
        "failed" if (state or {}).get("training_error") else "incomplete")
    evaluation_status = "complete" if (training_complete and eval_complete) else (
        "incomplete" if training_complete else "missing")
    status = "complete" if training_complete and eval_complete else (
        "training_only_evaluation_incomplete" if training_complete else training_status)
    return {"training_status": training_status, "evaluation_status": evaluation_status,
            "status": status, "receipt": receipt, "state": state}


def _initial_metrics_for_row(plan, job, benchmark):
    for iid in job.get("initial_job_ids") or []:
        initial_job = (plan.get("initial_jobs") or {}).get(iid)
        if not initial_job or initial_job.get("benchmark") != benchmark:
            continue
        checked = _verify_initial_dependency(plan, initial_job)
        if checked.get("verified") and checked.get("receipt"):
            metrics = checked["receipt"].get("metrics")
            if isinstance(metrics, dict) and metrics:
                return copy.deepcopy(metrics), checked.get("path")
        # reuse receipt verified in build plan has no embedded metrics
        return "missing", checked.get("path")
    return "missing", None


def _metrics_delta(initial, final):
    if not isinstance(initial, dict) or not isinstance(final, dict):
        return "missing"
    common = set(initial) & set(final)
    if not common:
        return "missing"
    delta = {}
    for key in sorted(common):
        iv, fv = initial[key], final[key]
        if isinstance(iv, (int, float)) and not isinstance(iv, bool) and \
                isinstance(fv, (int, float)) and not isinstance(fv, bool):
            delta[key] = float(fv) - float(iv)
        else:
            delta[key] = "missing"
    return delta if any(v != "missing" for v in delta.values()) else "missing"


def summarize(plan_path, output=None):
    plan = load_plan(plan_path)
    jobs_by_id = {j["job_id"]: j for j in plan["jobs"]}
    # Build fresh rows for every frozen job method/LR identity; never mutate plan.
    rows = []
    base_rows = copy.deepcopy(plan.get("result_table") or [])
    rows_by_job = {r.get("job_id"): copy.deepcopy(r) for r in base_rows if r.get("job_id")}
    for job in plan["jobs"]:
        identity = _branch_status_from_disk(plan, job)
        state = identity.get("state") or {}
        receipt = identity.get("receipt") or {}
        row = rows_by_job.get(job["job_id"])
        if row is None:
            row = {"model": job["model"], "dataset": job["dataset"],
                   "domain": job.get("domain"),
                   "selection_fraction": (job.get("selection_fraction") or {}).get("value"),
                   "method": job["method"], "learning_rate": job["learning_rate"],
                   "job_id": job["job_id"], "synthetic": bool(plan.get("synthetic")),
                   "benchmarks": {b: {"initial": "missing", "final": "missing",
                                      "delta": "missing"}
                                  for b in job.get("benchmarks", [])},
                   "cost": {"status": "missing"}}
            rows.append(row)
        elif row not in rows:
            rows.append(row)
        row["job_id"] = job["job_id"]
        row["epochs"] = (job.get("training") or {}).get("epochs")
        row["framework_epoch_policy"] = (plan.get("resolved_config") or {}).get(
            "framework_epoch_policy", "legacy_per_round")
        row["framework_identity"] = job.get("framework_identity")
        row["reuse_of_job_id"] = job.get("reuse_of_job_id")
        row["reuse_status"] = job.get("reuse_status")
        row["execution_status"] = identity["status"]
        row["training_status"] = identity["training_status"]
        row["evaluation_status"] = identity["evaluation_status"]
        row["evidence_path"] = str(Path(job["run_dir"]).resolve())
        row["synthetic"] = bool(plan.get("synthetic"))
        evaluations = {}
        raw_evals = receipt.get("evaluations") if isinstance(receipt, dict) else None
        if not isinstance(raw_evals, dict):
            raw_evals = state.get("evaluations") or {}
        for benchmark, value in raw_evals.items():
            wrapped = _wrap_eval_state(value)
            evaluations[benchmark] = wrapped
        comparability_problems = []
        if receipt and receipt.get("plan_hash") != plan["plan_hash"]:
            comparability_problems.append("plan_hash_mismatch")
        if identity["status"] == "tampered":
            comparability_problems.append("branch_receipt_tampered")
        per_bench = {}
        for benchmark in job.get("benchmarks", []):
            initial, initial_path = _initial_metrics_for_row(plan, job, benchmark)
            final = evaluations.get(benchmark, {}).get("metrics", "missing")
            delta = _metrics_delta(initial, final)
            per_bench[benchmark] = {"initial": initial, "final": final, "delta": delta,
                                    "initial_receipt": initial_path,
                                    "final_result": (evaluations.get(benchmark, {}).get("result") or {}).get("path")
                                    if isinstance(evaluations.get(benchmark), dict) else None}
            if initial == "missing":
                comparability_problems.append("initial_missing:" + benchmark)
            if final == "missing":
                comparability_problems.append("final_missing:" + benchmark)
        row["benchmarks"] = per_bench
        row["comparability"] = ("comparable" if not comparability_problems
                                else "incomplete_or_non_comparable")
        row["comparability_problems"] = comparability_problems
        cost = receipt.get("cost") if isinstance(receipt, dict) else None
        if not isinstance(cost, dict):
            cost = state.get("cost") or {}
        if cost:
            merged_cost = copy.deepcopy(cost)
            if "status" not in merged_cost:
                merged_cost["status"] = "recorded"
            for key in ("wall_seconds", "gpu_hours", "api_usage", "monetary_cost",
                        "shared_cost", "incremental_cost", "total_cost"):
                merged_cost.setdefault(key, "missing")
            row["cost"] = merged_cost
        else:
            row["cost"] = {"status": "missing", "wall_seconds": "missing",
                           "gpu_hours": "missing", "api_usage": "missing",
                           "monetary_cost": "missing", "shared_cost": "missing",
                           "incremental_cost": "missing", "total_cost": "missing"}
        if identity["status"] == "complete":
            row["status"] = ("synthetic_verified" if plan.get("synthetic")
                             else "complete_not_formal_benchmark_verified")
        elif identity["status"] == "training_only_evaluation_incomplete":
            row["status"] = "training_complete_evaluation_incomplete"
        elif identity["status"] == "tampered":
            row["status"] = "tampered"
        elif identity["status"] == "failed":
            row["status"] = "failed"
        elif identity["status"] == "blocked":
            row["status"] = "blocked"
        else:
            row["status"] = identity["status"] if identity["status"] != "missing" else (
                "prepared_not_run" if not plan.get("synthetic") else "prepared_synthetic")
    # Keep reference/reference rows (full/random/base) without job ids.
    seen_ids = {r.get("job_id") for r in rows if r.get("job_id")}
    for base_row in base_rows:
        if base_row.get("job_id") is None and base_row.get("method") in ("base", "full",
                                                                         "random_static"):
            rows.append(copy.deepcopy(base_row))
    formal_receipts = []
    for job in plan["jobs"]:
        receipt_path = Path(job["run_dir"]) / "branch-receipt.json"
        if receipt_path.is_file():
            try:
                body = read(receipt_path)
                formal_receipts.append(body)
            except Exception:
                pass
    formal_run = bool(not plan.get("synthetic") and plan.get("approved") and
                      (plan.get("resolved_config") or {}).get("approved") and
                      formal_receipts and
                      all(r.get("synthetic") is False and r.get("formal") is True and
                          r.get("complete") is True for r in formal_receipts))
    aggregate = {}
    for benchmark in {b for c in plan.get("datasets") or [] for b in c.get("benchmarks", [])}:
        initial_values, final_values, deltas = [], [], []
        missing_initial = 0
        missing_final = 0
        for row in rows:
            entry = (row.get("benchmarks") or {}).get(benchmark)
            if not isinstance(entry, dict):
                continue
            if entry.get("initial") == "missing":
                missing_initial += 1
            elif isinstance(entry.get("initial"), dict):
                initial_values.append(entry["initial"])
            if entry.get("final") == "missing":
                missing_final += 1
            elif isinstance(entry.get("final"), dict):
                final_values.append(entry["final"])
            if isinstance(entry.get("delta"), dict):
                deltas.append(entry["delta"])
        aggregate[benchmark] = {
            "initial_rows": len(initial_values),
            "final_rows": len(final_values),
            "delta_rows": len(deltas),
            "missing_initial_rows": missing_initial,
            "missing_final_rows": missing_final,
            "initial": "missing" if not initial_values else initial_values,
            "final": "missing" if not final_values else final_values,
            "delta": "missing" if not deltas else deltas,
        }
    summary = {
        "schema": SUMMARY_SCHEMA,
        "plan_hash": plan["plan_hash"],
        "synthetic": bool(plan.get("synthetic")),
        "formal_run": formal_run,
        "formal_run_basis": "plan approved + all published branch receipts non-synthetic/formal/complete",
        "rows": rows,
        "per_benchmark": aggregate,
        "status_counts": _status_counts(rows),
        "dataset_epochs": plan.get("dataset_epochs"),
        "framework_epoch_policy": (plan.get("resolved_config") or {}).get(
            "framework_epoch_policy", "legacy_per_round"),
        "protocol_revision": (plan.get("resolved_config") or {}).get("protocol_revision"),
        "reused_v3_jobs": [{"job_id": j["job_id"], "reuse_of_job_id": j.get("reuse_of_job_id"),
                            "framework_identity": j.get("framework_identity")}
                           for j in plan.get("jobs") or [] if j.get("reuse_of_job_id")],
        "note": "Missing values remain 'missing'; never filled with zero. Synthetic local checks are never formal results.",
    }
    if output:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        write(out / "summary.json", summary)
        write(out / "result-table.json", rows)
    return summary


def _status_counts(rows):
    counts = {}
    for row in rows:
        counts[row.get("status", "unknown")] = counts.get(row.get("status", "unknown"), 0) + 1
    return counts


# --------------------------------------------------------------------------- CLI

def _parse_dataset_paths(values):
    result = {}
    for value in values or []:
        if "=" not in value:
            raise FormalError("--dataset expects NAME=POOL_DIR")
        name, path = value.split("=", 1)
        if not name or not path:
            raise FormalError("--dataset expects NAME=POOL_DIR")
        result[name] = path
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        prog="exp002-formal",
        description="Formal EXP002 preparation/planning/dispatch (local CPU safe).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preview", help="unexpanded preview; works with unresolved config")
    p.add_argument("--config", required=True)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--dataset", action="append", default=[])
    p.add_argument("--subset-epochs", type=int)
    p.add_argument("--fraction")
    p.add_argument("--models", action="append", default=[])
    p.add_argument("--learning-rates", action="append", type=float, default=[])
    p.add_argument("--out")

    p = sub.add_parser("inventory", help="environment/resource inventory; no downloads/API calls")
    p.add_argument("--config", required=True)
    p.add_argument("--bindings")
    p.add_argument("--out")

    p = sub.add_parser("plan", help="freeze an actual/synthetic plan; unresolved fields refuse")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", action="append", default=[])
    p.add_argument("--datasets", action="append", default=[])
    p.add_argument("--selection-fraction")
    p.add_argument("--subset-epochs", type=int)
    p.add_argument("--models", action="append", default=[])
    p.add_argument("--methods", action="append", default=[])
    p.add_argument("--variants", action="append", default=[])
    p.add_argument("--learning-rates", action="append", type=float, default=[])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--approved", action="store_true")
    p.add_argument("--assets-json")
    p.add_argument("--allow-unapproved-plan", action="store_true",
                   help="generate prepared plan with approved=false (formal default)")

    p = sub.add_parser("validate", help="validate frozen formal plan")
    p.add_argument("--plan", required=True)

    p = sub.add_parser("execute-initial", help="execute missing formal Initial benchmark groups")
    p.add_argument("--plan", required=True)
    p.add_argument("--runtime")
    p.add_argument("--bindings")
    p.add_argument("--job", action="append", default=[])
    p.add_argument("--models", action="append", default=[])
    p.add_argument("--benchmarks", action="append", default=[])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-synthetic", action="store_true")

    p = sub.add_parser("materialize-bundle", help="materialize an isolated ablation bundle from a frozen job")
    p.add_argument("--plan", required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--assets")
    p.add_argument("--out")

    p = sub.add_parser("execute", help="execute selected prepared/synthetic branches")
    p.add_argument("--plan", required=True)
    p.add_argument("--runtime")
    p.add_argument("--bindings")
    p.add_argument("--job", action="append", default=[])
    p.add_argument("--models", action="append", default=[])
    p.add_argument("--methods", action="append", default=[])
    p.add_argument("--datasets", action="append", default=[])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-synthetic", action="store_true")

    p = sub.add_parser("summary", help="export result table with missing values explicit")
    p.add_argument("--plan", required=True)
    p.add_argument("--out")

    p = sub.add_parser("full-preview", help="unexpanded full preview alias")
    p.add_argument("--config", required=True)
    p.add_argument("--out")
    return parser


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    command = args.pop("command")
    try:
        if command in ("preview", "full-preview"):
            overrides = {}
            if args.get("dataset"):
                overrides["dataset_paths"] = _parse_dataset_paths(args["dataset"])
            if args.get("subset_epochs") is not None:
                overrides["subset_epochs"] = args["subset_epochs"]
            if args.get("fraction") is not None:
                overrides["selection_fraction"] = args["fraction"]
            if args.get("models"):
                overrides["models"] = args["models"]
            if args.get("learning_rates"):
                overrides["learning_rates"] = args["learning_rates"]
            if args.get("synthetic"):
                overrides["synthetic"] = True
            result = preview(args["config"], overrides=overrides)
            if args.get("out"):
                Path(args["out"]).mkdir(parents=True, exist_ok=True)
                write(Path(args["out"]) / "preview.json", result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if command == "inventory":
            result = inventory(args["config"], bindings_path=args.get("bindings"))
            if args.get("out"):
                Path(args["out"]).mkdir(parents=True, exist_ok=True)
                write(Path(args["out"]) / "inventory.json", result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if command == "plan":
            datasets_override = args.get("datasets") or None
            dataset_paths = _parse_dataset_paths(args.get("dataset"))
            if args.get("dataset") and not datasets_override:
                datasets_override = list(dataset_paths)
            assets = read(args["assets_json"]) if args.get("assets_json") else {}
            result = build_plan(
                args["config"], args["out"],
                datasets=datasets_override,
                selection_fraction=args.get("selection_fraction"),
                subset_epochs=args.get("subset_epochs"),
                models=args.get("models") or None,
                baseline_methods=args.get("methods") or None,
                ablation_variants=args.get("variants") or None,
                learning_rates=args.get("learning_rates") or None,
                dataset_paths=dataset_paths or None,
                synthetic=True if args.get("synthetic") else None,
                approved=True if args.get("approved") else None,
                assets=assets,
            )
            print(json.dumps({
                "status": result["status"], "plan_hash": result["plan_hash"],
                "jobs": len(result["jobs"]), "initial_jobs": len(result["initial_jobs"]),
                "selection_records": len(result["selection_records"]),
                "shared_inits": len(result["shared_inits"]),
                "plan": str(Path(args["out"]) / "plan.json"),
            }, ensure_ascii=False, indent=2))
            return 0
        if command == "validate":
            plan = load_plan(args["plan"])
            print(json.dumps({"status": "valid", "plan_hash": plan["plan_hash"],
                              "jobs": len(plan["jobs"]), "approved": plan.get("approved")},
                             ensure_ascii=False))
            return 0
        if command == "execute-initial":
            runtime = read(args["runtime"]) if args.get("runtime") else None
            result = execute_initial(
                args["plan"], runtime=runtime, resume=bool(args.get("resume")),
                allow_synthetic=bool(args.get("allow_synthetic")),
                branch_ids=args.get("job") or None,
                models=args.get("models") or None,
                benchmarks=args.get("benchmarks") or None,
                bindings=args.get("bindings"),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if command == "materialize-bundle":
            assets = read(args["assets"]) if args.get("assets") else None
            result = materialize_ablation_bundle(
                args["plan"], args["job_id"], assets=assets, output=args.get("out"))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if command == "execute":
            runtime = read(args["runtime"]) if args.get("runtime") else None
            result = execute_plan(
                args["plan"], runtime=runtime, resume=bool(args.get("resume")),
                allow_synthetic=bool(args.get("allow_synthetic")),
                branch_ids=args.get("job") or None,
                models=args.get("models") or None,
                methods=args.get("methods") or None,
                datasets=args.get("datasets") or None,
                bindings=args.get("bindings"),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if any(r.get("status") not in ("completed", "already_complete")
                   for r in result.get("results") or []):
                return 1
            return 0
        if command == "summary":
            result = summarize(args["plan"], args.get("out"))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        raise FormalError("Unknown command: " + str(command))
    except FormalError as exc:
        print(json.dumps({"status": "blocked" if "blocked" in str(exc).lower() else "error",
                          "error": type(exc).__name__, "message": str(exc),
                          "details": getattr(exc, "details", {})}, ensure_ascii=False,
                         default=str), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
