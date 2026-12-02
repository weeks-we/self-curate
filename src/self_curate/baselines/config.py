"""Experiment-profile loading with strict null auditing.

Two rules drive this module:

* A null is a *pending decision*, never a default.  ``--dry-run`` may show
  pending fields; production entry points refuse them.
* Resolved profiles are written next to their hash, so a report can prove which
  numbers produced which selection.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .common import digest, read_json, write_json
from .errors import BaselineError, Codes
from .registry import METHODS

SCHEMA = "baseline-config-v1"
PROFILES = ("native_reference", "transferred_core", "adapted_variant")
TRACKS = ("A", "B")

TOP_LEVEL = (
    "schema",
    "experiment",
    "models",
    "data",
    "training",
    "budget",
    "methods",
    "runtime",
    "approvals",
)

# Fields whose null value is a real decision to be made, not a parse failure.
PENDING_SECTIONS = ("models", "data", "training", "budget", "methods")

# A full-config null audit must not drown in optional method keys.
OPTIONAL_NULLS = {
    "data.pool_manifest",
    "data.final_benchmarks",
    "budget.search_total_train_tokens",
    "budget.search_full_evaluations",
    "methods.less.checkpoints",
    "methods.autoselection_k.sae_path",
    "methods.autoselection_k.controller_model_id",
    "methods.claude_code_fixed_pool.cli_version",
}


def load(path) -> dict:
    config = read_json(path)
    return validate(config, source=str(path))


def validate(config, *, source="<memory>") -> dict:
    if not isinstance(config, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Config root must be an object", source=source)
    if config.get("schema") != SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported baseline config schema", schema=config.get("schema"))
    unknown = sorted(set(config) - set(TOP_LEVEL))
    if unknown:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown top-level config keys", keys=unknown, source=source)
    missing = [k for k in TOP_LEVEL if k not in config]
    if missing:
        raise BaselineError(Codes.INVALID_CONFIG, "Missing top-level config keys", keys=missing, source=source)

    experiment = config["experiment"]
    if experiment.get("profile") not in PROFILES:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "profile must be native_reference / transferred_core / adapted_variant",
            profile=experiment.get("profile"),
        )
    if type(experiment.get("seeds")) is not list or not experiment["seeds"]:
        raise BaselineError(Codes.INVALID_CONFIG, "experiment.seeds must be a nonempty list")
    if len(set(experiment["seeds"])) != len(experiment["seeds"]):
        raise BaselineError(Codes.INVALID_CONFIG, "Duplicate seed")

    data = config["data"]
    ratio = data.get("selection_ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not (0 < float(ratio) <= 1):
        raise BaselineError(Codes.INVALID_CONFIG, "data.selection_ratio must lie in (0,1]", value=repr(ratio))
    if data.get("quota_unit") != "canonical_training_record":
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "quota_unit must count canonical training records, not problems",
            value=data.get("quota_unit"),
        )
    if type(data.get("domains")) is not list or not data["domains"]:
        raise BaselineError(Codes.INVALID_CONFIG, "data.domains must be a nonempty list")

    training = config["training"]
    if training.get("finetuning_type") not in ("full", "lora"):
        raise BaselineError(Codes.INVALID_CONFIG, "training.finetuning_type must be full or lora")
    if training.get("response_only_loss") is not True:
        raise BaselineError(Codes.INVALID_CONFIG, "Baselines require response-only loss")
    if training.get("packing") not in (True, False):
        raise BaselineError(Codes.INVALID_CONFIG, "training.packing must be an explicit boolean")

    budget = config["budget"]
    if budget.get("static_unique_quota") != "exact_k":
        raise BaselineError(Codes.INVALID_CONFIG, "Static track requires exact_k quota")
    if budget.get("online_budget") != "trained_response_tokens" and budget.get("online_budget") is not None:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Online track budget must be trained_response_tokens",
            value=budget.get("online_budget"),
        )
    if budget.get("count_failed_runs") is not True:
        raise BaselineError(Codes.INVALID_CONFIG, "Failed runs must be counted")

    methods = config["methods"]
    enabled = methods.get("enabled")
    if type(enabled) is not list or not enabled:
        raise BaselineError(Codes.INVALID_CONFIG, "methods.enabled must be a nonempty list")
    unknown_methods = sorted(set(enabled) - set(METHODS))
    if unknown_methods:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown method in methods.enabled", methods=unknown_methods)
    if "base" not in enabled:
        raise BaselineError(Codes.INVALID_CONFIG, "methods.enabled must include base")
    for name in enabled:
        spec = METHODS[name]
        if not isinstance(methods.get(name), dict):
            raise BaselineError(Codes.INVALID_CONFIG, "Enabled method lacks its config block", method=name)
        if spec.track not in ("A", "B", "none"):
            raise BaselineError(Codes.INVALID_CONFIG, "Invalid method track", method=name)

    reused = experiment.get("reused_results") or []
    if not isinstance(reused, list):
        raise BaselineError(Codes.INVALID_CONFIG, "experiment.reused_results must be a list")
    model_names = set(config["models"])
    domain_names = set(data["domains"])
    for row in reused:
        if not isinstance(row, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "reused_results entries must be objects")
        method = row.get("method")
        if method not in METHODS:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown reused method", method=method)
        if method in enabled:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "A method cannot be both enabled and reused; remove it from methods.enabled",
                method=method,
            )
        unknown_models = sorted(set(row.get("models") or []) - model_names)
        unknown_domains = sorted(set(row.get("domains") or []) - domain_names)
        if unknown_models or unknown_domains:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "Reused result references an undeclared model/domain",
                models=unknown_models,
                domains=unknown_domains,
                method=method,
            )
        if type(row.get("models")) is not list or not row["models"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Reused result needs a nonempty models list", method=method)
        if type(row.get("domains")) is not list or not row["domains"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Reused result needs a nonempty domains list", method=method)
        if type(row.get("seeds")) is not list or not row["seeds"] or any(
            isinstance(s, bool) or not isinstance(s, int) for s in row["seeds"]
        ):
            raise BaselineError(Codes.INVALID_CONFIG, "Reused result needs integer seeds", method=method)
        if row.get("receipt") is not None and not isinstance(row["receipt"], str):
            raise BaselineError(Codes.INVALID_CONFIG, "Reused receipt must be null or a path", method=method)
        for ratio in row.get("ratios") or []:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not (0 < float(ratio) <= 1):
                raise BaselineError(Codes.INVALID_CONFIG, "Reused ratio must lie in (0,1]", method=method)

    safety = config["approvals"]
    for key in ("approved", "benchmarks_locked", "auto_launch_full_matrix"):
        if type(safety.get(key)) is not bool:
            raise BaselineError(Codes.INVALID_CONFIG, "approvals must hold explicit booleans", key=key)
    if safety["auto_launch_full_matrix"]:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Automatic full-matrix launch is forbidden by the protocol",
        )
    runtime = config["runtime"]
    if "offline" in runtime and type(runtime["offline"]) is not bool:
        raise BaselineError(Codes.INVALID_CONFIG, "runtime.offline must be boolean", value=repr(runtime.get("offline")))
    if runtime.get("launch") not in (None, "manual"):
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "runtime.launch must be manual; automatic launches are forbidden",
            value=runtime.get("launch"),
        )
    return config


def pending(config) -> list[dict]:
    """Every null that blocks a production run, with its dotted path."""
    found = []

    def walk(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                walk(value[key], f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            if not value and path in ("data.final_benchmarks",):
                found.append({"path": path, "reason": "empty is unresolved, not 'no benchmark'"})
        elif value is None:
            found.append({"path": path, "reason": "null"})

    for section in PENDING_SECTIONS:
        walk(config.get(section), section)
    return found


def blocking_nulls(config, *, method=None, sections=None) -> list[dict]:
    sections = set(sections or PENDING_SECTIONS)
    primary = (config.get("experiment") or {}).get("primary_model")
    finetuning = (config.get("training") or {}).get("finetuning_type")
    lora_only = {
        "training.lora_rank",
        "training.lora_alpha",
        "training.lora_dropout",
        "training.lora_target_modules",
    }
    rows = []
    for item in pending(config):
        path = item["path"]
        top = path.split(".", 1)[0]
        if top not in sections:
            continue
        if path in OPTIONAL_NULLS:
            continue
        if top == "models":
            # Only the active model's identity blocks this run.
            parts = path.split(".")
            if len(parts) >= 2 and primary is not None and parts[1] != primary:
                continue
        if path in lora_only and finetuning == "full":
            continue
        # Epoch-based UDS does not require an invented Random token budget.
        if method == "uds" and not config["methods"]["uds"].get("token_budget_gate", False):
            if path in ("budget.online_reference_receipt", "methods.uds.response_token_budget",
                        "methods.uds.save_at_token_fractions"):
                continue
        if path == "budget.online_reference_receipt":
            # Only dynamic (B-track) methods need the measured Random-static
            # reference. A static selection must not be blocked by it.
            from .registry import METHODS

            if method is None or METHODS[method].track != "B":
                continue
        if method and top == "methods" and not path.startswith(f"methods.{method}"):
            # Another method's pending hyperparameters do not block this one,
            # but shared keys under methods.enabled do.
            continue
        if method is None and top == "methods":
            # A shared gate (production/final_test) must not be blocked by one
            # method's optional group hyperparameters; method gates pass a name.
            continue
        rows.append(item)
    return rows


def require_resolved(config, *, method=None, sections=None):
    rows = blocking_nulls(config, method=method, sections=sections)
    if rows:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Unresolved configuration fields block production execution",
            method=method,
            pending=[r["path"] for r in rows],
        )
    return config


def production_gate(config, *, method=None, action="select"):
    """Server-side gate.  ``select`` may run on CPU; training/eval may not."""
    require_resolved(config, method=method)
    approvals = config["approvals"]
    if not approvals["approved"]:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Config is not approved for formal execution",
            action=action,
        )
    if action in ("final_test", "evaluate_final") and not approvals["benchmarks_locked"]:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Final benchmarks are not locked; do not fill a results table",
            action=action,
        )
    if action in ("train", "retrain", "candidate_sft") and config["data"].get("pool_manifest") is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Training needs a resolved pool manifest", action=action)
    if action in ("train", "retrain", "candidate_sft"):
        model = _active_model(config)
        for key in ("model_id", "revision", "variant"):
            if model.get(key) is None:
                raise BaselineError(Codes.INVALID_CONFIG, "Model identity is unresolved", field=f"models.{key}")
        if model.get("variant") not in ("base", "instruct"):
            raise BaselineError(Codes.INVALID_CONFIG, "variant must be base or instruct", value=model.get("variant"))
    return config


def _active_model(config):
    primary = config["experiment"].get("primary_model")
    models = config.get("models") or {}
    if primary not in models:
        raise BaselineError(Codes.INVALID_CONFIG, "primary_model is not declared under models", value=primary)
    return models[primary]


def method_config(config, name):
    block = copy.deepcopy(config["methods"].get(name) or {})
    block.setdefault("profile", config["experiment"]["profile"])
    return block


def resolve(config, output_dir, *, method=None) -> dict:
    """Write the resolved snapshot and return {path, hash, pending}."""
    snapshot = {
        "schema": "baseline-resolved-v1",
        "method": method,
        "config": config,
        "config_hash": digest(config),
        "pending": pending(config),
        "blocking": blocking_nulls(config, method=method),
    }
    output_dir = Path(output_dir)
    write_json(output_dir / "resolved-config.json", snapshot)
    return {
        "path": str(output_dir / "resolved-config.json"),
        "config_hash": snapshot["config_hash"],
        "pending": snapshot["pending"],
        "blocking": snapshot["blocking"],
    }


def quotas(config, pool_size: int) -> dict:
    from .common import floor_ratio

    k = floor_ratio(pool_size, config["data"]["selection_ratio"])
    return {
        "pool_rows": pool_size,
        "selection_ratio": float(config["data"]["selection_ratio"]),
        "k": k,
        "unit": config["data"]["quota_unit"],
    }
