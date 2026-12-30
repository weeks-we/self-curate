"""Production publication/import/gating of per-accepted-model scoring Adam assets.

The NICE scoring protocol transforms candidate gradients with an immutable named
Adam state bound to the *current accepted* ModelRef.  An initial A0 asset is
never valid for an accepted M1/M2 adapter.  This module owns the missing
production bridge between outer acceptance and the next round's first NICE call:

* ``import_accepted_scoring_asset`` verifies an externally produced named-Adam
  manifest against the exact accepted composite ModelRef/adapter bytes and
  publishes an immutable by-model record with a complete marker and cost
  receipt (or an explicit ``missing`` cost status; never invented cost).
* ``calibrate_accepted_scoring_asset`` runs the already-approved frozen-weight
  moment calibration protocol (``framework_scoring_adam``) at the accepted
  adapter when the site has explicitly opted in.  It is never implicit.
* ``ensure_scoring_asset_for_accepted`` is the fail-closed gate before a round's
  first NICE call: reuse an already published matching asset without charging a
  second time, otherwise apply an explicit verified import or explicit
  calibration, otherwise raise ``ScoringAssetGateError`` naming the remedies.

Zero moments, relabelled A0 assets and training-optimizer state are rejected by
the existing strict manifest/identity validation and are never constructed here.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from self_curate.contracts import ModelRef
from .common import atomic_replace, digest, read, sha, write

PUBLICATION_SCHEMA = "framework-scoring-asset-publication-v1"
COMPLETE_SCHEMA = "framework-scoring-asset-publication-complete-v1"
CALIBRATION_JOB_SCHEMA = "framework-scoring-adam-calibration-job-v1"
CALIBRATION_CONFIG_SCHEMA = "framework-scoring-calibration-config-v1"
CALIBRATION_PLAN_SCHEMA = "framework-scoring-adam-calibration-plan-binding-v1"
CALIBRATION_PROTOCOL = "frozen_weight_adam_moment_calibration_v1"
CALIBRATION_VERSION = "framework-scoring-adam-calibration-v1"
CALIBRATION_ATTEMPT_SCHEMA = "framework-scoring-adam-calibration-attempt-v1"
CALIBRATION_COST_SCHEMA = "framework-scoring-adam-calibration-cost-v1"
CALIBRATION_RUN_REQUEST_SCHEMA = "framework-scoring-adam-calibration-run-request-v1"
CALIBRATION_WORKER_SCHEMA = "framework-scoring-adam-calibration-worker-result-v1"
_CALIBRATION_COST_POLICY = {
    "schema": CALIBRATION_COST_SCHEMA,
    "billing": "one_calibration_per_accepted_model",
    "completed_status": "recorded",
    "interrupted_status": "incurred_unknown",
    "monetary_cost_missing_status": "missing",
    "zero_cost_requires_explicit_receipt": True,
}


class ScoringAssetGateError(RuntimeError):
    """Fail-closed gate when accepted M1/M2 has no verified readonly Adam asset."""

    def __init__(self, message, *, model_hash=None, adapter_hash=None,
                 round_index=None, by_model_root=None, remedies=None,
                 attempted=None):
        super().__init__(message)
        self.details = {
            "model_hash": model_hash,
            "adapter_hash": adapter_hash,
            "round_index": round_index,
            "by_model_root": str(by_model_root) if by_model_root else None,
            "remedies": list(remedies or ()),
            "attempted": list(attempted or ()),
        }


def _as_ref(value):
    if isinstance(value, ModelRef):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("model_ref"), dict):
            value = value["model_ref"]
        from self_curate.contracts.parsing import model_ref as parse_model_ref
        return parse_model_ref(value)
    raise ValueError("Expected a canonical ModelRef")


def _loads(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_scoring_calibration_config(raw, *, source="config"):
    """Validate the explicit opt-in cross-round calibration configuration."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{source} scoring_calibration must be an object")
    allowed = {"schema", "enabled", "mode", "protocol", "version",
               "records", "seed", "epochs", "cost_policy"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{source} scoring_calibration has unsupported fields: {unknown}")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"{source} scoring_calibration.enabled must be boolean")
    if not enabled:
        return {"schema": CALIBRATION_CONFIG_SCHEMA, "enabled": False}
    if raw.get("schema") != CALIBRATION_CONFIG_SCHEMA:
        raise ValueError(f"{source} scoring_calibration schema mismatch")
    if raw.get("mode") not in ("unattended", "manual"):
        raise ValueError(f"{source} scoring_calibration.mode must be unattended or manual")
    if raw.get("protocol") != CALIBRATION_PROTOCOL:
        raise ValueError(f"{source} scoring_calibration protocol differs from the approved protocol")
    if raw.get("version") != CALIBRATION_VERSION:
        raise ValueError(f"{source} scoring_calibration version differs")
    records = raw.get("records")
    seed = raw.get("seed")
    epochs = raw.get("epochs")
    if isinstance(records, bool) or not isinstance(records, int) or records < 1:
        raise ValueError(f"{source} scoring_calibration.records must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{source} scoring_calibration.seed must be an integer")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"{source} scoring_calibration.epochs must be a positive integer")
    cost_policy = raw.get("cost_policy")
    if cost_policy != _CALIBRATION_COST_POLICY:
        raise ValueError(f"{source} scoring_calibration.cost_policy differs from the approved policy")
    return {
        "schema": CALIBRATION_CONFIG_SCHEMA,
        "enabled": True,
        "mode": raw["mode"],
        "protocol": raw["protocol"],
        "version": raw["version"],
        "records": int(records),
        "seed": int(seed),
        "epochs": int(epochs),
        "cost_policy": dict(_CALIBRATION_COST_POLICY),
    }


def _tokenizer_identity_dict(value):
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        value = {name: getattr(value, name) for name in value.__dataclass_fields__}
    if not isinstance(value, dict):
        raise ValueError("Tokenizer identity must be a mapping or TokenizerRef")
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False))


def calibration_plan_identity(plan):
    """Canonical identity of the frozen row-selection plan (no future model hash)."""
    if not isinstance(plan, dict):
        raise ValueError("Calibration plan must be an object")
    return digest({
        "schema": CALIBRATION_PLAN_SCHEMA,
        "ids_sha256": digest(list(plan.get("ids") or [])),
        "records": int(plan.get("records") or 0),
        "pool_sha256": plan.get("pool_sha256"),
        "lengths_identity": plan.get("lengths_identity"),
        "dev_identity": plan.get("dev_identity"),
        "benchmark_excluded_count": plan.get("benchmark_excluded_count"),
        "admitted_count": plan.get("admitted_count"),
        "quota_identity": plan.get("quota_identity"),
        "config": plan.get("config"),
    })


def _file_pair_hashes(path_value):
    path = Path(path_value).resolve()
    body = {"path": str(path), "exists": path.exists()}
    if path.is_dir():
        for name in ("tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "added_tokens.json"):
            target = path / name
            body[name + "_sha256"] = sha(target) if target.is_file() else None
    elif path.is_file():
        body["sha256"] = sha(path)
    return body


def build_scoring_calibration_binding(
        config_path, config_value, *, pool, lengths, benchmark_ids,
        preview, tokenizer_path, tokenizer_identity):
    """Resolve the config opt-in into an immutable, self-contained binding."""
    raw = config_value.get("scoring_calibration") if isinstance(config_value, dict) else None
    normalized = normalize_scoring_calibration_config(raw, source=str(config_path))
    if not normalized or not normalized.get("enabled"):
        return None
    from .framework_scoring_adam import DEFAULT_CALIBRATION, select_calibration_rows
    config_path = Path(config_path).resolve()
    pool = Path(pool).resolve()
    lengths = Path(lengths).resolve()
    benchmark_ids = Path(benchmark_ids).resolve()
    preview = Path(preview).resolve()
    for label, path in (("pool", pool), ("lengths", lengths),
                        ("benchmark_ids", benchmark_ids), ("preview", preview)):
        if not path.is_file():
            raise ScoringAssetGateError(
                f"Scoring calibration binding needs existing {label} file",
                remedies=[f"provide {label}={path}"])
    if normalized["epochs"] != int(config_value.get("scoring_adam_epochs", 4)):
        raise ScoringAssetGateError(
            "scoring_calibration.epochs differs from config scoring_adam_epochs",
            remedies=["make epochs match the frozen calibration schedule"])
    length_receipt = read(lengths)
    if (length_receipt.get("schema") != "framework-token-lengths-v1"
            or length_receipt.get("identity") != digest({
                k: v for k, v in length_receipt.items() if k != "identity"})):
        raise ScoringAssetGateError("Scoring calibration needs a valid frozen length receipt")
    plan = select_calibration_rows(
        Path("."), str(config_path), pool=str(pool), lengths=str(lengths),
        benchmark_ids=str(benchmark_ids), preview=str(preview),
        records=normalized["records"], seed=normalized["seed"])
    if int(plan["config"].get("epochs", 0)) != normalized["epochs"]:
        raise ScoringAssetGateError("Calibration plan epochs differ from config binding")
    tokenizer_path = Path(tokenizer_path).resolve()
    identity = _tokenizer_identity_dict(tokenizer_identity)
    binding = {
        **normalized,
        "schema": CALIBRATION_PLAN_SCHEMA,
        "config_path": str(config_path),
        "config_sha256": sha(config_path),
        "pool": str(pool),
        "pool_sha256": sha(pool),
        "lengths": str(lengths),
        "lengths_identity": length_receipt.get("identity"),
        "benchmark_ids": str(benchmark_ids),
        "benchmark_excluded_ids_sha256": sha(benchmark_ids),
        "benchmark_excluded_count": plan.get("benchmark_excluded_count"),
        "preview": str(preview),
        "preview_sha256": sha(preview),
        "dev_identity": plan.get("dev_identity"),
        "tokenizer": str(tokenizer_path),
        "tokenizer_files": _file_pair_hashes(tokenizer_path),
        "tokenizer_identity": identity,
        "template_hash": (identity or {}).get("template_hash"),
        "plan_identity": calibration_plan_identity(plan),
        "selected_ids_sha256": digest(list(plan["ids"])),
        "selection_config": plan["config"],
        "quota_identity": plan.get("quota_identity"),
        "calibration_schedule_default": dict(DEFAULT_CALIBRATION),
    }
    return binding


def validate_scoring_calibration_binding(binding, *, tokenizer_identity=None,
                                        check_plan=True, config_value=None):
    """Validate an immutable calibration binding without loading any model/GPU."""
    if not isinstance(binding, dict):
        raise ValueError("Scoring calibration binding must be an object")
    if binding.get("schema") != CALIBRATION_PLAN_SCHEMA:
        raise ValueError("Unsupported scoring calibration binding schema")
    if binding.get("enabled") is not True:
        raise ValueError("Scoring calibration binding is not enabled")
    normalized = normalize_scoring_calibration_config(
        {"schema": CALIBRATION_CONFIG_SCHEMA,
         **{key: binding.get(key) for key in (
             "enabled", "mode", "protocol", "version",
             "records", "seed", "epochs", "cost_policy")}},
        source="scoring calibration binding")
    for key in ("mode", "protocol", "version", "records", "seed", "epochs", "cost_policy"):
        if normalized.get(key) != binding.get(key):
            raise ValueError("Scoring calibration binding field differs: " + key)
    config_path = Path(binding.get("config_path") or "")
    if not config_path.is_file() or sha(config_path) != binding.get("config_sha256"):
        raise ValueError("Scoring calibration frozen config is missing or changed")
    if config_value is not None:
        raw = config_value.get("scoring_calibration")
        expected = normalize_scoring_calibration_config(raw, source="bundle config")
        if expected != normalized:
            raise ValueError("Bundle scoring calibration differs from frozen config")
    for label, path_key, sha_key in (
            ("pool", "pool", "pool_sha256"),
            ("benchmark_ids", "benchmark_ids", "benchmark_excluded_ids_sha256"),
            ("preview", "preview", "preview_sha256")):
        path = Path(binding.get(path_key) or "")
        if not path.is_file() or sha(path) != binding.get(sha_key):
            raise ValueError(f"Scoring calibration {label} is missing or changed")
    lengths = Path(binding.get("lengths") or "")
    if not lengths.is_file():
        raise ValueError("Scoring calibration lengths receipt is missing")
    length_body = read(lengths)
    if (length_body.get("identity") != binding.get("lengths_identity")
            or length_body.get("identity") != digest({
                k: v for k, v in length_body.items() if k != "identity"})):
        raise ValueError("Scoring calibration lengths identity changed")
    tokenizer = Path(binding.get("tokenizer") or "")
    if not tokenizer.is_dir():
        raise ValueError("Scoring calibration tokenizer directory is missing")
    if _file_pair_hashes(tokenizer) != binding.get("tokenizer_files"):
        raise ValueError("Scoring calibration tokenizer files changed")
    if tokenizer_identity is not None:
        actual = _tokenizer_identity_dict(tokenizer_identity)
        if actual != binding.get("tokenizer_identity"):
            raise ValueError("Scoring calibration tokenizer/template identity changed")
        if actual.get("template_hash") != binding.get("template_hash"):
            raise ValueError("Scoring calibration template hash changed")
    if check_plan:
        from .framework_scoring_adam import select_calibration_rows
        plan = select_calibration_rows(
            Path("."), str(config_path), pool=binding["pool"],
            lengths=binding["lengths"], benchmark_ids=binding["benchmark_ids"],
            preview=binding["preview"], records=binding["records"],
            seed=binding["seed"])
        if calibration_plan_identity(plan) != binding.get("plan_identity"):
            raise ValueError("Scoring calibration plan differs from the frozen binding")
        if digest(list(plan["ids"])) != binding.get("selected_ids_sha256"):
            raise ValueError("Scoring calibration selected row identity changed")
        if plan.get("config") != binding.get("selection_config"):
            raise ValueError("Scoring calibration schedule differs from the binding")
    return binding


def scoring_calibration_missing(bundle):
    """Preflight gaps for configured cross-round calibration; never loads GPUs."""
    if not isinstance(bundle, dict):
        return []
    raw = bundle.get("scoring_calibration")
    if raw is None:
        cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
        raw = cfg.get("scoring_calibration") if isinstance(cfg, dict) else None
    if raw is None:
        return []
    cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else None
    if isinstance(raw, dict) and raw.get("schema") == CALIBRATION_PLAN_SCHEMA:
        normalized = {"enabled": raw.get("enabled"), "mode": raw.get("mode")}
        if normalized.get("enabled") is not True:
            return []
        gaps = []
        try:
            validate_scoring_calibration_binding(
                raw, check_plan=True, config_value=cfg)
        except Exception as exc:
            gaps.append("scoring_calibration:binding:" + str(exc)[:140])
    else:
        try:
            normalized = normalize_scoring_calibration_config(raw, source="bundle")
        except Exception as exc:
            return ["scoring_calibration:invalid:" + str(exc)[:120]]
        if not normalized or not normalized.get("enabled"):
            return []
        gaps = ["scoring_calibration:binding:not_frozen_in_bundle"]
    if normalized.get("mode") == "unattended":
        profile = bundle.get("profile")
        if profile not in ("framework_lora_dual4090", "framework_lora_lab24"):
            gaps.append("scoring_calibration_runner:unsupported_profile")
    return gaps


def validate_scoring_calibration_bundle(bundle, *, tokenizer_identity=None,
                                        check_plan=True):
    raw = bundle.get("scoring_calibration") if isinstance(bundle, dict) else None
    cfg = bundle.get("config") if isinstance(bundle, dict) and isinstance(
        bundle.get("config"), dict) else None
    if raw is None and cfg and cfg.get("scoring_calibration") is not None:
        # The config declares opt-in but the bundle omitted the resolved binding.
        raise ValueError("Bundle config declares scoring_calibration without a resolved binding")
    if raw is None:
        return None
    if isinstance(raw, dict) and raw.get("schema") == CALIBRATION_PLAN_SCHEMA:
        if raw.get("enabled") is not True:
            return None
        return validate_scoring_calibration_binding(
            raw, tokenizer_identity=tokenizer_identity, check_plan=check_plan,
            config_value=cfg)
    normalized = normalize_scoring_calibration_config(raw, source="bundle scoring_calibration")
    if not normalized or not normalized.get("enabled"):
        return None
    raise ValueError("Bundle declares scoring_calibration without a frozen resolved binding")


def publication_root(bundle=None, explicit_root=None):
    """Resolve the directory searched by NICEProductionEvaluator for by-model assets."""
    if explicit_root:
        return Path(explicit_root).resolve()
    if isinstance(bundle, dict):
        if bundle.get("scoring_assets_dir"):
            return Path(bundle["scoring_assets_dir"]).resolve()
        scoring = bundle.get("scoring_assets")
        if isinstance(scoring, dict):
            receipt = scoring.get("adam_receipt") or scoring.get("receipt")
            if receipt:
                return (Path(receipt).resolve().parent / "by-model")
        if isinstance(scoring, str) and scoring:
            manifest_path = Path(scoring)
            if manifest_path.is_file():
                manifest = _loads(manifest_path)
                receipt = manifest.get("adam_receipt")
                if receipt:
                    return (Path(receipt).resolve().parent / "by-model")
    env_dir = os.environ.get("FRAMEWORK_SCORING_ASSET_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    raise ValueError("Cannot determine scoring asset publication root")


def _initial_model_hash(bundle):
    if not isinstance(bundle, dict):
        return None
    scoring = bundle.get("scoring_assets")
    if isinstance(scoring, dict):
        ref = scoring.get("scoring_model_ref") or {}
        return ref.get("adam_model_identity")
    try:
        return _loads(Path(scoring)).get("scoring_model_ref", {}).get(
            "adam_model_identity") if scoring else None
    except Exception:
        return None


def adapter_path_for_ref(ref, *, trained=None, records=(), store=None):
    """Find a verified local adapter directory for ``ref``; fail closed otherwise."""
    ref = _as_ref(ref)
    if ref.parameterization != "lora" or not ref.adapter_hash:
        raise ScoringAssetGateError(
            "Scoring Adam asset production/import is defined only for LoRA references",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
    from self_curate.training.artifacts import checkpoint_fingerprint
    candidates = []
    if isinstance(trained, dict):
        nested = trained.get("model_ref") if isinstance(trained.get("model_ref"), dict) else {}
        for value in (trained.get("adapter"), nested.get("adapter"),
                      trained.get("base_path") if trained.get("parameterization") == "lora" else None):
            if value:
                candidates.append(Path(value))
    for record in records or ():
        if not isinstance(record, dict):
            continue
        nested = record.get("model_ref") if isinstance(record.get("model_ref"), dict) else {}
        hashes = {record.get("adapter_hash"), record.get("adapter_fingerprint"),
                  record.get("identity"), record.get("model_hash"),
                  nested.get("adapter_hash")}
        if ref.adapter_hash in hashes or ref.model_hash in hashes:
            for value in (record.get("adapter"), record.get("path"),
                          nested.get("adapter")):
                if value:
                    candidates.append(Path(value))
    paths = getattr(store, "paths", None)
    if isinstance(paths, dict):
        for key in (ref.adapter_hash, ref.model_hash):
            value = paths.get(str(key))
            if isinstance(value, str) and value:
                candidates.append(Path(value))
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if not candidate.is_dir():
            continue
        fingerprint = checkpoint_fingerprint(candidate)[0]
        if fingerprint == ref.adapter_hash:
            return candidate.resolve()
    raise ScoringAssetGateError(
        "No verified local adapter directory matches accepted ModelRef; cannot bind "
        "a scoring asset",
        model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
        remedies=["provide the accepted adapter directory in the site state",
                  "supply the matching verified scoring asset for import"])


def _cost_record(cost=None):
    if cost is None:
        return {"status": "missing", "monetary_cost": None}
    if isinstance(cost, (str, Path)):
        path = Path(cost)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return {"status": "recorded", "source_path": str(path.resolve()),
                "source_sha256": sha(path), "receipt": _loads(path)}
    if isinstance(cost, dict):
        return {"status": "recorded", "receipt": cost}
    raise ValueError("Cost receipt must be a path, object or null")


def _complete_entry(entry_dir, *, manifest, manifest_path, expected_ref,
                    adapter_path, source, cost, extra=None):
    from .framework_adapters import validate_scoring_asset
    validate_scoring_asset(manifest, expected_model_ref=expected_ref,
                           expected_adapter_hash=expected_ref.adapter_hash)
    entry_dir.mkdir(parents=True, exist_ok=True)
    published_manifest = entry_dir / "asset.json"
    if not published_manifest.exists():
        write(published_manifest, manifest)
    else:
        if _loads(published_manifest).get("asset_identity") != manifest.get("asset_identity"):
            raise ValueError("Published scoring asset manifest differs: " + str(entry_dir))
    source_record = {
        "schema": PUBLICATION_SCHEMA,
        "model_ref": expected_ref.to_dict(),
        "model_hash": expected_ref.model_hash,
        "adapter_hash": expected_ref.adapter_hash,
        "adapter_path": str(Path(adapter_path).resolve()),
        "source": source,
        "source_asset_path": str(Path(manifest_path).resolve()),
        "asset_identity": manifest.get("asset_identity"),
        "adam_identity": manifest.get("adam_identity"),
        "step": manifest.get("step"),
        "parameter_order_hash": digest(manifest.get("parameter_order") or []),
        "coordinates_hash": digest(manifest.get("coordinates") or {}),
        "cost": _cost_record(cost),
    }
    write(entry_dir / "publication.json", source_record)
    if extra:
        write(entry_dir / "extra.json", extra)
    complete = {
        "schema": COMPLETE_SCHEMA,
        "model_hash": expected_ref.model_hash,
        "adapter_hash": expected_ref.adapter_hash,
        "asset_identity": manifest.get("asset_identity"),
        "published_asset_sha256": sha(published_manifest),
        "publication_sha256": sha(entry_dir / "publication.json"),
        "cost_status": source_record["cost"]["status"],
        "source": source,
    }
    write(entry_dir / "complete.json", complete)
    return source_record, complete


def _verify_complete(entry_dir, expected_ref):
    complete_path = entry_dir / "complete.json"
    if not complete_path.is_file():
        raise ValueError("Published scoring asset lacks complete marker: " + str(entry_dir))
    complete = _loads(complete_path)
    if complete.get("schema") != COMPLETE_SCHEMA:
        raise ValueError("Unsupported scoring asset complete marker")
    if complete.get("model_hash") != expected_ref.model_hash or \
            complete.get("adapter_hash") != expected_ref.adapter_hash:
        raise ValueError("Published scoring asset marker belongs to another model/adapter")
    manifest_path = entry_dir / "asset.json"
    if sha(manifest_path) != complete.get("published_asset_sha256"):
        raise ValueError("Published scoring asset manifest changed")
    if sha(entry_dir / "publication.json") != complete.get("publication_sha256"):
        raise ValueError("Published scoring asset publication record changed")
    manifest = _loads(manifest_path)
    from .framework_adapters import validate_scoring_asset
    validate_scoring_asset(manifest, expected_model_ref=expected_ref,
                           expected_adapter_hash=expected_ref.adapter_hash)
    return manifest, complete


def import_accepted_scoring_asset(asset_path, *, expected_ref, adapter_path=None,
                                  scoring_root=None, bundle=None, cost=None,
                                  source="import", trained=None, records=(), store=None):
    """Verify and publish an externally produced asset for the accepted model."""
    ref = _as_ref(expected_ref)
    if ref.parameterization != "lora" or not ref.adapter_hash:
        raise ValueError("Accepted scoring Adam import requires a LoRA ModelRef with adapter_hash")
    from self_curate.training.artifacts import checkpoint_fingerprint
    merged_trained = dict(trained or {})
    if adapter_path:
        merged_trained["adapter"] = adapter_path
    adapter = adapter_path_for_ref(ref, trained=merged_trained or None, records=records,
                                   store=store)
    fingerprint = checkpoint_fingerprint(adapter)[0]
    if fingerprint != ref.adapter_hash:
        raise ValueError("Accepted adapter bytes differ from ModelRef adapter_hash")
    manifest_path = Path(asset_path).resolve()
    manifest = _loads(manifest_path)
    root = publication_root(bundle, scoring_root)
    root.mkdir(parents=True, exist_ok=True)
    entry_dir = root / ref.model_hash
    if (entry_dir / "complete.json").is_file():
        published, complete = _verify_complete(entry_dir, ref)
        if published.get("asset_identity") != manifest.get("asset_identity"):
            raise ValueError(
                "A different scoring asset is already published for this accepted model")
        if cost is not None:
            publication = _loads(entry_dir / "publication.json")
            provided = _cost_record(cost)
            if publication.get("cost") != provided:
                raise ValueError(
                    "Existing scoring asset publication cost receipt differs from "
                    "the recovered calibration cost")
        _publish_pointer_files(root, ref, published, ref)
        return {"reused": True, "source": "existing", "publication_root": str(root),
                "entry_dir": str(entry_dir),
                "asset_path": str(root / (ref.model_hash + ".json")),
                "manifest": published, "complete": complete,
                "adapter_path": str(adapter)}
    # Validate fully before making any pointer visible.
    from .framework_adapters import validate_scoring_asset
    validate_scoring_asset(manifest, expected_model_ref=ref,
                           expected_adapter_hash=ref.adapter_hash)
    tmp = Path(tempfile.mkdtemp(prefix="." + ref.model_hash[:12] + ".",
                                dir=str(root)))
    try:
        source_record, complete = _complete_entry(
            tmp, manifest=manifest, manifest_path=manifest_path,
            expected_ref=ref, adapter_path=adapter, source=source, cost=cost)
        # Re-validate the exact copied manifest before publication.
        _verify_complete(tmp, ref)
        if entry_dir.exists():
            raise ValueError("Incomplete or conflicting published entry exists: "
                             + str(entry_dir))
        os.replace(tmp, entry_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if _calibration_fault("SELF_CURATE_FAULT_SCORING_CALIBRATION_AFTER_ENTRY", ref):
        raise RuntimeError("injected interruption after scoring asset entry before pointer publication")
    _publish_pointer_files(root, ref, manifest, ref)
    return {"reused": False, "source": source, "publication_root": str(root),
            "entry_dir": str(entry_dir),
            "asset_path": str(root / (ref.model_hash + ".json")),
            "manifest": manifest, "complete": complete,
            "adapter_path": str(adapter),
            "publication": source_record}


def is_verified_published(ref, *, scoring_root=None, bundle=None):
    ref = _as_ref(ref)
    root = publication_root(bundle, scoring_root)
    for name in (ref.model_hash + ".json", str(ref.adapter_hash) + ".json"):
        path = root / name
        if path.is_file():
            manifest = _loads(path)
            from .framework_adapters import validate_scoring_asset
            validate_scoring_asset(manifest, expected_model_ref=ref,
                                   expected_adapter_hash=ref.adapter_hash)
            entry = root / ref.model_hash
            if (entry / "complete.json").is_file():
                _verify_complete(entry, ref)
            return path, manifest
    return None


def _calibration_context(bundle, calibration_context=None):
    context = dict(calibration_context or {})
    if isinstance(bundle, dict) and isinstance(bundle.get("scoring_calibration"), dict):
        bundle_context = dict(bundle["scoring_calibration"])
        # A resolved bundle binding is authoritative; callers may only fill
        # absent legacy fields, never silently change the binding.
        if bundle_context.get("schema") == CALIBRATION_PLAN_SCHEMA:
            if calibration_context:
                for key, value in context.items():
                    if key in bundle_context and bundle_context[key] != value:
                        raise ValueError(
                            "Calibration context overrides frozen bundle binding: " + key)
            context = {**bundle_context, **{k: v for k, v in context.items()
                                            if k not in bundle_context}}
        else:
            context = {**bundle_context, **context}
    return context


def _calibration_fault(name, ref):
    value = os.environ.get(name)
    if not value:
        return False
    return value in ("1", str(ref.model_hash), str(ref.adapter_hash))


def _call_site_frames(limit=8):
    import traceback
    return [{"file": frame.filename, "function": frame.name, "line": frame.lineno}
            for frame in traceback.extract_stack(limit=limit)]


def _attempt_id(ref, plan_identity, config_sha):
    return digest({"schema": CALIBRATION_ATTEMPT_SCHEMA,
                   "model_hash": ref.model_hash,
                   "adapter_hash": ref.adapter_hash,
                   "plan_identity": plan_identity,
                   "config_sha256": config_sha})


def _validate_attempt_record(record, *, ref, plan_identity, config_sha, attempt_id):
    if not isinstance(record, dict) or record.get("schema") != CALIBRATION_ATTEMPT_SCHEMA:
        raise ValueError("Unsupported scoring calibration attempt journal")
    expected = {
        "attempt_id": attempt_id,
        "model_hash": ref.model_hash,
        "adapter_hash": ref.adapter_hash,
        "plan_identity": plan_identity,
        "config_sha256": config_sha,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError("Scoring calibration attempt belongs to another model or plan: " + key)
    if record.get("model_ref") != ref.to_dict():
        raise ValueError("Scoring calibration attempt model_ref changed")
    return record


def _cost_receipt(*, status, ref, plan_identity, config_sha, attempt_id,
                  result=None, worker=None, error=None):
    body = {
        "schema": CALIBRATION_COST_SCHEMA,
        "model_hash": ref.model_hash,
        "adapter_hash": ref.adapter_hash,
        "plan_identity": plan_identity,
        "config_sha256": config_sha,
        "attempt_id": attempt_id,
        "billing": _CALIBRATION_COST_POLICY["billing"],
        "cost_policy": dict(_CALIBRATION_COST_POLICY),
    }
    if status == "recorded":
        if not isinstance(result, dict):
            raise ValueError("Recorded calibration cost needs a calibration result")
        body.update({
            "status": "recorded",
            "monetary_cost": result.get("monetary_cost"),
            "monetary_cost_status": result.get("monetary_cost_status") or "missing",
            "wall_seconds": result.get("wall_seconds"),
            "step": result.get("step"),
            "records": result.get("records"),
            "epochs": result.get("epochs"),
            "device": result.get("device"),
            "calibration_result_sha256": digest(result),
            "asset_sha256": result.get("asset_sha256"),
            "worker": worker,
        })
        if body["monetary_cost"] == 0 and not (worker or {}).get("explicit_zero_cost_receipt"):
            raise ValueError("Zero calibration cost needs an explicit receipt; not inferred")
    elif status == "incurred_unknown":
        body.update({
            "status": "incurred_unknown",
            "monetary_cost": None,
            "monetary_cost_status": "unknown",
            "cost_note": ("Calibration worker was started or may have run; final cost is "
                          "incurred but unknown, never recorded as zero"),
        })
        if error:
            body["error"] = str(error)[:2000]
        if worker:
            body["worker"] = worker
    else:
        raise ValueError("Unsupported calibration cost status: " + str(status))
    return body


def _validate_cost_file(body, *, ref, plan_identity, config_sha, attempt_id):
    if not isinstance(body, dict) or body.get("schema") != CALIBRATION_COST_SCHEMA:
        raise ValueError("Unsupported calibration cost receipt")
    if (body.get("model_hash") != ref.model_hash
            or body.get("adapter_hash") != ref.adapter_hash
            or body.get("plan_identity") != plan_identity
            or body.get("config_sha256") != config_sha
            or body.get("attempt_id") != attempt_id):
        raise ValueError("Calibration cost receipt belongs to another model or plan")
    if body.get("status") not in ("recorded", "incurred_unknown"):
        raise ValueError("Unknown calibration cost status")
    if body.get("status") == "incurred_unknown":
        if body.get("monetary_cost") is not None or body.get("monetary_cost_status") != "unknown":
            raise ValueError("Incurred-unknown calibration cost cannot be zero or recorded")
    if body.get("status") == "recorded":
        if body.get("calibration_result_sha256") is None:
            raise ValueError("Recorded calibration cost lacks result identity")
        if body.get("monetary_cost") == 0:
            raise ValueError("Recorded zero monetary cost is forbidden without explicit receipt")
    return body


def _calibration_worker_evidence(worker, *, ref, test_profile=False, allow_cpu_test=False):
    if not isinstance(worker, dict):
        raise ValueError("Calibration runner returned no worker evidence")
    if worker.get("gateway") == "in_process_explicit_cpu_test_only":
        if not (test_profile and allow_cpu_test and worker.get("unit_test_only") is True):
            raise ValueError("In-process calibration is allowed only in explicit CPU test profile")
        return worker
    if worker.get("schema") != CALIBRATION_WORKER_SCHEMA:
        raise ValueError("Calibration worker evidence schema mismatch")
    expected = worker.get("expected_gpu_uuid")
    authorized = worker.get("authorized_gpu_uuid")
    actual = worker.get("actual_cuda_visible_devices")
    if not (isinstance(expected, str) and expected.startswith("GPU-")
            and expected == authorized == actual and "," not in expected):
        raise ValueError("Calibration worker GPU UUID isolation mismatch")
    pid = worker.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError("Calibration worker lacks an owned child PID")
    keys = worker.get("environment_keys")
    if not isinstance(keys, list) or not keys or any(not isinstance(k, str) for k in keys):
        raise ValueError("Calibration worker environment whitelist receipt missing")
    def _secret_like(key):
        upper = key.upper()
        if any(word in upper for word in ("SECRET", "PASSWORD", "CREDENTIAL")):
            return True
        return upper in ("API_KEY", "TOKEN", "KEY") or upper.endswith(
            ("_API_KEY", "_ACCESS_TOKEN", "_AUTH_TOKEN"))
    if any(_secret_like(key) for key in keys):
        raise ValueError("Calibration worker environment leaked credential variable names")
    if worker.get("cleanup_verified") is not True:
        raise ValueError("Calibration worker cleanup was not verified")
    receipt_value = worker.get("stage_receipt")
    if receipt_value:
        receipt = _loads(receipt_value)
        if receipt.get("release_verified") is not True:
            raise ValueError("Calibration stage release receipt is missing verification")
    else:
        raise ValueError("Calibration worker lacks a managed stage receipt")
    if worker.get("worker_log") and not Path(worker["worker_log"]).is_file():
        raise ValueError("Calibration worker log is missing")
    if worker.get("model_hash") not in (None, ref.model_hash):
        raise ValueError("Calibration worker model hash differs")
    return worker


def _validate_calibration_result(result, *, ref, plan, plan_identity, calibration_dir):
    if not isinstance(result, dict):
        raise ValueError("Scoring Adam calibration result must be an object")
    if result.get("schema") != "framework-scoring-adam-calibration-result-v1":
        raise ValueError("Unsupported scoring calibration result schema")
    if result.get("status") != "completed":
        raise ValueError("Scoring calibration result is incomplete")
    if result.get("model_hash") != ref.model_hash or \
            result.get("adapter_hash") != ref.adapter_hash:
        raise ValueError("Calibration result belongs to another accepted model/adapter")
    try:
        if _as_ref(result.get("model_ref")).model_hash != ref.model_hash:
            raise ValueError("Calibration result model_ref differs")
    except Exception as exc:
        raise ValueError("Calibration result model_ref is invalid: " + str(exc)) from exc
    for flag in ("weights_unchanged", "base_unchanged", "adapter_disk_unchanged"):
        if result.get(flag) is not True:
            raise ValueError("Calibration did not prove immutability: " + flag)
    for flag in ("optimizer_step_called", "weight_updates_applied"):
        if result.get(flag) is not False:
            raise ValueError("Calibration changed weights or called optimizer step")
    body = result.get("calibration_body")
    if not isinstance(body, dict) or digest(body) != result.get("config_hash"):
        raise ValueError("Calibration body/config hash changed")
    selection = body.get("selection") or {}
    expected_selection = {
        "pool_sha256": plan.get("pool_sha256"),
        "admitted_count": plan.get("admitted_count"),
        "ids_sha256": digest(list(plan.get("ids") or [])),
        "dev_identity": plan.get("dev_identity"),
        "benchmark_excluded_count": plan.get("benchmark_excluded_count"),
    }
    for key, value in expected_selection.items():
        if selection.get(key) != value:
            raise ValueError("Calibration result was produced from another plan: " + key)
    calibration = result.get("calibration") or {}
    plan_config = plan.get("config") or {}
    for key in ("epochs", "seed", "max_length", "global_batch_size",
                "micro_batch_size", "gradient_accumulation_steps", "adam_beta1",
                "adam_beta2", "adam_epsilon", "loss_reduction", "supervision_policy"):
        if key in plan_config and calibration.get(key) != plan_config[key]:
            raise ValueError("Calibration schedule differs from plan field: " + key)
    if calibration.get("records") != len(plan.get("rows") or []) or \
            calibration.get("records") != len(plan.get("ids") or []) or \
            int(plan.get("records") or 0) != len(plan.get("ids") or []):
        raise ValueError("Calibration result record count differs from plan")
    data_path = Path(result.get("data_path") or "")
    expected_data = (calibration_dir / "calibration-data.jsonl").resolve()
    if data_path.resolve() != expected_data or not data_path.is_file():
        raise ValueError("Calibration data file is missing or belongs to another directory")
    if sha(data_path) != result.get("data_sha256"):
        raise ValueError("Calibration data sha changed")
    data_rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if [str(r.get("id")) for r in data_rows] != [str(x) for x in plan.get("ids") or []]:
        raise ValueError("Calibration data rows differ from the frozen plan")
    state_path = Path(result.get("state_path") or "")
    if state_path.resolve() != (calibration_dir / "scoring-adam-state.pt").resolve() \
            or not state_path.is_file():
        raise ValueError("Calibration state file is missing or misplaced")
    asset_path = Path(result.get("asset_path") or "")
    expected_asset = (calibration_dir / "asset.json").resolve()
    if asset_path.resolve() != expected_asset or not asset_path.is_file():
        raise ValueError("Calibration asset manifest is missing or misplaced")
    from .framework_adapters import validate_scoring_asset
    manifest = validate_scoring_asset(
        _loads(asset_path), expected_model_ref=ref,
        expected_adapter_hash=ref.adapter_hash)
    if manifest.get("asset_identity") != result.get("asset_identity"):
        raise ValueError("Calibration asset identity differs from result")
    result["asset_sha256"] = sha(asset_path)
    result["state_sha256"] = sha(state_path)
    result["data_sha256"] = sha(data_path)
    result["plan_identity"] = plan_identity
    return result


def _publish_pointer_files(root, ref, manifest, fault_ref):
    for name in (ref.model_hash + ".json", str(ref.adapter_hash) + ".json"):
        pointer = root / name
        if pointer.exists():
            existing = _loads(pointer)
            if existing.get("asset_identity") != manifest.get("asset_identity"):
                raise ValueError("Scoring asset pointer collision for another identity: " + name)
            continue
        tmp_pointer = root / ("." + name + "." + str(os.getpid()) + ".tmp")
        write(tmp_pointer, manifest)
        atomic_replace(tmp_pointer, pointer)
        if _calibration_fault("SELF_CURATE_FAULT_SCORING_ASSET_AFTER_POINTER", fault_ref):
            raise RuntimeError("injected interruption after scoring asset pointer publication")


def _finalize_recovered_publication(root, ref):
    """Mark a cost-recorded calibration published only when both pointers exist."""
    cal_dir = Path(root) / "calibration" / ref.model_hash
    journal_path = cal_dir / "attempt.json"
    if not journal_path.is_file():
        return
    journal = _loads(journal_path)
    if (journal.get("model_hash") != ref.model_hash
            or journal.get("status") != "cost_recorded"):
        return
    pointer_paths = [Path(root) / (ref.model_hash + ".json"),
                     Path(root) / (str(ref.adapter_hash) + ".json")]
    if not all(path.is_file() for path in pointer_paths):
        return
    identities = {_loads(path).get("asset_identity") for path in pointer_paths}
    if len(identities) != 1 or None in identities:
        return
    cost_path = cal_dir / "cost.json"
    if not cost_path.is_file() or _loads(cost_path).get("status") != "recorded":
        return
    journal["status"] = "published"
    write(journal_path, journal)


def calibrate_accepted_scoring_asset(*, expected_ref, bundle, adapter_path=None,
                                     scoring_root=None, calibration_context=None,
                                     trained=None, records=(), store=None,
                                     device="cpu", test_profile=False,
                                     allow_cpu_test=False, plan=None,
                                     cost=None, calibration_runner=None):
    """Explicitly run the approved frozen-weight calibration at an accepted adapter."""
    ref = _as_ref(expected_ref)
    context = _calibration_context(bundle, calibration_context)
    if context.get("enabled") is not True:
        raise ScoringAssetGateError(
            "Accepted-model scoring Adam calibration is not enabled; explicit opt-in "
            "is required so calibration budget is never silently consumed",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
            remedies=["import a verified accepted-model scoring asset",
                      "enable explicit scoring_calibration in the site/bundle"])
    mode = context.get("mode", "unattended")
    if mode not in ("unattended", "manual"):
        raise ScoringAssetGateError("Unsupported scoring calibration mode: " + str(mode),
                                    model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
    if mode == "manual":
        raise ScoringAssetGateError(
            "Scoring calibration is configured in manual mode; no automatic calibration "
            "was started. Import a verified asset at the published breakpoint and resume.",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
            remedies=["use the breakpoint import/resume commands"])
    has_binding = context.get("schema") == CALIBRATION_PLAN_SCHEMA
    if has_binding:
        config_value = bundle.get("config") if isinstance(bundle, dict) and isinstance(
            bundle.get("config"), dict) else None
        validate_scoring_calibration_binding(context, check_plan=False,
                                             config_value=config_value)
        if bundle.get("tokenizer") is not None:
            btok = Path(context["tokenizer"]).resolve()
            if Path(bundle["tokenizer"]).resolve() != btok:
                raise ValueError("Bundle tokenizer differs from scoring calibration binding")
    adapter = adapter_path_for_ref(ref, trained=trained, records=records, store=store) \
        if adapter_path is None else Path(adapter_path)
    from self_curate.training.artifacts import checkpoint_fingerprint
    if not Path(adapter).is_dir() or checkpoint_fingerprint(Path(adapter))[0] != ref.adapter_hash:
        raise ValueError("Calibration adapter path does not match accepted adapter_hash")
    root = publication_root(bundle, scoring_root)
    existing = is_verified_published(ref, scoring_root=root)
    if existing:
        # Complete both immutable pointers if a previous publication was
        # interrupted between pointer writes; never re-run or re-charge.
        _publish_pointer_files(root, ref, existing[1], ref)
        _finalize_recovered_publication(root, ref)
        return {"reused": True, "source": "existing", "adapter_path": str(adapter),
                "asset_path": str(existing[0]), "manifest": existing[1]}
    if has_binding:
        config_path = Path(context["config_path"]).resolve()
    else:
        config_path = (context.get("config_path") or bundle.get("config_path")
                       or bundle.get("config"))
        if isinstance(config_path, dict):
            config_path = context.get("config_path")
    if not config_path or not Path(config_path).is_file():
        raise ScoringAssetGateError(
            "Calibration needs the frozen config path for the approved protocol",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
            remedies=["provide scoring_calibration.config_path"])
    config_path = Path(config_path).resolve()
    config_sha = sha(config_path)
    tokenizer_path = Path((context.get("tokenizer") if has_binding else bundle.get("tokenizer")) or "")
    if not tokenizer_path.is_dir():
        raise ScoringAssetGateError("Calibration tokenizer directory is missing",
                                    model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
    if plan is None:
        from .framework_scoring_adam import select_calibration_rows
        if has_binding:
            plan = select_calibration_rows(
                Path("."), str(config_path), pool=context["pool"],
                lengths=context["lengths"], benchmark_ids=context["benchmark_ids"],
                preview=context["preview"], records=context["records"],
                seed=context["seed"])
            if calibration_plan_identity(plan) != context.get("plan_identity"):
                raise ValueError("Calibration plan differs from the frozen binding")
        else:
            lengths = context.get("lengths")
            pool = context.get("pool") or bundle.get("pool")
            if pool and Path(pool).is_dir():
                pool = Path(pool) / "pool.jsonl"
            if not lengths:
                raise ScoringAssetGateError(
                    "Calibration needs the frozen length receipt to select identical rows",
                    model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
                    remedies=["provide scoring_calibration.lengths",
                              "or supply an explicit verified calibration plan"])
            plan = select_calibration_rows(
                context.get("root") or Path(str(config_path)).resolve().parent,
                str(config_path), pool=pool, lengths=lengths,
                benchmark_ids=context.get("benchmark_ids"),
                preview=context.get("preview"), records=context.get("records"),
                seed=int(context.get("seed", 42)))
    plan_identity = (context.get("plan_identity") if has_binding
                     else calibration_plan_identity(plan))
    if plan_identity != calibration_plan_identity(plan):
        raise ValueError("Supplied calibration plan differs from its identity")
    if context.get("plan_identity") and context["plan_identity"] != plan_identity:
        raise ValueError("Supplied calibration plan differs from context identity")
    calibration_dir = root / "calibration" / ref.model_hash
    calibration_dir.mkdir(parents=True, exist_ok=True)
    attempt_id = _attempt_id(ref, plan_identity, config_sha)
    journal_path = calibration_dir / "attempt.json"
    cost_path = calibration_dir / "cost.json"
    plan_path = calibration_dir / "plan.json"
    result_path = calibration_dir / "calibration.json"
    asset_path = calibration_dir / "asset.json"
    state_path = calibration_dir / "scoring-adam-state.pt"
    data_path = calibration_dir / "calibration-data.jsonl"
    worker_result_path = calibration_dir / "worker-result.json"
    expected_files = {"result": result_path, "asset": asset_path,
                      "state": state_path, "data": data_path}
    exists_map = {name: path.is_file() for name, path in expected_files.items()}
    complete_files = all(exists_map.values())
    any_files = any(exists_map.values())
    journal = None
    if journal_path.is_file():
        journal = _loads(journal_path)
        _validate_attempt_record(journal, ref=ref, plan_identity=plan_identity,
                                 config_sha=config_sha, attempt_id=attempt_id)
        if journal.get("plan_path") and Path(journal["plan_path"]).resolve() != plan_path.resolve():
            raise ValueError("Calibration journal plan path changed")
        if plan_path.is_file() and journal.get("plan_sha256") != sha(plan_path):
            raise ValueError("Calibration journal plan file changed")
    if plan_path.is_file():
        saved_plan = _loads(plan_path)
        if calibration_plan_identity(saved_plan) != plan_identity:
            raise ValueError("Saved calibration plan belongs to another model/plan")
        if list(saved_plan.get("ids") or []) != list(plan.get("ids") or []):
            raise ValueError("Saved calibration plan selected rows differ")
    if complete_files:
        if not plan_path.is_file():
            write(plan_path, plan)
        result = _validate_calibration_result(
            _loads(result_path), ref=ref, plan=plan,
            plan_identity=plan_identity, calibration_dir=calibration_dir)
        if not journal_path.is_file():
            journal = {
                "schema": CALIBRATION_ATTEMPT_SCHEMA,
                "attempt_id": attempt_id,
                "model_ref": ref.to_dict(),
                "model_hash": ref.model_hash,
                "adapter_hash": ref.adapter_hash,
                "adapter_path": str(Path(adapter).resolve()),
                "plan_identity": plan_identity,
                "config_sha256": config_sha,
                "plan_path": str(plan_path.resolve()),
                "plan_sha256": sha(plan_path),
                "status": "result_ready",
            }
            write(journal_path, journal)
        worker = None
        if worker_result_path.is_file():
            raw_worker = _loads(worker_result_path)
            if raw_worker.get("schema") == CALIBRATION_WORKER_SCHEMA:
                worker = _calibration_worker_evidence(
                    raw_worker, ref=ref,
                    test_profile=bool(result.get("test_profile")),
                    allow_cpu_test=bool(result.get("test_profile")))
        if cost_path.is_file():
            existing_cost = _validate_cost_file(
                _loads(cost_path), ref=ref, plan_identity=plan_identity,
                config_sha=config_sha, attempt_id=attempt_id)
            if existing_cost.get("status") == "recorded":
                recorded_cost = existing_cost
            else:
                recorded_cost = None
        else:
            recorded_cost = None
        if recorded_cost is None:
            recorded_cost = _cost_receipt(
                status="recorded", ref=ref, plan_identity=plan_identity,
                config_sha=config_sha, attempt_id=attempt_id,
                result=result, worker=worker)
            write(cost_path, recorded_cost)
        _validate_cost_file(recorded_cost, ref=ref, plan_identity=plan_identity,
                            config_sha=config_sha, attempt_id=attempt_id)
        journal["status"] = "cost_recorded"
        write(journal_path, journal)
        published = import_accepted_scoring_asset(
            asset_path, expected_ref=ref, adapter_path=str(adapter),
            scoring_root=root, bundle=bundle, cost=recorded_cost,
            source="calibration" if not result.get("test_profile") else "calibration_test_profile",
            trained=trained, records=records, store=store)
        journal["status"] = "published"
        write(journal_path, journal)
        published.update({
            "source": "calibration", "calibration_dir": str(calibration_dir),
            "calibration_step": result.get("step"),
            "calibration_records": result.get("records"),
            "calibration_wall_seconds": result.get("wall_seconds"),
            "calibration_cost": recorded_cost,
            "cost_receipt_path": str(cost_path.resolve()),
            "worker": worker,
            "recovered": True,
        })
        return published
    if any_files:
        # Partial output is rejected without rerunning or charging again.
        existing_cost = None
        if cost_path.is_file():
            try:
                existing_cost = _validate_cost_file(
                    _loads(cost_path), ref=ref, plan_identity=plan_identity,
                    config_sha=config_sha, attempt_id=attempt_id)
            except Exception:
                existing_cost = None
        if journal_path.is_file():
            journal["status"] = "failed_unknown_cost"
            write(journal_path, journal)
        raise ScoringAssetGateError(
            "Partial calibration output exists; refusing silent recomputation",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
            remedies=["inspect preserved calibration directory",
                      "record cost as incurred_unknown rather than zero"])
    if journal_path.is_file():
        if journal.get("status") in ("started", "failed_unknown_cost"):
            # Cost is recorded once as incurred_unknown; never zero.
            if cost_path.is_file():
                existing_cost = _validate_cost_file(
                    _loads(cost_path), ref=ref, plan_identity=plan_identity,
                    config_sha=config_sha, attempt_id=attempt_id)
            else:
                existing_cost = _cost_receipt(
                    status="incurred_unknown", ref=ref, plan_identity=plan_identity,
                    config_sha=config_sha, attempt_id=attempt_id)
                write(cost_path, existing_cost)
            journal["status"] = "failed_unknown_cost"
            write(journal_path, journal)
            raise ScoringAssetGateError(
                "Previous calibration attempt was interrupted before producing a result; "
                "recorded cost status is incurred_unknown (not zero). Inspect before retry.",
                model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
                remedies=["preserve attempt/cost evidence",
                          "use a fresh approved calibration root or explicit operator resolution"])
        raise ScoringAssetGateError(
            "Calibration journal exists without a usable result; refusing silent rerun",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
    if cost_path.is_file():
        raise ScoringAssetGateError(
            "Calibration cost receipt exists without a result; refusing duplicate charge",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
    if calibration_runner is None and not (
            test_profile and allow_cpu_test and str(device) == "cpu"):
        raise ScoringAssetGateError(
            "Real accepted-model scoring calibration must run in a managed isolated "
            "worker process; direct coordinator calibration is forbidden",
            model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
            remedies=["attach the lab24/dual4090 managed calibration runner",
                      "or supply an explicit verified import"])
    write(plan_path, plan)
    journal = {
        "schema": CALIBRATION_ATTEMPT_SCHEMA,
        "attempt_id": attempt_id,
        "model_ref": ref.to_dict(),
        "model_hash": ref.model_hash,
        "adapter_hash": ref.adapter_hash,
        "adapter_path": str(Path(adapter).resolve()),
        "plan_identity": plan_identity,
        "config_sha256": config_sha,
        "plan_path": str(plan_path.resolve()),
        "plan_sha256": sha(plan_path),
        "status": "started",
    }
    write(journal_path, journal)
    unknown_cost = _cost_receipt(
        status="incurred_unknown", ref=ref, plan_identity=plan_identity,
        config_sha=config_sha, attempt_id=attempt_id)
    write(cost_path, unknown_cost)
    job = {
        "schema": CALIBRATION_JOB_SCHEMA,
        "plan": plan,
        "output_dir": str(calibration_dir.resolve()),
        "model_path": str(Path(bundle["model_path"]).resolve()),
        "tokenizer": str(Path(bundle["tokenizer"]).resolve()),
        "adapter_path": str(Path(adapter).resolve()),
        "config_path": str(config_path),
        "result_path": str(worker_result_path.resolve()),
        "test_profile": bool(test_profile),
        "allow_cpu_test": bool(allow_cpu_test),
        "test_device": ("cpu" if test_profile and allow_cpu_test and str(device) == "cpu"
                        else "cuda:0"),
    }
    if bundle.get("initial_adapter") and not test_profile:
        job.update(initial_adapter=str(Path(bundle["initial_adapter"]).resolve()),
                   expected_ref=ref.to_dict())
    worker_evidence = None
    try:
        if calibration_runner is None:
            from .framework_scoring_adam import run_calibration
            result = run_calibration(
                plan, output_dir=str(calibration_dir),
                model_path=bundle["model_path"], tokenizer=bundle["tokenizer"],
                adapter_path=str(adapter), config_path=str(config_path),
                device="cpu", test_profile=bool(test_profile),
                allow_cpu_test=bool(allow_cpu_test))
            worker_evidence = {
                "schema": CALIBRATION_WORKER_SCHEMA,
                "gateway": "in_process_explicit_cpu_test_only",
                "unit_test_only": True,
                "test_profile": True,
                "allow_cpu_test": True,
                "expected_gpu_uuid": None,
                "authorized_gpu_uuid": None,
                "actual_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "pid": os.getpid(),
                "environment_keys": sorted(os.environ),
                "cleanup_verified": True,
                "stage_release_verified": False,
                "worker_entry": "framework_scoring_adam.run_calibration",
                "call_site": _call_site_frames(),
            }
        else:
            request = {
                "schema": CALIBRATION_RUN_REQUEST_SCHEMA,
                "job": job,
                "model_ref": ref.to_dict(),
                "calibration_dir": str(calibration_dir.resolve()),
                "test_profile": bool(test_profile),
                "allow_cpu_test": bool(allow_cpu_test),
                "requested_device": job["test_device"],
                "call_site": _call_site_frames(),
            }
            response = calibration_runner(request)
            if not isinstance(response, dict) or not isinstance(response.get("worker"), dict):
                raise ValueError("Calibration runner returned no structured worker evidence")
            worker_evidence = dict(response["worker"])
            worker_evidence.setdefault("schema", CALIBRATION_WORKER_SCHEMA)
            worker_evidence.setdefault("call_site", request["call_site"])
            worker_evidence.setdefault("model_hash", ref.model_hash)
            _calibration_worker_evidence(
                worker_evidence, ref=ref, test_profile=test_profile,
                allow_cpu_test=allow_cpu_test)
            write(worker_result_path, worker_evidence)
            result = _loads(result_path)
    except Exception as exc:
        try:
            failure_worker = worker_evidence
            failure_cost = _cost_receipt(
                status="incurred_unknown", ref=ref, plan_identity=plan_identity,
                config_sha=config_sha, attempt_id=attempt_id,
                worker=failure_worker, error=f"{type(exc).__name__}: {exc}")
            write(cost_path, failure_cost)
            journal["status"] = "failed_unknown_cost"
            journal["error"] = f"{type(exc).__name__}: {str(exc)[:1200]}"
            write(journal_path, journal)
        except Exception:
            pass
        raise
    result = _validate_calibration_result(
        result, ref=ref, plan=plan, plan_identity=plan_identity,
        calibration_dir=calibration_dir)
    # Window 1: calibration finished on disk, cost not yet recorded.
    if _calibration_fault("SELF_CURATE_FAULT_SCORING_CALIBRATION_AFTER_RESULT", ref):
        raise RuntimeError("injected interruption after calibration result before cost record")
    recorded_cost = _cost_receipt(
        status="recorded", ref=ref, plan_identity=plan_identity,
        config_sha=config_sha, attempt_id=attempt_id,
        result=result, worker=worker_evidence)
    write(cost_path, recorded_cost)
    # Window 2: cost recorded, publication pointer not yet published.
    if _calibration_fault("SELF_CURATE_FAULT_SCORING_CALIBRATION_AFTER_COST", ref):
        raise RuntimeError("injected interruption after calibration cost before publication")
    journal["status"] = "cost_recorded"
    write(journal_path, journal)
    published = import_accepted_scoring_asset(
        asset_path, expected_ref=ref, adapter_path=str(adapter),
        scoring_root=root, bundle=bundle, cost=recorded_cost,
        source="calibration" if not result.get("test_profile") else "calibration_test_profile",
        trained=trained, records=records, store=store)
    journal["status"] = "published"
    write(journal_path, journal)
    published.update({
        "source": "calibration", "calibration_dir": str(calibration_dir),
        "calibration_step": result.get("step"),
        "calibration_records": result.get("records"),
        "calibration_wall_seconds": result.get("wall_seconds"),
        "calibration_cost": recorded_cost,
        "cost_receipt_path": str(cost_path.resolve()),
        "worker": worker_evidence,
    })
    return published


def _resume_calibration_plan(bundle, run, ref):
    """Explicit opt-in for an existing dual4090 run without a calibration binding."""
    import hashlib
    from .framework_dual4090_bootstrap import _layout
    from .framework_scoring_adam import select_calibration_rows, DEFAULT_CALIBRATION
    from .framework_adapters import validate_scoring_asset
    layout = _layout()
    run = Path(run).resolve()
    if (bundle.get("profile") != "framework_lora_dual4090"
            or run != (layout.bundle_dir / "run").resolve()
            or not (run / "v3-state.json").is_file()
            or Path(os.environ["DUAL4090_CALIBRATE_RUN"]).resolve() != run):
        raise ValueError("Scoring calibration opt-in does not match this resumed run")
    initial = bundle["scoring_assets"]
    if isinstance(initial, str):
        initial = read(initial)
    from dataclasses import replace
    m0 = replace(ref, adapter_hash=bundle["initial_adapter_hash"])
    validate_scoring_asset(initial, expected_model_ref=m0, expected_adapter_hash=m0.adapter_hash)
    receipt = read(initial["adam_receipt"])
    if not layout.split_preview.is_file() or not layout.excluded_ids.is_file():
        raise ValueError("Missing frozen dev preview or benchmark exclusions for calibration")
    plan = select_calibration_rows(layout.root, layout.config_path, pool=layout.pool,
                                   lengths=layout.lengths, benchmark_ids=layout.excluded_ids,
                                   preview=layout.split_preview)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in plan["rows"]).encode()
    if (hashlib.sha256(data).hexdigest() != receipt["warmup_data_sha256"]
            or plan["config"] != DEFAULT_CALIBRATION or len(plan["rows"]) != 600):
        raise ValueError("Calibration rows or schedule differ from the approved 600 x 4 plan")
    # Reconstruct exactly the initial protocol, including its tokenizer and LoRA settings.
    from .framework_scoring_adam import _lora_config
    body = {**plan["config"], "model_ref": m0.to_dict(), "base_fingerprint": m0.weights_hash,
            "adapter_fingerprint": m0.adapter_hash, "tokenizer_identity": m0.tokenizer.to_dict(),
            "lora": _lora_config(read(layout.config_path)),
            "selection": {"pool_sha256": plan["pool_sha256"], "admitted_count": plan["admitted_count"],
                          "ids_sha256": digest(plan["ids"]), "dev_identity": plan["dev_identity"],
                          "benchmark_excluded_count": plan["benchmark_excluded_count"]}}
    if digest(body) != receipt["warmup_config_hash"]:
        raise ValueError("Scoring calibration protocol differs from the verified M0 receipt")
    context = dict(enabled=True, mode="unattended", config_path=str(layout.config_path),
                   plan_identity=calibration_plan_identity(plan))
    opt_in = {"schema": "dual4090-run-scoring-opt-in-v1", "run": str(run),
              "initial_asset_identity": initial["asset_identity"],
              "accepted_model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash,
              "plan_identity": context["plan_identity"], "config_sha256": sha(layout.config_path),
              "records": 600, "epochs": 4, "cost_policy": _CALIBRATION_COST_POLICY}
    proof = run / "scoring-assets" / f"opt-in-{ref.model_hash}.json"
    if proof.exists():
        if read(proof) != opt_in:
            raise ValueError("Run scoring opt-in differs from the original plan")
    else:
        write(proof, opt_in)
    print(f"[scoring-adam] verified M0 plan, calibrating accepted model {ref.model_hash[:12]} "
          "600 rows x 4 epochs, frozen weights", flush=True)
    return context, plan


def ensure_scoring_asset_for_accepted(bundle, ref, *, trained=None, records=(),
                                      store=None, scoring_root=None,
                                      calibration_context=None, round_index=None,
                                      is_last_round=False, device="cpu",
                                      test_profile=False, allow_cpu_test=False,
                                      calibration_runner=None, resume_run=None):
    """Gate before a round's first NICE call for the currently accepted model."""
    ref = _as_ref(ref)
    initial = _initial_model_hash(bundle)
    if initial and ref.model_hash == initial:
        # M0 is supplied by the initial bootstrap; never re-sign/re-calibrate it.
        return {"source": "initial", "prepared": False, "reused": True,
                "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash}
    if is_last_round:
        return {"source": "not_needed_last_round", "prepared": False,
                "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash}
    root = publication_root(bundle, scoring_root)
    attempted = []
    try:
        existing = is_verified_published(ref, scoring_root=root)
    except Exception as exc:
        attempted.append({"kind": "published_pointer_invalid", "error": str(exc)})
        existing = None
    if existing:
        # Repair a missing second pointer after an interrupted pointer
        # publication window without spawning a worker or charging again.
        _publish_pointer_files(root, ref, existing[1], ref)
        _finalize_recovered_publication(root, ref)
        return {"source": "existing", "prepared": False, "reused": True,
                "asset_path": str(existing[0]), "manifest": existing[1],
                "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash}
    imports = bundle.get("scoring_asset_imports") if isinstance(bundle, dict) else None
    if isinstance(imports, dict):
        candidate = (imports.get(ref.model_hash) or imports.get(str(ref.adapter_hash))
                     or imports.get("*"))
        if candidate:
            attempted.append({"kind": "declared_import", "asset": str(candidate)})
            result = import_accepted_scoring_asset(
                candidate, expected_ref=ref, bundle=bundle, records=records,
                store=store, trained=trained, scoring_root=root, source="declared_import")
            result.update({"prepared": True, "model_hash": ref.model_hash,
                           "adapter_hash": ref.adapter_hash})
            return result
    context = _calibration_context(bundle, calibration_context)
    plan = None
    if (resume_run is not None and os.environ.get("DUAL4090_CALIBRATE_RUN")
            and not context.get("enabled") and not test_profile
            and bundle.get("profile") == "framework_lora_dual4090"):
        context, plan = _resume_calibration_plan(bundle, resume_run, ref)
    auto_mode = context.get("enabled") is True and context.get("mode", "unattended") == "unattended"
    if context.get("enabled") is True and context.get("mode") == "manual":
        attempted.append({"kind": "manual_mode_no_automatic_calibration"})
    elif auto_mode:
        attempted.append({"kind": "explicit_calibration",
                          "gateway": ("managed_runner" if calibration_runner else "direct_test_only")})
        result = calibrate_accepted_scoring_asset(
            expected_ref=ref, bundle=bundle, scoring_root=root,
            calibration_context=context, trained=trained, records=records, plan=plan,
            store=store, device=device, test_profile=test_profile,
            allow_cpu_test=allow_cpu_test, calibration_runner=calibration_runner)
        result.update({"prepared": not result.get("reused", False),
                       "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash})
        return result
    # Try resolving an adapter path only to make the error actionable.
    adapter_error = None
    try:
        adapter = adapter_path_for_ref(ref, trained=trained, records=records, store=store)
    except Exception as exc:
        adapter = None
        adapter_error = str(exc)
    remedies = [
        ("import a verified named-Adam asset for this exact accepted ModelRef via "
         "`python -m self_curate.experiments.ordinary.framework_scoring_assets "
         "import --asset <asset.json> --expected-ref <ref.json> --adapter <dir>`"),
        "or declare bundle.scoring_asset_imports[model_hash|adapter_hash] = asset path",
        ("or enable explicit unattended scoring_calibration for the approved frozen-weight "
         "worker protocol; no calibration budget is consumed implicitly"),
    ]
    raise ScoringAssetGateError(
        "Accepted model has no verified readonly scoring Adam asset for the next NICE round "
        f"(model_hash={ref.model_hash}, adapter_hash={ref.adapter_hash}); "
        "the initial M0 asset cannot be reused and no zeros/fixture/optimizer state are invented",
        model_hash=ref.model_hash, adapter_hash=ref.adapter_hash,
        round_index=round_index, by_model_root=root, remedies=remedies,
        attempted=attempted + ([{"kind": "adapter_lookup", "error": adapter_error}]
                               if adapter_error else []))


def register_scoring_asset_cli(argv=None):
    """Small explicit CLI for verified accepted-model asset import/publication."""
    import argparse
    parser = argparse.ArgumentParser(prog="framework-scoring-assets")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("import", help="verify and publish an accepted-model asset")
    p.add_argument("--asset", required=True)
    p.add_argument("--expected-ref", required=True,
                   help="accepted ModelRef JSON file")
    p.add_argument("--adapter", required=True)
    p.add_argument("--scoring-root", help="by-model publication root")
    p.add_argument("--bundle", help="bundle JSON to locate publication root/identity")
    p.add_argument("--cost", help="explicit cost receipt JSON")
    p.add_argument("--expected-initial-model-hash")
    args = parser.parse_args(argv)
    if args.command == "import":
        ref_value = read(args.expected_ref)
        ref = _as_ref(ref_value)
        bundle = read(args.bundle) if args.bundle else None
        if args.expected_initial_model_hash and ref.model_hash == args.expected_initial_model_hash:
            raise ScoringAssetGateError(
                "Refusing to re-sign the initial M0 scoring asset",
                model_hash=ref.model_hash, adapter_hash=ref.adapter_hash)
        result = import_accepted_scoring_asset(
            args.asset, expected_ref=ref, adapter_path=args.adapter,
            scoring_root=args.scoring_root, bundle=bundle, cost=args.cost,
            source="cli_import", trained={"adapter": args.adapter})
        print(json.dumps({k: v for k, v in result.items()
                          if k not in ("manifest", "complete", "publication")},
                         ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(register_scoring_asset_cli())
