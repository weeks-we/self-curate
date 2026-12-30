"""CPU-only baseline launch preflight for the seven EXP002 baseline methods.

This command answers, before allocating GPUs or calling external APIs:
* is the method code path actually implemented and wired to the formal CLI?
* which required site assets / approvals / dependencies are missing?
* are common config, runtime, bindings, output paths and dependencies sane?

It deliberately separates ``code_gap`` (must be fixed in code) from
``site_asset_missing`` / ``approval_pending`` / ``runtime_missing`` (site gates)
and ``config_invalid`` / ``dependency_missing`` / ``path_problem``.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from self_curate.experiments.ordinary.common import read, write, sha, digest

SCHEMA = "exp002-baseline-launch-check-v1"
METHODS = ("length", "superfiltering", "less", "nice", "gip_sc", "uds", "autoselection_k")


def _version(dist):
    try:
        return importlib.metadata.version(dist)
    except Exception:
        return None


def _dep_versions():
    out = {}
    for name in ("numpy", "torch", "transformers", "datasets", "accelerate", "peft",
                 "openai", "math-verify", "tokenizers", "safetensors"):
        out[name] = _version(name)
    return out


def _import_check(module_names):
    missing = []
    for name in module_names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            missing.append({"module": name, "error": type(exc).__name__ + ": " + str(exc)[:140]})
    return missing


def _file(path, *, kind="file"):
    if not path:
        return {"ok": False, "reason": "path_not_configured", "path": None}
    p = Path(str(path))
    if kind == "dir":
        ok = p.is_dir()
    else:
        ok = p.is_file()
    return {"ok": ok, "path": str(p), "reason": None if ok else ("directory_missing" if kind == "dir" else "file_missing")}


def _code_checks():
    checks = {
        "length": {
            "modules": ["self_curate.baselines.length_identity", "self_curate.baselines.simple.length"],
            "entries": ["select --method length --length-asset", "exp002_producers produce-length-asset"],
        },
        "superfiltering": {
            "modules": ["self_curate.baselines.superfiltering.scorer", "self_curate.baselines.superfiltering.adapter",
                        "self_curate.experiments.ordinary.exp002_producers"],
            "entries": ["scripts/baselines/prepare_superfiltering.py", "select --method superfiltering"],
        },
        "less": {
            "modules": ["self_curate.baselines.less.adapter", "self_curate.baselines.less.collector",
                        "self_curate.baselines.less.gradient_store", "self_curate.baselines.feature_manifest"],
            "entries": ["warmup-less", "collect-less", "select --method less --features-manifest"],
        },
        "nice": {
            "modules": ["self_curate.baselines.nice.adapter", "self_curate.baselines.nice.collector",
                        "self_curate.baselines.nice.reward_gradient", "self_curate.baselines.nice.sign_check"],
            "entries": ["nice-sign-check", "scripts/baselines/collect_nice_taco.py", "select --method nice --features-manifest"],
        },
        "gip_sc": {
            "modules": ["self_curate.baselines.gip_sc.encoder", "self_curate.baselines.gip_sc.vectors",
                        "self_curate.baselines.gip_sc.selector", "self_curate.baselines.gip_sc.binding",
                        "self_curate.baselines.gip_sc.training_gate", "self_curate.baselines.gip_sc.consumer"],
            "entries": ["gip-vector-preflight", "gip-vectors", "select --method gip_sc --vector-manifest", "gip-target-job"],
        },
        "uds": {
            "modules": ["self_curate.baselines.uds.trainer", "self_curate.baselines.uds.trainer_adapter",
                        "self_curate.baselines.uds.budget", "self_curate.training.ordinary"],
            "entries": ["formal plan uds job", "training.ordinary UDSTrainer hook"],
        },
        "autoselection_k": {
            "modules": ["self_curate.baselines.autoselection.runner", "self_curate.baselines.autoselection.upstream_mcts",
                        "self_curate.baselines.autoselection.controller", "self_curate.baselines.autoselection.broker_entry",
                        "self_curate.baselines.autoselection.sae", "self_curate.baselines.autoselection.llm_budget"],
            "entries": ["run-autoselection --engine upstream", "api-preflight", "broker module build_evaluator"],
        },
    }
    out = {}
    for method, spec in checks.items():
        missing_mods = _import_check(spec["modules"])
        missing_files = []
        for entry in spec["entries"]:
            if entry.startswith("scripts/") or entry.endswith(".py"):
                p = Path(__file__).resolve().parents[4] / entry
                if not p.is_file():
                    missing_files.append(entry)
        out[method] = {
            "implemented": not missing_mods and not missing_files,
            "modules": spec["modules"],
            "entries": spec["entries"],
            "missing_modules": missing_mods,
            "missing_entry_files": missing_files,
            "code_gap": bool(missing_mods or missing_files),
        }
    return out


def _method_site_check(method, config, dataset_name, model, assets, template_methods):
    """Return method-specific site/asset blockers, separate from code gaps."""
    blockers = []
    selection_assets = config.get("selection_assets") or {}
    method_assets = {}
    for key in (method, f"{method}:{dataset_name}:{model}"):
        if isinstance(selection_assets.get(key), dict):
            method_assets.update(selection_assets[key])
    method_cfg = dict(template_methods.get(method) or {})
    method_cfg.update(method_assets)
    assets = assets or {}
    details = {}

    def missing(code, field, path=None):
        blockers.append({"category": "site_asset_missing", "code": code, "field": field,
                         "path": str(path) if path is not None else None})

    if method == "length":
        length_asset = (assets.get("length_assets") or {}).get(model) or method_assets.get("length_asset")
        if not length_asset:
            missing("length_asset_missing", "length_asset")
        else:
            ok = _file(length_asset)
            details["length_asset"] = ok
            if not ok["ok"]:
                missing("length_asset_file_missing", "length_asset", length_asset)
            else:
                try:
                    from self_curate.baselines.length_identity import load_length_asset
                    from self_curate.baselines.data import PoolView
                    # Pool validation is performed by the formal plan when pool exists;
                    # here only basic file/hash/identity shape is checked.
                    body = read(length_asset)
                    if body.get("synthetic") and not config.get("synthetic"):
                        missing("length_asset_synthetic_in_formal", "length_asset", length_asset)
                    details["length_asset_identity"] = {
                        "model_key": (body.get("identity") or {}).get("model_key") or body.get("model_key"),
                        "sha256": sha(length_asset),
                    }
                except Exception as exc:
                    missing("length_asset_invalid:" + type(exc).__name__, "length_asset", length_asset)
        details["target_tokenizer_required"] = "target model native tokenizer/template hash bound in asset"
    elif method == "superfiltering":
        scorer = dict(method_cfg.get("scorer") or {})
        fixture_scorer = assets.get("superfiltering_scorer")
        if isinstance(fixture_scorer, dict):
            scorer = {**scorer, **{k: v for k, v in fixture_scorer.items() if v is not None}}
        model_path = scorer.get("model_path")
        if not model_path:
            missing("superfiltering_gpt2_proxy_path_missing", "scorer.model_path")
        else:
            ok = _file(model_path, kind="dir")
            details["scorer_model_path"] = ok
            if not ok["ok"]:
                missing("superfiltering_gpt2_proxy_dir_missing", "scorer.model_path", model_path)
        if not scorer.get("revision") or len(str(scorer.get("revision"))) != 40:
            missing("superfiltering_scorer_revision_not_locked", "scorer.revision")
        if scorer.get("max_length") is None or scorer.get("over_length_policy") != "reject":
            missing("superfiltering_overlength_policy_not_reject", "scorer")
        if scorer.get("kind") == "synthetic" and not config.get("synthetic"):
            missing("superfiltering_synthetic_scorer_in_formal", "scorer")
    elif method in ("less", "nice"):
        shared = assets.get("shared_warmup") or {}
        warmup = assets.get("warmup_checkpoints") or shared.get("warmup_checkpoints")
        if not warmup:
            missing(method + "_warmup_checkpoints_missing", "warmup_checkpoints")
        else:
            details["warmup"] = warmup
        if not assets.get("warmup_optimizer_state"):
            missing(method + "_warmup_optimizer_state_missing", "warmup_optimizer_state")
        if not (assets.get("gradient_features") or assets.get("features_manifest")):
            missing(method + "_gradient_features_missing", "gradient_features")
        if not assets.get("dev_file") and not (config.get("dataset_registry", {}).get(dataset_name) or {}).get("dev"):
            missing(method + "_dev_split_file_missing", "dev_file")
        if method == "nice":
            if not assets.get("reward_executor"):
                missing("nice_reward_executor_or_checker_missing", "reward_executor")
            if not assets.get("reward_tasks"):
                missing("nice_train_heldout_reward_tasks_missing", "reward_tasks")
            if not (assets.get("sign_check_receipt") or assets.get("sign_check")):
                missing("nice_sign_check_receipt_missing", "sign_check_receipt")
            details["rollouts"] = method_cfg.get("rollouts") or (config.get("ablation") or {}).get("nice_rollouts")
            details["optimizer_step_forbidden"] = "NICE scoring is differentiation only; adapter/sign_check expose no optimizer.step"
            details["target_gradient_separate_from_less"] = True
        else:
            if not assets.get("dev_tasks"):
                missing("less_dev_tasks_missing", "dev_tasks")
        details["shared_less_nice_once"] = "same warmup cache identity shared only when model/pool/tokenizer/mask/optimization identity match"
    elif method == "gip_sc":
        encoder = dict(method_cfg.get("encoder") or {})
        if isinstance(assets.get("gip_encoder"), dict):
            encoder.update(assets["gip_encoder"])
        details["encoder"] = encoder
        for field in ("revision", "weights_sha256", "tokenizer_sha256", "config_sha256", "tree_sha256"):
            val = encoder.get(field)
            if not val:
                missing("gip_encoder_" + field + "_missing", "encoder." + field)
            elif field == "revision" and len(str(val)) != 40:
                missing("gip_encoder_revision_not_commit", "encoder.revision")
        enc_path = encoder.get("model_path") or encoder.get("path")
        if not enc_path:
            missing("gip_encoder_path_missing", "encoder.model_path")
        else:
            ok = _file(enc_path, kind="dir")
            details["encoder_path"] = ok
            if not ok["ok"]:
                missing("gip_encoder_dir_missing", "encoder.model_path", enc_path)
            else:
                weight = Path(enc_path) / "model.safetensors"
                if not weight.is_file():
                    missing("gip_encoder_weights_file_missing", "encoder.model_path", str(weight))
                lock = Path(enc_path) / "encoder-lock.json"
                if not lock.is_file():
                    missing("gip_encoder_lock_missing", "encoder.model_path", str(lock))
        vector = assets.get("gip_vector_manifest") or method_assets.get("vector_manifest")
        if not vector:
            missing("gip_vector_manifest_missing", "vector_manifest")
        else:
            p = Path(str(vector))
            if not (p.is_file() or (p.is_dir() and (p / "manifest.json").is_file())):
                missing("gip_vector_manifest_file_missing", "vector_manifest", vector)
            else:
                details["vector_manifest"] = str(p)
        target_assets = ((config.get("target_assets") or {}).get(model) or {})
        for key in ("model_path", "tokenizer_path"):
            val = target_assets.get(key)
            if not val:
                missing("gip_target_" + key + "_missing", "target_assets." + key)
            else:
                if key == "tokenizer_path" and Path(str(val)).is_dir():
                    ok = {"ok": True, "kind": "dir", "path": str(Path(str(val)).resolve())}
                else:
                    ok = _file(val, kind="dir" if key == "model_path" else "file")
                details["target_" + key] = ok
                if not ok["ok"]:
                    missing("gip_target_" + key + "_file_missing", "target_assets." + key, val)
    elif method == "uds":
        details["protocol"] = "online UDS; no static subset asset required"
        rate = method_cfg.get("selection_rate")
        details["selection_rate"] = str(rate) if rate is not None else None
        details["trainer_hook"] = "training.ordinary UDSTrainer + global selected-count budget + per-rank queue checkpoint"
        if not method_cfg.get("global_selected_count_gate") and not config.get("synthetic"):
            # Formal plan overrides to explicit 10% gate; config-only check still flags if absent.
            details["formal_plan_gate_expected"] = "formal plan injects global_selected_count_gate=true, K=floor(N*0.1)"
        details["tail_policy"] = "retain short tail; inert sentinel zero-loss; no extra research sample; budget/K per pass"
    elif method == "autoselection_k":
        ext = (config.get("external_services") or {}).get("autoselection_k") or {}
        api = ext.get("api_policy_ref") or ext.get("api_service_profile")
        details["api_policy_ref"] = api
        details["provider"] = ext.get("provider")
        details["model_id"] = ext.get("model_id") or (ext.get("historical_candidate") or {}).get("model_id")
        approved = ext.get("approved_for_call") is True
        details["approved_for_call"] = approved
        if not approved:
            blockers.append({"category": "approval_pending", "code": "controller_api_usage_not_approved",
                             "field": "external_services.autoselection_k.approved_for_call"})
        # Verify API service profile negative/positive state from policy file if configured.
        policy_file = config.get("api_policy") or {}
        pol_path = Path(policy_file.get("path") or "configs/ordinary/api_services.json")
        if not pol_path.is_absolute():
            pol_path = Path(__file__).resolve().parents[4] / pol_path
        details["api_policy_file_exists"] = pol_path.is_file()
        if not pol_path.is_file():
            blockers.append({"category": "config_invalid", "code": "api_policy_file_missing",
                             "field": "api_policy.path"})
        features = assets.get("autoselection_features_manifest") or method_assets.get("features_manifest")
        if not features or not Path(str(features)).is_file():
            missing("autoselection_feature_manifest_missing", "features_manifest", features)
        broker = assets.get("broker_module") or method_cfg.get("broker_module") or "self_curate.baselines.autoselection.broker_entry"
        if _import_check([broker]) or not callable(getattr(importlib.import_module(broker), "build_evaluator", None)):
            missing("autoselection_broker_or_dev_evaluator_missing", "broker_module", broker)
        if not assets.get("dev_evaluator") and not assets.get("ordinary_config"):
            missing("autoselection_dev_evaluator_missing", "dev_evaluator")
        capability = assets.get("controller_api_verified")
        if not (isinstance(capability, dict) and capability.get("receipt") and Path(str(capability["receipt"])).is_file()):
            blockers.append({"category": "approval_pending", "code": "controller_capability_receipt_missing",
                             "field": "controller_api_verified"})
        sae = assets.get("sae_if_required")
        if sae is False:
            details["sae_mode"] = "explicit_reduced_no_sae_labeled"
        elif isinstance(sae, dict) and sae.get("receipt") and Path(str(sae["receipt"])).is_file():
            details["sae_mode"] = "full_sae_receipt_present"
        else:
            missing("sae_mona_asset_unresolved_no_cross_model_substitution", "sae_if_required")
        details["budget_ledger"] = "shared ApiBudget ledger persists unknown fees/429/calls across resume"
        details["loopback_only_this_round"] = True
    return blockers, details


def run_launch_check(config_path, *, plan_path=None, assets=None, bindings_path=None,
                     runtime_path=None, project_root=None, config_cls=None):
    """Generate a structured launch-check report without launching anything."""
    root = Path(project_root or Path(__file__).resolve().parents[4])
    config_path = Path(config_path)
    config = read(config_path)
    if config_cls is not None:
        config_cls(config, source=str(config_path))
    else:
        from self_curate.experiments.ordinary import exp002_formal as F
        F.validate_config(config, source=str(config_path))
    template_path = root / ((config.get("references") or {}).get("baseline_template", "configs/baselines/exp-baselines.json"))
    template = read(template_path) if template_path.is_file() else {}
    template_methods = template.get("methods") or {}
    if assets is None:
        assets = dict(config.get("selection_assets") or {})
    assets = dict(assets or {})
    code = _code_checks()
    deps = _dep_versions()
    dependencies = {}
    required_deps = {
        "common": ["numpy", "torch", "transformers", "datasets", "accelerate"],
        "superfiltering": ["torch", "transformers"],
        "less": ["torch", "transformers", "peft"],
        "nice": ["torch", "transformers", "peft"],
        "gip_sc": ["torch", "transformers", "numpy"],
        "uds": ["numpy", "torch"],
        "autoselection_k": ["numpy", "openai"],
        "length": ["tokenizers"],
    }
    for method, names in required_deps.items():
        missing_deps = [n for n in names if deps.get(n) is None]
        dependencies[method] = {"required": names, "missing": missing_deps,
                                "versions": {n: deps.get(n) for n in names}}
    bindings = None
    if bindings_path:
        bp = Path(bindings_path)
        if not bp.is_file():
            bindings = {"ok": False, "reason": "bindings_file_missing", "path": str(bp)}
        else:
            body = read(bp)
            models = body.get("models") or {}
            model_info = {}
            for name, meta in models.items():
                model_info[name] = {
                    "path": meta.get("path"),
                    "path_exists": bool(meta.get("path") and Path(str(meta["path"])).exists()),
                    "model_hash_present": bool(meta.get("model_hash")),
                    "loader": meta.get("loader"),
                }
            bindings = {
                "ok": True, "path": str(bp), "sha256": sha(bp),
                "models": model_info,
                "storage": body.get("storage"),
                "storage_exists": bool(body.get("storage") and Path(str(body["storage"])).exists()),
                "asset_seal_declared": bool(body.get("asset_seal_hash") and body.get("asset_seal_file")),
                "server_smoke_passed": bool(body.get("server_smoke_passed")),
                "grader_image_pinned": bool(body.get("grader_image")),
                "benchmarks_declared": sorted((body.get("benchmarks") or {}).keys()),
            }
    runtime = None
    if runtime_path:
        rp = Path(runtime_path)
        if not rp.is_file():
            runtime = {"ok": False, "reason": "runtime_file_missing", "path": str(rp)}
        else:
            rb = read(rp)
            gpus = ((rb.get("hardware") or {}).get("gpu_uuids") or [])
            world = ((rb.get("training") or {}).get("world_size") or
                     (rb.get("hardware") or {}).get("world_size"))
            runtime = {
                "ok": True, "path": str(rp), "sha256": sha(rp),
                "gpu_uuid_count": len(gpus), "unique_gpu_uuids": len(set(gpus)) == len(gpus),
                "world_size": world,
                "global_batch_size": (rb.get("training") or {}).get("global_batch_size"),
                "has_evaluation": isinstance(rb.get("evaluation"), dict),
            }
    # Per-combination table
    models = list(config.get("models") or [])
    dataset_names = []
    for item in config.get("datasets") or []:
        dataset_names.append(item.get("name") if isinstance(item, dict) else item)
    if not dataset_names:
        dataset_names = list((config.get("dataset_registry") or {}).keys())
    plan = None
    plan_jobs = {}
    if plan_path:
        from self_curate.experiments.ordinary import exp002_formal as F
        plan = F.load_plan(plan_path)
        for job in plan.get("jobs") or []:
            plan_jobs[(job.get("model"), job.get("dataset"), job.get("method"))] = job
    combinations = []
    for dataset_name in dataset_names:
        registry = (config.get("dataset_registry") or {}).get(dataset_name) or {}
        entry_epochs = registry.get("epochs", config.get("subset_epochs"))
        pool = registry.get("pool")
        pool_info = _file(pool, kind="dir") if pool else {"ok": False, "reason": "pool_not_configured", "path": None}
        if pool_info["ok"]:
            pool_info["manifest_exists"] = (Path(str(pool)) / "manifest.json").is_file()
        for model in models:
            meta = (config.get("model_registry") or {}).get(model) or {}
            meta_ok = all(bool(meta.get(k)) for k in ("hf", "revision", "family", "tool_parser")) and len(str(meta.get("revision", ""))) == 40
            for method in METHODS:
                if method not in (config.get("baseline_methods") or []):
                    continue
                method_blockers = []
                job = plan_jobs.get((model, dataset_name, method)) or plan_jobs.get((model, dataset_name, method.upper()))
                job_status = job.get("status") if job else "not_in_frozen_plan"
                job_blockers = list((job or {}).get("blockers") or [])
                # Common blockers
                if not meta_ok:
                    method_blockers.append({"category": "config_invalid", "code": "model_metadata_incomplete_or_revision_not_pinned",
                                            "field": "model_registry." + model})
                if not pool_info["ok"] or not pool_info.get("manifest_exists"):
                    method_blockers.append({"category": "site_asset_missing", "code": "legal_pool_or_manifest_missing",
                                            "field": "dataset_registry.%s.pool" % dataset_name,
                                            "path": pool_info.get("path")})
                if not entry_epochs:
                    method_blockers.append({"category": "config_invalid", "code": "dataset_epochs_missing",
                                            "field": "dataset_registry.%s.epochs" % dataset_name})
                # Job blockers exact categories from formal plan
                for b in job_blockers:
                    if b.startswith(("formal_site_bundle", "scoring_adam", "shared_warmup", "candidate_train_dev_gradient",
                                     "nice_reward", "warmup_optimizer", "gpt2_proxy", "superfiltering_",
                                     "modernbert_", "gip_", "sae_", "claude_", "length_asset_", "autoselection_",
                                     "controller_", "broker_", "sae_mona", "dev_evaluator")):
                        method_blockers.append({"category": "site_asset_missing", "code": b})
                    elif b.startswith(("controller_api_usage", "api_", "controller_service_capability")):
                        method_blockers.append({"category": "approval_pending", "code": b})
                    elif b in ("unknown_method", "label_contract_blocked"):
                        method_blockers.append({"category": "config_invalid", "code": b})
                    else:
                        method_blockers.append({"category": "formal_plan_blocker", "code": b})
                site_blockers, details = _method_site_check(method, config, dataset_name, model, assets, template_methods)
                method_blockers.extend(site_blockers)
                # dedupe blockers
                seen = set(); deduped = []
                for b in method_blockers:
                    key = (b.get("category"), b.get("code"), b.get("field"))
                    if key in seen:
                        continue
                    seen.add(key); deduped.append(b)
                method_blockers = deduped
                dep = dependencies.get(method, {"missing": []})
                if dep.get("missing"):
                    method_blockers.append({"category": "dependency_missing", "code": "python_dependencies_missing",
                                            "field": ",".join(dep["missing"])})
                if code[method]["code_gap"]:
                    method_blockers.append({"category": "code_gap", "code": "method_code_path_incomplete",
                                            "detail": code[method]["missing_modules"] or code[method]["missing_entry_files"]})
                # Common runtime/bindings blockers
                if bindings_path and bindings is not None:
                    if not bindings.get("ok"):
                        method_blockers.append({"category": "runtime_missing", "code": "bindings_file_missing"})
                    else:
                        minfo = (bindings.get("models") or {}).get(model) or {}
                        if not minfo.get("path_exists") or not minfo.get("model_hash_present"):
                            method_blockers.append({"category": "site_asset_missing", "code": "bound_model_weights_missing_or_hash_absent",
                                                    "field": "bindings.models." + model})
                        if not bindings.get("server_smoke_passed"):
                            method_blockers.append({"category": "approval_pending", "code": "server_smoke_receipt_not_passed",
                                                    "field": "bindings.server_smoke_passed"})
                        if not bindings.get("asset_seal_declared"):
                            method_blockers.append({"category": "config_invalid", "code": "asset_seal_not_declared"})
                if runtime_path and runtime is not None:
                    if not runtime.get("ok"):
                        method_blockers.append({"category": "runtime_missing", "code": "runtime_file_missing"})
                    else:
                        if runtime.get("global_batch_size") not in (32, None):
                            method_blockers.append({"category": "config_invalid", "code": "runtime_global_batch_not_32"})
                        if runtime.get("world_size") not in (4, 8, None):
                            method_blockers.append({"category": "config_invalid", "code": "runtime_world_size_unsupported"})
                        if runtime.get("world_size") and runtime.get("gpu_uuid_count") not in (None, runtime.get("world_size")):
                            method_blockers.append({"category": "runtime_missing", "code": "runtime_gpu_uuid_count_mismatch"})
                categories = sorted({b.get("category") for b in method_blockers})
                status = "prepared" if not method_blockers else (
                    "blocked_site_pending" if set(categories) <= {"site_asset_missing", "approval_pending", "runtime_missing", "formal_plan_blocker"}
                    else "blocked_prelaunch_error")
                combinations.append({
                    "model": model, "dataset": dataset_name, "method": method,
                    "epochs": entry_epochs,
                    "global_batch_size": 32,
                    "status": status,
                    "frozen_plan_job_id": (job or {}).get("job_id"),
                    "frozen_plan_status": job_status,
                    "blocked_categories": categories,
                    "blockers": method_blockers,
                    "code_status": "implemented" if code[method]["implemented"] else "code_gap",
                    "method_details": details,
                })
    # Code-gap / config-level summary
    path_spaces = sorted({str(b.get("path")) for row in combinations for b in row["blockers"]
                          if b.get("path") and " " in str(b.get("path"))})
    report = {
        "schema": SCHEMA,
        "config_path": str(config_path.resolve()),
        "config_sha256": sha(config_path),
        "config_hash": digest(config),
        "plan_path": str(Path(plan_path).resolve()) if plan_path else None,
        "plan_hash": (plan or {}).get("plan_hash"),
        "synthetic_config": bool(config.get("synthetic")),
        "approved_config": bool(config.get("approved")),
        "runtime": runtime,
        "bindings": bindings,
        "dependencies": dependencies,
        "dependency_versions": deps,
        "method_code": code,
        "method_combinations": combinations,
        "counts": {
            method: {
                "prepared": sum(1 for r in combinations if r["method"] == method and r["status"] == "prepared"),
                "blocked_site_pending": sum(1 for r in combinations if r["method"] == method and r["status"] == "blocked_site_pending"),
                "blocked_prelaunch_error": sum(1 for r in combinations if r["method"] == method and r["status"] == "blocked_prelaunch_error"),
            } for method in METHODS
        },
        "config_errors": [r for r in combinations if "config_invalid" in r["blocked_categories"]][:50],
        "code_gaps": [m for m in METHODS if code[m]["code_gap"]],
        "path_with_spaces": {
            "paths_sample": path_spaces[:20], "count": len(path_spaces),
            "policy": "subprocess/container argv lists only, no shell string concatenation; covered by synthetic path-with-spaces check"
        },
        "api_policy": {
            "paid_calls_executed": False,
            "loopback_only": True,
            "note": "AutoSelection external API remains unapproved unless explicit site approval receipt is present; no provider switch/paid call by this command"
        },
        "site_gate_policy": "Only code_gap/config_invalid/dependency_missing/path_problem are prelaunch code/config errors; site_asset_missing/approval_pending/runtime_missing are site gates and do not hide whether other methods are runnable.",
        "no_execution_performed": True,
    }
    report["report_sha256"] = digest(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="baseline-launch-check")
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan")
    parser.add_argument("--assets-json")
    parser.add_argument("--bindings")
    parser.add_argument("--runtime")
    parser.add_argument("--out")
    parser.add_argument("--strict-code", action="store_true",
                        help="exit nonzero if any code_gap/config_invalid/dependency_missing exists")
    args = parser.parse_args(argv)
    assets = read(args.assets_json) if args.assets_json else None
    report = run_launch_check(args.config, plan_path=args.plan, assets=assets,
                              bindings_path=args.bindings, runtime_path=args.runtime)
    if args.out:
        write(Path(args.out), report)
    print(json.dumps({"report_sha256": report["report_sha256"], "counts": report["counts"],
                      "code_gaps": report["code_gaps"],
                      "config_error_combinations": len(report["config_errors"])}, ensure_ascii=False))
    if args.strict_code:
        has_error = bool(report["code_gaps"] or report["config_errors"] or
                         any(r["blocked_categories"] and
                             set(r["blocked_categories"]) - {"site_asset_missing", "approval_pending", "runtime_missing", "formal_plan_blocker"}
                             for r in report["method_combinations"]))
        return 1 if has_error else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
