"""Unified final GIP+SC training gate for serial/parallel workers and trainers.

The frozen ordinary plan identifies GIP jobs by the plan's method/job record,
not by fields a mutable job may delete.  Independent expectations are rebuilt
from the frozen plan, control-side selection receipt/binding, actual target
pool, actual target tokenizer/model assets and the materialized ordered data.
"""
from __future__ import annotations

from pathlib import Path

from ..common import canonical_json, digest, read_json, sha256_file
from ..data import PoolView
from ..errors import BaselineError, Codes
from ..selection_artifact import job_declares_gip, verify_selection_job_fields
from .consumer import (ANCHOR_SCHEMA, build_training_anchor,
                       verify_target_training_job)
from .binding import verify_binding


def plan_context_for(plan, planned_job):
    config = plan.get("config") or {}
    model = str(planned_job.get("model"))
    target_spec = (plan.get("gip_targets") or {}).get(model)
    return {
        "schema": "gip-sc-plan-anchor-context-v1",
        "plan_config_hash": digest(config),
        "target_spec": target_spec,
        "target_spec_hash": digest(target_spec) if target_spec is not None else None,
        "job_id": planned_job.get("job_id"),
        "method": "gip_sc",
        "plan_synthetic": bool(plan.get("synthetic")),
    }


def trainer_context_for(config, *, model, model_path, tokenizer_path, training,
                        formal, synthetic, base_job=None):
    return {
        "schema": "gip-sc-trainer-contract-v1",
        "config_hash": digest(config),
        "model": str(model),
        "model_path": model_path,
        "tokenizer_path": tokenizer_path,
        "training_digest": digest(training),
        "synthetic": bool(synthetic),
        "formal": bool(formal),
    }


def _verify_plan_hash(plan):
    if not isinstance(plan, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Frozen training plan must be an object")
    if "plan_hash" in plan:
        body = {k: v for k, v in plan.items() if k != "plan_hash"}
        if plan.get("plan_hash") != digest(body):
            raise BaselineError(Codes.INTEGRITY, "Frozen training plan hash changed")


def _find_plan_job(plan, job):
    job_id = job.get("job_id")
    matches = [item for item in (plan.get("jobs") or [])
               if isinstance(item, dict) and item.get("job_id") == job_id]
    if len(matches) != 1:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Frozen plan does not identify exactly one training job",
                            job_id=job_id, matching=len(matches))
    return matches[0]


def _plan_job_is_gip(plan, planned_job, job):
    if isinstance(planned_job, dict):
        if planned_job.get("method") == "gip_sc":
            return True
        if job_declares_gip(planned_job):
            return True
        # Only a plan job whose method was deleted/changed can still be
        # identified by the plan-level GIP job record; ordinary/initial jobs
        # in the same GIP plan remain ordinary.
        job_id = planned_job.get("job_id")
        gip_jobs = plan.get("gip_jobs") if isinstance(plan, dict) else None
        if isinstance(gip_jobs, dict) and job_id in gip_jobs:
            return True
        if job_declares_gip(job or {}) and job_id == (job or {}).get("job_id"):
            return True
        return False
    if job_declares_gip(job or {}):
        return True
    gip_jobs = plan.get("gip_jobs") if isinstance(plan, dict) else None
    if isinstance(gip_jobs, dict) and isinstance(job, dict) and job.get("job_id") in gip_jobs:
        return True
    return False


def _load_plan_pool(plan, planned_job, job):
    domain = str(planned_job.get("domain") or job.get("domain"))
    pools = plan.get("pools") if isinstance(plan, dict) else None
    pool_path = None
    if isinstance(pools, dict):
        pool_path = pools.get(domain)
    if not pool_path:
        pool_path = planned_job.get("target_pool_path") or job.get("target_pool_path")
    if not pool_path:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Frozen plan has no target pool path for GIP job", domain=domain)
    return PoolView.load(Path(pool_path))


def _check_backend_assets(backend, planned_job, verification, model_path, model):
    if backend is None:
        return
    expected_path = str(Path(model_path).resolve()) if model_path else None
    candidates = []
    if hasattr(backend, "bindings") and isinstance(getattr(backend, "bindings"), dict):
        models = backend.bindings.get("models")
        if isinstance(models, dict) and isinstance(models.get(model), dict):
            candidates.append(models[model])
    if hasattr(backend, "target_assets") and isinstance(getattr(backend, "target_assets"), dict):
        value = backend.target_assets.get(model)
        if isinstance(value, dict):
            candidates.append(value)
        elif isinstance(value, (str, Path)):
            candidates.append({"path": str(value)})
    for entry in candidates:
        actual_path = entry.get("path") or entry.get("model_path") or entry.get("base_path")
        if actual_path:
            if expected_path is None or str(Path(actual_path).resolve()) != expected_path:
                raise BaselineError(Codes.STALE_CACHE,
                                    "Site backend target model asset differs from frozen plan",
                                    expected=expected_path,
                                    actual=str(Path(actual_path).resolve()))
            config = Path(actual_path) / "config.json"
            if config.is_file() and verification.get("model_asset", {}).get("config_sha256"):
                if sha256_file(config) != verification["model_asset"]["config_sha256"]:
                    raise BaselineError(Codes.STALE_CACHE,
                                        "Site backend model config changed after verification")
        declared_hash = entry.get("model_hash") or entry.get("identity")
        bound_hash = verification.get("model_asset", {}).get("model_hash")
        if declared_hash and bound_hash and str(declared_hash) != str(bound_hash):
            raise BaselineError(Codes.STALE_CACHE,
                                "Site backend target model identity differs from verification",
                                expected=bound_hash, actual=declared_hash)
    if hasattr(backend, "model_hash_by_model") and isinstance(getattr(backend, "model_hash_by_model"), dict):
        declared = backend.model_hash_by_model.get(model)
        bound = verification.get("model_asset", {}).get("model_hash")
        if declared and bound and str(declared) != str(bound):
            raise BaselineError(Codes.STALE_CACHE,
                                "Site backend model hash map differs from verification")


def _check_training_config(plan, planned_job, branch_config, expected_formal):
    from ...training.supervision import training_config
    config = plan.get("config") or {}
    plan_training = config.get("training") or {}
    job_training = planned_job.get("training") or {}
    if not isinstance(job_training, dict):
        raise BaselineError(Codes.INTEGRITY, "Plan GIP job lacks normalized training block")
    max_length = job_training.get("max_length")
    policy = job_training.get("supervision_policy")
    if max_length is None or policy is None:
        raise BaselineError(Codes.INTEGRITY,
                            "Plan GIP job lacks explicit max_length/supervision_policy")
    if plan_training.get("max_length") is not None and int(plan_training["max_length"]) != int(max_length):
        raise BaselineError(Codes.STALE_CACHE,
                            "GIP job max_length differs from frozen plan config",
                            job=max_length, plan=plan_training.get("max_length"))
    plan_policy = training_config({"supervision_policy": plan_training.get("supervision_policy")
                                   or policy})["supervision_policy"]
    if plan_training.get("supervision_policy") is not None and plan_policy != policy:
        raise BaselineError(Codes.STALE_CACHE,
                            "GIP job supervision policy differs from frozen plan config",
                            job=policy, plan=plan_policy)
    if branch_config is not None:
        try:
            resolved = training_config(branch_config.get("training") or {})
        except ValueError as exc:
            raise BaselineError(Codes.INVALID_CONFIG, str(exc)) from exc
        if int(resolved.get("max_length")) != int(max_length):
            raise BaselineError(Codes.STALE_CACHE,
                                "Actual trainer max_length differs from verified job",
                                trainer=resolved.get("max_length"), job=max_length)
        if resolved.get("supervision_policy") != policy:
            raise BaselineError(Codes.STALE_CACHE,
                                "Actual trainer supervision policy differs from verified job",
                                trainer=resolved.get("supervision_policy"), job=policy)
    if bool(expected_formal) and policy != training_config({"supervision_policy": policy})["supervision_policy"]:
        raise BaselineError(Codes.INVALID_CONFIG, "Invalid supervision policy")


def _check_job_identity(job, planned_job, *, require_runtime_equal=False):
    if not isinstance(job, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Training job must be an object")
    if not isinstance(planned_job, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC training requires a matching frozen plan job")
    if require_runtime_equal:
        if canonical_json(job) != canonical_json(planned_job):
            raise BaselineError(Codes.INTEGRITY,
                                "Runtime training job differs from the frozen plan job")
    for field in ("job_id", "method", "model", "domain", "ids", "count", "data",
                  "data_sha256", "selection_artifact", "selection_identity",
                  "selection_binding", "target_model_verification",
                  "gip_training_anchor", "target_model", "training", "synthetic",
                  "formal", "model_path", "tokenizer_path", "target_pool_path"):
        if field not in job:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training job is missing a required field",
                                field=field)
        if field in planned_job and canonical_json(job.get(field)) != canonical_json(planned_job.get(field)):
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training job field differs from the frozen plan",
                                field=field)


def verify_gip_training_job(job, *, plan=None, planned_job=None, branch_config=None,
                            backend=None, require_plan_anchor=True):
    """Final plan-anchored gate executed before trainer/reuse/retired receipt."""
    if plan is not None:
        _verify_plan_hash(plan)
        if planned_job is None:
            planned_job = _find_plan_job(plan, job)
        if not _plan_job_is_gip(plan, planned_job, job):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Plan job is not a GIP+SC job; refusing GIP gate branch")
        gip_marker = (plan.get("gip_jobs") or {}).get(planned_job.get("job_id"))
        if not isinstance(gip_marker, dict):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen plan lacks the GIP job anchor record",
                                job_id=planned_job.get("job_id"))
        # Require explicit fields on both copies; deleting method/artifact/binding
        # cannot fall through to an ordinary artifact-free branch.
        for field in ("job_id", "method", "model", "domain", "ids", "count", "data",
                      "data_sha256", "selection_artifact", "selection_identity",
                      "selection_binding", "target_model_verification",
                      "gip_training_anchor", "target_model", "training", "synthetic",
                      "formal", "model_path", "tokenizer_path", "target_pool_path"):
            if field not in job or field not in planned_job:
                raise BaselineError(Codes.INTEGRITY,
                                    "GIP+SC plan/runtime job is missing a required field",
                                    field=field)
        if (job.get("method") != "gip_sc" or planned_job.get("method") != "gip_sc"
                or gip_marker.get("method") != "gip_sc"):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Plan method/record is not GIP+SC",
                                job_method=job.get("method"),
                                plan_method=planned_job.get("method"),
                                method_record=gip_marker.get("method"))
        _check_job_identity(job, planned_job, require_runtime_equal=True)
        synthetic = (
            bool(plan.get("synthetic")) if "synthetic" in plan else None
        )
        if synthetic is None:
            raise BaselineError(Codes.INTEGRITY, "Frozen plan lacks explicit synthetic marker")
        expected_formal = bool(plan.get("formal", not synthetic))
        if expected_formal and synthetic:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Formal training plan cannot consume synthetic selections")
        if bool(job.get("synthetic")) != synthetic or bool(planned_job.get("synthetic")) != synthetic:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP job synthetic marker differs from frozen plan",
                                plan=synthetic, job=job.get("synthetic"),
                                planned=planned_job.get("synthetic"))
        if bool(job.get("formal")) != expected_formal or bool(planned_job.get("formal")) != expected_formal:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP job formal marker differs from frozen plan",
                                plan=expected_formal, job=job.get("formal"),
                                planned=planned_job.get("formal"))
        if bool(gip_marker.get("synthetic")) != synthetic or bool(gip_marker.get("formal")) != expected_formal:
            raise BaselineError(Codes.INTEGRITY,
                                "Plan GIP marker synthetic/formal differs from plan")
        _check_training_config(plan, planned_job, branch_config, expected_formal)

        target_spec = (plan.get("gip_targets") or {}).get(str(planned_job.get("model")))
        if not isinstance(target_spec, dict):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen plan lacks target model assets for GIP job",
                                model=planned_job.get("model"))
        expected_model_path = target_spec.get("model_path")
        expected_tokenizer_path = target_spec.get("tokenizer_path") or expected_model_path
        if not expected_model_path or not expected_tokenizer_path:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen plan target assets are incomplete")
        if str(Path(planned_job["model_path"]).resolve()) != str(Path(expected_model_path).resolve()):
            raise BaselineError(Codes.STALE_CACHE,
                                "Plan job model_path differs from frozen target assets")
        if str(Path(planned_job["tokenizer_path"]).resolve()) != str(Path(expected_tokenizer_path).resolve()):
            raise BaselineError(Codes.STALE_CACHE,
                                "Plan job tokenizer_path differs from frozen target assets")
        if job.get("target_model") != job.get("model") or planned_job.get("target_model") != planned_job.get("model"):
            raise BaselineError(Codes.INTEGRITY, "Target model alias differs from model")

        expected_binding = planned_job.get("selection_binding")
        if not isinstance(expected_binding, dict):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen plan GIP job lacks selection binding")
        verify_binding(expected_binding, formal=expected_formal)
        if expected_binding.get("binding_hash") != gip_marker.get("selection_binding_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "Plan job binding differs from plan-level GIP marker")
        expected_identity = planned_job.get("selection_identity")
        if not isinstance(expected_identity, dict):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen plan GIP job lacks selection identity")
        if expected_identity.get("identity_hash") != gip_marker.get("selection_identity_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "Plan job identity differs from plan-level GIP marker")
        pool = _load_plan_pool(plan, planned_job, job)
        receipt_path = planned_job.get("selection_receipt_path")
        if not receipt_path:
            receipt_path = str((Path(planned_job["selection_artifact"]).resolve().parent
                                / "selection_receipt.json"))
        if not Path(receipt_path).is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Frozen GIP job selection receipt is missing",
                                path=str(receipt_path))
        anchor = planned_job.get("gip_training_anchor")
        if not isinstance(anchor, dict) or anchor.get("schema") != ANCHOR_SCHEMA:
            raise BaselineError(Codes.INTEGRITY, "Plan GIP job lacks its training anchor")
        if anchor.get("anchor_hash") != digest({k: v for k, v in anchor.items() if k != "anchor_hash"}):
            raise BaselineError(Codes.INTEGRITY, "Plan GIP training anchor hash changed")
        if anchor.get("anchor_hash") != gip_marker.get("anchor_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "Plan GIP training anchor differs from plan-level marker")
        if anchor.get("verification_hash") != gip_marker.get("verification_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "Plan GIP verification hash differs from plan-level marker")
        if anchor.get("receipt_hash") and anchor.get("receipt_hash") != planned_job.get("control_receipt_hash"):
            raise BaselineError(Codes.INTEGRITY, "Plan GIP receipt hash mismatch")
        training = planned_job.get("training") or {}
        verified_job = verify_target_training_job(
            job,
            artifact_path=job["selection_artifact"],
            pool=pool,
            target_model=str(planned_job["model"]),
            tokenizer_path=expected_tokenizer_path,
            max_length=int(training["max_length"]),
            supervision_policy=training["supervision_policy"],
            expected_binding=expected_binding,
            expected_identity=expected_identity,
            trusted_receipt=receipt_path,
            formal=expected_formal,
            model_path=expected_model_path,
            target_pool_path=str(pool.root.resolve()),
            plan_context=plan_context_for(plan, planned_job),
            require_data=True,
        )
        verification = verified_job["target_model_verification"]
        if verification.get("verification_hash") != gip_marker.get("verification_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "Recomputed GIP verification differs from plan marker")
        if verification.get("synthetic") is not synthetic or bool(verification.get("formal")) != expected_formal:
            raise BaselineError(Codes.INTEGRITY,
                                "Recomputed GIP verification synthetic/formal differs from plan")
        if verified_job.get("gip_training_anchor") != anchor:
            raise BaselineError(Codes.INTEGRITY,
                                "Recomputed GIP training anchor differs from frozen plan")
        if verified_job.get("verification_hash") != gip_marker.get("verification_hash"):
            raise BaselineError(Codes.INTEGRITY, "Verified job verification hash mismatch")
        if canonical_json(verified_job) != canonical_json(planned_job):
            raise BaselineError(Codes.INTEGRITY,
                                "Re-verified GIP job differs from frozen plan job")
        _check_backend_assets(backend, planned_job, verification, expected_model_path,
                              str(planned_job["model"]))
        return verified_job

    # Standalone mode (no frozen plan supplied).
    return verify_gip_training_job_standalone(job)


def verify_gip_training_job_standalone(job):
    """Standalone final gate used by public verify_training_job and direct train entry."""
    if not isinstance(job, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC training job must be an object")
    if job.get("method") != "gip_sc":
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC training job lacks explicit method gip_sc")
    baseline = job.get("baseline")
    if isinstance(baseline, dict) and baseline.get("method") not in (None, "gip_sc"):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job baseline method conflicts")
    for field in ("selection_artifact", "selection_binding", "selection_identity",
                  "target_model_verification", "gip_training_anchor",
                  "target_model", "training", "ids", "count", "synthetic",
                  "formal", "target_pool_path", "tokenizer_path"):
        if field not in job or job.get(field) in (None, ""):
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training job is missing a required field",
                                field=field)
    if job.get("target_model") != job.get("model"):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC target_model/model alias mismatch")
    binding = job.get("selection_binding")
    if not isinstance(binding, dict):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job selection_binding is not an object")
    verify_binding(binding, formal=bool(job.get("formal")))
    identity = job.get("selection_identity")
    if not isinstance(identity, dict):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job selection_identity is not an object")
    anchor = job.get("gip_training_anchor")
    if not isinstance(anchor, dict) or anchor.get("schema") != ANCHOR_SCHEMA:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job lacks a valid training anchor")
    if anchor.get("anchor_hash") != digest({k: v for k, v in anchor.items() if k != "anchor_hash"}):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job training anchor hash changed")
    expected_values = {
        "job_id": job.get("job_id"),
        "method": "gip_sc",
        "model": str(job.get("model")),
        "target_model": str(job.get("target_model")),
        "domain": str(job.get("domain")),
        "ids": list(job.get("ids") or []),
        "count": len(job.get("ids") or []),
        "ordered_ids_sha256": digest(list(job.get("ids") or [])),
        "selection_binding_hash": binding.get("binding_hash"),
        "selection_identity_hash": binding.get("identity_hash"),
        "selection_synthetic": binding.get("synthetic"),
        "synthetic": bool(job.get("synthetic")),
        "formal": bool(job.get("formal")),
        "verification_hash": (job.get("target_model_verification") or {}).get("verification_hash"),
        "data_sha256": job.get("data_sha256"),
    }
    for field, expected in expected_values.items():
        if anchor.get(field) != expected:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training anchor disagrees with job field",
                                field=field, expected=expected, actual=anchor.get(field))
    if bool(binding.get("synthetic")) != bool(job.get("synthetic")):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job/binding synthetic mismatch")
    if bool(job.get("formal")) and bool(job.get("synthetic")):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic GIP+SC job cannot claim formal training")
    training = job.get("training")
    if not isinstance(training, dict) or training.get("max_length") is None \
            or not training.get("supervision_policy"):
        raise BaselineError(Codes.INTEGRITY,
                            "GIP+SC job training lacks explicit max_length/supervision_policy")
    if anchor.get("training") != training or anchor.get("training_digest") != digest(training):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job training contract differs from anchor")
    anchor_context = anchor.get("plan_context") or {}
    if anchor_context.get("schema") == "gip-sc-trainer-contract-v1":
        baseline = job.get("baseline") or {}
        if baseline.get("config_hash") != anchor_context.get("config_hash"):
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC job config hash differs from training anchor")
    model_path = job.get("model_path") or anchor.get("model_path")
    verification_asset = (job.get("target_model_verification") or {}).get("model_asset") or {}
    nonformal_unbound = bool(verification_asset.get("nonformal_unbound")
                             and not bool(job.get("formal"))
                             and bool(job.get("synthetic"))
                             and not (job.get("execution") == "server" and job.get("approved")))
    if not model_path and not nonformal_unbound:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC job lacks target model asset path")
    if model_path and str(Path(model_path).resolve()) != str(Path(anchor.get("model_path") or model_path).resolve()):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC job model_path differs from anchor")
    target_pool_path = Path(job["target_pool_path"])
    if not target_pool_path.exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC target pool path is missing",
                            path=str(target_pool_path))
    pool = PoolView.load(target_pool_path)
    receipt_path = job.get("selection_receipt_path")
    if anchor.get("receipt_hash") is not None:
        if not receipt_path or not Path(receipt_path).is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC job control receipt is missing", path=str(receipt_path))
    trusted_receipt = receipt_path if receipt_path and Path(receipt_path).is_file() else None
    data_sha = job.get("data_sha256")
    data_path = job.get("data")
    require_data = bool(data_sha not in (None, "")) or (
        isinstance(data_path, str) and data_path not in ("", "unused", "unused-before-consume"))
    verified_job = verify_target_training_job(
        job,
        artifact_path=job["selection_artifact"],
        pool=pool,
        target_model=str(job["target_model"]),
        tokenizer_path=job["tokenizer_path"],
        max_length=int(training["max_length"]),
        supervision_policy=training["supervision_policy"],
        expected_binding=binding,
        expected_identity=identity,
        trusted_receipt=trusted_receipt,
        formal=bool(job.get("formal")),
        model_path=model_path,
        target_pool_path=str(pool.root.resolve()),
        plan_context=anchor.get("plan_context"),
        require_data=require_data,
    )
    if verified_job.get("gip_training_anchor") != anchor:
        raise BaselineError(Codes.INTEGRITY,
                            "Recomputed GIP+SC training anchor differs from job anchor")
    verification = verified_job.get("target_model_verification") or {}
    if verification.get("verification_hash") != expected_values["verification_hash"]:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC verification hash changed")
    if canonical_json(verified_job) != canonical_json(job):
        raise BaselineError(Codes.INTEGRITY,
                            "Re-verified GIP+SC job differs from supplied job")
    return list(job["ids"])


def enforce_plan_job_gate(job, *, plan, config=None, backend=None, branch_config=None,
                          planned_job=None):
    """Production entry used by serial and parallel workers before trainer/reuse."""
    if plan is not None:
        _verify_plan_hash(plan)
        if planned_job is None and isinstance(job, dict):
            matches = [item for item in (plan.get("jobs") or [])
                       if isinstance(item, dict) and item.get("job_id") == job.get("job_id")]
            if len(matches) == 1:
                planned_job = matches[0]
    is_gip = _plan_job_is_gip(plan or {}, planned_job, job)
    if is_gip:
        if plan is None:
            return verify_gip_training_job_standalone(job)
        if planned_job is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC runtime job has no matching frozen plan job",
                                job_id=(job or {}).get("job_id"))
        return verify_gip_training_job(
            job, plan=plan, planned_job=planned_job,
            branch_config=branch_config, backend=backend)
    if isinstance(job, dict) and job.get("selection_artifact"):
        return verify_selection_job_fields(job)
    return None
