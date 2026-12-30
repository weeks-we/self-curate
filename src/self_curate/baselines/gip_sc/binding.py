"""Control-side binding and synthetic-marker checks for GIP+SC selections.

The selection artifact is published by one method, but every training job is
approved from a separately frozen binding (or trusted receipt/plan).  Consumers
must never derive the expected identity from the artifact they are checking.
"""
from __future__ import annotations

from pathlib import Path

from ..common import digest, read_json
from ..errors import BaselineError, Codes
from ..reuse import (selection_identity, verify_selection_identity_integrity,
                     verify_selection_reuse)
from .greedy import ALGORITHM, NUMERIC_POLICY, TIE_BREAK, _validate_lambda
from .inputs import INPUT_SCHEMES, canonical_pool_identity

BINDING_SCHEMA = "gip-sc-selection-binding-v1"
BINDING_REQUIRED = (
    "method", "identity_hash", "pool_sha256", "ordered_ids_sha256",
    "selected_set_sha256", "quota", "k", "domain", "canonical_pool_identity",
    "vector_identity_hash", "vector_manifest_hash", "algorithm", "lambda",
    "tie_break", "numeric_policy", "input_view", "profile", "synthetic",
    "target_model_independent",
)


def strict_synthetic(value, *, field="synthetic", context="GIP+SC"):
    if type(value) is not bool:
        raise BaselineError(Codes.INTEGRITY,
                            context + " synthetic marker must be an explicit boolean",
                            field=field, value=repr(value))
    return value


def derive_synthetic_from_manifest(manifest, *, vector_identity=None,
                                   encoder_identity=None, complete=None,
                                   formal=False, context="vector manifest"):
    if not isinstance(manifest, dict):
        raise BaselineError(Codes.INTEGRITY, context + " is not an object")
    if "synthetic" not in manifest:
        raise BaselineError(Codes.INTEGRITY, context + " lacks an explicit synthetic marker")
    flags = {context + ".synthetic": strict_synthetic(manifest.get("synthetic"),
                                                       field=context + ".synthetic")}
    vector = vector_identity if vector_identity is not None else manifest.get("vector_identity")
    if not isinstance(vector, dict) or "synthetic" not in vector:
        raise BaselineError(Codes.INTEGRITY, context + ".vector_identity lacks synthetic marker")
    flags["vector_identity.synthetic"] = strict_synthetic(
        vector.get("synthetic"), field="vector_identity.synthetic")
    enc = (encoder_identity if encoder_identity is not None
           else manifest.get("encoder_identity") or vector.get("encoder"))
    if not isinstance(enc, dict) or "synthetic" not in enc:
        raise BaselineError(Codes.INTEGRITY, context + " encoder identity lacks synthetic marker")
    flags["encoder_identity.synthetic"] = strict_synthetic(
        enc.get("synthetic"), field="encoder_identity.synthetic")
    if complete is not None:
        if not isinstance(complete, dict) or "synthetic" not in complete:
            raise BaselineError(Codes.INTEGRITY, context + " complete marker lacks synthetic flag")
        flags["complete.synthetic"] = strict_synthetic(
            complete.get("synthetic"), field="complete.synthetic")
    values = set(flags.values())
    if len(values) != 1:
        raise BaselineError(Codes.INTEGRITY, "Conflicting synthetic markers in GIP+SC cache/artifact",
                            flags=flags)
    value = next(iter(values))
    if formal and value:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic GIP+SC cache is forbidden in formal consumption",
                            synthetic=True, context=context)
    return value


def validate_method_params(method_config):
    if not isinstance(method_config, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC method config must be an object")
    algorithm = str(method_config.get("algorithm") or ALGORITHM)
    if algorithm != ALGORITHM:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC algorithm", algorithm=algorithm)
    try:
        lambda_value = _validate_lambda(method_config.get("lambda", 1.0))
    except ValueError as exc:
        raise BaselineError(Codes.INVALID_CONFIG, str(exc)) from exc
    tie_break = str(method_config.get("tie_break") or TIE_BREAK)
    if tie_break != TIE_BREAK:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC tie-break rule", tie_break=tie_break)
    numeric = str(method_config.get("numeric_policy") or NUMERIC_POLICY)
    if numeric != NUMERIC_POLICY:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC numeric policy", numeric_policy=numeric)
    input_view = str(method_config.get("input_view") or "paper_v1")
    if input_view not in INPUT_SCHEMES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown GIP+SC input view", input_view=input_view)
    return algorithm, lambda_value, tie_break, numeric, input_view


def gip_selection_identity(pool, ids, quota, method_config, manifest, profile, *,
                           formal=False):
    if not isinstance(manifest, dict):
        raise BaselineError(Codes.INTEGRITY, "Verified vector manifest is missing")
    synthetic = derive_synthetic_from_manifest(manifest, formal=formal,
                                               context="selection vector manifest")
    algorithm, lambda_value, tie_break, numeric, input_view = validate_method_params(method_config)
    monkey_input = manifest.get("input_view")
    if monkey_input is not None and str(monkey_input) != input_view:
        raise BaselineError(Codes.INVALID_CONFIG, "Manifest input view differs from method config",
                            manifest=input_view, config=monkey_input)
    canonical = manifest.get("canonical_pool_identity")
    actual_canonical = canonical_pool_identity(pool)
    if canonical != actual_canonical:
        raise BaselineError(Codes.STALE_CACHE, "Vector manifest canonical pool differs from actual pool")
    encoder = manifest.get("encoder_identity")
    if not isinstance(encoder, dict) or encoder.get("synthetic") is not synthetic:
        raise BaselineError(Codes.INTEGRITY, "Vector encoder synthetic identity differs from manifest")
    ids = [str(item) for item in ids]
    if len(ids) != len(set(ids)):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC selection IDs contain duplicates")
    if isinstance(quota, bool) or not isinstance(quota, int) or quota < 1 or len(ids) != quota:
        raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC selection quota/K differs from selected IDs",
                            quota=quota, selected=len(ids))
    scorer = {
        "method": "gip_sc",
        "vector_identity_hash": manifest.get("vector_identity_hash"),
        "vector_manifest_hash": manifest.get("manifest_hash"),
        "encoder": encoder,
        "synthetic": synthetic,
    }
    extra = {
        "profile": profile,
        "domain": str(pool.domain),
        "vector_identity_hash": manifest.get("vector_identity_hash"),
        "vector_manifest_hash": manifest.get("manifest_hash"),
        "input_view": input_view,
        "canonical_pool_identity": actual_canonical,
        "ordered_ids_sha256": digest(ids),
        "selected_set_sha256": digest(sorted(ids)),
        "algorithm": algorithm,
        "lambda": lambda_value,
        "k": int(quota),
        "tie_break": tie_break,
        "numeric_policy": numeric,
        "target_model_independent": True,
        "synthetic": synthetic,
    }
    return selection_identity(
        pool_sha256=pool.fingerprint(), selected_ids=ids, quota=int(quota),
        method="gip_sc", algorithm=algorithm, scorer=scorer,
        tokenizer_hashes=(), template_hash=None, extra=extra,
    )


def binding_from_identity(identity):
    verify_selection_identity_integrity(identity)
    if identity.get("method") != "gip_sc":
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Selection binding is only for method gip_sc",
                            method=identity.get("method"))
    extra = identity.get("extra") or {}
    scorer = identity.get("scorer") or {}
    synthetic = extra.get("synthetic")
    if synthetic is None and isinstance(scorer, dict):
        synthetic = scorer.get("synthetic")
    synthetic = strict_synthetic(synthetic, field="selection identity extra.synthetic")
    k_value = extra.get("k", identity.get("quota"))
    body = {
        "schema": BINDING_SCHEMA,
        "method": "gip_sc",
        "identity_hash": identity["identity_hash"],
        "pool_sha256": identity["pool_sha256"],
        "candidate_ids_sha256": identity["candidate_ids_sha256"],
        "ordered_ids_sha256": extra.get("ordered_ids_sha256"),
        "selected_set_sha256": extra.get("selected_set_sha256"),
        "quota": int(identity["quota"]),
        "k": int(k_value),
        "domain": extra.get("domain"),
        "canonical_pool_identity": extra.get("canonical_pool_identity"),
        "vector_identity_hash": extra.get("vector_identity_hash", scorer.get("vector_identity_hash") if isinstance(scorer, dict) else None),
        "vector_manifest_hash": extra.get("vector_manifest_hash", scorer.get("vector_manifest_hash") if isinstance(scorer, dict) else None),
        "algorithm": extra.get("algorithm", identity.get("algorithm")),
        "lambda": extra.get("lambda"),
        "tie_break": extra.get("tie_break"),
        "numeric_policy": extra.get("numeric_policy"),
        "input_view": extra.get("input_view"),
        "profile": extra.get("profile"),
        "target_model_independent": bool(extra.get("target_model_independent")),
        "synthetic": synthetic,
        "selection_identity": dict(identity),
    }
    body["binding_hash"] = digest(body)
    return body


def verify_binding(binding, *, loaded=None, pool=None, formal=False):
    if not isinstance(binding, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC consumption needs a frozen selection binding")
    if binding.get("schema") != BINDING_SCHEMA:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Unsupported GIP+SC selection binding schema",
                            schema=binding.get("schema"))
    missing = [field for field in BINDING_REQUIRED if field not in binding]
    if missing:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "GIP+SC selection binding is incomplete",
                            missing=missing)
    if "binding_hash" in binding:
        if binding["binding_hash"] != digest({k: v for k, v in binding.items()
                                              if k != "binding_hash"}):
            raise BaselineError(Codes.INTEGRITY, "GIP+SC selection binding hash changed")
    if binding.get("method") != "gip_sc":
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Selection is not a GIP+SC artifact",
                            method=binding.get("method"))
    synthetic = strict_synthetic(binding.get("synthetic"), field="binding.synthetic")
    if formal and synthetic:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic GIP+SC selection binding is forbidden in formal consumption")
    if binding.get("target_model_independent") is not True:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC binding is not target-model independent")
    if int(binding.get("quota")) != int(binding.get("k")):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC binding quota and K differ")
    if loaded is None:
        return binding
    identity = loaded.get("identity")
    verify_selection_identity_integrity(identity, context="artifact selection identity")
    if identity.get("method") != "gip_sc" or identity.get("method") != binding.get("method"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Artifact is not the pinned GIP+SC method",
                            expected="gip_sc", actual=identity.get("method"))
    if binding.get("selection_identity") is not None:
        try:
            verify_selection_reuse(identity, binding["selection_identity"])
        except BaselineError as exc:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Published selection differs from trusted frozen identity",
                                reason=str(exc)) from exc
    extra = identity.get("extra") or {}
    scorer = identity.get("scorer") or {}
    ids = list(loaded.get("ids") or [])
    if len(ids) != len(set(ids)) or len(ids) != int(binding["quota"]):
        raise BaselineError(Codes.INTEGRITY, "Artifact selected IDs do not fill pinned K",
                            expected=binding["quota"], actual=len(ids))
    if identity.get("identity_hash") != binding.get("identity_hash"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Artifact identity hash differs from frozen binding",
                            expected=binding.get("identity_hash"),
                            actual=identity.get("identity_hash"))
    if digest(ids) != binding.get("ordered_ids_sha256"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Artifact ordered IDs differ from frozen binding",
                            expected=binding.get("ordered_ids_sha256"), actual=digest(ids))
    if digest(sorted(ids)) != binding.get("selected_set_sha256"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Artifact selected set differs from frozen binding")
    if digest(sorted(ids)) != identity.get("candidate_ids_sha256"):
        raise BaselineError(Codes.INTEGRITY, "Artifact candidate IDs hash disagrees with identity")
    expected_fields = {
        "pool_sha256": identity.get("pool_sha256"),
        "quota": int(identity.get("quota")),
        "k": int(extra.get("k")),
        "domain": extra.get("domain"),
        "canonical_pool_identity": extra.get("canonical_pool_identity"),
        "vector_identity_hash": extra.get("vector_identity_hash", scorer.get("vector_identity_hash") if isinstance(scorer, dict) else None),
        "vector_manifest_hash": extra.get("vector_manifest_hash", scorer.get("vector_manifest_hash") if isinstance(scorer, dict) else None),
        "algorithm": extra.get("algorithm", identity.get("algorithm")),
        "lambda": extra.get("lambda"),
        "tie_break": extra.get("tie_break"),
        "numeric_policy": extra.get("numeric_policy"),
        "input_view": extra.get("input_view"),
        "profile": extra.get("profile"),
        "synthetic": extra.get("synthetic", scorer.get("synthetic") if isinstance(scorer, dict) else None),
    }
    for field, actual in expected_fields.items():
        expected = binding.get(field)
        if field == "lambda":
            try:
                expected = float(expected)
                actual = float(actual)
            except (TypeError, ValueError):
                pass
        if actual != expected:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Artifact field differs from frozen binding",
                                field=field, expected=expected, actual=actual)
    if expected_fields["synthetic"] is not synthetic:
        raise BaselineError(Codes.INTEGRITY, "Artifact synthetic marker conflicts with binding",
                            artifact=expected_fields["synthetic"], binding=synthetic)
    if expected_fields["domain"] != binding.get("domain") or expected_fields["canonical_pool_identity"] != binding.get("canonical_pool_identity"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Artifact domain/canonical pool identity changed")
    if scorer.get("method") not in (None, "gip_sc") or identity.get("algorithm") != expected_fields["algorithm"]:
        raise BaselineError(Codes.INTEGRITY, "Artifact scorer/algorithm disagrees with GIP+SC binding")
    if scorer.get("synthetic") != synthetic:
        raise BaselineError(Codes.INTEGRITY, "Artifact scorer synthetic marker conflicts with binding")
    if pool is not None:
        actual_canonical = canonical_pool_identity(pool)
        if actual_canonical != binding.get("canonical_pool_identity"):
            raise BaselineError(Codes.STALE_CACHE, "Selection binding belongs to another canonical pool")
        if str(pool.domain) != binding.get("domain"):
            raise BaselineError(Codes.STALE_CACHE, "Selection binding belongs to another domain",
                                expected=binding.get("domain"), actual=str(pool.domain))
    return binding


def binding_from_trusted_receipt(receipt, *, formal=False):
    if not isinstance(receipt, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted receipt is not an object")
    from ..contracts import verify_receipt
    verify_receipt(receipt)
    if receipt.get("method") != "gip_sc" or receipt.get("status") != "completed":
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted receipt is not a completed GIP+SC receipt",
                            method=receipt.get("method"), status=receipt.get("status"))
    binding = receipt.get("selection_binding")
    if binding is None:
        binding = (receipt.get("artifacts") or {}).get("selection_binding")
    if binding is None:
        binding = ((receipt.get("artifacts") or {}).get("gip_sc") or {}).get("selection_binding")
    if binding is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Trusted receipt has no frozen GIP+SC selection binding")
    verify_binding(binding, formal=formal)
    synthetic = strict_synthetic(receipt.get("synthetic"), field="receipt.synthetic")
    if synthetic != binding.get("synthetic"):
        raise BaselineError(Codes.INTEGRITY, "Receipt synthetic marker conflicts with its binding")
    if receipt.get("quota") != binding.get("quota"):
        raise BaselineError(Codes.INTEGRITY, "Receipt quota differs from frozen binding")
    return binding


def binding_from_trusted_plan(plan, *, base_job=None, formal=False):
    if not isinstance(plan, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted plan is not an object")
    if plan.get("schema") == "ordinary-plan-v1":
        if plan.get("plan_hash") != digest({k: v for k, v in plan.items() if k != "plan_hash"}):
            raise BaselineError(Codes.INTEGRITY, "Trusted training plan hash changed")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted plan has no jobs")
    candidates = []
    job_id = base_job.get("job_id") if isinstance(base_job, dict) else None
    for job in jobs:
        if not isinstance(job, dict) or job.get("method") != "gip_sc":
            continue
        if job_id and job.get("job_id") != job_id:
            continue
        if base_job and base_job.get("model") and job.get("model") not in (None, base_job.get("model")):
            continue
        if base_job and base_job.get("domain") and job.get("domain") not in (None, base_job.get("domain")):
            continue
        candidates.append(job)
    if len(candidates) != 1:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted plan does not identify one frozen GIP+SC job",
                            job_id=job_id, matching=len(candidates))
    job = candidates[0]
    binding = job.get("selection_binding")
    if binding is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted plan job has no frozen GIP+SC binding")
    verify_binding(binding, formal=formal)
    if job.get("synthetic") is not None and strict_synthetic(job.get("synthetic"), field="plan.job.synthetic") != binding.get("synthetic"):
        raise BaselineError(Codes.INTEGRITY, "Trusted plan job synthetic marker conflicts with binding")
    if plan.get("synthetic") is not None and strict_synthetic(plan.get("synthetic"), field="plan.synthetic") != binding.get("synthetic"):
        raise BaselineError(Codes.INTEGRITY, "Trusted plan synthetic marker conflicts with binding")
    return binding


def resolve_trusted_binding(*, expected_identity=None, expected_binding=None,
                            trusted_receipt=None, trusted_plan=None, base_job=None,
                            formal=False):
    candidates = []
    if expected_binding is not None:
        if isinstance(expected_binding, (str, Path)):
            expected_binding = read_json(expected_binding)
        verify_binding(expected_binding, formal=formal)
        candidates.append(("expected_binding", expected_binding))
    if expected_identity is not None:
        if isinstance(expected_identity, (str, Path)):
            expected_identity = read_json(expected_identity)
        verify_selection_identity_integrity(expected_identity, context="expected selection identity")
        derived = binding_from_identity(expected_identity)
        verify_binding(derived, formal=formal)
        candidates.append(("expected_identity", derived))
    if trusted_receipt is not None:
        if isinstance(trusted_receipt, (str, Path)):
            trusted_receipt = read_json(trusted_receipt)
        candidates.append(("trusted_receipt", binding_from_trusted_receipt(trusted_receipt, formal=formal)))
    if trusted_plan is not None:
        if isinstance(trusted_plan, (str, Path)):
            trusted_plan = read_json(trusted_plan)
        candidates.append(("trusted_plan", binding_from_trusted_plan(trusted_plan, base_job=base_job,
                                                                     formal=formal)))
    if base_job is not None:
        for key in ("expected_selection_binding", "selection_binding"):
            value = base_job.get(key)
            if value is not None:
                if isinstance(value, (str, Path)):
                    value = read_json(value)
                verify_binding(value, formal=formal)
                candidates.append(("base_job." + key, value))
        if base_job.get("expected_selection_identity") is not None:
            ident = base_job["expected_selection_identity"]
            if isinstance(ident, (str, Path)):
                ident = read_json(ident)
            derived = binding_from_identity(ident)
            verify_binding(derived, formal=formal)
            candidates.append(("base_job.expected_selection_identity", derived))
    if not candidates:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "GIP+SC target consumption requires a control-side frozen identity/binding, trusted receipt or plan; "
            "the published artifact is never used as its own expected value",
        )
    first_name, first = candidates[0]
    for name, other in candidates[1:]:
        if (other.get("identity_hash") != first.get("identity_hash")
                or other.get("ordered_ids_sha256") != first.get("ordered_ids_sha256")
                or other.get("quota") != first.get("quota")
                or other.get("synthetic") != first.get("synthetic")):
            raise BaselineError(Codes.INTEGRITY,
                                "Conflicting trusted GIP+SC bindings supplied",
                                first=first_name, conflicting=name)
    binding = dict(first)
    identity = binding.get("selection_identity")
    return binding, identity
