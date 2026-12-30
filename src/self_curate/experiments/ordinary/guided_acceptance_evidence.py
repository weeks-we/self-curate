"""Read-only old-run inspection and frozen-evidence loading for guided acceptance.

No function in this module writes to an old run, source evidence file or model
asset.  New artifacts are written only under the independent acceptance root.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

from self_curate.agents.guided_steps import (
    GuidedSteps, _validate_nice_validity_row, _validate_pool_summary_row,
    _validate_skill_report_row,
)
from self_curate.analysis.evidence import (
    _report_hash as digest_report, nice_validity_fields,
    skill_feedback, validate_skill_feedback,
)
from self_curate.analysis.sample_flow import load_flow
from self_curate.contracts.program import parse_program
from self_curate.experiments.ordinary.model_profiles import (
    MODEL_PROFILES, PROFILE_KEYS, ModelProfileError,
    load_profiles_document, profile,
)


class AcceptanceError(RuntimeError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class AcceptanceBlocked(AcceptanceError):
    """Missing/inconsistent acceptance assets or configuration."""


EXPECTED_CASES = (
    "read_evidence_decide",
    "operator_supplement_read",
    "leval_representative_sample_path_feedback",
    "error_correction",
    "no_trace_permissions",
    "completed_step_recovery",
)

_REQUIRED_BOUNDS = (
    "max_model_requests", "max_total_wall_seconds", "max_case_wall_seconds",
    "request_timeout_seconds", "max_steps", "max_tokens", "leval_max_steps",
    "leval_max_tool_calls", "startup_timeout_seconds", "health_timeout_seconds",
    "stop_timeout_seconds",
)

_SERVING_KEYS = (
    "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    "gpu_memory_utilization", "dtype", "enable_chunked_prefill",
    "enable_tool_calling", "max_lora_rank", "context_output_reserve",
    "context_margin", "required_free_gpu_gb",
)


def _require_int(value, label, low=None, high=None):
    if type(value) is not int:
        raise AcceptanceBlocked(label + " must be an integer")
    if low is not None and value < low:
        raise AcceptanceBlocked(label + " is below bound", value=value, minimum=low)
    if high is not None and value > high:
        raise AcceptanceBlocked(label + " is above bound", value=value, maximum=high)
    return value


def load_acceptance_config(path, *, root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[4]
    path = Path(path)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AcceptanceBlocked("Acceptance config is unreadable", path=str(path),
                                error=str(exc)) from exc
    if not isinstance(body, dict):
        raise AcceptanceBlocked("Acceptance config must be a JSON object")
    schema = body.get("schema")
    if schema == "ordinary-guided-role-acceptance-config-v1":
        expected_top = {
            "schema", "acceptance_profile", "enabled_for_run", "interaction_protocol",
            "guided_step_schema", "model_profiles_file", "serving", "bounds", "cases",
            "read_only_old_runs", "synthetic_or_scripted_allowed", "note",
        }
        expected_protocol = "guided-read-decide-v1"
        expected_step_schema = "guided-step-v3"
    elif schema == "ordinary-guided-role-acceptance-config-v2":
        expected_top = {
            "schema", "acceptance_profile", "enabled_for_run", "interaction_protocol",
            "guided_step_schema", "knowledge_forms_version", "resource_sha256",
            "model_profiles_file", "serving", "bounds", "cases",
            "read_only_old_runs", "synthetic_or_scripted_allowed", "note",
        }
        expected_protocol = "guided-knowledge-forms-v1"
        expected_step_schema = "guided-form-step-v1"
    else:
        raise AcceptanceBlocked("Unsupported acceptance config schema", actual=schema)
    missing = sorted(expected_top - set(body))
    unknown = sorted(set(body) - expected_top)
    if missing:
        raise AcceptanceBlocked("Acceptance config is missing fields", missing=missing)
    if unknown:
        raise AcceptanceBlocked("Acceptance config has unexpected fields", fields=unknown)
    if body.get("synthetic_or_scripted_allowed") is not False:
        raise AcceptanceBlocked("Acceptance config must forbid synthetic/scripted responses")
    if body.get("read_only_old_runs") is not True:
        raise AcceptanceBlocked("Acceptance config must require read-only old-run checks")
    if body.get("interaction_protocol") != expected_protocol:
        raise AcceptanceBlocked("Acceptance config protocol differs",
                                actual=body.get("interaction_protocol"))
    if body.get("guided_step_schema") != expected_step_schema:
        raise AcceptanceBlocked("Acceptance config guided_step_schema differs",
                                actual=body.get("guided_step_schema"))
    if schema == "ordinary-guided-role-acceptance-config-v2":
        from self_curate.agents.knowledge_forms import (
            KNOWLEDGE_FORMS_VERSION, knowledge_forms_metadata,
        )
        if body.get("knowledge_forms_version") != KNOWLEDGE_FORMS_VERSION:
            raise AcceptanceBlocked("Acceptance config knowledge_forms_version differs",
                                    actual=body.get("knowledge_forms_version"))
        if body.get("resource_sha256") != knowledge_forms_metadata()["file_sha256"]:
            raise AcceptanceBlocked("Acceptance config resource_sha256 differs from bundled resource")
    acceptance_profile = body.get("acceptance_profile")
    if acceptance_profile not in PROFILE_KEYS:
        raise AcceptanceBlocked("Unknown acceptance_profile", profile=acceptance_profile)
    enabled = body.get("enabled_for_run")
    if (not isinstance(enabled, list) or not enabled
            or any(item not in PROFILE_KEYS for item in enabled)
            or len(set(enabled)) != len(enabled)
            or acceptance_profile not in enabled):
        raise AcceptanceBlocked("enabled_for_run must contain the explicit acceptance profile",
                                enabled=enabled, acceptance_profile=acceptance_profile)
    profiles_rel = body.get("model_profiles_file")
    if not isinstance(profiles_rel, str) or not profiles_rel:
        raise AcceptanceBlocked("model_profiles_file must be explicit")
    profiles_path = (root / profiles_rel).resolve()
    if not profiles_path.is_file():
        raise AcceptanceBlocked("model_profiles_file is missing", path=str(profiles_path))
    profiles_doc = load_profiles_document(profiles_path)
    serving = body.get("serving")
    if not isinstance(serving, dict):
        raise AcceptanceBlocked("Acceptance config serving must be an object")
    expected_serving = profile(acceptance_profile)["serving"]
    missing_serving = [k for k in _SERVING_KEYS if k not in serving]
    unknown_serving = sorted(set(serving) - set(_SERVING_KEYS))
    if missing_serving or unknown_serving:
        raise AcceptanceBlocked("Acceptance serving config fields differ",
                                missing=missing_serving, unexpected=unknown_serving)
    for key in _SERVING_KEYS:
        expected = expected_serving[key]
        actual = serving[key]
        if isinstance(expected, bool):
            equal = type(actual) is bool and actual == expected
        elif isinstance(expected, float):
            equal = (type(actual) in (int, float) and not isinstance(actual, bool)
                     and math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-12))
        else:
            equal = actual == expected
        if not equal:
            raise AcceptanceBlocked("Acceptance serving config differs from model profile",
                                    field=key, expected=expected, actual=actual)
    bounds = body.get("bounds")
    if not isinstance(bounds, dict) or set(bounds) != set(_REQUIRED_BOUNDS):
        raise AcceptanceBlocked("Acceptance bounds fields are incomplete",
                                expected=list(_REQUIRED_BOUNDS),
                                found=sorted(bounds) if isinstance(bounds, dict) else None)
    checked_bounds = {
        "max_model_requests": _require_int(bounds["max_model_requests"],
                                           "bounds.max_model_requests", 1, 256),
        "max_total_wall_seconds": _require_int(bounds["max_total_wall_seconds"],
                                               "bounds.max_total_wall_seconds", 1, 7200),
        "max_case_wall_seconds": _require_int(bounds["max_case_wall_seconds"],
                                              "bounds.max_case_wall_seconds", 1, 7200),
        "request_timeout_seconds": _require_int(bounds["request_timeout_seconds"],
                                                "bounds.request_timeout_seconds", 1, 3600),
        "max_steps": _require_int(bounds["max_steps"], "bounds.max_steps", 1, 32),
        "max_tokens": _require_int(bounds["max_tokens"], "bounds.max_tokens", 1, 32768),
        "leval_max_steps": _require_int(bounds["leval_max_steps"],
                                        "bounds.leval_max_steps", 1, 32),
        "leval_max_tool_calls": _require_int(bounds["leval_max_tool_calls"],
                                             "bounds.leval_max_tool_calls", 1, 32),
        "startup_timeout_seconds": _require_int(bounds["startup_timeout_seconds"],
                                                "bounds.startup_timeout_seconds", 1, 7200),
        "health_timeout_seconds": _require_int(bounds["health_timeout_seconds"],
                                               "bounds.health_timeout_seconds", 1, 120),
        "stop_timeout_seconds": _require_int(bounds["stop_timeout_seconds"],
                                             "bounds.stop_timeout_seconds", 1, 600),
    }
    if checked_bounds["max_tokens"] != serving["context_output_reserve"]:
        raise AcceptanceBlocked("bounds.max_tokens must equal context_output_reserve",
                                max_tokens=checked_bounds["max_tokens"],
                                context_output_reserve=serving["context_output_reserve"])
    if checked_bounds["max_case_wall_seconds"] > checked_bounds["max_total_wall_seconds"]:
        raise AcceptanceBlocked("max_case_wall_seconds exceeds total wall budget")
    if checked_bounds["request_timeout_seconds"] > checked_bounds["max_total_wall_seconds"]:
        raise AcceptanceBlocked("request_timeout_seconds exceeds total wall budget")
    cases = body.get("cases")
    if (not isinstance(cases, list) or tuple(cases) != EXPECTED_CASES
            or len(set(cases)) != len(cases)):
        raise AcceptanceBlocked("Acceptance cases must be the exact six minimal cases",
                                expected=list(EXPECTED_CASES), actual=cases)
    return {
        **body,
        "config_path": str(path.resolve()),
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_profiles_path": str(profiles_path),
        "profiles_document": profiles_doc,
        "serving": {k: serving[k] for k in _SERVING_KEYS},
        "bounds": checked_bounds,
    }


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_tree(root):
    """Record file stats without following symlinks or writing anything."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise AcceptanceBlocked("Run root must be a real directory", path=str(root))
    rows = {}
    errors = []
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        files.sort()
        rel_base = Path(base).relative_to(root)
        for name in files:
            path = Path(base) / name
            rel = (rel_base / name).as_posix()
            try:
                stat = path.lstat()
                rows[rel] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "symlink": path.is_symlink(),
                }
            except OSError as exc:
                errors.append({"path": rel, "error": str(exc)})
    return {"root": str(root.resolve()), "files": rows, "errors": errors}


def compare_fingerprints(before, after):
    if before.get("root") != after.get("root"):
        return False, ["root_changed"]
    left, right = before.get("files") or {}, after.get("files") or {}
    differences = []
    for name in sorted(set(left) | set(right)):
        if left.get(name) != right.get(name):
            differences.append(name)
            if len(differences) >= 20:
                break
    return not differences, differences


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, type(exc).__name__ + ": " + str(exc)


def _minimal_legacy_work():
    return {
        "task_card_id": "round_policy",
        "scope": {"run": "acceptance-legacy-v2-check", "round": 1, "attempt": 1,
                  "stage": "round_policy", "model_hash": "legacy-check"},
        "kind": "lopt_round_policy", "inputs": {},
        "feedback_id": "legacy-check-feedback",
        "skill_catalog": ["legacy.a", "legacy.b"],
        "pool_summary": {"remaining": 2, "quota": 1,
                         "skill_counts": {"legacy.a": 1, "legacy.b": 1}},
        "development_result": {
            "model_hash": "legacy-check", "result_id": "legacy-check-result",
            "overall": {"passed": 1, "tasks": 2}},
    }


def _find_guided_states(root):
    found = []
    roles = Path(root) / "roles"
    if not roles.is_dir() or roles.is_symlink():
        return found
    for base, dirs, files in os.walk(roles, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(base) / d).is_symlink())
        if "guided-state" not in Path(base).parts:
            continue
        for name in sorted(files):
            if name.endswith(".json"):
                found.append(Path(base) / name)
    return found


def inspect_old_run(root, *, acceptance_root=None):
    """Read-only compatibility inspection including legacy v2 checkpoint rejection."""
    root = Path(root)
    before = fingerprint_tree(root)
    read_hashes = {}
    summary = {
        "schema": "ordinary-guided-acceptance-old-run-readonly-v1",
        "root": str(root.resolve()),
        "readonly": True,
        "files": {},
        "v3_state": None,
        "round_protocol_state": None,
        "guided_state_schemas": {},
        "guided_state_files": 0,
        "legacy_v2_check": None,
        "compatibility": {},
    }

    def read_root_file(name):
        path = root / name
        if not path.is_file() or path.is_symlink():
            return None
        read_hashes[str(path.resolve())] = _sha_file(path)
        value, error = _read_json(path)
        if error:
            summary["files"][name] = {"status": "unreadable", "error": error}
            return None
        summary["files"][name] = {
            "status": "read", "sha256": read_hashes[str(path.resolve())]}
        return value

    state = read_root_file("v3-state.json")
    if isinstance(state, dict):
        attempts = state.get("attempts") if isinstance(state.get("attempts"), list) else []
        rounds = state.get("rounds") if isinstance(state.get("rounds"), list) else []
        summary["v3_state"] = {
            "schema": state.get("schema"),
            "complete": state.get("complete"),
            "ablation_variant": state.get("ablation_variant"),
            "rounds": len(rounds),
            "attempts": len(attempts),
            "has_current_model": isinstance(state.get("current_model"), dict),
            "initial_model_hash": state.get("initial_model_hash"),
            "exposed_ids": len(state.get("exposed_ids") or []),
        }
        summary["compatibility"]["v3_state_schema"] = state.get("schema")
    protocol_state = read_root_file("round-protocol-state.json")
    if isinstance(protocol_state, dict):
        summary["round_protocol_state"] = {
            "schema": protocol_state.get("schema"),
            "protocol": protocol_state.get("protocol"),
            "rounds": sorted((protocol_state.get("rounds") or {}).keys()),
        }
        summary["compatibility"]["round_protocol_state"] = protocol_state.get("protocol")
    read_root_file("run-profile.json")

    guided_files = _find_guided_states(root)
    v2_candidates = []
    schema_counts = {}
    for path in guided_files:
        if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
            continue
        value, error = _read_json(path)
        if error:
            schema_counts["unreadable"] = schema_counts.get("unreadable", 0) + 1
            continue
        fields = value.get("identity_fields") if isinstance(value, dict) else None
        schema = fields.get("schema") if isinstance(fields, dict) else None
        schema = schema or (value.get("schema") if isinstance(value, dict) else None) or "unknown"
        schema_counts[schema] = schema_counts.get(schema, 0) + 1
        if schema == "guided-step-v2" and len(v2_candidates) < 4:
            v2_candidates.append(path)
    summary["guided_state_files"] = len(guided_files)
    summary["guided_state_schemas"] = schema_counts
    summary["compatibility"]["guided_state_schemas"] = dict(schema_counts)
    summary["compatibility"]["current_guided_schema"] = "guided-step-v3"

    if v2_candidates:
        if acceptance_root is None:
            summary["legacy_v2_check"] = {
                "status": "detected_not_checked",
                "candidate_count": len(v2_candidates),
                "source_hashes": {str(p.relative_to(root)).replace("\\", "/"): _sha_file(p)
                                  for p in v2_candidates},
            }
        else:
            source = v2_candidates[0]
            source_bytes = source.read_bytes()
            source_sha = hashlib.sha256(source_bytes).hexdigest()
            read_hashes[str(source.resolve())] = source_sha
            copy_dir = Path(acceptance_root) / "legacy-v2-check"
            copy_dir.mkdir(parents=True, exist_ok=True)
            copy_path = copy_dir / (hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:12]
                                    + "-legacy-guided-step-v2.json")
            copy_path.write_bytes(source_bytes)
            copy_before = copy_path.read_bytes()
            error_text = None
            try:
                GuidedSteps(
                    _minimal_legacy_work(), [], role="lopt",
                    model_ref={"model_hash": "legacy-check"},
                    prompt_hash="acceptance-legacy-check-prompt",
                    state_path=copy_path)
            except ValueError as exc:
                error_text = str(exc)
            except Exception as exc:
                error_text = type(exc).__name__ + ": " + str(exc)
            copy_after = copy_path.read_bytes()
            rejected = bool(error_text and (
                "checkpoint" in error_text.lower() or "version" in error_text.lower()))
            summary["legacy_v2_check"] = {
                "status": "rejected" if rejected else "accepted_or_unclassified",
                "source": str(source.relative_to(root)).replace("\\", "/"),
                "source_sha256": source_sha,
                "source_unchanged": source.read_bytes() == source_bytes,
                "copy_path": str(copy_path.resolve()),
                "copy_sha256": hashlib.sha256(copy_before).hexdigest(),
                "copy_unchanged": copy_before == copy_after,
                "rejected": rejected,
                "error": (error_text or "")[:500],
                "candidates": len(v2_candidates),
            }
    else:
        summary["legacy_v2_check"] = {"status": "not_present",
                                      "rejected": None}

    after = fingerprint_tree(root)
    unchanged, differences = compare_fingerprints(before, after)
    for path_text, expected_sha in read_hashes.items():
        path = Path(path_text)
        if not path.is_file() or _sha_file(path) != expected_sha:
            unchanged = False
            differences.append("read_hash_changed:" + path_text)
    summary["readonly_files"] = read_hashes
    summary["file_count"] = len(before.get("files") or {})
    summary["tree_unchanged"] = unchanged
    summary["tree_differences"] = differences
    if not unchanged:
        raise AcceptanceError("Old run changed during read-only inspection",
                              root=str(root), differences=differences)
    return summary


def validate_output_isolation(output, old_roots):
    output = Path(output)
    if output.exists():
        raise AcceptanceBlocked("Acceptance output directory must be fresh; refuse overwrite",
                                output=str(output))
    resolved = output.resolve()
    for root in old_roots:
        old = Path(root).resolve()
        if resolved == old or resolved.is_relative_to(old) or old.is_relative_to(resolved):
            raise AcceptanceBlocked("Acceptance output overlaps an old run/evidence root",
                                    output=str(resolved), old_root=str(old))
    return output


def _model_hash(model_ref):
    if isinstance(model_ref, dict):
        return model_ref.get("model_hash")
    return getattr(model_ref, "model_hash", None)


def _path_from_artifact(source_run, value):
    if not isinstance(value, str) or not value:
        return None
    candidate = Path(value)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        candidate = source_run / candidate
        if candidate.is_file():
            return candidate
    return None


def _load_json_tracked(path, read_hashes):
    resolved = str(Path(path).resolve())
    raw = Path(path).read_bytes()
    read_hashes[resolved] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8"))


def _skill_report_value(report, model_hash):
    if not isinstance(report, dict):
        raise ValueError("Development report is not an object")
    report = report.get("report") if (set(report) == {"report", "identity", "sha", "usage"}
                                      and isinstance(report.get("report"), dict)) else report
    if report.get("model_hash") != model_hash:
        raise ValueError("Development report belongs to another model")
    if isinstance(report.get("tasks"), list):
        from self_curate.analysis.evidence import _report_hash
        if report.get("report_hash") != _report_hash(report):
            raise ValueError("Development report hash changed")
    compact = {key: report.get(key) for key in (
        "schema", "model_hash", "benchmark", "counts", "skill_counts",
        "denominator", "dev_inputs_hash", "report_hash") if key in report}
    _validate_skill_report_row(compact)
    return compact


def _nice_identity_matches(nice, model_hash):
    ref = nice.get("scoring_model_ref")
    if isinstance(ref, dict):
        for key in ("adam_model_identity", "model_hash", "weights_hash"):
            value = ref.get(key)
            if value is not None and value != model_hash:
                # weights_hash is not the composite model hash; only reject
                # fields explicitly naming model identity.
                if key in ("adam_model_identity", "model_hash"):
                    return False, f"scoring_model_ref.{key} differs from live ModelRef"
    return True, None


def validate_frozen_nice(nice, flow, model_hash):
    if not isinstance(nice, dict) or not nice:
        raise ValueError("Frozen NICE report must be a nonempty object")
    if nice.get("batch_id") != flow.get("batch_id"):
        raise ValueError("Frozen NICE report belongs to another batch")
    if list(nice.get("training_order") or []) != list(flow.get("final_order") or []):
        raise ValueError("Frozen NICE training order differs from flow final order")
    if nice.get("comparable") is not True:
        raise ValueError("Frozen NICE report is not comparable")
    if nice.get("aggregation") != "skill_conditioned_v1":
        raise ValueError("Frozen NICE report is not skill_conditioned_v1")
    if nice.get("optimizer_step_called") is not False or nice.get("weights_updated") not in (False, None):
        raise ValueError("Frozen NICE report was not read-only")
    matched, reason = _nice_identity_matches(nice, model_hash)
    if not matched:
        raise ValueError(reason)
    scores = nice.get("skill_scores")
    denominators = nice.get("skill_denominators")
    if not isinstance(scores, dict) or not scores or set(scores) != set(denominators or {}):
        raise ValueError("Frozen NICE skill score/denominator identities differ")
    for skill, value in scores.items():
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(float(value)) \
                or not -1.0 - 1e-9 <= float(value) <= 1.0 + 1e-9:
            raise ValueError("Frozen NICE skill score is invalid: " + str(skill))
        if type(denominators[skill]) is not int or denominators[skill] < 1:
            raise ValueError("Frozen NICE skill denominator is invalid: " + str(skill))
    membership = nice.get("memberships")
    sample_scores = nice.get("sample_scores")
    if not isinstance(membership, dict) or not isinstance(sample_scores, dict):
        raise ValueError("Frozen NICE report lacks sample scores/memberships")
    order = list(nice.get("training_order") or [])
    if not order or any(sample not in sample_scores or sample not in membership for sample in order):
        raise ValueError("Frozen NICE report misses a selected sample")
    for sample, row in sample_scores.items():
        if not isinstance(row, dict):
            raise ValueError("Frozen NICE sample score row is malformed")
        value = row.get("max")
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(float(value)) \
                or not -1.0 - 1e-9 <= float(value) <= 1.0 + 1e-9:
            raise ValueError("Frozen NICE sample max score is invalid")
        if not isinstance(row.get("task_scores"), dict) or not row["task_scores"]:
            raise ValueError("Frozen NICE sample row lacks task_scores")
    _validate_nice_validity_row(nice_validity_fields(nice))
    return True


def load_frozen_evidence(source_run, *, model_ref, overrides=None, read_hashes=None):
    """Load validated frozen evidence from an old server run, read-only."""
    source_run = Path(source_run)
    if not source_run.is_dir() or source_run.is_symlink():
        raise AcceptanceBlocked("Frozen source run must be a real directory",
                                path=str(source_run))
    read_hashes = read_hashes if read_hashes is not None else {}
    overrides = dict(overrides or {})
    model_hash = _model_hash(model_ref)
    if not isinstance(model_hash, str) or not model_hash:
        raise AcceptanceBlocked("Live model_ref lacks model_hash")

    dev_candidates = []
    if overrides.get("dev_report"):
        dev_candidates.append(Path(overrides["dev_report"]))
    for relative in ("initial-dev-report.json",):
        path = source_run / relative
        if path.is_file():
            dev_candidates.append(path)
    for folder in (source_run / "artifacts" / "ability_dev",
                   source_run / "after-training-artifacts" / "ability_dev"):
        if folder.is_dir():
            dev_candidates.extend(sorted(folder.glob("*.json")))
    for folder in sorted(source_run.glob("round-*/post-training-dev")):
        path = folder / "evaluation.json"
        if path.is_file():
            dev_candidates.append(path)
    seen_paths = set()
    dev_report = None
    dev_source = None
    dev_errors = []
    for path in dev_candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen_paths or not path.is_file():
            continue
        seen_paths.add(key)
        try:
            raw = _load_json_tracked(path, read_hashes)
            value = _skill_report_value(raw, model_hash)
            dev_report, dev_source = value, str(path.resolve())
            break
        except Exception as exc:
            dev_errors.append({"path": str(path), "reason": str(exc)})
    if dev_report is None:
        raise AcceptanceBlocked("No frozen development skill_report matches the live model",
                                model_hash=model_hash, tried=dev_errors[:8])

    flow_candidates = []
    if overrides.get("flow_dir"):
        flow_candidates.append((Path(overrides["flow_dir"]), overrides.get("nice_report")))
    else:
        for attempt in sorted(source_run.glob("evidence/round-*/attempt-*")):
            flow_dir = attempt / "flow"
            if (flow_dir / "flow.json").is_file() and (flow_dir / "complete.json").is_file():
                flow_candidates.append((flow_dir, attempt / "nice-analysis.json"))
    artifact_nice_index = None

    def load_artifact_nice_index():
        nonlocal artifact_nice_index
        if artifact_nice_index is not None:
            return artifact_nice_index
        artifact_nice_index = []
        for index_path in (source_run / "artifacts" / "assets-index.json",
                           source_run / "after-training-artifacts" / "assets-index.json"):
            if not index_path.is_file():
                continue
            value = _load_json_tracked(index_path, read_hashes)
            for entry in (value.get("artifacts") or {}).values():
                if entry.get("kind") != "nice_raw":
                    continue
                path = _path_from_artifact(source_run, entry.get("path"))
                if path is not None:
                    artifact_nice_index.append((path, entry.get("scope") or {}))
        return artifact_nice_index

    flow = nice = flow_dir_used = nice_source = None
    leval_report = leval_report_source_value = None
    evidence_errors = []
    for flow_dir, nice_hint in flow_candidates:
        leval_report_value = None
        leval_report_source = None
        try:
            flow_value = load_flow(flow_dir)
            for path in (flow_dir / "flow.json", flow_dir / "complete.json",
                         flow_dir / "sample-paths.jsonl"):
                if path.is_file():
                    read_hashes[str(path.resolve())] = _sha_file(path)
            if (flow_value.get("header") or {}).get("model_hash") not in (None, model_hash):
                raise ValueError("Frozen flow belongs to another model")
            if not isinstance(flow_value.get("final_order"), list) or not flow_value["final_order"]:
                raise ValueError("Frozen flow has empty final_order")
            nice_path = Path(nice_hint) if nice_hint else None
            if nice_path is not None and not nice_path.is_file():
                raise ValueError("Explicit frozen NICE report is missing")
            if nice_path is None and (Path(flow_dir).parent / "nice-analysis.json").is_file():
                nice_path = Path(flow_dir).parent / "nice-analysis.json"
            if nice_path is None:
                for candidate_path, scope in load_artifact_nice_index():
                    if scope.get("batch_id") not in (None, flow_value.get("batch_id")):
                        continue
                    raw_candidate = _load_json_tracked(candidate_path, {})
                    if raw_candidate.get("batch_id") == flow_value.get("batch_id"):
                        nice_path = candidate_path
                        break
            if nice_path is None:
                raise ValueError("No frozen NICE report for flow batch")
            nice_value = _load_json_tracked(nice_path, read_hashes)
            validate_frozen_nice(nice_value, flow_value, model_hash)
            # Form deterministic skill feedback exactly as the real Leval consumer does.
            feedback, audit = skill_feedback(
                nice_value, flow_value, trace=True, include_internal_audit=True)
            if not feedback or not feedback.get("findings"):
                raise ValueError("Frozen evidence produced no per-skill feedback")
            validate_skill_feedback(feedback, flow=flow_value, nice=nice_value)
            leval_report_value = None
            leval_report_source = None
            leval_candidate = Path(flow_dir).parent / "leval-report.json"
            if leval_candidate.is_file():
                try:
                    candidate_report = _load_json_tracked(leval_candidate, read_hashes)
                    from self_curate.analysis.evidence import validate_report
                    validate_report(candidate_report, flow_id=flow_value["flow_id"])
                    if candidate_report.get("report_hash") != digest_report(candidate_report):
                        raise ValueError("Frozen Leval report hash differs")
                    leval_report_value = candidate_report
                    leval_report_source = str(leval_candidate.resolve())
                except Exception as exc:
                    evidence_errors.append({"flow_dir": str(flow_dir),
                                            "leval_report": str(exc)})
                    leval_report_value = None
            flow, nice = flow_value, nice_value
            flow_dir_used, nice_source = str(Path(flow_dir).resolve()), str(nice_path.resolve())
            leval_report = leval_report_value
            leval_report_source_value = leval_report_source
            break
        except Exception as exc:
            evidence_errors.append({"flow_dir": str(flow_dir), "reason": str(exc)})
    if flow is None or nice is None:
        raise AcceptanceBlocked("No validated frozen flow/NICE evidence matches the live model",
                                model_hash=model_hash, tried=evidence_errors[:8])

    feedback, audit = skill_feedback(
        nice, flow, trace=True, include_internal_audit=True)
    validate_skill_feedback(feedback, flow=flow, nice=nice)

    pool_path = Path(overrides["pool"]) if overrides.get("pool") else None
    if pool_path is None or not pool_path.is_file():
        raise AcceptanceBlocked("Frozen pool path is required and must exist",
                                pool=str(pool_path) if pool_path else None)
    read_hashes[str(pool_path.resolve())] = _sha_file(pool_path)
    pool_rows = []
    for line in pool_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise AcceptanceBlocked("Frozen pool row lacks a string id", pool=str(pool_path))
        skills = row.get("skills") or []
        if not isinstance(skills, list) or any(not isinstance(s, str) or not s for s in skills):
            raise AcceptanceBlocked("Frozen pool row has invalid skills",
                                    pool=str(pool_path), row_id=row["id"])
        pool_rows.append(row)
    if not pool_rows:
        raise AcceptanceBlocked("Frozen pool is empty", pool=str(pool_path))
    skills = sorted(set((dev_report.get("skill_counts") or {}).keys())
                    | set((nice.get("skill_scores") or {}).keys()))
    if not skills:
        raise AcceptanceBlocked("Frozen evidence has no skill catalog")
    counts = {skill: sum(1 for row in pool_rows if skill in (row.get("skills") or ()))
              for skill in skills}
    quota = None
    v3_state_path = source_run / "v3-state.json"
    if v3_state_path.is_file():
        try:
            state_value = _load_json_tracked(v3_state_path, read_hashes)
            rounds = state_value.get("rounds") if isinstance(state_value, dict) else None
            if isinstance(rounds, list) and rounds and isinstance(rounds[0], dict):
                order = rounds[0].get("training_order")
                if isinstance(order, list) and order:
                    quota = len(order)
        except Exception:
            quota = None
    if not quota:
        quota = len(flow.get("final_order") or [])
    pool_summary = {
        "remaining": len(pool_rows),
        "excluded_count": 0,
        "count_note": "Frozen pool skill counts overlap for multi-label rows; acceptance does not train or re-evaluate.",
        "skill_counts": counts,
        "skills": skills,
        "quota": int(quota),
    }
    _validate_pool_summary_row(pool_summary)

    program = None
    program_source = None
    raw_program = None
    if overrides.get("program"):
        program_path = Path(overrides["program"])
        if program_path.is_file():
            raw_program = _load_json_tracked(program_path, read_hashes)
            program_source = str(program_path.resolve())
    if raw_program is None:
        protocol_path = source_run / "round-protocol-state.json"
        if protocol_path.is_file():
            try:
                protocol_state = _load_json_tracked(protocol_path, read_hashes)
                rounds = protocol_state.get("rounds") if isinstance(protocol_state, dict) else {}
                first = rounds.get("1") if isinstance(rounds, dict) else None
                if isinstance(first, dict) and isinstance(first.get("initial_program"), dict):
                    raw_program = first["initial_program"]
                    program_source = str(protocol_path.resolve()) + "#rounds.1.initial_program"
            except Exception:
                raw_program = None
    if raw_program is None:
        raise AcceptanceBlocked("Frozen parent program is required for operator/revision cases")
    try:
        program = parse_program(raw_program)
    except Exception as exc:
        raise AcceptanceBlocked("Frozen parent program is invalid", error=str(exc)) from exc
    parent_skills = sorted({skill for node in program.nodes if node.op == "SkillSelect"
                            for skill in (node.params.get("skills") or [])})
    if not parent_skills:
        parent_skills = list(skills)
    parent_skills = [skill for skill in parent_skills if skill in counts and counts[skill] > 0]
    if not parent_skills:
        raise AcceptanceBlocked("Frozen parent program skills have no remaining pool candidates")

    reading = {
        "source_run": str(source_run.resolve()),
        "model_hash": model_hash,
        "dev_report": dev_report,
        "dev_report_source": dev_source,
        "flow": flow,
        "nice": nice,
        "flow_dir": flow_dir_used,
        "nice_source": nice_source,
        "feedback": feedback,
        "leval_report": leval_report,
        "leval_report_source": leval_report_source_value,
        "feedback_audit_present": bool(audit),
        "feedback_summary": {
            "scope_hash": feedback.get("scope_hash"),
            "batch_surrogate": feedback.get("batch_surrogate"),
            "skills_low_to_high": feedback.get("skills_low_to_high"),
            "findings_count": len(feedback.get("findings") or []),
        },
        "pool_path": str(pool_path.resolve()),
        "pool_rows": pool_rows,
        "pool_summary": pool_summary,
        "program": program,
        "program_source": program_source,
        "parent_skills": parent_skills,
        "skills": skills,
        "quota": int(quota),
        "read_hashes": read_hashes,
        "note": "All frozen evidence is loaded read-only; no dev evaluation, gradient, training or NICE recomputation is run.",
    }
    return reading


def verify_read_hashes(read_hashes):
    changed = []
    for path_text, expected in sorted((read_hashes or {}).items()):
        path = Path(path_text)
        if not path.is_file() or _sha_file(path) != expected:
            changed.append(path_text)
    if changed:
        raise AcceptanceError("Frozen read-only evidence changed during acceptance",
                              changed=changed[:20])
    return True
