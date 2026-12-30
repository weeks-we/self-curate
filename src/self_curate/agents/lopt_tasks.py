"""Structured Lopt tasks for EXP002.

The role model may return free text in its reasoning, but the fields below are
the only executable channel.  Skills and operators are never inferred from
prose: an unknown ID is a hard rejection.  Program construction reuses the
deterministic ``ProgramSpec`` validator.

This module defines the protocol and validation only.  It does not call a model,
refresh signals, run a search or train.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..contracts.program import NodeSpec, ProgramSpec, parse_program
from ..contracts.types import canonical_json, digest
from ..operators.handlers import HANDLERS

TASKS = ("initial_program", "round_policy", "inner_revision")
V3_ONLY = ("inner_revision",)


def revision_evidence_index(work):
    """One finding-owned citation/support index for compiler and parent validation."""
    findings = work.get("findings")
    observations = work.get("observations") or []
    source = findings if isinstance(findings, list) and findings else observations
    index = {}
    for row in source:
        if not isinstance(row, dict):
            raise ValueError("Revision evidence row must be an object")
        key = row.get("evidence_id") or row.get("id")
        if not isinstance(key, str) or not key or key in index:
            raise ValueError("Revision evidence ID is missing or duplicated")
        supports = row.get("supports")
        if supports is None:
            supports = [row["skill"]] if row.get("skill") else []
        if not isinstance(supports, (list, tuple)) or any(not isinstance(s, str) or not s for s in supports):
            raise ValueError("Revision finding supports must be explicit skill IDs")
        index[key] = {"id": key, "supports": sorted(set(supports))}
    if source is findings:
        seen = set()
        for row in observations:
            if not isinstance(row, dict):
                raise ValueError("Revision observation index row must be an object")
            key = row.get("id") or row.get("evidence_id")
            supports = row.get("supports")
            if supports is None:
                supports = [row["skill"]] if row.get("skill") else []
            if (not isinstance(key, str) or key in seen or key not in index
                    or not isinstance(supports, (list, tuple))
                    or any(not isinstance(s, str) or not s for s in supports)
                    or sorted(set(supports)) != index[key]["supports"]):
                raise ValueError("Revision observation index contradicts the authoritative finding catalog")
            seen.add(key)
    return list(index.values())
STRATEGY_INTENT_SCHEMA = "strategy-intent-v1"
CHANGE_INTENT_SCHEMA = "change-intent-v1"
INTENTS = ("coverage", "exploration", "evidence_adjustment")
CHANGE_BASES = ("exploration", "empirical")
_AGGREGATE_ONLY_FINDINGS = {
    "skill_mean", "low_score_threshold", "low_score_group",
    "macro_mean", "zero_score_count",
}

_PROGRAM_KEYS = {"schema_version", "program_id", "parent_id", "seed", "output", "nodes"}
_NODE_KEYS = {"id", "op", "inputs", "params"}


def load_protocol(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1":
        raise ValueError("Unsupported Lopt task protocol schema")
    missing = [task for task in TASKS if task not in (payload.get("tasks") or {})]
    if missing:
        raise ValueError(f"Lopt task protocol misses tasks: {missing}")
    return payload


def protocol_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _exact(payload, required, what, *, optional=()):
    if not isinstance(payload, dict):
        raise ValueError(f"{what} must be a JSON object")
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - required - set(optional))
    if missing or unknown:
        raise ValueError(f"{what} schema mismatch; missing={missing} unknown={unknown}")


def _nonempty_text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _string_list(value, what, *, unique=True):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"{what} must be a list of non-empty strings")
    if unique and len(set(value)) != len(value):
        raise ValueError(f"{what} contains duplicates")
    return list(value)


def _visible_set(visible_evidence_ids):
    if visible_evidence_ids is None:
        return None
    return {str(v) for v in visible_evidence_ids}


def _check_refs(refs, *, visible, what):
    if not refs:
        return
    if visible is None:
        raise ValueError(f"{what}: visible evidence catalog is required to validate references")
    unknown = sorted(set(refs) - visible)
    if unknown:
        raise ValueError(f"{what} cites evidence outside the current round scope: {unknown}")


def _normalize_strategy_intent(value, *, main_skills, visible_evidence_ids):
    if not isinstance(value, dict):
        raise ValueError("strategy_intent must be an object")
    if value.get("schema_version") != STRATEGY_INTENT_SCHEMA:
        raise ValueError("Unsupported strategy_intent schema_version")
    list_keys = [k for k in ("intents", "items", "skills") if k in value]
    if len(list_keys) != 1:
        raise ValueError("strategy_intent needs exactly one list field (intents)")
    list_key = list_keys[0]
    unknown = sorted(set(value) - {"schema_version", list_key})
    if unknown:
        raise ValueError(f"strategy_intent has unknown fields: {unknown}")
    rows = value[list_key]
    if not isinstance(rows, list) or not rows:
        raise ValueError("strategy_intent needs one row per approved skill")
    visible = _visible_set(visible_evidence_ids)
    normalized, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"strategy_intent[{index}] must be an object")
        _exact(row, {"skill", "intent", "evidence_refs"}, f"strategy_intent[{index}]",
               optional={"operator_preferences", "hypothesis"})
        skill = _nonempty_text(row["skill"], f"strategy_intent[{index}].skill")
        if skill not in main_skills:
            raise ValueError(f"strategy_intent names a skill outside main_skills: {skill}")
        if skill in seen:
            raise ValueError(f"strategy_intent has duplicate rows for skill {skill}")
        seen.add(skill)
        intent = row["intent"]
        if intent not in INTENTS:
            raise ValueError(f"strategy_intent[{index}].intent must be one of {list(INTENTS)}")
        refs = _string_list(row["evidence_refs"], f"strategy_intent[{index}].evidence_refs")
        _check_refs(refs, visible=visible, what=f"strategy_intent[{index}]")
        if intent == "evidence_adjustment" and not refs:
            raise ValueError("evidence_adjustment requires current visible evidence_refs")
        preferences = row.get("operator_preferences")
        if preferences is not None:
            if not isinstance(preferences, dict) or any(not isinstance(k, str) or not k for k in preferences):
                raise ValueError(f"strategy_intent[{index}].operator_preferences must be an object")
            preferences = json.loads(json.dumps(preferences, ensure_ascii=False, allow_nan=False))
        hypothesis = row.get("hypothesis")
        if hypothesis is not None:
            hypothesis = _nonempty_text(hypothesis, f"strategy_intent[{index}].hypothesis")
        item = {"skill": skill, "intent": intent, "evidence_refs": refs}
        if preferences is not None:
            item["operator_preferences"] = preferences
        if hypothesis is not None:
            item["hypothesis"] = hypothesis
        normalized.append(item)
    missing = sorted(set(main_skills) - seen)
    if missing:
        raise ValueError(f"strategy_intent misses approved skills: {missing}")
    order = {skill: i for i, skill in enumerate(main_skills)}
    normalized.sort(key=lambda row: order[row["skill"]])
    return {"schema_version": STRATEGY_INTENT_SCHEMA, "intents": normalized}


def _normalize_change_intent(value, *, main_skills, visible_evidence_ids,
                             finding_catalog=None, no_change=False):
    if not isinstance(value, dict):
        raise ValueError("change_intent must be an object")
    if value.get("schema_version") != CHANGE_INTENT_SCHEMA:
        raise ValueError("Unsupported change_intent schema_version")
    if no_change:
        _exact(value, {"schema_version", "changes"}, "change_intent",
               optional={"basis", "expected_effect", "evidence_refs"})
        if value["changes"] != []:
            raise ValueError("no_change must declare an empty change_intent.changes list")
        normalized = {"schema_version": CHANGE_INTENT_SCHEMA, "changes": []}
        if "basis" in value:
            if value["basis"] not in ("insufficient_evidence", "exploration", "empirical"):
                raise ValueError("no_change change_intent basis is unsupported")
            normalized["basis"] = value["basis"]
        if "expected_effect" in value:
            normalized["expected_effect"] = _nonempty_text(
                value["expected_effect"], "change_intent.expected_effect")
        if "evidence_refs" in value:
            refs = _string_list(value["evidence_refs"], "change_intent.evidence_refs")
            _check_refs(refs, visible=_visible_set(visible_evidence_ids),
                        what="change_intent.evidence_refs")
            normalized["evidence_refs"] = refs
        return normalized
    # Accept canonical changes list; also normalize a single top-level change
    # only when it declares exactly one target skill. No prose is parsed.
    if "changes" not in value and "target_skill" in value:
        row = {k: v for k, v in value.items() if k not in ("schema_version", "target_skill")}
        row["target_skill"] = value["target_skill"]
        value = {"schema_version": value["schema_version"], "changes": [row]}
    _exact(value, {"schema_version", "changes"}, "change_intent")
    rows = value["changes"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("A changed program needs at least one change_intent row")
    visible = _visible_set(visible_evidence_ids)
    catalog = {str(k): v for k, v in (finding_catalog or {}).items()}
    normalized, targets = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"change_intent[{index}] must be an object")
        row = dict(row)
        for canonical, aliases in {
                "target_skill": ("skill",),
                "operation_type": ("operation", "operation_category"),
                "evidence_refs": ("evidence_references",),
                "expected_effect": ("expected_measurable_effect",),
                "basis": ("evidence_basis",),
        }.items():
            for alias in aliases:
                if canonical not in row and alias in row:
                    row[canonical] = row.pop(alias)
        _exact(row, {"target_skill", "operation_type", "evidence_refs", "basis",
                     "unverified", "expected_effect"}, f"change_intent[{index}]",
               optional={"hypothesis"})
        skill = _nonempty_text(row["target_skill"], f"change_intent[{index}].target_skill")
        if skill not in main_skills:
            raise ValueError(f"change_intent names a skill outside the round's main skills: {skill}")
        if skill in targets:
            raise ValueError(f"change_intent lists target skill more than once: {skill}")
        targets.add(skill)
        operation = _nonempty_text(row["operation_type"], f"change_intent[{index}].operation_type")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", operation):
            raise ValueError(f"change_intent[{index}].operation_type is not a bounded category")
        refs = _string_list(row["evidence_refs"], f"change_intent[{index}].evidence_refs")
        _check_refs(refs, visible=visible, what=f"change_intent[{index}]")
        basis = row["basis"]
        if basis not in CHANGE_BASES:
            raise ValueError(f"change_intent[{index}].basis must be exploration or empirical")
        if type(row["unverified"]) is not bool:
            raise ValueError(f"change_intent[{index}].unverified must be boolean")
        if basis == "exploration" and row["unverified"] is not True:
            raise ValueError("Exploration changes must be marked unverified=true")
        if basis == "empirical" and not refs:
            raise ValueError("Empirical changes require visible evidence_refs")
        expected = _nonempty_text(row["expected_effect"], f"change_intent[{index}].expected_effect")
        hypothesis = row.get("hypothesis")
        if hypothesis is not None:
            hypothesis = _nonempty_text(hypothesis, f"change_intent[{index}].hypothesis")
        # A low-score mean alone cannot establish a proved NLL/entropy direction.
        prose = " ".join(v for v in (operation, expected, hypothesis or "") if v).lower()
        metric_claim = ("nll" in prose or "entropy" in prose or "?" in prose)
        proven_claim = any(word in prose for word in (
            "proven", "proves", "proved", "established caus", "??", "???"))
        if metric_claim and proven_claim:
            raise ValueError(
                "A low-score aggregate cannot establish a proved NLL/entropy direction; "
                "mark the change as an unverified hypothesis")
        if basis == "empirical" and catalog and metric_claim:
            supported = [catalog.get(ref) for ref in refs]
            if all(isinstance(f, dict) and f.get("statement_type") in _AGGREGATE_ONLY_FINDINGS
                   for f in supported):
                raise ValueError(
                    "Only aggregate score findings cannot establish an NLL/entropy direction; "
                    "use exploration or cite measured metric/path evidence")
        item = {
            "target_skill": skill,
            "operation_type": operation,
            "evidence_refs": refs,
            "basis": basis,
            "unverified": row["unverified"],
            "expected_effect": expected,
        }
        if hypothesis is not None:
            item["hypothesis"] = hypothesis
        normalized.append(item)
    return {"schema_version": CHANGE_INTENT_SCHEMA, "changes": normalized}


def _program(payload, *, expected_parent_id):
    _exact(payload, _PROGRAM_KEYS, "program")
    if payload["schema_version"] != "1":
        raise ValueError("Unsupported ProgramSpec schema")
    if expected_parent_id is None:
        if payload["parent_id"] is not None:
            raise ValueError("The initial program must have parent_id=null")
    elif payload["parent_id"] != expected_parent_id:
        raise ValueError("Revised program parent_id does not match the supplied parent")
    if not isinstance(payload["nodes"], list) or not payload["nodes"]:
        raise ValueError("Program needs a non-empty nodes list")
    nodes = []
    for node in payload["nodes"]:
        _exact(node, _NODE_KEYS, "node")
        if node["op"] not in HANDLERS:
            raise ValueError(f"Unknown operator: {node['op']!r}")
        if not isinstance(node["params"], dict):
            raise ValueError("Node params must be an object")
        nodes.append(
            NodeSpec(
                id=node["id"],
                op=node["op"],
                inputs=tuple(node["inputs"]),
                params_json=canonical_json(node["params"]),
            )
        )
    return ProgramSpec(
        program_id=payload["program_id"],
        nodes=tuple(nodes),
        output=payload["output"],
        seed=payload["seed"],
        parent_id=payload["parent_id"],
    )


def validate_initial_program(payload, *, policy_hash=None, skills=None,
                             require_policy_hash=True):
    required = {"task", "program", "rationale", "hypothesis", "cited_feedback_id"}
    if require_policy_hash or "policy_hash" in payload:
        required.add("policy_hash")
    _exact(payload, required, "initial_program")
    if payload["task"] != "initial_program":
        raise ValueError("Expected task=initial_program")
    for key in ("rationale", "hypothesis", "cited_feedback_id"):
        _nonempty_text(payload[key], key)
    if require_policy_hash or "policy_hash" in payload:
        _nonempty_text(payload["policy_hash"], "policy_hash")
        if policy_hash is not None and payload["policy_hash"] != policy_hash:
            raise ValueError("initial_program policy_hash does not bind the approved round_policy")
    program = _program(payload["program"], expected_parent_id=None)
    result = {
        "task": payload["task"],
        "program": program,
        "rationale": payload["rationale"],
        "hypothesis": payload["hypothesis"],
        "cited_feedback_id": payload["cited_feedback_id"],
    }
    if "policy_hash" in payload:
        result["policy_hash"] = payload["policy_hash"]
    if skills:
        from ..search.skill_direction import branch_summary, skill_branches
        skill_branches(program, skills)
        result["branch_summary"] = branch_summary(program, skills)
    result["program_hash"] = program.recipe_hash
    return result


def validate_round_focus(main_skills, skill_catalog, round_index):
    """Later rounds focus on a subset; rows may carry additional skill labels."""
    catalog = set(skill_catalog)
    if round_index is not None and int(round_index) > 1 and len(catalog) > 1:
        if set(main_skills) >= catalog:
            raise ValueError('Later rounds require a nonempty proper subset of skills; '
                             'use accepted-model feedback, not all-skill coverage')


def validate_skill_union_coverage(main_skills, remaining_skill_sets, quota):
    """Deduplicate multi-label skill overlap before checking quota capacity."""
    selected = set(main_skills)
    if not selected:
        raise ValueError("At least one main skill is required for quota coverage")
    capacity = sum(bool(selected.intersection(tags))
                   for tags in (remaining_skill_sets or ()))
    if capacity < int(quota):
        raise ValueError(
            f"Filtered eligible union supports only {capacity} distinct candidates "
            f"for quota {int(quota)}; overlapping labels are not double-counted")
    return capacity


def validate_round_policy(payload, *, skill_ids, visible_evidence_ids=None,
                          quota=None, pool_counts=None, require_strategy_intent=True):
    required = {"task", "main_skills", "policy", "rationale", "cited_feedback_id"}
    if require_strategy_intent or "strategy_intent" in payload:
        required.add("strategy_intent")
    _exact(payload, required, "round_policy")
    if payload["task"] != "round_policy":
        raise ValueError("Expected task=round_policy")
    known = set(skill_ids)
    skills = payload["main_skills"]
    if not isinstance(skills, list) or not skills:
        raise ValueError("main_skills must be a non-empty list")
    if any(not isinstance(item, str) for item in skills):
        raise ValueError("main_skills must contain strings")
    unknown = sorted(set(skills) - known)
    if unknown:
        raise ValueError(f"main_skills contains IDs outside the supplied catalog: {unknown}")
    if len(set(skills)) != len(skills):
        raise ValueError("main_skills contains duplicates")
    if quota is not None and len(skills) > int(quota):
        raise ValueError(f"More main skill branches ({len(skills)}) than the round quota ({quota})")
    if pool_counts is not None:
        empty = [s for s in skills if int((pool_counts or {}).get(s) or 0) <= 0]
        if empty:
            raise ValueError(f"Selected skills have no remaining candidates: {empty}")
    for key in ("policy", "rationale", "cited_feedback_id"):
        _nonempty_text(payload[key], key)
    result = {
        "task": payload["task"],
        "main_skills": list(skills),
        "policy": payload["policy"],
        "rationale": payload["rationale"],
        "cited_feedback_id": payload["cited_feedback_id"],
    }
    if require_strategy_intent or "strategy_intent" in payload:
        intent = _normalize_strategy_intent(
            payload["strategy_intent"], main_skills=skills,
            visible_evidence_ids=visible_evidence_ids)
        # Deduplicated skill union must support the quota before real filtering.
        result["strategy_intent"] = intent
    return result


def validate_inner_revision(payload, *, parent_program, mode="V3", attempt_index=1,
                            max_attempts=5, main_skills=None, visible_evidence_ids=None,
                            finding_catalog=None, require_change_intent=True):
    required = {"task", "parent_program_id", "parent_recipe_hash", "program",
                "change_summary", "hypothesis", "cited_feedback_id"}
    if require_change_intent or "change_intent" in payload:
        required.add("change_intent")
    _exact(
        payload,
        required,
        "inner_revision",
        optional={"cited_report_hash", "cited_observation_ids", "no_change",
                  "expected_flow_change", "validation_metric"},
    )
    if payload["task"] != "inner_revision":
        raise ValueError("Expected task=inner_revision")
    if mode != "V3":
        raise ValueError("inner_revision is allowed only in V3")
    if not (1 <= int(attempt_index) <= int(max_attempts)):
        raise ValueError("attempt_index is outside the frozen attempt budget")
    if payload["parent_program_id"] != parent_program.program_id:
        raise ValueError("parent_program_id does not match the parent")
    if payload["parent_recipe_hash"] != parent_program.recipe_hash:
        raise ValueError("parent_recipe_hash does not match the parent")
    if "no_change" in payload and type(payload["no_change"]) is not bool:
        raise ValueError("no_change must be boolean")
    no_change = bool(payload.get("no_change"))
    program = _program(payload["program"], expected_parent_id=(
        parent_program.parent_id if no_change else parent_program.program_id))
    if no_change and program.to_dict() != parent_program.to_dict():
        raise ValueError("no_change must retain the exact parent program")
    if no_change is False and program.recipe_hash == parent_program.recipe_hash:
        raise ValueError("An unchanged recipe must use no_change=true and the exact parent")
    if "cited_observation_ids" in payload and not (
            isinstance(payload["cited_observation_ids"], list)
            and all(isinstance(v, str) for v in payload["cited_observation_ids"])):
        raise ValueError("cited_observation_ids must be a list of text IDs")
    for key in ("expected_flow_change", "validation_metric", "cited_report_hash"):
        if key in payload and (not isinstance(payload[key], str) or not payload[key].strip()):
            raise ValueError(f"{key} must be non-empty text")
    for key in ("change_summary", "hypothesis", "cited_feedback_id"):
        _nonempty_text(payload[key], key)
    skills = tuple(main_skills) if main_skills is not None else tuple(
        s for n in parent_program.nodes if n.op == "SkillSelect"
        for s in n.params.get("skills", ()))
    change_intent = None
    if require_change_intent or "change_intent" in payload:
        change_intent = _normalize_change_intent(
            payload["change_intent"], main_skills=skills,
            visible_evidence_ids=visible_evidence_ids,
            finding_catalog=finding_catalog, no_change=no_change)
    actual_changed = []
    if skills:
        from ..analysis.revision_feedback import changed_branches
        actual_changed = sorted(changed_branches(parent_program, program, skills))
    if not no_change and not actual_changed:
        raise ValueError("A changed revision must affect at least one declared skill branch")
    if change_intent is not None and not no_change:
        declared = {row["target_skill"] for row in change_intent["changes"]}
        if declared != set(actual_changed):
            raise ValueError(
                "change_intent target skills differ from actual program_diff affected branches; "
                f"declared={sorted(declared)} actual={actual_changed}")
    if no_change and actual_changed:
        raise ValueError("no_change changed branch behavior")
    result = {
        "task": payload["task"],
        "program": program,
        "program_hash": program.recipe_hash,
        "parent_program_id": payload["parent_program_id"],
        "parent_recipe_hash": payload["parent_recipe_hash"],
        "change_summary": payload["change_summary"],
        "hypothesis": payload["hypothesis"],
        "cited_feedback_id": payload["cited_feedback_id"],
        "no_change": no_change,
        "changed_branches": actual_changed,
    }
    if "cited_observation_ids" in payload:
        result["cited_observation_ids"] = list(payload["cited_observation_ids"])
    if "cited_report_hash" in payload:
        result["cited_report_hash"] = payload["cited_report_hash"]
    if "expected_flow_change" in payload:
        result["expected_flow_change"] = payload["expected_flow_change"]
    if "validation_metric" in payload:
        result["validation_metric"] = payload["validation_metric"]
    if change_intent is not None:
        result["change_intent"] = change_intent
    return result
