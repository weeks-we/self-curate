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
from pathlib import Path

from ..contracts.program import NodeSpec, ProgramSpec
from ..contracts.types import canonical_json
from ..operators.handlers import HANDLERS

TASKS = ("initial_program", "round_policy", "inner_revision")
V3_ONLY = ("inner_revision",)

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


def validate_initial_program(payload):
    _exact(payload, {"task", "program", "rationale", "hypothesis", "cited_feedback_id"}, "initial_program")
    if payload["task"] != "initial_program":
        raise ValueError("Expected task=initial_program")
    for key in ("rationale", "hypothesis", "cited_feedback_id"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    program = _program(payload["program"], expected_parent_id=None)
    return {
        "task": payload["task"],
        "program": program,
        "program_hash": program.recipe_hash,
        "rationale": payload["rationale"],
        "hypothesis": payload["hypothesis"],
        "cited_feedback_id": payload["cited_feedback_id"],
    }


def validate_round_policy(payload, *, skill_ids):
    _exact(payload, {"task", "main_skills", "policy", "rationale", "cited_feedback_id"}, "round_policy")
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
    for key in ("policy", "rationale", "cited_feedback_id"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    return {
        "task": payload["task"],
        "main_skills": list(skills),
        "policy": payload["policy"],
        "rationale": payload["rationale"],
        "cited_feedback_id": payload["cited_feedback_id"],
    }


def validate_inner_revision(payload, *, parent_program, mode="V3", attempt_index=1, max_attempts=5):
    _exact(
        payload,
        {"task", "parent_program_id", "parent_recipe_hash", "program", "change_summary", "hypothesis", "cited_feedback_id"},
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
    program = _program(payload["program"], expected_parent_id=(
        parent_program.parent_id if payload.get("no_change") else parent_program.program_id))
    if payload.get("no_change") and program.recipe_hash != parent_program.recipe_hash:
        raise ValueError("no_change must retain the exact parent program")
    if "cited_observation_ids" in payload and not (
            isinstance(payload["cited_observation_ids"], list)
            and all(isinstance(v, str) for v in payload["cited_observation_ids"])):
        raise ValueError("cited_observation_ids must be a list of text IDs")
    for key in ("expected_flow_change", "validation_metric", "cited_report_hash"):
        if key in payload and (not isinstance(payload[key], str) or not payload[key].strip()):
            raise ValueError(f"{key} must be non-empty text")
    for key in ("change_summary", "hypothesis", "cited_feedback_id"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    return {
        "task": payload["task"],
        "program": program,
        "program_hash": program.recipe_hash,
        "parent_program_id": payload["parent_program_id"],
        "parent_recipe_hash": payload["parent_recipe_hash"],
        "change_summary": payload["change_summary"],
        "hypothesis": payload["hypothesis"],
        "cited_feedback_id": payload["cited_feedback_id"],
    }
