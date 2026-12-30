"""Deterministic execution diagnostics, evidence investigation and role tools.

The module owns calculations and evidence validation.  Agents may choose which
bounded tool to call, but they cannot invent numeric facts or access arbitrary
files/benchmarks.  Every tool observation is stored with the question, parameters
and citation identity.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path

from self_curate.contracts import ArtifactRef, digest
from self_curate.contracts.types import require
from self_curate.contracts.program import parse_program
from self_curate.contracts.selection import verify_batch
from self_curate.data.pool import write_json
from self_curate.operators import prepare_selection
from self_curate.agents.side_effects import (
    LegacyCallableService, SideEffectError, SideEffectInFlight, SideEffectReceipt,
    SideEffectUnknown,
)

from .sample_flow import SampleFlowQuery, build_flow, load_flow, publish_flow, sample_events, verify_flow

SCHEMA_DIAG = "exp002-lexec-diagnostic-v1"
SCHEMA_REPORT = "exp002-evidence-report-v1"
SCHEMA_DEV = "exp002-dev-report-v1"


def _hash(value):
    return digest(value)


def _report_hash(report):
    # Normalize tuples/floats exactly as the JSON persistence round-trip does.
    body = {k: v for k, v in report.items() if k != "report_hash"}
    normalized = json.loads(json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return digest(normalized)


def build_dev_report(*, model_hash, benchmark, tasks, dev_inputs_hash=None):
    """Build a task-level development report from deterministic execution rows."""
    rows = []
    skill_counts = {}
    seen = set()
    for row in tasks:
        task_id = row.get("task_id")
        require(task_id is not None and str(task_id).strip() and str(task_id) not in seen,
                "Development task ID missing or duplicated")
        seen.add(str(task_id))
        require(type(row.get("passed")) is bool, "Development passed must be boolean")
        value = row["passed"]
        skills = row.get("skills")
        if skills is None and row.get("skill") is not None:
            skills = [row.get("skill")]
        require(isinstance(skills, (list, tuple, type(None))), "Invalid development skills")
        skills = list(skills or [])
        require(all(isinstance(s, str) and s.strip() for s in skills)
                and len(set(skills)) == len(skills), "Invalid or duplicate development skill")
        for skill in skills:
            stat = skill_counts.setdefault(skill, {"tasks": 0, "passed": 0})
            stat["tasks"] += 1
            stat["passed"] += int(value)
        rows.append({
            "task_id": str(row["task_id"]),
            "skills": skills,
            "passed": value,
            "status": row.get("status") or ("passed" if value else "wrong"),
            "output_tokens": row.get("output_tokens"),
            "max_tokens": row.get("max_tokens"),
            "truncated": bool(row.get("truncated", False)),
            "empty": bool(row.get("empty", False)),
            "format_error": bool(row.get("format_error", False)),
            **({"checker_error": True} if row.get("checker_error") else {}),
            "score": row.get("score"),
        })
    report = {
        "schema": SCHEMA_DEV,
        "model_hash": str(model_hash),
        "benchmark": str(benchmark),
        "tasks": rows,
        "skill_counts": {k: {**v, "rate": v["passed"] / v["tasks"] if v["tasks"] else None}
                         for k, v in sorted(skill_counts.items())},
        "counts": {
            "tasks": len(rows),
            "passed": sum(row["passed"] for row in rows),
            "truncated": sum(row["truncated"] for row in rows),
            "empty": sum(row["empty"] for row in rows),
            "format_error": sum(row["format_error"] for row in rows),
        },
        "denominator": len(rows),
    }
    if dev_inputs_hash is not None:
        report["dev_inputs_hash"] = dev_inputs_hash
    report["report_hash"] = _report_hash(report)
    return report


class LexecStepRunner:
    """Node-by-node driver passed into the real ``execute_program`` loop."""

    def __init__(self):
        self.steps = []
        self.stopped = None

    def __call__(self, node, traces, values):
        trace = traces[-1]
        ids = list(trace.output_ids)
        step = {
            "node_id": node.id, "operator": node.op,
            "inputs": len({i for _, source in trace.inputs for i in source}),
            "outputs": len(ids), "unique_outputs": len(set(ids)),
            "exclusions": len(trace.exclusions),
            "status": "ok" if len(ids) == len(set(ids)) else "duplicate_ids",
        }
        self.steps.append(step)
        if len(ids) != len(set(ids)):
            self.stopped = "duplicate_ids"
            raise ValueError("Duplicate IDs after node " + node.id)
        return "continue"


class LexecWorkflow:
    """Deterministic Lexec workflow over a real flow and batch."""

    def __init__(self, *, flow, view, batch, quota=None, supplemental_service=None,
                 supplement_budget=0):
        self.flow = flow
        self.view = view
        self.batch = batch
        self.query = SampleFlowQuery(flow)
        self.quota = int(quota) if quota is not None else len(flow.get("final_order") or [])
        self.supplemental_service = supplemental_service
        self.supplement_budget = int(supplement_budget)
        self.supplement_calls = 0
        self.calls = []

    def preflight(self):
        checks = {
            "flow": self.query.verify(view=self.view, batch=self.batch),
            "batch_size": len(self.batch.training_order) == self.quota,
            "unique_training_ids": len(set(self.batch.training_order)) == len(self.batch.training_order),
            "pool_subset": set(self.batch.training_order).issubset(set(self.view.data_ids)),
            "order_matches_flow": list(self.batch.training_order) == list(self.flow.get("final_order") or []),
        }
        return {"status": "ok" if all(checks.values()) else "blocked",
                "checks": checks, "flow_id": self.flow["flow_id"],
                "batch_id": self.batch.batch_id, "quota": self.quota}

    def diagnose(self):
        """Find the first node that can explain a shortfall; do not guess cause."""
        preflight = self.preflight()
        nodes = self.flow["nodes"]
        problems = []
        if preflight["status"] != "ok":
            for name, ok in preflight["checks"].items():
                if not ok:
                    problems.append({"type": "IDENTITY_OR_COUNT", "check": name,
                                     "node_id": None, "impact": None})
        final_count = len(self.flow.get("final_order") or [])
        if final_count < self.quota:
            culprit = None
            for node in nodes:
                if node["counts"]["outputs"] < self.quota and node["counts"]["exclusions"]:
                    culprit = node
                    break
            problems.append({
                "type": "SHORTFALL",
                "node_id": culprit["node_id"] if culprit else nodes[-1]["node_id"],
                "impact": self.quota - final_count,
                "evidence": {
                    "node_counts": None if culprit is None else culprit["counts"],
                    "exclusions": None if culprit is None else culprit["exclusions"][:8],
                },
                "examined": [
                    {"node_id": n["node_id"], "outputs": n["counts"]["outputs"],
                     "exclusions": n["counts"]["exclusions"]}
                    for n in nodes
                ],
                "allowed_actions": ["diagnose_node", "request_recompute", "return_to_lopt"],
            })
        # Missing metric versions at any node are a real diagnostic, not zero.
        for node in nodes:
            missing = []
            for cell in node["metrics"]:
                if any(signal["missing"] for signal in cell["signals"]):
                    missing.append(cell["data_id"])
            if missing:
                problems.append({
                    "type": "MISSING_METRIC_CELL",
                    "node_id": node["node_id"],
                    "impact": len(missing),
                    "evidence": {"example_ids": missing[:5]},
                    "examined": ["metric_coverage"],
                    "allowed_actions": ["request_recompute", "return_to_lopt"],
                })
        return {
            "schema": SCHEMA_DIAG,
            "status": "blocked" if problems else "completed",
            "node_id": problems[0]["node_id"] if problems else None,
            "problems": problems,
            "preflight": preflight,
            "evidence_ref": {"flow_id": self.flow["flow_id"], "batch_id": self.batch.batch_id},
            "summary": "shortfall/metric diagnostics are deterministic; agent interpretation is not a pass",
        }

    def request_recompute(self, *, node_id, data_ids, reason):
        request = {"node_id": str(node_id), "data_ids": list(data_ids)[:32],
                   "reason": str(reason), "budget": self.supplement_budget,
                   "calls_used": self.supplement_calls}
        if not data_ids:
            raise ValueError("Recompute request needs data IDs")
        if self.supplement_calls >= self.supplement_budget:
            result = {"status": "blocked", "code": "BUDGET_EXHAUSTED", "request": request}
        elif self.supplemental_service is None:
            result = {"status": "blocked", "code": "NO_AUTHORIZED_SERVICE",
                      "request": request, "gap": "no diagnostic recompute service configured"}
        else:
            self.supplement_calls += 1
            result = {"status": "completed", "request": request,
                      "observation": self.supplemental_service(request)}
        self.calls.append({"tool": "request_recompute", "request": request, "result": result})
        return result

    def authorize_recompute(self, *, request):
        """Authorize one operation at the existing computation-service budget."""
        if self.supplement_calls >= self.supplement_budget:
            return {"status": "blocked", "code": "BUDGET_EXHAUSTED", "request": request}
        if self.supplemental_service is None:
            return {"status": "blocked", "code": "NO_AUTHORIZED_SERVICE",
                    "request": request, "gap": "no diagnostic recompute service configured"}
        self.supplement_calls += 1
        return {"status": "authorized", "request": request}


class LevalInvestigator:
    """Multi-step bounded investigation over evaluation, flow and exposure."""

    def __init__(self, *, flow, view, batch, before_report=None, after_report=None,
                 training_exposure=None):
        self.flow = flow
        self.view = view
        self.batch = batch
        self.query = SampleFlowQuery(flow)
        self.before = before_report
        self.after = after_report
        self.training_exposure = training_exposure
        self.questions = []

    def _record(self, question, tool, params, observation, evidence, conclusion, more):
        item = {"question": question, "tool": tool, "params": params,
                "observation": observation, "evidence": evidence,
                "conclusion": conclusion, "needs_more": bool(more)}
        self.questions.append(item)
        return item

    def evaluate_validity(self):
        rows = (self.after or {}).get("tasks") or []
        counts = (self.after or {}).get("counts") or {}
        problems = []
        if not rows:
            problems.append("NO_TASK_ROWS")
        if counts.get("tasks") != len(rows):
            problems.append("DENOMINATOR_MISMATCH")
        if any(row.get("status") == "failed" for row in rows):
            problems.append("JUDGE_OR_EXECUTION_FAILURE")
        obs = {"task_count": len(rows), "counts": counts,
               "problems": problems, "report_hash": (self.after or {}).get("report_hash")}
        evidence = ([{"kind": "dev_report", "report_hash": self.after.get("report_hash")}]
                    if self.after else [])
        return self._record("Is the development evaluation valid and complete?",
                            "evaluation_summary", {}, obs, evidence,
                            "valid" if not problems else "invalid_or_incomplete", bool(problems))

    def evaluate_change(self):
        if not self.before or not self.after:
            return self._record("What changed between before and after?",
                                "skill_changes", {}, {"available": False},
                                [], "insufficient: before/after report missing", True)
        before = {(row.get("task_id")): row for row in self.before.get("tasks", [])}
        after = {(row.get("task_id")): row for row in self.after.get("tasks", [])}
        common = sorted(set(before) & set(after))
        flips = []
        for task_id in common:
            if before[task_id].get("passed") != after[task_id].get("passed"):
                flips.append({"task_id": task_id, "before": before[task_id].get("passed"),
                              "after": after[task_id].get("passed"),
                              "skills": after[task_id].get("skills")})
        skill = {}
        for task_id in common:
            for name in after[task_id].get("skills", []):
                row = skill.setdefault(name, {"tasks": 0, "before_passed": 0, "after_passed": 0})
                row["tasks"] += 1
                row["before_passed"] += int(before[task_id].get("passed"))
                row["after_passed"] += int(after[task_id].get("passed"))
        obs = {"common_tasks": len(common), "flips": flips[:32], "flip_count": len(flips),
               "skills": skill, "before_hash": self.before.get("report_hash"),
               "after_hash": self.after.get("report_hash")}
        evidence = [{"kind": "dev_report", "report_hash": self.before.get("report_hash")},
                    {"kind": "dev_report", "report_hash": self.after.get("report_hash")}]
        return self._record("What is the scale and location of the change?", "skill_changes",
                            {"common_only": True}, obs, evidence,
                            "measured; no causal claim", False)

    def evaluate_output_failures(self):
        rows = (self.after or {}).get("tasks") or []
        failures = [row for row in rows if row.get("truncated") or row.get("empty") or row.get("format_error") or row.get("status") == "failed"]
        obs = {"count": len(failures), "examples": failures[:16],
               "denominator": len(rows)}
        evidence = ([{"kind": "dev_report", "report_hash": self.after.get("report_hash")}]
                    if self.after else [])
        return self._record("Are output failures concentrated enough to explain the change?",
                            "output_failures", {}, obs, evidence,
                            "output failure slice available" if failures else "no output failures observed",
                            False)

    def evaluate_exposure(self):
        exposure = self.training_exposure or {"available": False}
        obs = {"available": bool(exposure.get("available", True)),
               "summary": exposure.get("summary") if isinstance(exposure, dict) else None,
               "actual_ids": len(exposure.get("ids", [])) if isinstance(exposure, dict) else 0}
        evidence = ([{"kind": "training_exposure", "hash": _hash(self.training_exposure)}]
                    if self.training_exposure is not None else [])
        return self._record("What did training actually consume?", "training_exposure", {}, obs,
                            evidence,
                            "actual exposure measured" if obs["available"] else "exposure unavailable",
                            not obs["available"])

    def evaluate_screening(self):
        # Link skill/coverage changes to the first node where those IDs disappear.
        before = self.before or {}
        after = self.after or {}
        declined = []
        for skill, row in (after.get("skill_counts") or {}).items():
            old = (before.get("skill_counts") or {}).get(skill) or {}
            if row.get("rate") is not None and old.get("rate") is not None and row["rate"] < old["rate"]:
                declined.append(skill)
        links = []
        for skill in declined:
            nodes = []
            for node in self.flow["nodes"]:
                ids = node["output_ids"]
                supported = [i for i in ids if skill in ((next((c for c in node["metrics"] if c["data_id"] == i), {}) or {}).get("static", {}).get("skills") or [])]
                excluded = [row for row in node["exclusions"] if any(i == row["data_id"] for i in node["input_ids"])]
                if supported or excluded:
                    nodes.append({"node_id": node["node_id"], "operator": node["operator"],
                                  "supporting_ids": len(supported), "exclusions": len(excluded)})
            links.append({"skill": skill, "nodes": nodes})
        obs = {"declined_skills": declined, "links": links,
               "caution": "correlation only; node is not established as causal"}
        return self._record("Where in the filtering path did the relevant coverage change?",
                            "group_stats", {"fields": ["skills"]}, obs,
                            [{"kind": "flow", "flow_id": self.flow["flow_id"]}],
                            "screening path identified for review", bool(declined))

    def investigate(self):
        self.evaluate_validity()
        self.evaluate_change()
        self.evaluate_output_failures()
        self.evaluate_exposure()
        self.evaluate_screening()
        observations = [q for q in self.questions if q["conclusion"].startswith(("valid", "measured", "actual", "output", "screening", "no "))]
        unresolved = [q["question"] for q in self.questions if q["needs_more"]]
        hypotheses = []
        if any(q["tool"] == "output_failures" and q["observation"].get("count") for q in self.questions):
            hypotheses.append({"hypothesis": "output/truncation failures may contribute to lower scores",
                               "support": "output failure slice", "against": "not proven causal"})
        if any(q["tool"] == "skill_changes" and q["observation"].get("flip_count") for q in self.questions):
            hypotheses.append({"hypothesis": "selection/exposure distribution may explain skill-specific flips",
                               "support": "task flips and skill denominators", "against": "single-run correlation, no intervention"})
        report = {
            "schema": SCHEMA_REPORT,
            "flow_id": self.flow["flow_id"],
            "batch_id": self.batch.batch_id,
            "observations": observations,
            "hypotheses": hypotheses,
            "unresolved": unresolved,
            "recommended_changes": self.recommended_changes(),
            "insufficient_evidence": bool(unresolved) and not hypotheses,
            "questions": self.questions,
        }
        # Normalize exactly to the JSON persisted form before sealing the hash.
        report = json.loads(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))
        report["report_hash"] = _report_hash(report)
        validate_report(report, self)
        return report

    def recommended_changes(self):
        changes = []
        for question in self.questions:
            if question["tool"] == "skill_changes" and question["observation"].get("flip_count"):
                changes.append({"action": "review_selection_path", "field": "skills",
                                "reason": "skill-specific flips need a controlled rerun",
                                "requires_verification": True})
        if any(q["tool"] == "output_failures" and q["observation"].get("count") for q in self.questions):
            changes.append({"action": "review_output_failure_filter", "field": "status",
                            "reason": "output failures are concentrated in the result slice",
                            "requires_verification": True})
            changes.append({"action": "review_selection_path", "field": "method",
                            "reason": "a controlled selection rerun is needed before attributing output failures",
                            "requires_verification": True})
        return changes


def validate_report(report, investigator=None, *, flow_id=None):
    if report.get("schema") != SCHEMA_REPORT:
        raise ValueError("Unsupported evidence report")
    if report.get("report_hash") != _report_hash(report):
        raise ValueError("Evidence report hash changed")
    if not isinstance(report.get("observations"), list) or not isinstance(report.get("hypotheses"), list):
        raise ValueError("Evidence report lacks observations/hypotheses")
    current_protocol = bool(report.get("skill_feedback") or report.get("scope_hash")
                            or report.get("cited_evidence_ids"))
    if current_protocol and any(isinstance(item, str)
                                for item in report.get("observations") or ()):
        raise ValueError("Current protocol rejects plain-text observations without finding IDs")
    feedback = report.get("skill_feedback")
    if feedback is not None:
        validate_skill_feedback(feedback)
        if report.get("scope_hash") is not None and feedback.get("scope_hash") != report["scope_hash"]:
            raise ValueError("Report scope hash differs from its skill feedback")
        visible_ids = {row["evidence_id"] for row in feedback.get("findings") or ()
                       if isinstance(row, dict) and row.get("evidence_id")}
        if report.get("scope_hash") is not None and feedback.get("scope_hash") != report["scope_hash"]:
            raise ValueError("Report scope differs from deterministic feedback")
        for item in report.get("observations") or ():
            if isinstance(item, dict):
                eid = item.get("evidence_id", item.get("finding_id"))
                if eid is not None and eid not in visible_ids:
                    raise ValueError("Report observations cite an unknown or out-of-scope finding ID")
                if (item.get("sample_scope") == "single_example"
                        and eid in visible_ids
                        and any(word in str(item.get("conclusion") or "").lower()
                                for word in ("all samples", "overall", "population", "every sample",
                                             "??", "??", "????"))):
                    raise ValueError("Single example cannot be presented as a population finding")
                if eid is not None:
                    finding = next(row for row in feedback["findings"]
                                   if row.get("evidence_id") == eid)
                    if (finding.get("quality_known") is False
                            and any(word in str(item.get("conclusion") or "").lower()
                                    for word in ("low quality", "lower quality", "worse",
                                                 "inferior", "??", "???", "???", "??"))):
                        raise ValueError("Unscored excluded samples have unknown quality")
        for eid in report.get("finding_ids") or ():
            if eid not in visible_ids:
                raise ValueError("Report cited an unknown or out-of-scope finding ID")
        for eid in report.get("cited_evidence_ids") or ():
            if eid not in visible_ids:
                raise ValueError("Report citation list names an unknown or out-of-scope finding ID")
    if flow_id is not None:
        for question in report.get("questions", []):
            for ref in question.get("evidence", []):
                if ref.get("kind") == "flow" and ref.get("flow_id") != flow_id:
                    raise ValueError("Evidence citation points to another flow")
    if investigator is not None:
        known_reports = {x.get("report_hash") for x in (investigator.before, investigator.after) if x}
        known_exposure = _hash(investigator.training_exposure) if investigator.training_exposure is not None else None
        for question in report.get("questions", []):
            for ref in question.get("evidence", []):
                if ref.get("kind") == "flow" and ref.get("flow_id") != investigator.flow["flow_id"]:
                    raise ValueError("Evidence citation points to another flow")
                if ref.get("kind") == "dev_report" and ref.get("report_hash") not in known_reports:
                    raise ValueError("Evidence citation points to an unknown development report")
                if ref.get("kind") == "training_exposure" and ref.get("hash") != known_exposure:
                    raise ValueError("Evidence citation points to another exposure record")
    return True


def analyze_nice(*, flow, influence_scores, task_directions, excluded_ids,
                 training_exposure=None, batch_surrogate=None, influence_available=None):
    """NICE analysis without inventing excluded-sample influence."""
    if influence_available is True and not influence_scores:
        raise ValueError("NICE analysis cannot claim availability with empty influence scores")
    included = set(flow.get("final_order") or [])
    scores = {i: float(v) for i, v in (influence_scores or {}).items() if i in included and v is not None}
    excluded = [i for i in excluded_ids if i not in included]
    skill = Counter()
    for node in flow["nodes"]:
        for cell in node["metrics"]:
            if cell["data_id"] in scores:
                for name in cell["static"].get("skills") or []:
                    skill[name] += 1
    report = {
        "schema": "exp002-nice-analysis-v1",
        "flow_id": flow["flow_id"],
        "included_count": len(included),
        "influence_count": len(scores),
        "excluded_count": len(excluded),
        "excluded_influence_computed": False,
        "excluded_claim": "NOT_EVALUATED; excluded samples were not assigned NICE influence",
        "included_influence": scores,
        "influence_available": bool(scores) if influence_available is None else bool(influence_available),
        "analysis_status": "complete" if scores else "no_influence_available",
        "batch_surrogate": batch_surrogate,
        "batch_surrogate_name": "framework-nice-batch-mean-max-v1" if batch_surrogate is not None else None,
        "skill_counts": dict(sorted(skill.items())),
        "task_directions": list(task_directions or []),
        "training_exposure": training_exposure,
        "caution": "selecting only included scores cannot establish that excluded samples are worse",
    }
    report["analysis_hash"] = _hash(report)
    return report






def score_only_report(report, nice):
    """Derive bounded feedback from a validated NICE batch, never from role text."""
    import math
    validate_report(report)
    score = nice.get("batch_surrogate")
    if (report.get("insufficient_evidence") is not True or nice.get("comparable") is not True
            or not report.get("batch_id") or nice.get("batch_id") != report["batch_id"]
            or type(score) not in (int, float) or not math.isfinite(score)):
        raise ValueError("Score-only feedback requires matching comparable NICE results")
    feedback = {"batch_surrogate": score, "comparable": True}
    for key in ("actual_total_rollouts", "valid_direction_count", "zero_reward_count"):
        if type(nice.get(key)) is int:
            feedback[key] = nice[key]
    counts = nice.get("skill_denominators")
    if isinstance(counts, dict) and all(type(v) is int and v >= 0 for v in counts.values()):
        feedback["skill_denominators"] = dict(counts)
    result = dict(report, feedback_only=True, measured_feedback=feedback,
                  observations=[], questions=[], hypotheses=[], recommended_changes=[],
                  stage_answers=[])
    result["report_hash"] = _report_hash(result)
    validate_report(result)
    return result


def nice_validity_fields(report):
    """Explicit NICE counts/denominators; no M-as-total ambiguity."""
    task_ids = list(report.get("task_ids") or ())
    sample_scores = report.get("sample_scores") or {}
    skill_to_task = {str(skill): list(ids) for skill, ids in
                     (report.get("skill_to_task") or {}).items()}
    m = int(report.get("rollouts_per_task") or report.get("denominator") or 0)
    unique_tasks = len(set(task_ids))
    expected = unique_tasks * m
    actual = report.get("actual_total_rollouts")
    actual = int(actual) if actual is not None else None
    return {
        "evaluation_role": "nice_target",
        "skill_task_counts": {k: len(v) for k, v in skill_to_task.items()},
        "skill_mapping_status": "available" if skill_to_task else "unavailable",
        "unique_task_count": unique_tasks,
        "skill_membership_task_count": len(task_ids),
        "rollouts_per_task": m,
        "expected_total_rollouts": expected,
        "actual_total_rollouts": actual,
        "normalization_divisor_per_task": report.get("denominator"),
        "reward_count": report.get("reward_count"),
        "zero_reward_count": report.get("zero_reward_count"),
        "valid_direction_count": report.get("valid_direction_count"),
        "missing_sample_count": len(report.get("missing_samples") or []),
        "comparable": report.get("comparable"),
        "reason": report.get("reason"),
        "batch_id": report.get("batch_id"),
        "protocol": report.get("aggregation"),
        "check_count": len(report.get("checks") or []),
        "field_guide": {
            "rollouts_per_task": "M; not the total number of rollouts",
            "expected_total_rollouts": "unique_task_count * M",
            "actual_total_rollouts": "actual completed rollouts",
            "normalization_divisor_per_task": "fixed denominator inside each target",
        },
    }


def skill_rows(report, skill):
    """Return the exact nonzero within-skill maxima used by skill_conditioned_v1."""
    import math
    tasks = (report.get("skill_to_task") or {}).get(skill)
    if not tasks:
        return None
    pairs = []
    for key, labels in report["memberships"].items():
        if skill not in labels:
            continue
        scores = report["sample_scores"][key]["task_scores"]
        value = max(float(scores[t]) for t in tasks)
        if not math.isfinite(value):
            raise ValueError("Nonfinite within-skill score")
        if value != 0:
            pairs.append((value, key))
    if len(pairs) != report["skill_denominators"][skill] or not pairs:
        raise ValueError("Skill coverage disagrees with NICE")
    if not math.isclose(math.fsum(v for v, _ in pairs) / len(pairs),
                        report["skill_scores"][skill], abs_tol=1e-12):
        raise ValueError("Within-skill mean disagrees with NICE")
    return sorted(pairs)


EVIDENCE_SCOPE_SCHEMA = "framework-evidence-scope-v1"
EVIDENCE_FINDING_SCHEMA = "framework-evidence-finding-v1"
SKILL_FEEDBACK_SCHEMA = "framework-skill-feedback-v1"


def evidence_scope(flow, nice=None):
    """Scope identity bound into every deterministic finding."""
    header = flow.get("header") or {}
    batch = flow.get("final_batch") or {}
    nice = nice or {}
    return {
        "schema": EVIDENCE_SCOPE_SCHEMA,
        "run_id": header.get("run_id"),
        "outer_round": header.get("outer_round"),
        "inner_attempt": header.get("inner_attempt"),
        "execution_id": header.get("execution_id"),
        "execution_hash": header.get("execution_hash") or flow.get("execution_hash"),
        "flow_id": flow.get("flow_id"),
        "batch_id": nice.get("batch_id") or flow.get("batch_id") or batch.get("batch_id"),
        "program_hash": (nice.get("program_hash") or header.get("program_hash")
                         or flow.get("program_hash")),
        "model_hash": header.get("model_hash") or header.get("reference_model"),
        "input_snapshot_hash": header.get("input_snapshot_hash"),
        "snapshot_hash": batch.get("snapshot_hash"),
    }


def _finding(scope_hash, body):
    clean = json.loads(json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return {
        "schema": EVIDENCE_FINDING_SCHEMA,
        "evidence_id": "evi-" + digest({"scope_hash": scope_hash, "finding": clean}),
        "scope_hash": scope_hash,
        **clean,
    }


def _finding_body(statement_type, *, skill=None, source_branch=None, node_id=None,
                  numerator=None, denominator=None, statistic=None, value=None,
                  low_cutoff=None, sample_scope=None, path_group=None,
                  route=None, data_id=None, supports=(), scored=True,
                  quality_known=True, extra=None):
    body = {
        "statement_type": statement_type,
        "skill": skill,
        "node_id": node_id,
        "source_branch": source_branch,
        "numerator": numerator,
        "denominator": denominator,
        "statistic": statistic,
        "value": value,
        "low_cutoff": low_cutoff,
        "sample_scope": sample_scope,
        "path_group": path_group,
        "route": route,
        "data_id": data_id,
        "supports": sorted(set(s for s in supports if s)),
        "scored": bool(scored),
        "quality_known": bool(quality_known),
    }
    if extra:
        body.update(extra)
    return body


def _aggregate_body(body):
    """Role-visible aggregate projection; trace keys are omitted entirely."""
    allowed = (
        "statement_type", "skill", "numerator", "denominator", "statistic", "value",
        "low_cutoff", "sample_scope", "supports", "scored", "quality_known",
        "zero_score_count", "total_membership_count", "zero_score_policy", "note",
    )
    return {key: body[key] for key in allowed if key in body}


def _visible_finding(scope_hash, body):
    return _finding(scope_hash, _aggregate_body(body))


def _internal_finding(scope_hash, body, internal):
    finding = _finding(scope_hash, body)
    finding["internal"] = json.loads(json.dumps(
        internal, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return finding


def compact_finding_rows(findings):
    """Bounded role projection of the full machine provenance table."""
    keys = ("evidence_id", "statement_type", "skill", "supports", "numerator",
            "denominator", "statistic", "value", "low_cutoff", "sample_scope",
            "node_id", "source_branch", "path_group", "route", "data_id",
            "scored", "quality_known", "zero_score_count", "total_membership_count",
            "low_group_count")
    rows = []
    for finding in findings or ():
        if not isinstance(finding, dict) or not finding.get("evidence_id"):
            continue
        row = {key: finding[key] for key in keys
               if key in finding and finding[key] is not None}
        if finding.get("example"):
            row["example"] = True
        rows.append(row)
    return rows


def project_role_evidence_work(work):
    """Explicit bounded role view; full evidence remains with the coordinator."""
    stage = work.get("task_card_id") or work.get("task")
    if stage not in ("leval_nice_validity", "leval_distribution", "leval_trace",
                     "leval_evidence", "inner_revision"):
        return work
    findings = work.get("findings") or []
    existing = work.get("evidence_projection")
    if isinstance(existing, dict) and existing.get("schema") == "role-evidence-view-v1":
        if (existing.get("stage") != stage or existing.get("visible_hash") != digest(findings)
                or existing.get("visible_count") != len(findings)):
            raise ValueError("Role evidence projection identity changed")
        return work
    if len(findings) <= 64 and len(json.dumps(findings, ensure_ascii=False)) <= 24000:
        return work
    trace_types = {"representative_example", "route_count", "source_branch_count",
                   "low_group_source_branch_count"}
    aggregate, groups = [], {}
    trace = work.get("trace_enabled") is not False
    trace_stage = stage in ("leval_trace", "leval_evidence", "inner_revision")
    permitted = (set(work["visible_finding_ids"])
                 if "visible_finding_ids" in work else None)
    for row in findings:
        if permitted is not None and row.get("evidence_id") not in permitted:
            continue
        kind = row.get("statement_type")
        is_trace = kind in trace_types or any(row.get(k) is not None
                    for k in ("data_id", "path_group", "route", "node_id"))
        if not is_trace:
            aggregate.append(row)
        elif trace and trace_stage:
            groups.setdefault((kind, row.get("skill")), []).append(row)
    feedback = work.get("skill_feedback") or (work.get("evidence_report") or {}).get("skill_feedback") or {}
    representatives = {row.get("evidence_ids", {}).get("low_example")
                       for row in feedback.get("skills_low_to_high", [])}
    if trace and trace_stage:
        representatives.update(c["route_id"] for c in feedback.get("route_contrasts", ()))
    selected = list(aggregate)
    for (kind, skill), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        pinned = [r for r in rows if r.get("evidence_id") in representatives]
        if pinned:
            selected.extend(pinned)
            continue
        def priority(row):
            value = row.get("value") if kind == "representative_example" else row.get("numerator")
            valid = type(value) in (int, float) and math.isfinite(value)
            return (not valid, (value if kind == "representative_example" else -value)
                    if valid else 0, str(row.get("evidence_id")))
        selected.append(min(rows, key=priority))
    visible_ids = {row["evidence_id"] for row in selected}
    source_ids = {row["evidence_id"] for row in findings}
    aggregate_ids = {row["evidence_id"] for row in findings
                     if row.get("statement_type") not in trace_types
                     and not any(row.get(k) is not None for k in
                                 ("data_id", "path_group", "route", "node_id"))}
    projected = dict(work)
    projected["findings"] = [row for row in findings if row["evidence_id"] in visible_ids]
    if "visible_finding_ids" in work:
        projected["visible_finding_ids"] = [row["evidence_id"] for row in projected["findings"]]
    if "observations" in work:
        # Lopt's observation index mirrors findings; real tool receipts stay intact.
        projected["observations"] = [row for row in work["observations"]
            if not isinstance(row, dict) or row.get("id") not in source_ids
            or row.get("id") in visible_ids]
    projected["evidence_projection"] = {
        "schema": "role-evidence-view-v1", "stage": stage,
        "source_count": len(findings), "visible_count": len(projected["findings"]),
        "source_hash": digest(findings), "visible_hash": digest(projected["findings"]),
        "complete_aggregate_statistics": aggregate_ids <= visible_ids,
        "trace_selection": "pinned_low_example_and_contrast_else_largest_per_type_per_skill",
        "full_catalog_preserved_by_coordinator": True,
    }
    projected["work_notes"] = (str(work.get("work_notes") or "") +
        " This is an explicit program-selected evidence view, not the full finding catalog. "
        "All authorized aggregate statistics are retained. Trace-stage detail selects each skill's "
        "bound low example and largest supported count for each route/branch finding type. "
        "Unshown detail is not zero or absent. Use allowed bounded tools for further evidence; "
        "otherwise report an unresolved gap. Do not infer whole-catalog claims from examples.")
    return projected


def route_concentrations(feedback, flow):
    """Compare disjoint selected routes within one scored skill. No excluded-row inference."""
    from collections import defaultdict
    routes = defaultdict(list)
    for f in feedback.get("findings", ()):
        if f.get("statement_type") == "route_count":
            routes[f["skill"]].append(f)
    if not routes:
        return []
    if feedback.get("scope_hash") != digest(evidence_scope(flow)):
        raise ValueError("Route comparison scope mismatch")
    nodes = {n["node_id"]: n for n in flow["nodes"]}
    bypass = ((flow["nodes"][-1].get("details") or {}).get("length_policy") or {}).get("skipped")
    ranked = []
    for row in feedback["skills_low_to_high"]:
        skill = row["skill"]
        group = routes.get(skill, [])
        if not group:
            continue
        total, low = row["n"], row["low_n"]
        if (sum(f["numerator"] for f in group) != total
                or sum(f["low_group_count"] for f in group) != low):
            raise ValueError("Selected route totals disagree with skill denominator")
        for f in group:
            n, k = f["numerator"], f["low_group_count"]
            rest = total - n
            if min(n, rest) < 5 or k * total <= low * n:
                continue
            chain, source_skills, settings = [], [], {}
            for key in f["route"]:
                node = nodes[key]
                op = node["operator"]
                if op == "SkillSelect":
                    source_skills.extend(node["params"].get("skills", []))
                if op in ("QualityGate", "BudgetPack", "MixAllocate", "SkillSelect"):
                    continue
                if bypass and op == "LengthSelect":
                    continue
                if all(key in other["route"] for other in group):
                    continue
                if len(chain) < 4:
                    settings[key] = {k:v for k,v in node["params"].items() if v is not None and k in (
                        "scope","scale","interval","rank_direction","keep_fraction","threshold",
                        "method","size","max_per_task","context_token_range","supervised_token_range")}
                chain.append([key, op])
            excess = k - n * low / total
            ranked.append(dict(scored_skill=skill, route_id=f["evidence_id"],
                               low_of_n=[k,n], other_low_of_n=[low-k,rest],
                               gap_pp=round(100*(k/n-(low-k)/rest),2),
                               source_skills=source_skills, settings=settings,
                               excess=round(excess,3), candidates=chain[:4],
                               omitted_nodes=max(0,len(chain)-4)))
    ranked.sort(key=lambda c: (-c["excess"], -c["gap_pp"], c["route_id"]))
    return ranked


def slim_skill_feedback(feedback, *, flow=None):
    """Drop duplicated full findings/path tables from the role work payload."""
    if not feedback:
        return {}
    keep = {key: feedback[key] for key in ("schema", "scope_hash", "batch_surrogate")
            if key in feedback}
    rows = []
    for row in feedback.get("skills_low_to_high") or ():
        if not isinstance(row, dict):
            continue
        item = {key: row[key] for key in (
            "skill", "mean", "n", "vs_macro", "low_n", "low_mean", "low_cutoff",
            "at_or_below", "negative_rate", "evidence_ids", "low_by_selected_branch",
            "top_routes", "lowest")
            if key in row}
        rows.append(item)
    keep["skills_low_to_high"] = rows
    if flow is not None:
        keep["route_contrasts"] = route_concentrations(feedback, flow)[:3]
    if feedback.get("revision_comparison") is not None:
        keep["revision_comparison"] = feedback["revision_comparison"]
    return keep


def validate_skill_feedback(feedback, *, flow=None, nice=None, expected_scope_hash=None):
    """Validate feedback schema, scope binding and every finding identity."""
    if not isinstance(feedback, dict) or feedback.get("schema") != SKILL_FEEDBACK_SCHEMA:
        raise ValueError("Unsupported skill feedback schema")
    scope_hash = feedback.get("scope_hash")
    if not isinstance(scope_hash, str) or len(scope_hash) != 64:
        raise ValueError("Skill feedback lacks a bound scope hash")
    if expected_scope_hash is not None and scope_hash != expected_scope_hash:
        raise ValueError("Skill feedback belongs to another execution scope")
    if flow is not None:
        if feedback.get("flow_id") is not None and feedback.get("flow_id") != flow.get("flow_id"):
            raise ValueError("Skill feedback flow_id differs from the executed flow")
        if feedback.get("scope") is not None and feedback["scope"] != evidence_scope(
                flow, nice):
            raise ValueError("Skill feedback scope differs from the executed flow")
    if flow is not None and nice is not None:
        if scope_hash != digest(evidence_scope(flow, nice)):
            raise ValueError("Skill feedback scope hash differs from the supplied flow/NICE report")
    findings = feedback.get("findings")
    if not isinstance(findings, list) or not findings:
        raise ValueError("Skill feedback lacks deterministic findings")
    seen = set()
    for finding in findings:
        if not isinstance(finding, dict) or finding.get("schema") != EVIDENCE_FINDING_SCHEMA:
            raise ValueError("Unsupported deterministic finding schema")
        evidence_id = finding.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.startswith("evi-"):
            raise ValueError("Finding lacks a valid evidence_id")
        if finding.get("scope_hash") != scope_hash:
            raise ValueError("Finding scope differs from feedback scope")
        if evidence_id in seen:
            raise ValueError("Duplicate deterministic finding identity")
        seen.add(evidence_id)
        body = {k: v for k, v in finding.items()
                if k not in ("evidence_id", "schema", "scope_hash", "internal")}
        expected = "evi-" + digest({"scope_hash": scope_hash, "finding": body})
        if evidence_id != expected:
            raise ValueError("Finding evidence_id does not bind its statement and scope")
        if not isinstance(finding.get("statement_type"), str) or not finding["statement_type"]:
            raise ValueError("Finding lacks statement_type")
    return True


def skill_feedback(nice, flow, *, trace, decisions=(), include_internal_audit=False):
    """Separate bounded role feedback from the complete internal audit.

    ``trace=False`` gives roles only aggregate findings and scoring schema.
    Full paths, sample IDs, source branches and events remain in the returned
    internal audit only when explicitly requested by operator code.
    """
    import math
    scores = nice.get("skill_scores") or {}
    if not scores or nice.get("aggregation") != "skill_conditioned_v1":
        return {}, None
    if nice["batch_id"] != flow["batch_id"] or nice["comparable"] is not True:
        raise ValueError("Skill feedback requires the evaluated batch")
    macro = nice["batch_surrogate"]
    if not math.isclose(math.fsum(scores.values()) / len(scores), macro, abs_tol=1e-12):
        raise ValueError("Skill macro disagrees with NICE")
    scope = evidence_scope(flow, nice)
    scope_hash = digest(scope)
    ranking, tails, scored = [], {}, {}
    for skill, mean in sorted(scores.items(), key=lambda kv: (kv[1], kv[0])):
        row = {"skill": skill, "mean": mean, "n": nice["skill_denominators"][skill],
               "vs_macro": ("equal" if math.isclose(mean, macro, rel_tol=0.0, abs_tol=1e-12)
                            else "above" if mean > macro else "below")}
        ranking.append(row)
        pairs = skill_rows(nice, skill)
        if pairs:
            tail = pairs[:(len(pairs) + 3) // 4]
            tails[skill] = [(v, key) for v, key in pairs if v <= tail[-1][0]]
            row.update(low_n=len(tails[skill]),
                       low_mean=math.fsum(v for v, _ in tails[skill]) / len(tails[skill]))
            scored[skill] = pairs
            row.update(low_cutoff=tail[-1][0], at_or_below=len(tails[skill]),
                       negative_rate=sum(v < 0 for v, _ in pairs) / len(pairs))
    # Aggregate evidence is generated from the full validated skill table.
    aggregate_visible, aggregate_internal, contracts = [], [], []
    macro_body = _finding_body(
        "macro_mean", numerator=math.fsum(scores.values()), denominator=len(scores),
        statistic="equal_weight_skill_macro_mean_v1", value=macro,
        sample_scope="all_valid_scored_skills", supports=sorted(scores))
    macro_visible = _visible_finding(scope_hash, macro_body)
    aggregate_visible.append(macro_visible)
    aggregate_internal.append(_internal_finding(
        scope_hash, _aggregate_body(macro_body),
        {"scope": scope, "valid_skills": sorted(scores)}))
    for row in ranking:
        skill = row["skill"]
        pairs = scored.get(skill) or []
        denom = len(pairs)
        membership_keys = {key for key, labels in (nice.get("memberships") or {}).items()
                           if skill in (labels or ())}
        zero_count = max(0, len(membership_keys) - denom)
        row["evidence_ids"] = {}
        mean_body = _finding_body(
            "skill_mean", skill=skill, numerator=math.fsum(v for v, _ in pairs),
            denominator=denom, statistic="mean_nonzero_within_skill_max_v1",
            value=row["mean"], sample_scope="all_scored_members_with_skill",
            supports=[skill],
            extra={"zero_score_count": zero_count,
                   "total_membership_count": denom + zero_count,
                   "zero_score_policy": "excluded_from_mean_preserved_as_count"})
        mean_visible = _visible_finding(scope_hash, mean_body)
        aggregate_visible.append(mean_visible)
        row["evidence_ids"]["skill_mean"] = mean_visible["evidence_id"]
        aggregate_internal.append(_internal_finding(
            scope_hash, _aggregate_body(mean_body), {
                "scope": scope, "sample_ids": [key for _, key in pairs],
                "zero_score_sample_ids": sorted(membership_keys - {k for _, k in pairs}),
                "low_cutoff": row.get("low_cutoff")}))
        contracts.append({"skill": skill, "denominator": denom,
                          "zero_score_count": zero_count,
                          "low_cutoff": row.get("low_cutoff"),
                          "at_or_below": row.get("at_or_below"),
                          "low_n": row.get("low_n")})
        if pairs:
            cutoff_body = _finding_body(
                "low_score_threshold", skill=skill, numerator=row["at_or_below"],
                denominator=denom, statistic="lowest_quartile_inclusive_ties_cutoff_v1",
                value=row["low_cutoff"], low_cutoff=row["low_cutoff"],
                sample_scope="lowest_quartile_inclusive_ties", supports=[skill])
            cutoff_visible = _visible_finding(scope_hash, cutoff_body)
            aggregate_visible.append(cutoff_visible)
            row["evidence_ids"]["low_threshold"] = cutoff_visible["evidence_id"]
            group_body = _finding_body(
                "low_score_group", skill=skill, numerator=len(tails[skill]),
                denominator=denom, statistic="low_group_mean_v1",
                value=row["low_mean"], low_cutoff=row["low_cutoff"],
                sample_scope="lowest_quartile_inclusive_ties", supports=[skill])
            group_visible = _visible_finding(scope_hash, group_body)
            aggregate_visible.append(group_visible)
            row["evidence_ids"]["low_group"] = group_visible["evidence_id"]
            aggregate_internal.append(_internal_finding(
                scope_hash, _aggregate_body(cutoff_body), {
                    "scope": scope, "sample_ids": [key for _, key in tails[skill]],
                    "cutoff": row["low_cutoff"], "ties_included": True}))
            aggregate_internal.append(_internal_finding(
                scope_hash, _aggregate_body(group_body), {
                    "scope": scope, "sample_ids": [key for _, key in tails[skill]],
                    "scores": [value for value, _ in tails[skill]]}))
    # Unscored excluded samples are explicitly unknown quality.
    all_events = sample_events(flow) if (trace or include_internal_audit) else {}
    unscored = _unscored_excluded_detail(flow, all_events, scored) if (trace or include_internal_audit) else {"count": 0, "samples": []}
    if unscored["count"]:
        unscored_body = _finding_body(
            "unscored_excluded_count", numerator=unscored["count"],
            denominator=len(flow.get("final_order") or ()) or None,
            statistic="excluded_rows_without_nice_score_v1", value=None,
            sample_scope="unscored_excluded_quality_unknown", supports=[],
            scored=False, quality_known=False,
            extra={"note": "Unscored excluded samples have unknown NICE quality"})
        aggregate_visible.append(_visible_finding(scope_hash, unscored_body))
        aggregate_internal.append(_internal_finding(
            scope_hash, _aggregate_body(unscored_body),
            {"scope": scope, "samples": unscored["samples"]}))
    summary = {
        "schema": SKILL_FEEDBACK_SCHEMA,
        "scope_hash": scope_hash,
        "batch_surrogate": macro,
        "skills_low_to_high": ranking,
        "findings": list(aggregate_visible),
        "evidence_provenance": {"schema": "framework-evidence-table-v1",
                                "scope_hash": scope_hash, "skills": contracts,
                                "full_table_internal": True},
    }
    if trace:
        summary["scope"] = scope
    trace_visible, trace_internal_id_updates = [], {}
    if trace:
        if list(flow["final_order"]) != list(nice["training_order"]):
            raise ValueError("Trace order differs from NICE batch")
        events = sample_events(flow, {key for pairs in scored.values() for _, key in pairs})
        owners = {m["data_id"]: m["branch"] for m in (flow.get("final_batch") or {}).get("members", ())}
        paths, path_events = {}, {}
        for key in {key for pairs in scored.values() for _, key in pairs}:
            if owners:
                if key not in owners or not any(e["operator"] == "BudgetPack" and e["output"]
                                                for e in events.get(key, [])):
                    raise ValueError("Scored row lacks a verified final selection")
                selected = [e["source"] for e in events[key]
                            if e["operator"] == "MixAllocate" and e["output"]]
                if selected and selected != [owners[key]]:
                    raise ValueError("Selection branch disagrees with evaluated manifest")
            key_events = events.get(key, [])
            path_events[key] = key_events
            chain = []
            for event in reversed(key_events):
                if not event["output"] or (chain and chain[-1]["source"] not in (None, event["node_id"])):
                    continue
                chain.append(event)
            paths[key] = [{"node": e["node_id"], "output_position": e["output_position"]}
                          for e in reversed(chain)]
        nodes_view = {n["node_id"]: {k: n[k] for k in
                      ("operator", "parents", "params", "counts")} for n in flow["nodes"]}
        for decision in decisions:
            node = nodes_view.get(decision.get("node_id"))
            if node is not None:
                node.setdefault("lexec", []).append(dict(decision))
        route_stats, source_counts = {}, {}
        for row in ranking:
            skill = row["skill"]
            tail = tails.get(skill)
            if not tail:
                continue
            # representative example is one sample, never a population.
            example = _finding(scope_hash, _finding_body(
                "representative_example", skill=skill, numerator=1, denominator=1,
                statistic="single_low_score_example_v1", value=tail[0][0],
                low_cutoff=row["low_cutoff"], sample_scope="single_example",
                data_id=tail[0][1], supports=[skill], extra={"example": True}))
            trace_visible.append(example)
            row["evidence_ids"]["low_example"] = example["evidence_id"]
            trace_internal_id_updates[example["evidence_id"]] = {
                "scope": scope, "path": paths[tail[0][1]], "events": path_events[tail[0][1]],
                "sample_scope": "single_example"}
            groups = {}
            for value, key in scored[skill]:
                route = tuple(p["node"] for p in paths[key])
                groups.setdefault(route, []).append(value)
            stats = []
            for route, values in groups.items():
                low = sum(v <= row["low_cutoff"] for v in values)
                stats.append({"nodes": list(route), "n": len(values), "count": low,
                              "low_rate": low / len(values),
                              "mean": math.fsum(values) / len(values)})
            stats.sort(key=lambda r: (-r["low_rate"], -r["n"], r["nodes"]))
            route_stats[skill] = stats
            row["top_routes"] = stats[:2]
            row["lowest"] = {"data_id": tail[0][1], "score": tail[0][0],
                             "nodes": [p["node"] for p in paths[tail[0][1]]]}
            sources = Counter(next((event["source"] for event in path_events[key]
                                    if event["operator"] == "MixAllocate" and event["output"]), None)
                              for _, key in tail)
            if None not in sources:
                row["low_by_selected_branch"] = dict(sources)
            source_all, source_low = Counter(), Counter()
            route_counts, route_low = Counter(), Counter()
            for value, key in scored[skill]:
                branch = next((e["source"] for e in path_events[key]
                               if e["operator"] == "MixAllocate" and e["output"]), None)
                source_all[branch] += 1
                if value <= row["low_cutoff"]:
                    source_low[branch] += 1
                route = tuple(p["node"] for p in paths[key])
                route_counts[route] += 1
                if value <= row["low_cutoff"]:
                    route_low[route] += 1
            source_counts[skill] = {"all": {str(k): v for k, v in source_all.items()},
                                    "low_group": {str(k): v for k, v in source_low.items()}}
            if None not in source_all:
                for branch in sorted(source_all, key=str):
                    body = _finding_body(
                        "source_branch_count", skill=skill, source_branch=branch,
                        numerator=source_all[branch], denominator=len(scored[skill]),
                        statistic="scored_rows_by_selected_source_branch_v1",
                        value=source_all[branch], sample_scope="all_scored_members_with_skill",
                        supports=[skill], extra={"low_group_count": source_low[branch]})
                    f = _finding(scope_hash, body)
                    trace_visible.append(f)
                    trace_internal_id_updates[f["evidence_id"]] = {"scope": scope}
                for branch in sorted(source_low, key=str):
                    body = _finding_body(
                        "low_group_source_branch_count", skill=skill, source_branch=branch,
                        numerator=source_low[branch], denominator=len(tails[skill]),
                        statistic="low_group_rows_by_selected_source_branch_v1",
                        value=source_low[branch], low_cutoff=row["low_cutoff"],
                        sample_scope="lowest_quartile_inclusive_ties", supports=[skill])
                    f = _finding(scope_hash, body)
                    trace_visible.append(f)
                    trace_internal_id_updates[f["evidence_id"]] = {"scope": scope}
            for route in sorted(route_counts):
                body = _finding_body(
                    "route_count", skill=skill, numerator=route_counts[route],
                    denominator=len(scored[skill]),
                    statistic="scored_rows_by_selected_route_v1", value=route_counts[route],
                    low_cutoff=row["low_cutoff"], sample_scope="all_scored_members_with_skill",
                    route=list(route), path_group=list(route), supports=[skill],
                    extra={"low_group_count": route_low[route],
                           "low_group_denominator": len(tails[skill])})
                f = _finding(scope_hash, body)
                trace_visible.append(f)
                trace_internal_id_updates[f["evidence_id"]] = {"scope": scope}
        summary["findings"] = list(aggregate_visible) + trace_visible
        summary["operators"] = {nid: item["operator"] for nid, item in nodes_view.items()}
        summary["skill_filters"] = {nid: item["params"].get("skills", [])
                                    for nid, item in nodes_view.items()
                                    if item["operator"] == "SkillSelect"}
    if not trace and not include_internal_audit:
        return summary, None
    # Internal audit always binds scope, full findings, raw paths and events.
    internal_findings = list(aggregate_internal)
    if trace:
        internal_findings.extend(_internal_finding(
            scope_hash, {k: v for k, v in f.items()
                         if k not in ("schema", "evidence_id", "scope_hash")},
            {**trace_internal_id_updates.get(f["evidence_id"], {"scope": scope}),
             "finding_id": f["evidence_id"]})
            for f in trace_visible)
    audit = {
        "flow_id": flow["flow_id"], "batch_id": flow["batch_id"],
        "scope": scope, "scope_hash": scope_hash, "nodes": nodes_view if trace else {},
        "findings": internal_findings, "low_quartile": {},
        "route_stats": route_stats if trace else {},
        "source_branch_counts": source_counts if trace else {},
        "representative_samples": {},
        "unscored_excluded": unscored,
    }
    if trace:
        for row in ranking:
            skill = row["skill"]
            if skill not in tails:
                continue
            audit["low_quartile"][skill] = [
                {"data_id": key, "score": value, "path": paths[key],
                 "events": path_events[key]} for value, key in tails[skill]]
            audit["representative_samples"][skill] = {
                "data_id": tails[skill][0][1], "score": tails[skill][0][0],
                "sample_scope": "single_example",
                "finding_id": row["evidence_ids"].get("low_example")}
        summary["trace_hash"] = digest(audit)
    return summary, audit


def _unscored_excluded_detail(flow, events, scored):
    scored_ids = {key for pairs in scored.values() for _, key in pairs}
    excluded = {}
    for node in flow.get("nodes", ()):
        for row in node.get("exclusions", ()):
            if row.get("data_id") not in scored_ids:
                excluded.setdefault(row.get("data_id"), []).append(
                    {"node_id": node.get("node_id"), "reason": row.get("reason"),
                     "detail": row.get("detail")})
    return {"count": len(excluded), "quality_known": False,
            "note": "Excluded samples without NICE scores have unknown quality",
            "samples": [{"data_id": key, "exclusions": value}
                        for key, value in sorted(excluded.items())]}


def nice_distribution(report, *, skills=None, bins=None):
    """Versioned text-only NICE distribution and subset_lower_tail_v1 objective.

    Overall rows use global maxima. Skill-conditioned sections use nonzero
    within-skill maxima. Incomparable reports return objective=None.
    """
    import math
    scores = report.get("sample_scores") or {}
    memberships = report.get("memberships") or {}
    rows = []
    for sample_id, item in scores.items():
        value = item.get("max") if isinstance(item, dict) else item
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("NICE distribution rejects NaN/Inf score: " + str(sample_id))
        rows.append({"sample_id": sample_id, "score": value,
                     "memberships": list(memberships.get(sample_id) or ())})
    if report.get("comparable") is False or report.get("batch_surrogate") is None:
        return {"schema": "nice-distribution-v1", "comparable": False,
                "reason": report.get("reason") or "INCOMPARABLE",
                "objective": None, "rows": rows,
                "objective_id": "subset_lower_tail_v1", "approved": False}
    if not rows:
        return {"schema": "nice-distribution-v1", "comparable": False,
                "reason": "NO_SAMPLE_SCORES", "objective": None, "rows": [],
                "objective_id": "subset_lower_tail_v1", "approved": False}
    values = sorted(row["score"] for row in rows)

    def quantile(sorted_values, q):
        if not sorted_values:
            return None
        position = (len(sorted_values) - 1) * q
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return sorted_values[lower]
        return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)

    n = len(values)
    mean = math.fsum(values) / n
    variance = math.fsum((value - mean) ** 2 for value in values) / n
    tail_count = max(1, int(math.ceil(n * 0.25)))
    lower_tail = math.fsum(values[:tail_count]) / tail_count
    objective = 0.5 * mean + 0.5 * lower_tail
    edges = bins or [round(-1 + 0.1 * index, 10) for index in range(21)]
    counts = [0] * (len(edges) - 1)
    for value in values:
        clamped = max(edges[0], min(edges[-1], value))
        index = min(len(counts) - 1,
                    max(0, int(math.floor((clamped - edges[0]) / 0.1))))
        counts[index] += 1
    per_skill = {}
    for skill in (skills or report.get("skill_scores") or ()):
        subset = [row["score"] for row in rows if skill in row["memberships"]]
        if report.get("aggregation") == "skill_conditioned_v1":
            subset = [v for v, _ in (skill_rows(report, skill) or [])] if skill in report.get("skill_scores", {}) else []
        if not subset:
            per_skill[skill] = {"n": 0, "comparable": False,
                                "reason": "MISSING_SKILL_SAMPLES"}
            continue
        subset.sort()
        per_skill[skill] = {
            "n": len(subset), "mean": math.fsum(subset) / len(subset),
            "median": quantile(subset, 0.5),
            "lower_tail": math.fsum(subset[:max(1, int(math.ceil(len(subset) * .25)))]) /
            max(1, int(math.ceil(len(subset) * .25))),
            "comparable": True,
        }
    return {
        "schema": "nice-distribution-v1", "comparable": True,
        "objective_id": "subset_lower_tail_v1", "approved": False,
        "ranking_used": False,
        "ranking_objective": "skill_conditioned_macro_v1",
        "objective": objective,
        "formula": "0.5*mean + 0.5*lowest_quartile_mean",
        "n": n, "mean": mean, "median": quantile(values, 0.5),
        "q25": quantile(values, 0.25), "q75": quantile(values, 0.75),
        "iqr": quantile(values, 0.75) - quantile(values, 0.25),
        "std": math.sqrt(variance), "std_ddof": 0,
        "lower_tail_count": tail_count, "lower_tail_mean": lower_tail,
        "negative_share": sum(1 for value in values if value < 0) / n,
        "bins": {"edges": edges, "counts": counts, "width": 0.1,
                 "range": [edges[0], edges[-1]], "boundary": "left_closed_right_open"},
        "per_skill": per_skill,
        "rows": sorted(rows, key=lambda row: (row["score"], row["sample_id"])),
        "sample_score_source": "report_sample_max",
        "score_range": [min(values), max(values)],
    }


DISTRIBUTION_SCALARS = (
    "schema", "comparable", "objective_id", "approved", "ranking_used",
    "ranking_objective", "objective", "formula", "n", "mean", "median",
    "q25", "q75", "iqr", "std", "std_ddof", "lower_tail_count",
    "lower_tail_mean", "negative_share", "sample_score_source", "reason",
)
DISTRIBUTION_SKILL_FIELDS = ("n", "mean", "median", "lower_tail",
                             "comparable", "reason")


def project_nice_distribution(value):
    """Read-only aggregate projection shared by cached and recomputed paths.

    The raw report and its sample rows stay in the internal audit artifact; role
    tools only receive finite summary statistics.  No sample ids, memberships,
    path-like references or nested per-sample arrays cross this boundary.
    """
    if not isinstance(value, dict):
        return None
    projected = {key: value[key] for key in DISTRIBUTION_SCALARS
                 if key in value}
    if projected.get("comparable") is False:
        projected.pop("rows", None)
        projected.pop("per_skill", None)
        return projected
    required = ("n", "mean", "median", "lower_tail_mean", "lower_tail_count")
    if any(projected.get(key) is None for key in required):
        return None
    if int(projected.get("n") or 0) < 1:
        return None
    bins = value.get("bins")
    if isinstance(bins, dict):
        projected["bins"] = {
            key: bins[key] for key in ("edges", "counts", "width", "range",
                                        "boundary")
            if key in bins}
    per_skill = value.get("per_skill")
    if isinstance(per_skill, dict):
        skills = {}
        for skill, row in per_skill.items():
            if not isinstance(row, dict):
                continue
            if row.get("comparable") is False:
                skills[str(skill)] = {
                    "n": int(row.get("n") or 0), "comparable": False,
                    "reason": row.get("reason") or "MISSING_SKILL_SAMPLES"}
                continue
            if int(row.get("n") or 0) < 1 or row.get("mean") is None:
                continue
            skills[str(skill)] = {
                key: row[key] for key in DISTRIBUTION_SKILL_FIELDS
                if key in row}
        projected["per_skill"] = skills
    # Never forward raw sample rows or arbitrary references.
    for key in ("rows", "samples", "sample_ids", "memberships", "path",
                "evidence", "artifact_ref", "report_ref"):
        projected.pop(key, None)
    return projected


def project_round_best(best):
    """Aggregate-only memory, never the persisted manifest/sample distribution."""
    card = {key: copy.deepcopy(best[key]) for key in
            ("attempt", "batch_surrogate", "objective", "training_count") if key in best}
    distribution = best.get("distribution")
    if isinstance(distribution, dict):
        scalars = ("comparable", "n", "mean", "median", "q25", "q75", "iqr",
                   "std", "lower_tail_count", "lower_tail_mean", "negative_share")
        summary = {key: copy.deepcopy(distribution[key]) for key in scalars
                   if key in distribution and not isinstance(distribution[key], (dict, list))}
        summary["per_skill"] = {
            skill: {key: copy.deepcopy(row[key]) for key in
                    ("n", "mean", "median", "lower_tail", "comparable", "reason")
                    if key in row and not isinstance(row[key], (dict, list))}
            for skill, row in (distribution.get("per_skill") or {}).items()
            if isinstance(row, dict)}
        card["distribution"] = summary
    if isinstance(best.get("training_order"), (list, tuple)):
        card["training_count"] = len(best["training_order"])
    card["projection"] = "aggregate-best-v1; full manifest, rows and references remain coordinator-side"
    return card


def analyze_sft(*, flow, before_report, after_report, training_exposure):
    if before_report is None or after_report is None:
        raise ValueError("SFT analysis requires an independent before and after report")
    before = {(row.get("task_id")): row for row in before_report.get("tasks", [])}
    after = {(row.get("task_id")): row for row in after_report.get("tasks", [])}
    common = sorted(set(before) & set(after))
    flips = [{"task_id": i, "before": before[i].get("passed"), "after": after[i].get("passed")}
             for i in common if before[i].get("passed") != after[i].get("passed")]
    report = {
        "schema": "exp002-sft-analysis-v1",
        "flow_id": flow["flow_id"],
        "before_report_hash": before_report.get("report_hash"),
        "after_report_hash": after_report.get("report_hash"),
        "before_model_hash": before_report.get("model_hash"),
        "after_model_hash": after_report.get("model_hash"),
        "denominator": len(common),
        "flips": flips,
        "exposure": training_exposure,
        "caution": "temporal/skill correlation only; no causal claim",
    }
    report["analysis_hash"] = _hash(report)
    return report


def _stage_projection(name, result, limit):
    """Preserve every skill and path event. Keep full details in the audit record."""
    def fits(value):
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False)) <= limit
    if name == "round_best" and result.get("status") == "ok" and result.get("rows"):
        value = project_round_best(result["rows"][0])
        return dict(result, rows=[value], best=value, projection="aggregate_best_v1",
                    source_result_hash=digest(result))
    if name not in ("sample_path", "nice_distribution") or result.get("status") != "ok" or fits(result):
        return result
    if name == "sample_path":
        rows = result["path"]
        if not isinstance(rows, list) or not all(isinstance(v, dict) for v in rows):
            return result
        events = []
        for row in rows:
            event = {k: row[k] for k in ("step", "node_id", "operator", "source", "output",
                                           "output_position", "outcome") if k in row}
            if row.get("exclusion"):
                event["exclusion"] = {k: v for k, v in row["exclusion"].items()
                                      if k in ("reason", "detail")}
            events.append(event)
        return dict(result, path=events, projection="node_outcomes")
    aggregate = dict(result["rows"][0])
    aggregate.pop("bins", None)
    if "per_skill" in aggregate:
        aggregate["per_skill"] = {
            skill: {k: v for k, v in row.items() if k in (
                "n", "comparable", "reason", "mean", "median", "lower_tail_mean",
                "lower_tail_count", "negative_share")}
            for skill, row in aggregate["per_skill"].items()}
    return dict(result, rows=[aggregate], projection="aggregate_summary")


class EvidenceToolbox:
    """Bounded role tools backed by deterministic calculators and the flow query."""

    NAMES = {
        "lexec": ("flow_summary", "node_summary", "exclusion_reasons", "sample_path",
                  "node_samples", "group_stats", "metric_coverage", "verify_flow",
                  "diagnose_shortfall", "request_recompute"),
        "leval": ("evaluation_summary", "skill_changes", "task_changes", "output_failures",
                  "training_exposure", "sample_path", "node_summary", "group_compare",
                  "history_evidence"),
        "lopt": ("program_context", "coverage_stats", "evidence_summary",
                 "dry_run_program", "skill_report", "pool_summary",
                 "length_distribution", "operator_catalog", "metric_coverage",
                 "skill_distribution_summary",
                 "round_best", "round_history", "metric_score_profile"),
    }
    STAGE_NAMES = {
        "lopt": ("skill_report", "pool_summary", "length_distribution",
                 "operator_catalog", "metric_coverage", "skill_distribution_summary",
                 "round_best", "round_history", "metric_score_profile",
                 "nice_distribution", "nice_sample_scores"),
        "lexec": ("preflight_summary", "batch_verification", "node_summary",
                  "exclusion_reasons", "node_samples", "sample_path",
                  "diagnose_shortfall", "request_recompute"),
        "leval": ("metric_score_profile", "nice_validity", "nice_distribution", "nice_sample_scores",
                  "representative_samples", "round_best", "round_history",
                  "training_exposure", "task_changes", "output_failures",
                  "skill_report", "node_summary", "exclusion_reasons",
                  "node_samples", "sample_path"),
    }
    for _role, _names in STAGE_NAMES.items():
        NAMES[_role] = tuple(dict.fromkeys(NAMES[_role] + _names))

    NO_TRACE_TOOLS = frozenset({
        "sample_path", "node_samples", "node_summary", "exclusion_reasons",
        "representative_samples", "task_changes", "output_failures",
        "training_exposure", "history_evidence", "round_history", "round_best",
        "verify_flow", "flow_summary", "nice_sample_scores",
    })

    def __init__(self, *, flow, view, batch, dev_report=None, before_report=None,
                 training_exposure=None, supplemental_service=None, supplement_budget=8,
                 output=None, max_calls_per_role=64, dry_run_context=None,
                 dry_run_objective=None, dry_run_budget=3, max_result_chars=12000,
                 replay_calls=None, artifacts=None, stage_history=None,
                 stage_data=None, problem_tracker=None, trace_enabled=True):
        self.trace_enabled = bool(trace_enabled)
        self.flow, self.view, self.batch = flow, view, batch
        self.query = SampleFlowQuery(flow)
        self.devs = dev_report
        self.before = before_report
        self.training_exposure = training_exposure
        self.output = Path(output) if output else None
        self.lexec = LexecWorkflow(flow=flow, view=view, batch=batch, quota=len(flow.get("final_order") or []),
                                   supplemental_service=supplemental_service,
                                   supplement_budget=supplement_budget)
        self.leval = LevalInvestigator(flow=flow, view=view, batch=batch,
                                       before_report=before_report, after_report=dev_report,
                                       training_exposure=training_exposure)
        self.calls = []
        self.full_results = []
        self.max_calls_per_role = int(max_calls_per_role)
        self.dry_run_context = dry_run_context
        self.dry_run_objective = dry_run_objective
        self.dry_run_budget = int(dry_run_budget)
        self.dry_run_calls = 0
        self.runtime = None
        self.max_result_chars = int(max_result_chars)
        self.artifacts = artifacts
        self.stage_history = stage_history
        self.stage_data = dict(stage_data or {})
        self.problem_tracker = problem_tracker
        self._replay = {}
        for record in replay_calls or ():
            key = (record.get("role"), record.get("tool"),
                   json.dumps(record.get("request") or {}, sort_keys=True, ensure_ascii=False))
            self._replay[key] = record.get("observation")

    def _problem_stage(self):
        scope = self.stage_data.get("scope") or {}
        stage = str(scope.get("stage") or "unknown")
        identity = {key: scope[key] for key in ("run", "round", "attempt", "batch_id", "model_hash")
                    if key in scope}
        return f"{stage}:{digest(identity)}" if identity else stage

    def names(self, role):
        return self.NAMES.get(role, ())

    def _page(self, *, ref, rows, offset=0, limit=20, query=None, role, cursor=None):
        import base64
        rows = list(rows)
        query = dict(query or {})
        if cursor not in (None, ""):
            try:
                raw = base64.urlsafe_b64decode(str(cursor) + "=" * (-len(str(cursor)) % 4))
                decoded = json.loads(raw)
            except Exception as exc:
                raise ValueError("Invalid cursor encoding") from exc
            if (decoded.get("ref") != ref or decoded.get("query") != query
                    or int(decoded.get("total", -1)) != len(rows)):
                raise ValueError("Cursor is bound to another reference/query")
            offset = int(decoded["offset"])
        else:
            offset = max(0, int(offset))
        limit = max(1, min(50, int(limit)))
        next_token = None
        if offset + limit < len(rows):
            next_token = base64.urlsafe_b64encode(json.dumps(
                {"offset": offset + limit, "ref": ref, "query": query,
                 "total": len(rows)}, sort_keys=True,
                separators=(",", ":")).encode()).decode().rstrip("=")
        body = {
            "schema": "framework-artifact-page-v1", "status": "ok",
            "artifact_ref": ref, "total": len(rows), "offset": offset,
            "rows": rows[offset:offset + limit],
            "has_more": offset + limit < len(rows),
            "next_cursor": next_token,
            "query": dict(query or {}), "scope": self.stage_data.get("scope"),
            "result_hash": digest(rows[offset:offset + limit]),
        }
        return body

    def _artifact_value(self, ref, *, role, check_scope=False, expected_kinds=None):
        if self.artifacts is None or not ref:
            return None
        entry = self.artifacts.entry(ref, role=role)
        if expected_kinds is not None and entry.get("kind") not in expected_kinds:
            raise ValueError("Artifact kind %s is invalid here; expected %s" %
                             (entry.get("kind"), sorted(expected_kinds)))
        if check_scope:
            expected = self.stage_data.get("scope") or {}
            for key in ("model_hash", "batch_id"):
                left = (entry.get("scope") or {}).get(key)
                right = expected.get(key)
                if left is not None and right is not None and left != right:
                    raise ValueError("Artifact scope %s differs from current stage" % key)
        return self.artifacts.load(ref, role=role)

    def _stage_tool(self, role, name, request):
        request = dict(request or {})
        data = self.stage_data
        try:
            if name == "skill_report":
                value = self._artifact_value(request.get("report_ref"), role=role,
                                             expected_kinds={"skill_report", "ability_dev"})
                value = value if value is not None else data.get("skill_report") or {}
                if isinstance(value, dict) and "tasks" in value:
                    value = {k: value[k] for k in ("counts", "skill_counts", "denominator",
                             "per_skill", "overall", "report_hash", "model_hash") if k in value}
                skills = request.get("skill_ids")
                if skills and isinstance(value, dict):
                    value = {**value, "per_skill": {
                        skill: (value.get("per_skill") or value.get("skill_counts") or {}).get(skill)
                        for skill in skills}}
                return {"status": "ok", "rows": [value], "total": 1,
                        "has_more": False, "next_cursor": None}
            if name == "pool_summary":
                value = self._artifact_value(request.get("pool_ref"), role=role)
                value = value if value is not None else data.get("pool_summary") or {}
                return {"status": "ok", "rows": [value], "total": 1,
                        "has_more": False, "next_cursor": None}
            if name == "length_distribution":
                value = self._artifact_value(request.get("pool_ref"), role=role)
                value = value if value is not None else data.get("length_distribution") or {}
                return {"status": "ok", "rows": [value], "total": 1,
                        "has_more": False, "next_cursor": None}
            if name == "skill_distribution_summary":
                from self_curate.agents.skill_distribution import project_summary
                summary = data.get("skill_distribution")
                if not isinstance(summary, dict) or not summary.get("rows"):
                    raise ValueError("No bound skill distribution summary is available")
                supplied_ref = request.get("snapshot_ref")
                expected_ref = summary.get("snapshot_ref")
                if supplied_ref is not None and (
                        not isinstance(supplied_ref, str) or not supplied_ref
                        or expected_ref is None or supplied_ref != expected_ref):
                    raise ValueError("skill_distribution_summary snapshot_ref differs from the current bound snapshot")
                include_quantiles = request.get("include_quantiles", True)
                include_sources = request.get("include_sources", True)
                include_specs = request.get("include_specs", True)
                for key, value in (("include_quantiles", include_quantiles),
                                   ("include_sources", include_sources),
                                   ("include_specs", include_specs)):
                    if type(value) is not bool:
                        raise ValueError(f"skill_distribution_summary.{key} must be boolean")
                projected = project_summary(
                    summary, skill_ids=request.get("skill_ids"),
                    metric=request.get("metric"), scope=request.get("scope"),
                    include_quantiles=include_quantiles,
                    include_sources=include_sources,
                    include_specs=include_specs)
                filter_query = {
                    "snapshot_ref": supplied_ref,
                    "skill_ids": request.get("skill_ids"),
                    "metric": request.get("metric"),
                    "scope": request.get("scope"),
                    "include_quantiles": include_quantiles,
                    "include_sources": include_sources,
                    "include_specs": include_specs,
                }
                rows = projected.pop("rows")
                page = self._page(
                    ref={"kind": "skill_distribution_summary",
                         "pool_hash": projected.get("pool_hash"),
                         "snapshot_hash": projected.get("snapshot_hash")},
                    rows=rows, cursor=request.get("cursor"),
                    limit=min(5, int(request.get("limit", 4))),
                    query=filter_query, role=role)
                projected.pop("projection", None)
                projected.pop("binding", None)
                projected.pop("_artifact_id", None)
                result = {**projected, **page}
                result["schema"] = projected["schema"]
                result.pop("scope", None)
                used_ids = {sid for row in result.get("rows") or ()
                            for sid in (row.get("source_counts") or {})}
                if "sources" in result:
                    result["sources"] = [src for src in result["sources"]
                                         if src.get("id") in used_ids]
                if summary.get("_artifact_id"):
                    result["summary_ref"] = summary["_artifact_id"]
                return result
            if name == "operator_catalog":
                value = data.get("operator_catalog") or {}
                names = request.get("operator_names") or sorted(value)
                rows = [{"operator": key, **(value.get(key) or {})}
                        for key in names if key in value]
                return self._page(ref={"kind": "operator_catalog"}, rows=rows,
                                  cursor=request.get("cursor"),
                                  limit=request.get("limit", 20), role=role)
            if name == "metric_coverage":
                value = self._artifact_value(request.get("snapshot_ref"), role=role)
                if value is None:
                    value = data.get("metric_coverage")
                if value is None:
                    value = self.query.metric_coverage(
                        data_id=request.get("data_id"),
                        node_id=request.get("node_id"),
                        offset=request.get("offset", 0) or 0,
                        limit=request.get("limit", 3) or 3)
                    value["offset"] = int(request.get("offset") or 0)
                    value["has_more"] = value["offset"] + len(value["cells"]) < value["total"]
                return {"status": "ok", "rows": [value], "total": 1,
                        "has_more": False, "next_cursor": None}
            if name == "preflight_summary":
                flow = self._artifact_value(request.get("program_ref"), role=role)
                checks = self.query.verify(view=self.view, batch=self.batch)
                return {"status": "ok", "rows": [{
                    "program_ref": request.get("program_ref"),
                    "context_ref": request.get("context_ref"),
                    "checks": checks,
                    "executable": bool(checks.get("valid"))}],
                    "total": 1, "has_more": False, "next_cursor": None}
            if name == "batch_verification":
                checks = self.query.verify(view=self.view, batch=self.batch)
                return {"status": "ok", "rows": [{
                    "batch_ref": request.get("batch_ref"),
                    "context_ref": request.get("context_ref"),
                    "quota": len(getattr(self.batch, "training_order", ())),
                    "order_verified": checks["valid"],
                    "checks": checks}],
                    "total": 1, "has_more": False, "next_cursor": None}
            if name in ("node_summary", "exclusion_reasons", "node_samples"):
                node_id = request.get("node_id")
                if name == "node_summary":
                    node = self.query.node(node_id, offset=0, limit=1)
                    rows = [{k: node[k] for k in ("node_id", "operator", "counts", "params")}]
                elif name == "exclusion_reasons":
                    rows = [{reason: {"count": group["count"], "examples": group["examples"][:2]}
                             for reason, group in self.query.exclusions(node_id).items()}]
                else:
                    rows = self.query.nodes[node_id]["output_records"]
                return self._page(ref={"kind": "flow", "flow_id": self.flow["flow_id"]},
                                  rows=rows, cursor=request.get("cursor"),
                                  query={"tool": name, "node_id": node_id, "role": role},
                                  limit=request.get("limit", 20), role=role)
            if name == "sample_path":
                data_id = request.get("data_id")
                if not isinstance(data_id, str) or not data_id:
                    return {"status": "error", "error_code": "MISSING_DATA_ID",
                            "retryable": False,
                            "message": "sample_path requires a non-empty data_id"}
                value = self.query.sample_path(data_id)
                if not value.get("path"):
                    return {"status": "error", "error_code": "UNKNOWN_DATA_ID",
                            "retryable": False,
                            "message": "data_id is not present in this flow",
                            "context": {"data_id": data_id}}
                return {"status": "ok", "data_id": data_id,
                        "path": value["path"], "final": value["final"],
                        "training_position": value.get("training_position"),
                        "outer_round": value.get("outer_round"),
                        "inner_attempt": value.get("inner_attempt"),
                        "total": len(value["path"]), "has_more": False,
                        "next_cursor": None, "flow_id": self.flow["flow_id"]}
            if name == "nice_validity":
                nice = self._artifact_value(request.get("nice_ref"), role=role,
                                            check_scope=True, expected_kinds={"nice_raw"})
                nice = nice if nice is not None else data.get("nice") or {}
                return {"status": "ok", "rows": [nice_validity_fields(nice)],
                        "total": 1, "has_more": False, "next_cursor": None}
            if name == "metric_score_profile":
                nice = self._artifact_value(request.get("nice_ref"), role=role,
                                            check_scope=True, expected_kinds={"nice_raw"})
                nice = nice if nice is not None else data.get("nice") or {}
                scores = nice.get("sample_scores") or {}
                members = nice.get("memberships") or data.get("skill_by_sample") or {}
                best = data.get("round_best") or {}
                best_scores = (best.get("distribution") or {}).get("per_skill") or {}
                out = {}
                for skill in (request.get("skill_ids") or
                              sorted({s for labels in members.values() for s in labels})):
                    vals = []
                    for sample_id, labels in members.items():
                        if skill not in labels:
                            continue
                        row = scores.get(sample_id)
                        value = row.get("max") if isinstance(row, dict) else row
                        if value is not None:
                            vals.append(float(value))
                    vals.sort()
                    if nice.get("aggregation") == "skill_conditioned_v1":
                        vals = [v for v, _ in (skill_rows(nice, skill) or [])] if skill in nice.get("skill_scores", {}) else []
                    if vals:
                        def q(p):
                            pos = (len(vals) - 1) * p
                            lo, hi = int(pos), min(len(vals) - 1, int(pos) + 1)
                            return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
                        stats = {"count": len(vals), "comparable_count": len(vals),
                                 "mean": sum(vals) / len(vals), "median": q(.5),
                                 "p25": q(.25), "lower_tail": sum(vals[:max(1, (len(vals) + 3) // 4)]) /
                                 max(1, (len(vals) + 3) // 4),
                                 "negative_share": sum(v < 0 for v in vals) / len(vals)}
                    else:
                        stats = {"count": 0, "comparable_count": 0,
                                 "reason": "MISSING_COVERAGE_OR_ALL_ZERO"}
                    if vals and best_scores.get(skill, {}).get("mean") is not None:
                        stats["vs_round_best"] = stats.get("mean",
                                                         0) - float(best_scores[skill].get("mean", 0))
                    out[skill] = stats
                return {"status": "ok", "rows": [out], "total": 1,
                        "has_more": False, "next_cursor": None,
                        "field_guide": {"count": "selected evaluated samples",
                                        "comparable_count": "finite comparable samples",
                                        "lower_tail": "mean of lowest quartile",
                                        "negative_share": "fraction < 0",
                                        "vs_round_best": "current minus best comparable"}}
            if name == "nice_distribution":
                nice = self._artifact_value(request.get("nice_ref"), role=role,
                                            check_scope=True, expected_kinds={"nice_raw"})
                nice = nice if nice is not None else data.get("nice") or {}
                source = nice.get("distribution")
                if source is None and nice.get("sample_scores"):
                    source = nice_distribution(nice)
                projected = project_nice_distribution(source)
                if projected is None:
                    return {"status": "unavailable",
                            "reason": "NO_VALID_AGGREGATE_DISTRIBUTION",
                            "retryable": False,
                            "rows": [], "total": 0, "has_more": False,
                            "next_cursor": None}
                return {"status": "ok", "rows": [projected],
                        "total": 1, "has_more": False, "next_cursor": None}
            if name == "nice_sample_scores":
                nice = self._artifact_value(request.get("nice_ref"), role=role,
                                            check_scope=True, expected_kinds={"nice_raw"})
                nice = nice if nice is not None else data.get("nice") or {}
                scores = nice.get("sample_scores") or {}
                rows = [{"sample_id": key,
                         "score": (value.get("max") if isinstance(value, dict)
                                   else value)}
                        for key, value in scores.items()]
                if request.get("skill"):
                    rows = [row for row in rows if request["skill"] in
                            (nice.get("memberships") or {}).get(row["sample_id"], ())]
                rows.sort(key=lambda row: (row["score"], row["sample_id"]),
                          reverse=request.get("order", "desc") == "desc")
                return self._page(ref={"kind": "nice_sample_scores"}, rows=rows,
                                  cursor=request.get("cursor"),
                                  query={"order": request.get("order", "desc"),
                                         "skill": request.get("skill")},
                                  limit=request.get("limit", 20), role=role)
            if name == "representative_samples":
                nice = self._artifact_value(request.get("nice_ref"), role=role,
                                            check_scope=True, expected_kinds={"nice_raw"})
                nice = nice if nice is not None else data.get("nice") or {}
                scores = nice.get("sample_scores") or {}
                rows = sorted(({"sample_id": key,
                                "score": (value.get("max") if isinstance(value, dict)
                                          else value)}
                               for key, value in scores.items()),
                              key=lambda row: (row["score"], row["sample_id"]))
                strategy = request.get("strategy", "low_tail")
                if request.get("skill") and nice.get("aggregation") == "skill_conditioned_v1":
                    skill = request["skill"]
                    pairs = skill_rows(nice, skill) if skill in (nice.get("skill_scores") or {}) else None
                    rows = [{"sample_id": key, "score": v} for v, key in pairs or ()]
                if strategy == "high_tail":
                    rows = list(reversed(rows))
                elif strategy == "median":
                    middle = len(rows) // 2
                    rows = rows[middle:middle + 1]
                page = self._page(
                    ref={"kind": "representative_samples"}, rows=rows,
                    cursor=request.get("cursor"),
                    query={"strategy": strategy, "skill": request.get("skill")},
                    limit=request.get("limit", 5), role=role)
                page.update({"strategy": strategy, "deterministic": True})
                return page
            if name == "round_best":
                value = self._artifact_value(request.get("round_ref"), role=role)
                value = value if value is not None else data.get("round_best")
                if not value:
                    return {"status": "ok", "rows": [], "best": None,
                            "reason": "NO_EVALUATED_BEST_FOR_ROUND",
                            "has_more": False, "next_cursor": None}
                if isinstance(value, dict) and "training_order" in value:
                    value = dict(value)
                    value["training_count"] = len(value.pop("training_order"))
                return {"status": "ok", "rows": [value], "best": value,
                        "total": 1, "has_more": False, "next_cursor": None}
            if name == "round_history":
                if self.stage_history is None:
                    return {"status": "error", "error_code": "MISSING_HISTORY",
                            "retryable": False, "message": "No stage history store"}
                requested_role = request.get("role") or role
                current_round = int(data.get("scope", {}).get("round", 1))
                if requested_role != role:
                    return {"status": "error", "error_code": "ROLE_SCOPE_DENIED",
                            "retryable": False,
                            "message": "round_history is bound to the calling role"}
                if request.get("round") not in (None, current_round):
                    return {"status": "error", "error_code": "ROUND_SCOPE_DENIED",
                            "retryable": False,
                            "message": "round_history is bound to the current round"}
                value = self.stage_history.read(
                    role=requested_role,
                    round=current_round,
                    stages=request.get("stage_filter"),
                    offset=request.get("cursor") or 0,
                    limit=request.get("limit", 20))
                return value
            if name == "training_exposure":
                value = self._artifact_value(request.get("training_ref"), role=role,
                                             expected_kinds={"training_exposure"})
                value = value if value is not None else data.get("training_exposure") or {}
                if not value:
                    return {"status": "not_applicable",
                            "reason": "outer_training_not_started",
                            "selected_batch_id": self.batch.batch_id,
                            "rows": [], "total": 0, "has_more": False,
                            "next_cursor": None}
                return {"status": "ok", "rows": [value], "total": 1,
                        "has_more": False, "next_cursor": None}
            if name in ("task_changes", "output_failures"):
                value = data.get(name) or {}
                rows = value.get("rows") if isinstance(value, dict) else value
                return self._page(ref={"kind": name}, rows=rows or [],
                                  cursor=request.get("cursor"),
                                  limit=request.get("limit", 20), role=role)
        except PermissionError as exc:
            return {"status": "error", "error_code": "REF_NOT_ALLOWED",
                    "retryable": False, "message": str(exc)}
        except (KeyError, ValueError, FileNotFoundError) as exc:
            return {"status": "error", "error_code": "BAD_ARTIFACT_OR_CURSOR",
                    "retryable": False, "message": str(exc)}
        raise ValueError("Unhandled stage tool: " + name)

    def _call(self, role, name, request):
        request = request or {}
        if name not in self.NAMES.get(role, ()):
            raise ValueError("Tool is not allowed for this role")
        if not isinstance(request, dict):
            raise ValueError("Tool request must be object")
        from self_curate.agents.stage_artifacts import described_tools
        schema = described_tools().get(name)
        if schema:
            unknown = sorted(set(request) - set(schema))
            if unknown:
                return {"status": "error", "error_code": "INVALID_TOOL_FIELD",
                        "retryable": False,
                        "message": "Unsupported field(s): " + ", ".join(unknown),
                        "context": {"allowed": sorted(schema)}}
        if len(json.dumps(request, ensure_ascii=False)) > 8192:
            raise ValueError("Tool request exceeds bounded size")
        if sum(1 for call in self.calls if call["role"] == role) >= self.max_calls_per_role:
            raise ValueError("Role tool-call budget exhausted")
        if self.problem_tracker is not None:
            stage = self._problem_stage()
            decision = self.problem_tracker.before(
                role=role, stage=stage, tool=name, request=request)
            if decision["status"] == "replayed":
                self.calls.append({"role": role, "tool": name, "request": request,
                                   "observation": decision["result"],
                                   "replayed": True,
                                   "problem_id": decision["problem_id"]})
                return decision["result"]
            if decision["status"] in ("exhausted", "blocked_budget"):
                return {"status": "error",
                        "error_code": decision["status"].upper(),
                        "retryable": False,
                        "message": decision.get("reason", "investigation exhausted"),
                        "context": {"problem_id": decision.get("problem_id")}}
        replay_key = (role, name, json.dumps(request or {}, sort_keys=True, ensure_ascii=False))
        if replay_key in self._replay:
            result = self._replay[replay_key]
            self.calls.append({"role": role, "tool": name, "request": request,
                               "observation": result, "replayed": True})
            return result
        if name == "flow_summary":
            result = self.query.summary()
            result["final_count"] = len(result.pop("final_order"))
        elif name == "node_summary":
            result = self._stage_tool(role, name, request)
        elif name == "exclusion_reasons":
            result = self._stage_tool(role, name, request)
        elif name == "sample_path":
            result = self._stage_tool(role, name, request)
        elif name == "node_samples":
            result = self._stage_tool(role, name, request)
        elif name == "group_stats" or name == "group_compare":
            result = self.query.group_stats(request.get("field"), request.get("node_id"))
        elif name == "metric_coverage":
            result = self._stage_tool(role, name, request)
        elif name == "verify_flow":
            result = self.query.verify(view=self.view, batch=self.batch)
        elif name == "diagnose_shortfall":
            result = self.lexec.diagnose()
        elif name == "request_recompute":
            result = self.lexec.request_recompute(node_id=request.get("node_id"),
                                                  data_ids=request.get("data_ids") or [],
                                                  reason=request.get("reason") or "agent request")
        elif name == "evaluation_summary":
            result = {"dev_report": self.devs, "batch_id": self.batch.batch_id}
        elif name == "skill_changes":
            result = self.leval.evaluate_change()["observation"]
        elif name == "task_changes":
            result = self._stage_tool(role, name, request)
        elif name == "output_failures":
            result = self._stage_tool(role, name, request)
        elif name == "training_exposure":
            result = self._stage_tool(role, name, request)
        elif name == "history_evidence":
            result = {"calls": self.calls[-20:]}
        elif name == "program_context":
            result = {"flow_header": self.flow["header"], "batch_id": self.batch.batch_id,
                      "final_order": self.flow["final_order"]}
        elif name == "coverage_stats":
            result = self.query.group_stats("skills")
        elif name == "evidence_summary":
            report = self.stage_data.get("evidence_report")
            if report is not None:
                ref = self.stage_data.get("evidence_report_ref")
                supplied = request.get("report_ref")
                if set(request) - {"report_ref"}:
                    raise ValueError("evidence_summary accepts only optional report_ref")
                if supplied is not None and (not ref or supplied not in (ref, ref["artifact_id"])):
                    raise ValueError("Evidence summary names another report")
                result = {"report_hash": report["report_hash"], "flow_id": report["flow_id"],
                          "batch_id": report["batch_id"], "observations": report["observations"],
                          "hypotheses": report["hypotheses"], "unresolved": report["unresolved"],
                          "citation_index": [{"id": f"q{i}", "tool": q["tool"], "conclusion": q["conclusion"]}
                                             for i, q in enumerate(report.get("questions") or [])]}
                if report.get("feedback_only"):
                    result.update(feedback_only=True, measured_feedback=report["measured_feedback"])
                if report.get("skill_feedback"):
                    result["skill_feedback"] = report["skill_feedback"]
            else:
                result = {"observations": self.leval.investigate()["observations"]}
        elif name == "dry_run_program":
            if self.dry_run_calls >= self.dry_run_budget:
                result = {"status": "blocked", "reason": "dry-run budget exhausted"}
            elif self.dry_run_context is None or self.dry_run_objective is None:
                result = {"status": "blocked", "reason": "dry-run context/objective missing"}
            else:
                from self_curate.contracts.program import parse_program
                raw = request.get("complete_program", request.get("program"))
                if raw is None:
                    return {"status": "error", "error_code": "MISSING_PROGRAM",
                            "retryable": False, "message": "Supply complete_program as a ProgramSpec object"}
                program = parse_program(raw) if isinstance(raw, dict) else raw
                self.dry_run_calls += 1
                value = dry_run_program(
                    program=program, context=self.dry_run_context,
                    objective=self.dry_run_objective, backend="mock",
                    execution_id=f"dry-run-{self.dry_run_calls}-{program.recipe_hash[:12]}",
                    budget=(self.dry_run_context.budget.to_dict()
                            if hasattr(self.dry_run_context, "budget") else None),
                )
                if value.get("status") == "feasible":
                    flow = value["flow"]
                    if self.output:
                        publish_flow(Path(self.output) / "dry-run" /
                                     f"call-{self.dry_run_calls}-{program.recipe_hash[:12]}",
                                     flow, resume=True)
                    result = {"status": "feasible", "dry_run": True,
                              "flow_id": flow["flow_id"], "batch_id": flow["batch_id"],
                              "program_hash": program.recipe_hash}
                else:
                    result = value
        elif name in self.STAGE_NAMES.get(role, ()):
            result = self._stage_tool(role, name, request)
        else:
            raise ValueError("Unhandled tool")
        text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.full_results.append(result)
        projected = _stage_projection(name, result, self.max_result_chars)
        if projected is not result:
            result = projected
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        truncated = False
        if (name in self.STAGE_NAMES.get(role, ())
                and len(text) > self.max_result_chars):
            result = {"status": "error", "error_code": "RESULT_TOO_LARGE",
                      "retryable": True,
                      "message": "Reduce limit or continue with next_cursor; "
                                 "string truncation is not allowed",
                      "context": {"chars": len(text),
                                  "max_result_chars": self.max_result_chars}}
            text = json.dumps(result, ensure_ascii=False)
        elif len(text) > self.max_result_chars:
            truncated = True
            result = {"truncated": True, "chars": len(text),
                      "preview": text[: self.max_result_chars]}
        if len(text) > 65536:
            raise ValueError("Tool result exceeds bounded response size")
        if self.problem_tracker is not None:
            stage = self._problem_stage()
            self.problem_tracker.record(role=role, stage=stage, tool=name,
                                        request=request, result=result)
        self.calls.append({"role": role, "tool": name, "request": request,
                           "observation": result, "truncated": truncated})
        return result

    def call(self, role, name, request=None, *, source="explicit"):
        if not self.trace_enabled and name in self.NO_TRACE_TOOLS:
            return {"status": "blocked", "error_code": "TRACE_DISABLED_BY_VARIANT",
                    "retryable": False,
                    "message": "This tool is not in the no-trace whitelist"}
        if self.runtime is not None:
            return self.runtime.run_tool(role, name, request or {},
                                         lambda: self._call(role, name, request),
                                         lambda value: {"keys": sorted(value)[:32],
                                                        "bounded": True})
        return self._call(role, name, request)

    def tools_by_role(self):
        """Build harness-managed smolagents tools; no shell/Python/file tools."""
        from self_curate.agents.smol_client import bind_role_tool
        result = {}
        for role, names in self.NAMES.items():
            tools = []
            for name in names:
                if not self.trace_enabled and name in self.NO_TRACE_TOOLS:
                    continue
                description = "Deterministic stage evidence tool " + name
                tools.append(bind_role_tool(
                    name, description,
                    (lambda request, role=role, name=name: self.call(role, name, request))))
            result[role] = tools
        return result

    def tool_definitions(self):
        """Plain schema summaries used for the pre-flight context budget."""
        return {
            role: [
                {
                    "name": name,
                    "description": "Deterministic EXP002 evidence query: " + name,
                    "inputs": {"request": {"type": "string", "description": "JSON object"}},
                }
                for name in names
            ]
            for role, names in self.NAMES.items()
        }

    def replay_records(self):
        return [dict(record) for record in self.calls]

    def report(self, *, before_report=None):
        return self.leval.investigate() if before_report is None else LevalInvestigator(
            flow=self.flow, view=self.view, batch=self.batch,
            before_report=before_report, after_report=self.devs,
            training_exposure=self.training_exposure).investigate()


class LiveToolbox:
    """Stable tool facade for the harness; delegates to the current bounded toolbox.

    Lexec inspects a partial flow while execution is in progress and the final
    flow afterwards.  Smol agents receive tools bound to this facade once; the
    system swaps ``current`` between deterministic toolbox instances.  Every
    native or session-driven call goes through the same persistent ToolBudget.
    """

    NAMES = EvidenceToolbox.NAMES

    def __init__(self, *, budget=None, output=None, max_result_chars=12000,
                 side_effect_service=None):
        self.current = None
        self.calls = []
        self.budget = budget
        self.output = Path(output) if output else None
        self.max_result_chars = int(max_result_chars)
        self.side_effect_service = side_effect_service

    @property
    def flow(self):
        return self.current.flow

    @property
    def batch(self):
        return self.current.batch

    @property
    def leval(self):
        return self.current.leval

    @property
    def view(self):
        return self.current.view

    def bind(self, toolbox):
        self.current = toolbox
        return toolbox

    def _bounded(self, value):
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(text) <= self.max_result_chars:
            return value
        return {"truncated": True, "chars": len(text),
                "preview": text[: self.max_result_chars]}

    def _persist_result(self, role, name, request, result):
        if self.output is None:
            return None
        result_hash = digest(result)
        path = self.output / "tool-results" / (result_hash + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"tool": name, "role": role,
                          "request": request or {}, "result": result})
        return str(path)

    @staticmethod
    def _receipt(value, operation_id):
        if isinstance(value, SideEffectReceipt):
            return value
        if isinstance(value, dict):
            return SideEffectReceipt(
                value.get("status", "unknown"), value.get("operation_id"),
                request_hash=value.get("request_hash"),
                result=value.get("result", value.get("observation")),
                result_hash=value.get("result_hash"),
                detail=value.get("detail"),
            )
        return SideEffectReceipt("unknown", operation_id,
                                 detail="service returned no receipt object")

    def _validate_receipt_identity(self, token, receipt):
        if receipt.operation_id != token.operation_id:
            self.budget.mark_unknown(token, reason="receipt operation ID mismatch")
            raise SideEffectUnknown(
                "Side-effect receipt operation ID does not match the persisted operation",
                operation_id=token.operation_id,
                state="unknown",
                record={"expected_operation_id": token.operation_id,
                        "receipt_operation_id": receipt.operation_id,
                        "status": receipt.status},
            )
        if not receipt.request_hash:
            self.budget.mark_unknown(token, reason="receipt request hash missing")
            raise SideEffectUnknown(
                "Side-effect receipt has no request hash",
                operation_id=token.operation_id,
                state="unknown",
                record={"receipt_status": receipt.status},
            )
        if receipt.request_hash != token.request_hash:
            self.budget.mark_unknown(token, reason="receipt request hash mismatch")
            raise SideEffectUnknown(
                "Side-effect receipt request hash does not match the submitted request",
                operation_id=token.operation_id,
                state="unknown",
                record={"expected_request_hash": token.request_hash,
                        "receipt_request_hash": receipt.request_hash},
            )
        if receipt.status == "completed":
            if receipt.result is None:
                self.budget.mark_unknown(token, reason="receipt result missing")
                raise SideEffectUnknown(
                    "Completed side-effect receipt has no result",
                    operation_id=token.operation_id, state="unknown",
                )
            if not receipt.result_hash:
                self.budget.mark_unknown(token, reason="receipt result hash missing")
                raise SideEffectUnknown(
                    "Completed side-effect receipt has no result hash",
                    operation_id=token.operation_id, state="unknown",
                )
            if digest(receipt.result) != receipt.result_hash:
                self.budget.mark_unknown(token, reason="receipt result hash mismatch")
                raise SideEffectUnknown(
                    "Completed side-effect result does not match its result hash",
                    operation_id=token.operation_id, state="unknown",
                    record={"receipt_result_hash": receipt.result_hash,
                            "actual_result_hash": digest(receipt.result)},
                )
        return receipt

    def _call_side_effect(self, role, name, request, source, *, new_operation=False):
        token = self.budget.reserve(
            tool=name, request=request or {}, source=source,
            side_effect=True, role=role, new_operation=new_operation,
        )
        if token.replayed:
            return token.observation
        service = self.side_effect_service
        if service is None:
            service = getattr(getattr(self.current, "lexec", None),
                              "supplemental_service", None)
        if service is None:
            self.budget.mark_unknown(token, reason="no idempotent recompute service")
            raise SideEffectUnknown("No side-effect service is bound",
                                    operation_id=token.operation_id)
        if callable(service) and not hasattr(service, "submit"):
            service = LegacyCallableService(service)
        if not token.resumed:
            authorize = getattr(getattr(self.current, "lexec", None),
                                "authorize_recompute", None)
            if authorize is not None:
                authorized = authorize(request=request or {})
                if authorized.get("status") != "authorized":
                    self.budget.fail(token, error=authorized,
                                     operation_state="failed_before_execution")
                    raise SideEffectError("Recompute was not authorized",
                                          operation_id=token.operation_id,
                                          state="failed_before_execution",
                                          record=authorized)
        supports_query = bool(getattr(service, "supports_query", False))
        supports_idempotency = bool(getattr(service, "supports_idempotency", False))

        def finish(receipt):
            self._validate_receipt_identity(token, receipt)
            if receipt.status == "completed":
                result = receipt.result
                result_ref = self._persist_result(role, name, request, result)
                bounded = self._bounded(result)
                self.budget.complete(token, observation=bounded, result_ref=result_ref)
                self.calls.append({"role": role, "tool": name, "request": request or {},
                                   "observation": bounded, "source": source,
                                   "result_ref": result_ref,
                                   "operation_id": token.operation_id})
                return bounded
            if receipt.status == "running":
                self.budget.mark_running(token)
                raise SideEffectInFlight("Side-effect operation is still running",
                                         operation_id=token.operation_id)
            if receipt.status == "not_executed":
                self.budget.fail(token, error=receipt.detail or "not executed",
                                 operation_state="failed_before_execution")
                raise SideEffectError("Service confirmed the operation did not execute",
                                      operation_id=token.operation_id,
                                      state="failed_before_execution",
                                      record=receipt.to_dict())
            if receipt.status == "failed_confirmed":
                self.budget.fail(token, error=receipt.detail or "failed",
                                 operation_state="failed_confirmed")
                raise SideEffectError("Service confirmed a failed operation",
                                      operation_id=token.operation_id,
                                      state="failed_confirmed",
                                      record=receipt.to_dict())
            self.budget.mark_unknown(token, reason=receipt.detail or "unknown service state")
            raise SideEffectUnknown("Side-effect result is unknown; refusing to redo",
                                    operation_id=token.operation_id,
                                    state="unknown", record=receipt.to_dict())

        if supports_query and token.resumed:
            try:
                receipt = self._receipt(service.query(token.operation_id), token.operation_id)
            except Exception as exc:
                self.budget.mark_unknown(token, reason=type(exc).__name__)
                raise SideEffectUnknown("Side-effect receipt query failed",
                                        operation_id=token.operation_id) from exc
            if receipt.status in ("completed", "running", "failed_confirmed", "unknown"):
                return finish(receipt)
            # not_executed falls through to the idempotent submit after identity validation.
            self._validate_receipt_identity(token, receipt)
        elif token.resumed:
            self.budget.mark_unknown(
                token, reason="legacy service cannot query or prove idempotency")
            raise SideEffectUnknown(
                "Side-effect service has no query/idempotency capability; refusing retry",
                operation_id=token.operation_id)
        try:
            receipt = self._receipt(
                service.submit(token.operation_id, {"tool": name, "request": request or {}}),
                token.operation_id,
            )
        except Exception as exc:
            self.budget.mark_unknown(token, reason=type(exc).__name__)
            raise SideEffectUnknown("Side-effect submission result is unknown",
                                    operation_id=token.operation_id) from exc
        return finish(receipt)

    def call(self, role, name, request=None, *, source="native", new_operation=False):
        require(self.current is not None, "No evidence toolbox is bound")
        if (not getattr(self.current, "trace_enabled", True)
                and name in getattr(self.current, "NO_TRACE_TOOLS", ())):
            return {"status": "blocked", "error_code": "TRACE_DISABLED_BY_VARIANT",
                    "retryable": False,
                    "message": "This tool is not in the no-trace whitelist"}
        # Bind omitted references before replay lookup and observation capture.
        if name in ("nice_validity", "nice_distribution", "representative_samples",
                    "nice_sample_scores", "metric_score_profile") and isinstance(request, (dict, type(None))):
            ref = (getattr(self.current, "stage_data", {}).get("input_refs") or {}).get("nice_ref")
            if ref and "nice_ref" not in (request or {}):
                from self_curate.agents.stage_artifacts import described_tools
                if "nice_ref" in described_tools().get(name, {}):
                    request = dict(request or {}, nice_ref=ref)
        if name == "request_recompute" and self.budget is not None:
            return self._call_side_effect(role, name, request, source,
                                          new_operation=new_operation)
        token = None
        if self.budget is not None:
            token = self.budget.reserve(
                tool=name, request=request or {}, source=source,
                side_effect=False, role=role,
                replay=not (getattr(self, "refresh_feedback_reads", False)
                            and role in ("leval", "lopt")),
            )
            if token.replayed:
                self.calls.append({"role": role, "tool": name, "request": request or {},
                                   "observation": token.observation, "source": "replay"})
                return token.observation
        try:
            before = len(getattr(self.current, "full_results", ()))
            result = self.current._call(role, name, request)
            full = (self.current.full_results[-1]
                    if len(getattr(self.current, "full_results", ())) > before else result)
            result_ref = self._persist_result(role, name, request, full)
            bounded = self._bounded(_stage_projection(name, result, self.max_result_chars))
            if token is not None:
                self.budget.complete(token, observation=bounded, result_ref=result_ref)
            self.calls.append({"role": role, "tool": name, "request": request or {},
                               "observation": bounded, "source": source,
                               "result_ref": result_ref})
            return bounded
        except BaseException as exc:
            if token is not None:
                self.budget.fail(token, error=exc)
            raise

    def final_answer(self, answer):
        if self.budget is not None:
            self.budget.record_final_answer(answer=answer)

    def tools_by_role(self):
        from self_curate.agents.smol_client import bind_role_tool

        return {
            role: [
                bind_role_tool(
                    name,
                    "Deterministic EXP002 evidence query: " + name,
                    (lambda request, role=role, name=name: self.call(role, name, request)),
                )
                for name in names
            ]
            for role, names in self.NAMES.items()
        }

    def tool_definitions(self):
        return EvidenceToolbox.tool_definitions(self)


def evolve_program_from_report(parent, report, *, skills):
    """Consume a validated evidence report to make one explicit child ProgramSpec.

    The local rule is deliberately minimal and deterministic: if the report
    recommends reviewing selection skills, switch the first SampleSelect node
    from uniform to ranked.  No report => no change.
    """
    if not report or not report.get("recommended_changes"):
        return None
    wanted = next((c for c in report["recommended_changes"]
                   if c.get("action") == "review_selection_path"), None)
    if wanted is None:
        return None
    raw = parent.to_dict()
    changed = []
    for node in raw["nodes"]:
        if node["op"] == "SampleSelect" and node["params"].get("method") == "uniform":
            node["params"]["method"] = "ranked"
            changed.append(node["id"])
            break
    if not changed:
        # A multi-branch program can still be revised in a measurable way: move
        # one allocation step between the first two branches.
        for node in raw["nodes"]:
            if node["op"] == "MixAllocate":
                shares = node["params"].get("branch_token_shares") or {}
                keys = sorted(shares)
                if len(keys) >= 2:
                    step = 0.01
                    if shares[keys[0]] > 0.02 and shares[keys[1]] < 0.98:
                        shares[keys[0]] = round(shares[keys[0]] - step, 4)
                        shares[keys[1]] = round(shares[keys[1]] + step, 4)
                        changed.append(node["id"])
                        break
    if not changed:
        return None
    raw["program_id"] = "evidence-" + digest({"parent": parent.recipe_hash,
                                               "report": report.get("report_hash")})[:20]
    raw["parent_id"] = parent.program_id
    child = parse_program(raw)
    return {
        "program": child,
        "evidence_report_hash": report.get("report_hash"),
        "citations": [{"flow_id": report.get("flow_id"), "report_hash": report.get("report_hash")}],
        "observations_used": len(report.get("observations") or []),
        "hypothesis": "selection path review should alter the next batch",
        "modified_nodes": changed,
        "expected_flow_change": "SampleSelect ranks instead of sampling uniformly",
        "validation_metric": "selection_dev",
    }


def dry_run_program(*, program, context, objective, backend, execution_id,
                    budget=None):
    """Explicit dry-run; returns a separate flow and never writes the historical best."""
    prepared = prepare_selection(program, context, objective, backend=backend,
                                 attempt_id="dry-run-" + execution_id,
                                 invocation_id="dry-run-" + execution_id)
    if prepared.status != "feasible" or prepared.workflow is None:
        return {"status": prepared.status, "error": prepared.error,
                "program_hash": program.recipe_hash, "dry_run": True}
    flow = build_flow(prepared, run_id=execution_id, branch="dry_run",
                      outer_round=0, inner_attempt=0, execution_id=execution_id,
                      base_model=None, reference_model=None,
                      budget_policy=budget)
    return {"status": "feasible", "flow": flow, "dry_run": True,
            "program_hash": program.recipe_hash, "batch_id": flow["batch_id"]}
