"""Deterministic execution diagnostics, evidence investigation and role tools.

The module owns calculations and evidence validation.  Agents may choose which
bounded tool to call, but they cannot invent numeric facts or access arbitrary
files/benchmarks.  Every tool observation is stored with the question, parameters
and citation identity.
"""
from __future__ import annotations

import json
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

from .sample_flow import SampleFlowQuery, build_flow, load_flow, publish_flow, verify_flow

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


def build_dev_report(*, model_hash, benchmark, tasks):
    """Build a task-level development report from deterministic execution rows."""
    rows = []
    skill_counts = {}
    for row in tasks:
        value = bool(row.get("passed"))
        skills = row.get("skills")
        if skills is None and row.get("skill") is not None:
            skills = [row.get("skill")]
        skills = list(skills or [])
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
        "task_manifest_ref": report.get("task_manifest_ref") or report.get("task_ids"),
        "skill_to_task": skill_to_task,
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
        "missing_samples": report.get("missing_samples") or [],
        "comparable": report.get("comparable"),
        "reason": report.get("reason"),
        "model_ref": report.get("scoring_model_ref"),
        "batch_id": report.get("batch_id"),
        "protocol": report.get("aggregation"),
        "checks": report.get("checks") or [],
        "field_guide": {
            "rollouts_per_task": "M; not the total number of rollouts",
            "expected_total_rollouts": "unique_task_count * M",
            "actual_total_rollouts": "actual completed rollouts",
            "normalization_divisor_per_task": "fixed denominator inside each target",
        },
    }


def nice_distribution(report, *, skills=None, bins=None):
    """Versioned text-only NICE distribution and subset_lower_tail_v1 objective.

    Sample input is the report's per-sample max (the frozen single-sample score
    source); per-skill sections reuse that same value and are explanatory, not a
    second ranking rule.  Incomparable reports return objective=None.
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
    for skill in (skills or ()):
        subset = [row["score"] for row in rows if skill in row["memberships"]]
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
                 "round_best", "round_history", "metric_score_profile"),
    }
    STAGE_NAMES = {
        "lopt": ("skill_report", "pool_summary", "length_distribution",
                 "operator_catalog", "metric_coverage", "round_best",
                 "round_history", "metric_score_profile", "nice_distribution", "nice_sample_scores"),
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

    def __init__(self, *, flow, view, batch, dev_report=None, before_report=None,
                 training_exposure=None, supplemental_service=None, supplement_budget=8,
                 output=None, max_calls_per_role=64, dry_run_context=None,
                 dry_run_objective=None, dry_run_budget=3, max_result_chars=12000,
                 replay_calls=None, artifacts=None, stage_history=None,
                 stage_data=None, problem_tracker=None):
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
                    if skill in best_scores:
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
                distribution = nice.get("distribution")
                if distribution is None and nice.get("sample_scores"):
                    distribution = nice_distribution(nice)
                return {"status": "ok", "rows": [distribution or {}],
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
        if self.runtime is not None:
            return self.runtime.run_tool(role, name, request or {},
                                         lambda: self._call(role, name, request),
                                         lambda value: {"keys": sorted(value)[:32],
                                                        "bounded": True})
        return self._call(role, name, request)

    def tools_by_role(self):
        """Build harness-managed smolagents tools; no shell/Python/file tools."""
        from self_curate.agents.smol_client import bind_role_tool
        from self_curate.agents.stage_artifacts import described_tools

        schemas = described_tools()
        result = {}
        for role, names in self.NAMES.items():
            tools = []
            for name in names:
                schema = schemas.get(name)
                description = ("Deterministic stage evidence tool " + name +
                               ". Input is a JSON object with exactly these fields: " +
                               json.dumps(schema or {"request": "object"}))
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
        if name == "request_recompute" and self.budget is not None:
            return self._call_side_effect(role, name, request, source,
                                          new_operation=new_operation)
        token = None
        if self.budget is not None:
            token = self.budget.reserve(
                tool=name, request=request or {}, source=source,
                side_effect=False, role=role,
            )
            if token.replayed:
                return token.observation
        try:
            result = self.current._call(role, name, request)
            full = (self.current.full_results[-1]
                    if getattr(self.current, "full_results", None) else result)
            result_ref = self._persist_result(role, name, request, full)
            bounded = self._bounded(result)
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
