"""Model-driven Lopt consumption of a validated evidence report.

The rule-based ``evolve_program_from_report`` helper remains an explicit test
double; the production path calls the Lopt role task interface and validates
the returned complete ProgramSpec, parent identity, citation and fixed budget
before the next execution consumes it.
"""
from __future__ import annotations

from self_curate.contracts import ContractError, ErrorCode, digest
from self_curate.contracts.parsing import fields
from self_curate.contracts.program import parse_program
from self_curate.contracts.types import require, text
from self_curate.agents.lopt import program_diff
from self_curate.agents.lopt_tasks import validate_inner_revision
from self_curate.operators.handlers import HANDLERS

from .evidence import validate_report


class LoptRevisionBlocked(RuntimeError):
    def __init__(self, reason, *, attempts=()):
        super().__init__(reason)
        self.reason = str(reason)
        self.attempts = list(attempts)


class LoptEvidenceRunner:
    def __init__(self, runtime, *, parent_program, report, flow, skills,
                 edit_policy, max_attempts=3, timeout_seconds=30, validation_metric="selection_dev",
                 history_refs=(), history_entries=(), artifact_refs=None):
        require(report is not None and report.get("report_hash"), "Lopt needs a validated evidence report")
        validate_report(report, flow_id=flow["flow_id"])
        self.runtime = runtime
        self.parent = parent_program
        self.report = report
        self.flow = flow
        self.skills = tuple(skills)
        self.policy = edit_policy
        self.max_attempts = int(max_attempts)
        self.timeout_seconds = float(timeout_seconds)
        self.validation_metric = str(validation_metric)
        self.history_refs = list(history_refs)
        self.history_entries = list(history_entries)
        self.artifact_refs = dict(artifact_refs or {})
        self.attempts = []

    def _observation_index(self):
        rows = []
        for index, question in enumerate(self.report.get("questions") or []):
            rows.append({
                "id": f"q{index}",
                "tool": question.get("tool"),
                "params": question.get("params"),
                "conclusion": question.get("conclusion"),
                "evidence": question.get("evidence"),
            })
        return rows

    def _validate_candidate(self, content):
        require(type(content) is dict, "Lopt response must be an object")
        fields(content, ("task", "parent_program_id", "parent_recipe_hash", "program",
                         "change_summary", "hypothesis", "cited_feedback_id"),
               ("cited_report_hash", "cited_observation_ids", "no_change",
                "expected_flow_change", "validation_metric"))
        require(content["task"] == "inner_revision", "Lopt must use the inner_revision task")
        require(content["parent_program_id"] == self.parent.program_id
                and content["parent_recipe_hash"] == self.parent.recipe_hash,
                "Lopt response names another parent", ErrorCode.ARTIFACT_MISMATCH)
        require(content["cited_feedback_id"] == self.report["report_hash"],
                "Lopt cited another report", ErrorCode.ARTIFACT_MISMATCH)
        if content.get("cited_report_hash") is not None:
            require(content["cited_report_hash"] == self.report["report_hash"],
                    "Lopt cited another report hash", ErrorCode.ARTIFACT_MISMATCH)
        known = {row["id"] for row in self._observation_index()}
        cited = content.get("cited_observation_ids") or []
        require(type(cited) is list and all(isinstance(v, str) for v in cited),
                "cited_observation_ids must be text IDs")
        require(set(cited) <= known, "Lopt cited an observation outside the report",
                ErrorCode.ARTIFACT_MISMATCH, unknown=sorted(set(cited) - known))
        if known and not content.get("no_change"):
            require(bool(cited), "A changed program must cite at least one report observation")
        text(content["change_summary"], "change_summary")
        text(content["hypothesis"], "hypothesis")
        expected = content.get("expected_flow_change")
        text(expected, "expected_flow_change")
        metric = content.get("validation_metric") or self.validation_metric
        require(metric == self.validation_metric, "Lopt selected an unapproved validation metric")
        candidate = parse_program(content["program"])
        if content.get("no_change"):
            require(candidate.recipe_hash == self.parent.recipe_hash,
                    "no_change must return the exact parent program")
            return candidate, None, True
        require(candidate.parent_id == self.parent.program_id,
                "Lopt program parent_id changed", ErrorCode.ARTIFACT_MISMATCH)
        diff = program_diff(self.parent, candidate)
        require(len(diff.added) + len(diff.removed) + len(diff.modified) <= self.policy.max_changed_nodes,
                "Lopt exceeds the fixed changed-node budget")
        require(len(candidate.nodes) <= self.policy.max_nodes, "Lopt exceeds the fixed node budget")
        require(self.policy.allow_seed_change or not diff.seed_changed,
                "Lopt changed a fixed seed")
        for node in candidate.nodes:
            if node.op == "MixAllocate":
                require(all(self.policy.minimum_share <= v <= self.policy.maximum_share
                            for v in node.params["branch_token_shares"].values()),
                        "Lopt violates fixed branch share bounds")
        return candidate, diff, False

    def propose(self):
        known = self._observation_index()
        errors = []
        for attempt in range(1, self.max_attempts + 1):
            from self_curate.agents.stage_protocol import build_work
            stage_work = build_work(
                stage="inner_revision",
                scope={"round": None, "attempt": attempt,
                       "stage": "inner_revision",
                       "program_hash": self.parent.recipe_hash,
                       "batch_id": self.flow.get("batch_id")},
                inputs={"evidence_report": self.report["report_hash"],
                        "flow": self.flow["flow_id"],
                        "best_program": self.parent.recipe_hash,
                        **getattr(self, "artifact_refs", {})},
                history_refs=self.history_refs,
                extra={"history": list(self.history_entries)},
                budget={"attempt_index": attempt, "max_attempts": self.max_attempts},
                feedback_id=self.report["report_hash"])
            work = {
                **stage_work,
                "kind": "lopt_inner_revision",
                "task": "inner_revision",
                "mode": "V3",
                "parent_program": self.parent.to_dict(),
                "parent_program_id": self.parent.program_id,
                "parent_recipe_hash": self.parent.recipe_hash,
                "evidence_report": {
                    "report_hash": self.report["report_hash"],
                    "flow_id": self.report["flow_id"],
                    "batch_id": self.report.get("batch_id"),
                    "observations": self.report.get("observations"),
                    "hypotheses": self.report.get("hypotheses"),
                    "unresolved": self.report.get("unresolved"),
                    "recommended_changes": self.report.get("recommended_changes"),
                },
                "observations": known,
                "skill_catalog": list(self.skills),
                "operator_catalog": sorted(HANDLERS),
                "fixed_policy": self.policy.to_dict(),
                "attempt_index": attempt,
                "max_attempts": self.max_attempts,
                "validation_metric": self.validation_metric,
                "previous_errors": list(errors[-3:]),
                "constraints": {"final_benchmark": "unavailable", "complete_program": True},
            }
            try:
                reply = self.runtime.generate(
                    "lopt", work, timeout_seconds=self.timeout_seconds,
                    validator=self._validate_candidate,
                )
                content = reply.content
                candidate, diff, no_change = self._validate_candidate(content)
                self.attempts.append({"index": attempt, "status": "accepted",
                                      "call_id": reply.call_id})
                citations = {
                    "report_hash": self.report["report_hash"],
                    "flow_id": self.report["flow_id"],
                    "observation_ids": list(content.get("cited_observation_ids") or []),
                    "call_id": reply.call_id,
                }
                return {
                    "program": candidate,
                    "parent_program": self.parent,
                    "parent_program_id": self.parent.program_id,
                    "parent_recipe_hash": self.parent.recipe_hash,
                    "evidence_report_hash": self.report["report_hash"],
                    "citations": citations,
                    "observations_used": len(content.get("cited_observation_ids") or []),
                    "hypothesis": content["hypothesis"],
                    "change_summary": content["change_summary"],
                    "modified_nodes": [] if no_change or diff is None else list(diff.modified),
                    "expected_flow_change": content["expected_flow_change"],
                    "validation_metric": content["validation_metric"],
                    "no_change": bool(no_change),
                    "attempt": attempt,
                    "model_call_id": reply.call_id,
                }
            except Exception as exc:
                cursor = exc
                for _ in range(10):
                    if "budget_exhausted" in str(cursor).lower():
                        raise
                    cursor = getattr(cursor, "__cause__", None) or getattr(cursor, "__context__", None)
                    if cursor is None:
                        break
                error = (
                    exc.to_dict() if isinstance(exc, ContractError)
                    else {"code": ErrorCode.ARTIFACT_MISMATCH.value, "message": str(exc),
                          "details": {"exception": type(exc).__name__}}
                )
                errors.append(error)
                self.attempts.append({"index": attempt, "status": "invalid", "error": error})
        raise LoptRevisionBlocked("Lopt produced no valid evidence revision", attempts=self.attempts)
