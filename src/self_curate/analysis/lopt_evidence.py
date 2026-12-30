"""Model-driven Lopt consumption of a validated evidence report.

The rule-based ``evolve_program_from_report`` helper remains an explicit test
double; the production path calls the Lopt role task interface and validates
the returned complete ProgramSpec, parent identity, citation and fixed budget
before the next execution consumes it.
"""
from __future__ import annotations

import copy

from self_curate.contracts import ContractError, ErrorCode, digest
from self_curate.contracts.parsing import fields
from self_curate.contracts.program import parse_program
from self_curate.contracts.types import require, text
from self_curate.agents.lopt import program_diff
from self_curate.agents.lopt_tasks import validate_inner_revision
from self_curate.operators.handlers import HANDLERS

from .evidence import compact_finding_rows, slim_skill_feedback, validate_report


class LoptRevisionBlocked(RuntimeError):
    def __init__(self, reason, *, attempts=()):
        self.reason = str(reason)
        self.attempts = list(attempts)
        # Preserve the bounded backend diagnostic in the terminal exception.
        # The role wrapper's generic message otherwise hides the actual field
        # rejection even though it remains available in the structured receipt.
        detail = self.attempts[-1].get("error") if self.attempts else None
        messages = []
        for _ in range(10):
            if not isinstance(detail, dict):
                break
            message = detail.get("message")
            if isinstance(message, str) and message != "Role backend call failed":
                messages.append(message)
            nested = detail.get("details")
            detail = nested.get("error") if isinstance(nested, dict) else None
        self.failure_summary = messages[-1][-1600:] if messages else None
        super().__init__(self.reason + (
            "; backend_reason=" + self.failure_summary if self.failure_summary else ""))


class LoptEvidenceRunner:
    def __init__(self, runtime, *, parent_program, report, flow, skills,
                 edit_policy, max_attempts=3, timeout_seconds=30, validation_metric="selection_dev",
                 history_refs=(), history_entries=(), artifact_refs=None,
                 trace_enabled=True, round_index=None, inner_attempt=None,
                 main_skills=(), quota=None, require_skill_branches=False,
                 guided_forms=None, domain=None, capabilities=None,
                 reference_groups=None, scope_run=None, round_best=None, revision_history=()):
        require(report is not None and report.get("report_hash"), "Lopt needs a validated evidence report")
        validate_report(report, flow_id=flow["flow_id"])
        self.runtime = runtime
        self.parent = parent_program
        self.report = report
        self.flow = flow
        self.skills = tuple(skills)
        self.policy = edit_policy
        self.max_attempts = int(max_attempts)
        self.trace_enabled = bool(trace_enabled)
        self.round_index, self.inner_attempt = round_index, inner_attempt
        self.require_skill_branches = require_skill_branches
        self.main_skills, self.quota = tuple(main_skills), quota
        self.timeout_seconds = float(timeout_seconds)
        self.validation_metric = str(validation_metric)
        self.history_refs = list(history_refs)
        self.history_entries = list(history_entries)
        self.artifact_refs = dict(artifact_refs or {})
        if guided_forms is not None:
            from self_curate.agents.knowledge_forms import normalize_guided_forms_config
            guided_forms = normalize_guided_forms_config(guided_forms, source="lopt guided_forms")
        self.guided_forms = guided_forms if isinstance(guided_forms, dict) and guided_forms.get("enabled") else None
        self.domain = domain or (self.guided_forms or {}).get("domain")
        self.capabilities = dict(capabilities or {})
        self.reference_groups = dict(reference_groups or {})
        self.scope_run = scope_run
        self.round_best = copy.deepcopy(round_best) if isinstance(round_best, dict) else None
        self.revision_history = copy.deepcopy(list(revision_history))
        self.attempts = []

    def _visible_findings(self):
        feedback = self.report.get("skill_feedback") or {}
        findings = feedback.get("findings")
        if findings is None:
            findings = []
        if not isinstance(findings, list):
            raise ValueError("Lopt report findings must be a list")
        from .evidence import evidence_scope, validate_skill_feedback
        expected_scope = digest(evidence_scope(self.flow))
        if feedback:
            validate_skill_feedback(feedback, flow=self.flow)
            if feedback.get("scope_hash") != expected_scope:
                raise ValueError("Lopt evidence feedback belongs to another execution scope")
        visible = []
        for finding in findings:
            if (not isinstance(finding, dict)
                    or finding.get("scope_hash") != expected_scope
                    or not isinstance(finding.get("evidence_id"), str)):
                raise ValueError("Lopt finding is outside the current execution scope")
            visible.append(finding)
        return visible

    def _observation_index(self):
        visible = self._visible_findings()
        if visible:
            rows = []
            for finding in visible:
                skill = finding.get("skill")
                supports = finding.get("supports") or ([skill] if skill else [])
                rows.append({
                    "id": finding["evidence_id"],
                    "evidence_id": finding["evidence_id"],
                    "statement_type": finding.get("statement_type"),
                    "skill": skill,
                    "supports": list(supports),
                    "mean": finding.get("value") if finding.get("statement_type") == "skill_mean" else None,
                    "n": finding.get("denominator"),
                    "value": finding.get("value"),
                    "numerator": finding.get("numerator"),
                    "denominator": finding.get("denominator"),
                    "sample_scope": finding.get("sample_scope"),
                })
            return rows
        # Explicit legacy report without deterministic findings retains the
        # historical question/skill observation index.
        rows = []
        for index, question in enumerate(self.report.get("questions") or []):
            rows.append({
                "id": f"q{index}",
                "tool": question.get("tool"),
                "params": question.get("params"),
                "conclusion": question.get("conclusion"),
                "evidence": question.get("evidence"),
            })
        if self.require_skill_branches:
            from .revision_feedback import branch_map
            branches = branch_map(self.parent, self.main_skills)
            for i, row in enumerate((self.report.get("skill_feedback") or {}).get("skills_low_to_high", [])):
                skill = row["skill"]
                relevant = {skill}
                if self.trace_enabled:
                    relevant.update(s for s,(end,_,_) in branches.items()
                                    if end in row.get("low_by_selected_branch", {}))
                rows.append(dict(id=f"skill:{i}", skill=skill, supports=sorted(relevant),
                                 mean=row["mean"], n=row["n"]))
        return rows

    def _validate_candidate(self, content):
        require(type(content) is dict, "Lopt response must be an object")
        findings = self._visible_findings()
        known_rows = self._observation_index()
        known = {row["id"] for row in known_rows}
        catalog = {f["evidence_id"]: f for f in findings}
        cited = content.get("cited_observation_ids") or []
        require(type(cited) is list and all(isinstance(v, str) for v in cited),
                "cited_observation_ids must be text IDs")
        normalized = validate_inner_revision(
            content, parent_program=self.parent, mode="V3",
            attempt_index=self.inner_attempt or 1,
            max_attempts=max(self.max_attempts, self.inner_attempt or 1),
            main_skills=self.main_skills or None,
            visible_evidence_ids=known,
            finding_catalog=catalog,
            require_change_intent=bool(self.require_skill_branches or findings),
        )
        require(content["task"] == "inner_revision", "Lopt must use the inner_revision task")
        require(content["parent_program_id"] == self.parent.program_id
                and content["parent_recipe_hash"] == self.parent.recipe_hash,
                "Lopt response names another parent", ErrorCode.ARTIFACT_MISMATCH)
        require(content["cited_feedback_id"] == self.report["report_hash"],
                "Lopt cited another report", ErrorCode.ARTIFACT_MISMATCH)
        if content.get("cited_report_hash") is not None:
            require(content["cited_report_hash"] == self.report["report_hash"],
                    "Lopt cited another report hash", ErrorCode.ARTIFACT_MISMATCH)
        require(set(cited) <= known, "Lopt cited an observation outside the report",
                ErrorCode.ARTIFACT_MISMATCH, unknown=sorted(set(cited) - known))
        if known and not normalized["no_change"]:
            require(bool(cited), "A changed program must cite at least one report observation")
        text(content["change_summary"], "change_summary")
        text(content["hypothesis"], "hypothesis")
        expected = content.get("expected_flow_change")
        text(expected, "expected_flow_change")
        metric = content.get("validation_metric")
        require(metric == self.validation_metric, "Lopt selected an unapproved validation metric")
        candidate = normalized["program"]
        if self.require_skill_branches:
            from self_curate.search.skill_direction import skill_branches
            skill_branches(candidate, self.main_skills)
            if not normalized["no_change"] and self.report.get("skill_feedback"):
                from .revision_feedback import validate_targets
                validate_targets(self.parent, candidate, self.main_skills, known_rows, cited)
        for node in candidate.nodes:
            if node.op == "SkillSelect":
                require(set(node.params["skills"]) <= set(self.skills),
                        "SkillSelect uses an unknown skill ID")
        # change_intent references must be visible finding IDs, and all
        # affected branches (including share donors) must be cited.
        if "change_intent" in normalized and normalized["change_intent"]:
            for row in normalized["change_intent"].get("changes") or []:
                require(set(row["evidence_refs"]) <= known,
                        "change_intent cites findings outside the current report",
                        ErrorCode.ARTIFACT_MISMATCH)
        if normalized["no_change"]:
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
                scope={"run": (str(self.scope_run) if self.scope_run is not None
                                else (self.flow.get("header") or {}).get("run_id")),
                       "round": self.round_index, "attempt": self.inner_attempt,
                       "stage": "inner_revision",
                       "execution_id": self.flow.get("header", {}).get("execution_id"),
                       "program_hash": self.parent.recipe_hash,
                       "model_hash": (self.flow.get("header") or {}).get("model_hash"),
                       "snapshot_hash": self.flow.get("header", {}).get("input_snapshot_hash"),
                       "batch_id": self.flow.get("batch_id")},
                inputs={"evidence_report": self.report["report_hash"],
                        "flow": self.flow["flow_id"],
                        "evaluated_parent_recipe_hash": self.parent.recipe_hash,
                        **getattr(self, "artifact_refs", {})},
                history_refs=self.history_refs,
                extra={"history": list(self.history_entries)},
                budget={"revision_retry": attempt, "max_retries_including_first": self.max_attempts, "quota": self.quota},
                feedback_id=self.report["report_hash"])
            work = {
                **stage_work,
                "kind": "lopt_inner_revision",
                "task": "inner_revision",
                **({"length_policy": self.flow["header"]["length_policy"]}
                   if self.flow.get("header", {}).get("length_policy") else {}),
                **({"registered_signal_scopes": self.flow["header"]["registered_signal_scopes"]}
                   if "registered_signal_scopes" in self.flow.get("header", {}) else {}),
                "trace_enabled": self.trace_enabled,
                "mode": "V3",
                "parent_program": self.parent.to_dict(),
                "parent_program_id": self.parent.program_id,
                "parent_recipe_hash": self.parent.recipe_hash,
                "findings": compact_finding_rows(self._visible_findings()),
                "visible_finding_ids": [f["evidence_id"] for f in self._visible_findings()],
                "change_intent_schema": "change-intent-v1",
                "evidence_report": {
                    **({"skill_feedback": slim_skill_feedback(
                        self.report["skill_feedback"], flow=self.flow if self.trace_enabled else None)}
                       if self.report.get("skill_feedback") else {}),
                    **({"feedback_only": True, "measured_feedback": self.report["measured_feedback"]}
                       if self.report.get("feedback_only") else {}),
                    "report_hash": self.report["report_hash"],
                    "flow_id": self.report["flow_id"],
                    "batch_id": self.report.get("batch_id"),
                    "observations": self.report.get("observations"),
                    "hypotheses": self.report.get("hypotheses"),
                    "unresolved": self.report.get("unresolved"),
                    "recommended_changes": self.report.get("recommended_changes"),
                },
                "observations": [{"id": row["id"], "supports": row.get("supports") or (),
                                  "statement_type": row.get("statement_type")}
                                 for row in known],
                "main_skills": list(self.main_skills),
                "require_skill_branches": self.require_skill_branches,
                "round_quota": self.quota,
                "skill_catalog": list(self.skills),
                "operator_catalog": sorted(HANDLERS),
                "fixed_policy": self.policy.to_dict(),
                "attempt_index": self.inner_attempt,
                "revision_retry": attempt,
                "max_revision_retries_including_first": self.max_attempts,
                "validation_metric": self.validation_metric,
                "previous_errors": list(errors[-3:]),
                "round_best": copy.deepcopy(self.round_best),
                "revision_history": copy.deepcopy(self.revision_history),
                "constraints": {"final_benchmark": "unavailable", "complete_program": True},
            }
            if self.guided_forms and self.trace_enabled and self.flow.get("nodes"):
                packed = set(self.flow["final_order"])
                work["node_effects"] = [
                    [n["node_id"], n["operator"], len(n["input_ids"]), len(n["output_ids"]),
                     len(packed.intersection(n["output_ids"]))] for n in self.flow["nodes"]]
                work["length_bypassed"] = bool((self.flow["nodes"][-1].get("details") or {})
                                               .get("length_policy", {}).get("skipped"))
            if self.guided_forms:
                from self_curate.agents.knowledge_forms import (
                    GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
                )
                work.update({
                    "interaction_protocol": GUIDED_FORMS_PROTOCOL,
                    "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
                    "revision_form_protocol": "action-choice-then-bound-parameters-v1",
                    "domain": self.domain,
                    "capabilities": dict(self.capabilities),
                    "reference_groups": dict(self.reference_groups),
                    "round_budgets": ([int(self.quota)] if self.quota is not None else []),
                })
            if not self.trace_enabled:
                from .evidence import EvidenceToolbox
                denied = EvidenceToolbox.NO_TRACE_TOOLS
                work["available_tools"] = [t for t in work["available_tools"] if t not in denied]
                work["task_card"]["tools"] = list(work["available_tools"])
            from .evidence import project_role_evidence_work
            work = project_role_evidence_work(work)
            try:
                reply = self.runtime.generate(
                    "lopt", work, timeout_seconds=self.timeout_seconds,
                    validator=self._validate_candidate,
                )
                content = reply.content
                candidate, diff, no_change = self._validate_candidate(content)
                normalized = validate_inner_revision(
                    content, parent_program=self.parent, mode="V3",
                    attempt_index=self.inner_attempt or attempt,
                    max_attempts=max(self.max_attempts, self.inner_attempt or attempt),
                    main_skills=self.main_skills or None,
                    visible_evidence_ids={row["id"] for row in self._observation_index()},
                    finding_catalog={f["evidence_id"]: f for f in self._visible_findings()},
                    require_change_intent=bool(self.require_skill_branches or self._visible_findings()),
                )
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
                    "change_intent": normalized.get("change_intent"),
                    "changed_branches": normalized.get("changed_branches"),
                    "attempt": attempt,
                    "model_call_id": reply.call_id,
                }
            except Exception as exc:
                from self_curate.agents.context import ContextBudgetExceeded
                from self_curate.agents.guided_steps import GuidedRequirementError
                from self_curate.agents.guided_forms import GuidedFormRequirementError
                context_refusal = False
                correction_exhausted = False
                precondition_refusal = False
                cursor = exc
                for _ in range(10):
                    if isinstance(cursor, ContextBudgetExceeded):
                        context_refusal = True
                    if isinstance(cursor, (GuidedRequirementError, GuidedFormRequirementError)):
                        precondition_refusal = True
                    if "correction exhausted" in str(cursor).lower():
                        correction_exhausted = True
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
                if context_refusal:
                    raise LoptRevisionBlocked(
                        "Lopt revision context budget refused; identical outer retries cannot repair the request",
                        attempts=self.attempts) from exc
                if correction_exhausted:
                    raise LoptRevisionBlocked(
                        "Lopt bounded correction exhausted; refusing to reset its budget through an outer retry",
                        attempts=self.attempts) from exc
                if precondition_refusal:
                    raise LoptRevisionBlocked(
                        "Lopt coordinator precondition failed; model retries cannot repair source evidence",
                        attempts=self.attempts) from exc
        raise LoptRevisionBlocked("Lopt produced no valid evidence revision", attempts=self.attempts)
