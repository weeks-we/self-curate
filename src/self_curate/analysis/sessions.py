"""Agent-driven interactive investigation over the deterministic toolbox.

The production path lets the role model choose tools and observations in the
real harness.  Code owns the tool catalog, permissions, budgets, state and the
final fact/citation validation; the deterministic ``investigate`` functions
remain available as analysis tools and test baselines, but the formal V3 path
uses these sessions instead of calling them directly.
"""
from __future__ import annotations

import copy
import json

from self_curate.contracts import ContractError, ErrorCode, canonical_json, digest
from .evidence import compact_finding_rows, slim_skill_feedback
from self_curate.contracts.types import require, text

from .evidence import (
    SCHEMA_REPORT, _hash, _report_hash, evidence_scope, validate_report,
)
from .sample_flow import sample_events


def _finite_number(value):
    import math
    return (type(value) in (int, float) and not isinstance(value, bool)
            and math.isfinite(float(value)))


PLACEHOLDER_CONCLUSIONS = frozenset({
    "State one supported fact from this scope.",
    "State one supported fact for this stage.",
    "The supplied deterministic aggregate finding applies to this batch.",
})


class LexecBlocked(RuntimeError):
    def __init__(self, reason, *, observations=()):
        super().__init__(reason)
        self.reason = str(reason)
        self.observations = list(observations)


def _bounded(value, limit=4096):
    text_value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(text_value) <= limit:
        return value
    return {"truncated": True, "chars": len(text_value), "preview": text_value[:limit]}


class LexecSession:
    """Node-by-node driver used as ``execute_program(step_callback=...)``.

    The callback runs in the real operator loop, so a node has already been
    computed before the model sees it.  The model may continue, inspect a
    bounded tool, or stop; code rejects any attempt to alter the program,
    budget, quality or objective.
    """

    FORBIDDEN = ("program", "budget", "quality", "objective", "seed", "nodes", "threshold")

    def __init__(self, runtime, toolbox=None, *, toolbox_factory=None,
                 max_model_calls_per_node=5, max_tool_calls_per_node=4,
                 timeout_seconds=30, persist=None, history_refs=(), quota=None,
                 token_target=None, trace_enabled=True):
        self.runtime = runtime
        self.toolbox = toolbox
        self.toolbox_factory = toolbox_factory
        self.persist = persist
        self.max_model_calls_per_node = int(max_model_calls_per_node)
        self.max_tool_calls_per_node = int(max_tool_calls_per_node)
        self.timeout_seconds = float(timeout_seconds)
        self.history_refs = list(history_refs)
        self.quota = quota
        self.token_target = token_target
        self.trace_enabled = bool(trace_enabled)
        self.steps = []
        self.decisions = []
        self.observations = []
        self._seen_calls = 0
        self.budget = getattr(toolbox, "budget", None)

    def review_turnover(self, order, traces, program, prior):
        """Deterministic final Lexec check before any new NICE work."""
        from .revision_feedback import nearest_batch, selection_signatures, selection_effects
        result = nearest_batch(order, [(i,v["order"]) for i,v in prior.items()])
        if result is None or result["passed"]:
            return None
        ref = prior[result["reference_attempt"]]
        reason = "UNCHANGED_MEMBERSHIP" if result["new_members"] == 0 else "LOW_MEMBERSHIP_TURNOVER"
        feedback = dict(violations=[reason], turnover=result,
                        same_as_attempt=result["reference_attempt"])
        if self.trace_enabled:
            effects = selection_effects(ref["nodes"],selection_signatures(traces),ref["program"],program)
            feedback["operator_effects"] = sorted(effects, key=lambda x:not x["edits"])
            if traces:
                feedback["length_policy"] = traces[-1].details.get("length_policy") or {}
        self.decisions.append({"action":"replan","reason":reason,"turnover":result})
        return feedback

    def _collect_new_calls(self):
        calls = list(getattr(self.toolbox, "calls", []) or ())
        for entry in calls[self._seen_calls:]:
            self.observations.append({
                "call": len(self.observations),
                "role": entry.get("role", "lexec"),
                "tool": entry.get("tool"),
                "request": _bounded(entry.get("request") or {}),
                "observation": _bounded(entry.get("observation"), limit=12000),
                "observation_hash": digest(entry.get("observation")),
            })
        self._seen_calls = len(calls)

    def _persist(self):
        if self.persist is not None:
            self.persist(self.observations)

    def _end_node(self):
        if self.budget is not None:
            self.budget.end_node()

    def _validate(self, content):
        require(type(content) is dict, "Lexec action must be an object")
        require(content.get("action") in ("continue", "investigate", "diagnose",
                                         "request_recompute", "stop"),
                "Lexec may only continue, investigate, request an authorized "
                "recompute, or stop")
        forbidden = sorted(set(content) & set(self.FORBIDDEN))
        require(not forbidden, "Lexec may not change program/budget/quality/objective",
                ErrorCode.ARTIFACT_MISMATCH, fields=forbidden)
        if content["action"] in ("investigate", "diagnose", "request_recompute"):
            require(content.get("tool") in self.toolbox.NAMES["lexec"],
                    "Lexec requested an unknown or unauthorized tool")
            require(isinstance(content.get("request") or {}, dict), "Tool request must be an object")
        if content["action"] == "stop":
            text(content.get("reason"), "Lexec stop reason")

    def __call__(self, node, traces, values):
        if self.toolbox_factory is not None:
            self.toolbox = self.toolbox_factory(traces)
        if self.budget is not None:
            self.budget.begin_node(node.id, max_calls=self.max_tool_calls_per_node)
        observation_start = len(self.observations)
        trace = traces[-1]
        input_ids = [i for _, ids in trace.inputs for i in ids]
        summary = {
            "node_id": node.id,
            "operator": node.op,
            "parents": [name for name, _ in trace.inputs],
            "input_count": len(input_ids),
            "unique_inputs": len(set(input_ids)),
            "output_count": len(trace.output_ids),
            "unique_outputs": len(set(trace.output_ids)),
            "exclusion_count": len(trace.exclusions),
            "overlap_removed": len((trace.details or {}).get("overlaps", ())),
            "duplicate_outputs": len(trace.output_ids) != len(set(trace.output_ids)),
            "params": (trace.details or {}).get("params") or {},
        }
        if self.trace_enabled:
            output_preview = list(trace.output_ids[:3])
            exclusion_preview = [
                {"data_id": data_id, "reason": reason}
                for data_id, reason, _ in trace.exclusions[:3]
            ]
            summary["output_ids"] = {
                "preview": output_preview,
                "sample_rule": "first_3_in_trace_output_order",
                "shown": len(output_preview),
                "total": len(trace.output_ids),
                "has_more": len(output_preview) < len(trace.output_ids),
            }
            summary["exclusions"] = {
                "preview": exclusion_preview,
                "sample_rule": "first_3_in_trace_exclusion_order",
                "shown": len(exclusion_preview),
                "total": len(trace.exclusions),
                "has_more": len(exclusion_preview) < len(trace.exclusions),
            }
        else:
            reasons = {}
            for _, reason, _ in trace.exclusions:
                reasons[str(reason)] = reasons.get(str(reason), 0) + 1
            reason_rows = [
                {"reason": reason, "count": count}
                for reason, count in sorted(reasons.items())]
            summary["exclusions"] = {
                "preview": reason_rows[:3],
                "sample_rule": "aggregate_counts_by_reason",
                "shown": min(3, len(reason_rows)),
                "total": len(reason_rows),
                "has_more": len(reason_rows) > 3,
                "aggregate": reason_rows,
            }
            summary["trace_projection"] = "aggregate_counts_only"
        summary["overlap_removed_note"] = (
            "overlap_removed is structural de-duplication across branches, not a quality failure")
        summary["full_trace_persisted_untruncated"] = True
        status = "ok" if not summary["duplicate_outputs"] else "duplicate_ids"
        step = {"node_id": node.id, "operator": node.op, "counts": summary,
                "status": status, "model_calls": 0, "tool_calls": 0}
        self.steps.append(step)
        self.runtime.set_task_state("lexec", {
            "current_node": node.id,
            "step": len(self.steps),
            "flow_status": status,
        })
        if summary["duplicate_outputs"]:
            self._end_node()
            raise LexecBlocked("duplicate IDs after node " + node.id, observations=self.observations)

        tool_calls = 0
        for call_index in range(self.max_model_calls_per_node):
            from self_curate.agents.stage_protocol import card, WORK_GUIDE
            stage_name = "lexec_node_review"
            current = getattr(self.toolbox, "current", self.toolbox)
            denied = (set(getattr(current, "NO_TRACE_TOOLS", ()) or ())
                      if not self.trace_enabled else set())
            task_card = card(stage_name)
            task_card["tools"] = [name for name in task_card.get("tools") or ()
                                  if str(name) not in denied]
            lexec_header = self.toolbox.flow.get("header") or {}
            lexec_scope = {
                "run": lexec_header.get("run_id"),
                "round": lexec_header.get("outer_round"),
                "attempt": lexec_header.get("inner_attempt"),
                "execution_id": lexec_header.get("execution_id"),
                "program_hash": lexec_header.get("program_hash") or self.toolbox.flow.get("program_hash"),
                "model_hash": lexec_header.get("model_hash"),
                "snapshot_hash": lexec_header.get("input_snapshot_hash"),
                "batch_id": self.toolbox.flow.get("batch_id")}
            work = {
                "kind": "lexec_interactive",
                "scope": lexec_scope,
                "trace_enabled": self.trace_enabled,
                "stage": stage_name,
                "task_card_id": stage_name,
                "task_card": task_card,
                "work_guide": WORK_GUIDE,
                "history_refs": getattr(self, "history_refs", []),
                "step": len(self.steps),
                "node": summary,
                "quota": self.quota,
                "token_target": self.token_target,
                "program_goal": "select the exact round quota; exclusions are expected",
                "allowed_actions": ["continue", "investigate", "diagnose",
                                    "request_recompute", "stop"],
                "tools": list(task_card["tools"]),
                "observations": self.observations[observation_start:][-6:],
                "constraints": {
                    "program": "immutable",
                    "budget": "immutable",
                    "quality": "immutable",
                    "objective": "immutable",
                    "final_benchmark": "unavailable",
                },
                "budget": {
                    "model_calls_left": self.max_model_calls_per_node - call_index,
                    "tool_calls_left": self.max_tool_calls_per_node - tool_calls,
                },
            }
            if self.trace_enabled and getattr(self, "execution_history", None):
                issues = []
                for prior in self.execution_history:
                    targets = [row for row in prior["affected"] if row[:2] == [node.id,node.op]]
                    if targets or node.op in ("MixAllocate","BudgetPack","QualityGate"):
                        issues.append({**{k:v for k,v in prior.items() if k != "rejected_nodes_hash"}, "affected":targets[:1],
                            "same_params":any(row[2] == summary["params"] for row in targets)})
                if issues:
                    work["execution_issues"] = issues
            reply = self.runtime.generate("lexec", work, validator=self._validate,
                                          timeout_seconds=self.timeout_seconds)
            content = reply.content
            self._collect_new_calls()
            self._persist()
            step["model_calls"] += 1
            if content["action"] == "continue":
                self.decisions.append({"node_id": node.id, "action": "continue",
                                       "observation_calls": tool_calls})
                self._end_node()
                return "continue"
            if content["action"] == "stop":
                self.decisions.append({"node_id": node.id, "action": "stop",
                                       "reason": content["reason"]})
                self._end_node()
                raise LexecBlocked(content["reason"], observations=self.observations)
            if tool_calls >= self.max_tool_calls_per_node:
                self._end_node()
                raise LexecBlocked("Lexec tool-call budget exhausted at " + node.id,
                                   observations=self.observations)
            tool = content["tool"]
            if tool in denied:
                raise LexecBlocked("Trace tool requested under no-trace variant: " + str(tool),
                                   observations=self.observations)
            request = content.get("request") or {}
            result = self.toolbox.call("lexec", tool, request, source="session")
            observation = {
                "call": len(self.observations),
                "node_id": node.id,
                "tool": tool,
                "request": _bounded(request),
                "observation": _bounded(result, limit=12000),
                "observation_hash": digest(result),
            }
            self.observations.append(observation)
            tool_calls += 1
            step["tool_calls"] = tool_calls
            self._persist()
            self.decisions.append({"node_id": node.id, "action": content["action"],
                                   "tool": tool, "call": observation["call"]})
        self._end_node()
        raise LexecBlocked("Lexec model-call budget exhausted at " + node.id,
                           observations=self.observations)


class LevalSession:
    """Multi-step, tool-using Leval investigation; code validates every fact."""

    REPORT_ACTIONS = (
        "review_selection_path", "review_output_failure_filter",
        "keep_program", "insufficient_evidence",
    )

    def __init__(self, runtime, toolbox, *, checklist=None, max_steps=10,
                   max_tool_calls=10, timeout_seconds=30, history_refs=(),
                   state_path=None, allow_trace=True,
                   legacy_text_observations=False):
        self.runtime = runtime
        self.toolbox = toolbox
        self.legacy_text_observations = bool(legacy_text_observations)
        self.checklist = list(checklist or (
            "validity and denominator", "change scale and task flips",
            "output/truncation/format failures", "actual training exposure",
            "screening path", "hypotheses, counter-evidence and gaps",
        ))
        self.max_steps = int(max_steps)
        self.max_tool_calls = int(max_tool_calls)
        self.timeout_seconds = float(timeout_seconds)
        self.history_refs = list(history_refs)
        self.allow_trace = bool(allow_trace)
        self.observations = []
        self.questions = []
        self.stage = "leval_nice_validity"
        self.stage_answers = []
        self._seen_calls = len(getattr(toolbox, "calls", []) or ())
        self.budget = getattr(toolbox, "budget", None)
        from pathlib import Path
        self.state_path = Path(state_path) if state_path else None
        current = getattr(toolbox, "current", toolbox)
        stage_data = getattr(current, "stage_data", {}) or {}
        header = (getattr(toolbox, "flow", None) or {}).get("header") or {}
        scope = stage_data.get("scope") or {}
        self.session_identity = digest({
            "schema": "leval-session-identity-v2",
            "flow": self.toolbox.flow.get("flow_id"),
            "batch": self.toolbox.batch.batch_id,
            "inputs": stage_data.get("input_refs", {}),
            "scope": {k: scope.get(k) for k in ("run", "round", "attempt", "model_hash",
                                                  "batch_id") if k in scope},
            "header": {k: header.get(k) for k in ("outer_round", "inner_attempt",
                                                    "model_hash", "reference_model",
                                                    "program_hash", "flow_id")
                       if k in header}})
        self.completed_report = None
        if self.state_path and self.state_path.is_file():
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            require(saved.get("identity") == self.session_identity,
                    "Leval checkpoint identity changed")
            body = {k: v for k, v in saved.items() if k != "sha256"}
            require(digest(body) == saved.get("sha256"), "Leval checkpoint changed")
            self.stage = saved["stage"]
            self.observations = saved["observations"]
            self.stage_answers = saved["stage_answers"]
            self.completed_report = saved.get("completed_report")
            required = [("leval_nice_validity", {"nice_validity"}),
                        ("leval_distribution", {"nice_distribution", "nice_sample_scores"})]
            if self.allow_trace:
                required.append(("leval_trace", {"sample_path"}))
            seen = {o.get("tool") for o in self.observations
                    if not (isinstance(o.get("observation"), dict)
                            and o["observation"].get("status") == "error")}
            for stage, tools in required:
                if not seen.intersection(tools):
                    self.stage = stage
                    self.completed_report = None
                    break

    def _checkpoint(self, report=None):
        if self.state_path:
            from self_curate.experiments.ordinary.common import write
            body = {"identity": self.session_identity, "stage": self.stage,
                    "observations": self.observations, "stage_answers": self.stage_answers,
                    "completed_report": report}
            write(self.state_path, {**body, "sha256": digest(body)})

    def _collect_new_calls(self):
        calls = list(getattr(self.toolbox, "calls", []) or ())
        for entry in calls[self._seen_calls:]:
            self.observations.append({
                "call": len(self.observations),
                "role": entry.get("role", "leval"),
                "tool": entry.get("tool"),
                "request": _bounded(entry.get("request") or {}),
                "observation": _bounded(entry.get("observation"), limit=12000),
                "observation_hash": digest(entry.get("observation")),
            })
        self._seen_calls = len(calls)

    def _stage_data(self):
        current = getattr(self.toolbox, "current", self.toolbox)
        return dict(getattr(current, "stage_data", {}) or {})

    def _validate_representative_finding(self, finding):
        """Validate one low-group representative sample per supported skill."""
        if not isinstance(finding, dict):
            raise ValueError("Representative finding must be an object")
        statement = finding.get("statement_type")
        is_rep = statement == "representative_example" or finding.get("sample_scope") == "single_example"
        trace_types = {"representative_example", "route_count", "source_branch_count",
                       "low_group_source_branch_count"}
        if not self.allow_trace and (is_rep or statement in trace_types
                                     or any(k in finding for k in (
                                         "data_id", "path_group", "route", "node_id"))):
            raise ValueError("no_trace variant must physically remove sample/path findings")
        if not is_rep:
            return
        scope_hash = digest(evidence_scope(self.toolbox.flow))
        if finding.get("scope_hash") != scope_hash:
            raise ValueError("Representative sample belongs to another execution scope")
        data_id = finding.get("data_id")
        if not isinstance(data_id, str) or not data_id:
            raise ValueError("Representative sample lacks data_id")
        if data_id not in set(self.toolbox.flow.get("final_order") or ()):
            raise ValueError("Representative sample was not finally selected in this batch")
        events = sample_events(self.toolbox.flow, {data_id})
        if not events.get(data_id):
            raise ValueError("Representative sample lacks a verified selection route")
        if not any(e.get("operator") == "BudgetPack" and e.get("output")
                   for e in events.get(data_id, ())):
            raise ValueError("Representative sample lacks a verified final selection step")
        flow_scope = evidence_scope(self.toolbox.flow)
        header = self.toolbox.flow.get("header") or {}
        if finding.get("scope_hash") != digest(flow_scope):
            raise ValueError("Representative sample scope differs from flow/model/attempt scope")
        supports = finding.get("supports") or ()
        if not isinstance(supports, list) or not supports:
            raise ValueError("Representative sample must name its supported skill(s)")
        fb = getattr(self, "skill_feedback", None)
        rows = {row.get("skill"): row for row in (fb or {}).get("skills_low_to_high") or ()
                if isinstance(row, dict)}
        for skill in supports:
            if skill in rows:
                row = rows[skill]
                cutoff = row.get("low_cutoff")
                value = finding.get("value")
                if not (_finite_number(value) and _finite_number(cutoff)
                        and float(value) <= float(cutoff)):
                    raise ValueError(
                        f"Representative sample is outside low group for skill {skill}")
                if finding.get("skill") not in (None, skill) and len(supports) == 1:
                    raise ValueError("Representative sample skill label differs")
                lowest = row.get("lowest")
                if isinstance(lowest, dict) and lowest.get("data_id"):
                    if lowest.get("data_id") != data_id:
                        raise ValueError(
                            f"Representative sample differs from validated low sample for {skill}")
            if finding.get("low_cutoff") is not None and _finite_number(
                    finding.get("low_cutoff")) and _finite_number(finding.get("value")):
                if float(finding["value"]) > float(finding["low_cutoff"]):
                    raise ValueError("Representative sample value exceeds recorded low cutoff")

    def _visible_findings(self):
        data = self._stage_data()
        raw = data.get("findings")
        if raw is None:
            report = data.get("evidence_report") or {}
            raw = (report.get("skill_feedback") or {}).get("findings") or []
        if not isinstance(raw, list):
            raise ValueError("Visible findings must be a list")
        expected_scope = digest(evidence_scope(self.toolbox.flow))
        result = []
        for finding in raw:
            if not isinstance(finding, dict) or not isinstance(finding.get("evidence_id"), str):
                raise ValueError("Malformed visible deterministic finding")
            if finding.get("scope_hash") != expected_scope:
                raise ValueError("Visible finding belongs to another execution scope")
            self._validate_representative_finding(finding)
            result.append(finding)
        return result

    def _visible_findings_map(self):
        return {f["evidence_id"]: f for f in self._visible_findings()}

    def _findings_required(self):
        data = self._stage_data()
        return bool(data.get("finding_catalog_required") or "findings" in data)

    def _validate_finding_citations(self, report):
        """Validate finding IDs exist and belong to the current scope."""
        if not isinstance(report, dict):
            raise ValueError("Leval report must be an object")
        citations = report.get("observations") or []
        if not isinstance(citations, list):
            raise ValueError("Leval observations must be a list")
        if citations and all(isinstance(item, str) for item in citations):
            if self.legacy_text_observations:
                return True
            raise ValueError("Current protocol rejects plain-text observations without finding IDs")
        visible = self._visible_findings_map()
        requires = self._findings_required()
        cited_ids = []
        for index, item in enumerate(report.get("finding_ids") or ()):
            if not isinstance(item, str) or item not in visible:
                raise ValueError("Leval cited an unknown or out-of-scope finding ID")
            cited_ids.append(item)
        if report.get("finding_ids") is not None and not isinstance(report.get("finding_ids"), list):
            raise ValueError("finding_ids must be a list")
        for index, item in enumerate(citations):
            if not isinstance(item, dict):
                raise ValueError("Each Leval observation must be an object with a call or finding ID")
            if isinstance(item.get("conclusion"), str) and \
                    item["conclusion"].strip() in PLACEHOLDER_CONCLUSIONS:
                raise ValueError("Placeholder conclusion is rejected")
            evidence_id = item.get("evidence_id", item.get("finding_id"))
            has_call = "call" in item
            if evidence_id is None and not has_call:
                raise ValueError("Leval observation must cite a finding ID or a verified tool call")
            finding = None
            if evidence_id is not None:
                if not isinstance(evidence_id, str) or evidence_id not in visible:
                    raise ValueError("Leval cited an unknown or out-of-scope finding ID")
                finding = visible[evidence_id]
                cited_ids.append(evidence_id)
                conclusion = str(item.get("conclusion") or "")
                if finding.get("quality_known") is False and any(
                        word in conclusion.lower() for word in (
                            "low quality", "lower quality", "worse", "inferior", "??",
                            "???", "???", "????", "??", "???")):
                    raise ValueError("Unscored excluded samples have unknown quality; do not call them low quality")
                if finding.get("sample_scope") == "single_example" and any(
                        word in conclusion.lower() for word in (
                            "all samples", "overall", "population", "every sample",
                            "??", "??", "????", "?")):
                    raise ValueError("A single example cannot be presented as a population statistic")
            if requires and evidence_id is None and not self.legacy_text_observations:
                raise ValueError("Current protocol requires finding IDs in Leval observations")
        return cited_ids

    def _stage_inputs(self):
        current = getattr(self.toolbox, "current", self.toolbox)
        return dict(getattr(current, "stage_data", {}).get("input_refs", {}) or {})

    @staticmethod
    def _ref_identity(value):
        if isinstance(value, dict):
            return (value.get("artifact_id") or value.get("id")
                    or value.get("uri") or digest(value))
        return value

    @classmethod
    def _strict_success(cls, tool, observation, request=None, inputs=None):
        """One definition of a real, cited, non-empty successful observation.

        ``status != error`` is not enough: unavailable / not_applicable / empty
        payloads and observations from another NICE reference are failures.
        """
        if not isinstance(observation, dict):
            return False
        if observation.get("status") != "ok":
            return False
        if observation.get("available") is False or observation.get("not_applicable") is True:
            return False
        if observation.get("error") or observation.get("error_code"):
            return False
        inputs = inputs or {}
        request = request or {}
        if tool in ("nice_validity", "nice_distribution", "nice_sample_scores",
                    "representative_samples", "metric_score_profile"):
            if inputs.get("nice_ref"):
                if (cls._ref_identity(request.get("nice_ref"))
                        != cls._ref_identity(inputs["nice_ref"])):
                    return False
            rows = observation.get("rows")
            if not isinstance(rows, list) or not rows:
                return False
            if not any(isinstance(row, dict) and row for row in rows):
                return False
        if tool == "nice_validity":
            row = next((row for row in observation.get("rows") or []
                        if isinstance(row, dict) and row), None)
            if row is None or row.get("comparable") is not True:
                return False
            if int(row.get("unique_task_count") or 0) < 1:
                return False
            if int(row.get("rollouts_per_task") or 0) < 1:
                return False
            if int(row.get("actual_total_rollouts") or 0) < 1:
                return False
        if tool == "nice_distribution":
            row = next((row for row in observation.get("rows") or []
                        if isinstance(row, dict) and row), None)
            if row is None or row.get("comparable") is False:
                return False
            if not (row.get("rows") or row.get("per_skill") or row.get("samples")
                    or row.get("mean") is not None or row.get("n")):
                return False
        if tool == "sample_path":
            path = observation.get("path")
            if isinstance(path, str):
                if not path.strip():
                    return False
            elif isinstance(path, (list, dict)):
                if not path:
                    return False
            else:
                return False
            if request.get("data_id"):
                if observation.get("data_id") not in (None, request["data_id"]):
                    return False
            if observation.get("flow_id") and inputs.get("flow_ref"):
                # flow_ref is a registered artifact id, not a flow id; identity
                # is already bound by the toolbox call scope.
                pass
        return True

    def _successful_observations(self, tools, *, stage=None):
        inputs = self._stage_inputs()
        names = set(tools)
        return [o for o in self.observations
                if o.get("tool") in names
                and self._strict_success(o.get("tool"), o.get("observation"),
                                         o.get("request"), inputs)]

    def _stage_has_success(self, stage):
        required = {"leval_nice_validity": ("nice_validity",),
                    "leval_distribution": ("nice_distribution", "nice_sample_scores"),
                    "leval_trace": ("sample_path",)}.get(stage, ())
        return bool(required) and any(self._successful_observations(required, stage=stage))

    def _end_session(self):
        if self.budget is not None:
            self.budget.end_session()

    def _validate_action(self, content):
        require(type(content) is dict, "Leval step must be an object")
        require(content.get("action") in ("call", "final"), "Leval may only call a tool or finalize")
        if content["action"] == "call":
            require(content.get("tool") in self.toolbox.NAMES["leval"],
                    "Leval requested an unknown or unauthorized tool")
            if not self.allow_trace:
                current = getattr(self.toolbox, "current", self.toolbox)
                denied = set(getattr(self.toolbox, "NO_TRACE_TOOLS", ()) or ()) | set(
                    getattr(current, "NO_TRACE_TOOLS", ()) or ()) | {
                        "sample_path", "node_samples", "node_summary",
                        "exclusion_reasons", "representative_samples",
                        "nice_sample_scores", "round_history"}
                require(content["tool"] not in denied,
                        "Trace tools are disabled by variant")
            require(isinstance(content.get("request") or {}, dict), "Tool request must be an object")
        else:
            require(isinstance(content.get("report"), dict), "Leval final report must be an object")
            self._collect_new_calls()
            self._validate_finding_citations(content["report"])
            required = {"leval_nice_validity": ("nice_validity",),
                        "leval_distribution": ("nice_distribution", "nice_sample_scores"),
                        "leval_trace": ("sample_path",)}.get(self.stage, ())
            inputs = self._stage_inputs()
            if required and inputs.get("nice_ref") and not self._stage_has_success(self.stage):
                report = content.get("report") or {}
                reasons = report.get("unresolved") or report.get("gaps") or []
                if not (report.get("insufficient_evidence") is True and reasons):
                    require(False,
                            "Read this stage's evidence tool before finalizing: "
                            + ",".join(required))

    def _validate_stage_coverage(self, visible, final_unresolved):
        """Check per-skill path/citation coverage on persisted stage answers."""
        fb = getattr(self, "skill_feedback", None) or {}
        rows = fb.get("skills_low_to_high") if isinstance(fb, dict) else None
        if not isinstance(rows, list) or not rows:
            return True
        route_types = {"route_count", "source_branch_count",
                       "low_group_source_branch_count", "low_score_group",
                       "low_score_threshold"}
        for stage_answer in self.stage_answers:
            if not isinstance(stage_answer, dict):
                continue
            stage = stage_answer.get("stage")
            report = stage_answer.get("report") or {}
            if not isinstance(report, dict):
                continue
            observations = report.get("observations") or []
            unresolved = report.get("unresolved") or report.get("gaps") or []
            cited_skills = set()
            route_skills = set()
            single_examples = []
            for item in observations:
                if not isinstance(item, dict):
                    continue
                eid = item.get("evidence_id", item.get("finding_id"))
                finding = visible.get(eid)
                if not isinstance(finding, dict):
                    continue
                supports = set(finding.get("supports") or ())
                cited_skills |= supports
                if finding.get("statement_type") in route_types:
                    route_skills |= supports
                if finding.get("sample_scope") == "single_example":
                    single_examples.append((eid, supports))
            for eid, supports in single_examples:
                for skill in supports:
                    if skill not in route_skills and not unresolved:
                        raise ValueError(
                            "Trace sample for skill " + str(skill)
                            + " lacks retaining-route evidence or unresolved gap")
            if stage == "leval_trace":
                for row in rows:
                    skill = row.get("skill")
                    if skill in cited_skills or unresolved:
                        continue
                    if row.get("top_routes") or row.get("lowest"):
                        raise ValueError(
                            "Trace report omits validated path card for skill " + str(skill))
                    raise ValueError(
                        "Missing path for skill " + str(skill) + " must be reported unresolved")
            if stage == "leval_distribution":
                for row in rows:
                    skill = row.get("skill")
                    if skill not in cited_skills and not unresolved:
                        raise ValueError(
                            "Distribution report omits active skill " + str(skill)
                            + " without unresolved gap")
            if stage == "leval_nice_validity" and not cited_skills \
                    and not unresolved and not report.get("insufficient_evidence"):
                raise ValueError("Validity report cites no supported skill or gap")
        return True

    def _final_report(self, envelope):
        report = envelope["report"]
        visible = self._visible_findings_map()
        requires = self._findings_required()
        allowed = {"observations", "hypotheses", "unresolved", "recommended_changes",
                   "insufficient_evidence", "gaps", "conclusion", "stage",
                   "scope", "validity", "comparable_skills",
                   "incomparable_or_unavailable", "missing_values_not_zero",
                   "counter_evidence", "skill_report", "output_failures",
                   "training_exposure", "comparable", "not_comparable",
                   "limitations", "next", "finding_ids"}
        unknown = sorted(set(report) - allowed)
        stage_extra = {key: report[key] for key in unknown}
        citations = report.get("observations") or []
        if isinstance(citations, dict):
            citations = [citations]
        require(type(citations) is list, "Leval observations must be a list")
        observations, questions, cited_ids = [], [], []
        textual = bool(citations) and all(isinstance(item, str) for item in citations)
        if textual:
            if not self.legacy_text_observations:
                raise ValueError("Current protocol rejects plain-text observations without finding IDs")
            observations = list(citations)
        else:
            for index, item in enumerate(citations):
                require(type(item) is dict, "Each Leval observation must be an object")
                call_index = item.get("call")
                evidence_id = item.get("evidence_id", item.get("finding_id"))
                conclusion_text = str(item.get("conclusion") or "")
                if conclusion_text.strip() in PLACEHOLDER_CONCLUSIONS:
                    raise ValueError("Placeholder conclusion is rejected")
                if item.get("evidence_alias") is not None:
                    raise ValueError("Compiled report must resolve evidence_alias before commit")
                if call_index is not None:
                    require(type(call_index) is int and 0 <= call_index < len(self.observations),
                            "Leval cited an unknown tool observation")
                    call = self.observations[call_index]
                    if not self._strict_success(call.get("tool"), call.get("observation"),
                                                call.get("request"), self._stage_inputs()):
                        require(False, "Leval cited an unsuccessful or empty tool observation")
                    observed = {
                        "call": call_index, "tool": call["tool"],
                        "params": call["request"], "observation": call["observation"],
                        "evidence": [{"kind": "flow", "flow_id": self.toolbox.flow["flow_id"]},
                                     {"kind": "tool_call", "index": call_index,
                                      "observation_hash": call["observation_hash"]}],
                    }
                else:
                    call = observed = None
                finding = None
                if evidence_id is not None:
                    require(isinstance(evidence_id, str) and evidence_id in visible,
                            "Leval cited an unknown or out-of-scope finding ID")
                    finding = visible[evidence_id]
                    cited_ids.append(evidence_id)
                    conclusion = str(item.get("conclusion") or "")
                    if finding.get("quality_known") is False and any(
                            word in conclusion.lower() for word in (
                                "low quality", "lower quality", "worse quality", "??",
                                "???", "????", "inferior")):
                        require(False, "Unscored excluded samples have unknown quality; do not call them low quality")
                    if finding.get("sample_scope") == "single_example" and any(
                            word in conclusion.lower() for word in (
                                "all samples", "overall", "population", "every sample",
                                "????", "??", "????")):
                        require(False, "A single example cannot be presented as a population statistic")
                    if observed is None:
                        observed = {
                            "evidence_id": evidence_id,
                            "finding": {k: v for k, v in finding.items() if k != "internal"},
                            "evidence": [{"kind": "deterministic_finding",
                                          "evidence_id": evidence_id,
                                          "scope_hash": finding.get("scope_hash")}],
                        }
                    else:
                        observed["evidence_id"] = evidence_id
                        observed["evidence"].append(
                            {"kind": "deterministic_finding", "evidence_id": evidence_id,
                             "scope_hash": finding.get("scope_hash")})
                if observed is None:
                    require(False, "Leval observation must cite a finding ID or verified tool call")
                if requires and evidence_id is None and not self.legacy_text_observations:
                    require(False, "Current protocol requires finding evidence IDs")
                observations.append({
                    **({"call": call_index} if call_index is not None else {}),
                    **({"evidence_id": evidence_id} if evidence_id is not None else {}),
                    "conclusion": item.get("conclusion") or observed,
                    "conclusion_source": "model_opinion",
                    **({"sample_scope": finding.get("sample_scope"),
                        "statement_type": finding.get("statement_type")}
                       if finding is not None else {}),
                })
                if call is not None:
                    questions.append({
                        "question": item.get("question") or call["tool"],
                        "tool": call["tool"], "params": call["request"],
                        "observation": call["observation"], "evidence": observed["evidence"],
                        "conclusion": item.get("conclusion") or "observed",
                        "needs_more": False,
                    })
                elif finding is not None:
                    questions.append({
                        "question": item.get("question") or "deterministic finding",
                        "tool": "deterministic_finding",
                        "params": {"evidence_id": evidence_id},
                        "observation": {k: v for k, v in finding.items() if k != "internal"},
                        "evidence": observed["evidence"],
                        "conclusion": item.get("conclusion") or "observed finding",
                        "needs_more": False,
                    })
        for item in report.get("finding_ids") or ():
            require(isinstance(item, str) and item in visible,
                    "Leval cited an unknown or out-of-scope finding ID")
            cited_ids.append(item)
        if requires and not textual and not cited_ids and report.get("insufficient_evidence") is not True:
            raise ValueError("Current protocol requires at least one visible finding citation")
        hypotheses = report.get("hypotheses") or []
        require(type(hypotheses) is list, "Leval hypotheses must be a list")
        structured = not textual
        if structured:
            for item in hypotheses:
                require(isinstance(item, dict)
                        and isinstance(item.get("hypothesis"), str)
                        and item["hypothesis"].strip()
                        and isinstance(item.get("against"), str),
                        "A hypothesis needs text and counter-evidence")
        unresolved = report.get("unresolved") or report.get("gaps") or []
        require(type(unresolved) is list and all(isinstance(v, str) for v in unresolved),
                "Leval unresolved items must be text")
        changes = report.get("recommended_changes") or []
        require(type(changes) is list, "Leval changes must be a list")
        for item in changes:
            require(isinstance(item, dict) and item.get("action") in self.REPORT_ACTIONS,
                    "Leval recommended an unsupported change")
            require(item.get("requires_verification") is True,
                    "Every Leval recommendation must require verification")
            if item["action"] != "insufficient_evidence":
                text(item.get("reason"), "Leval recommendation reason")
        if non_examples := [f for f in visible.values()
                            if f.get("sample_scope") == "single_example"
                            and f["evidence_id"] in cited_ids]:
            aggregate_cited = any(visible[eid].get("sample_scope") != "single_example"
                                  for eid in cited_ids if eid in visible)
            if changes and not aggregate_cited:
                raise ValueError("A single example cannot support recommended changes without aggregate evidence")
        insufficient = report.get("insufficient_evidence")
        if insufficient is None:
            insufficient = textual and not hypotheses
        require(type(insufficient) is bool, "insufficient_evidence must be explicit")
        if not insufficient and self._stage_inputs().get("nice_ref") and not questions and not cited_ids:
            require(False, "NICE evidence must cite a successful observation or finding")
        if insufficient:
            require(bool(unresolved), "Insufficient evidence needs an explicit gap list")
        self._validate_stage_coverage(visible, unresolved)
        full = {
            "schema": SCHEMA_REPORT,
            "flow_id": self.toolbox.flow["flow_id"],
            "batch_id": self.toolbox.batch.batch_id,
            "observations": observations,
            "hypotheses": hypotheses,
            "unresolved": unresolved,
            "recommended_changes": changes,
            "insufficient_evidence": insufficient,
            "questions": questions,
            "cited_evidence_ids": sorted(set(cited_ids)),
        }
        if textual:
            full["stage_report"] = {**stage_extra,
                                    **{key: report[key] for key in
                                       ("stage", "scope", "validity", "conclusion",
                                        "comparable_skills", "incomparable_or_unavailable",
                                        "missing_values_not_zero", "counter_evidence")
                                       if key in report}}
        normalized = json.loads(json.dumps(full, ensure_ascii=False, sort_keys=True, allow_nan=False))
        normalized["report_hash"] = _report_hash(normalized)
        validate_report(normalized, self.toolbox.leval)
        return normalized

    def investigate(self):
        if self.completed_report is not None:
            validate_report(self.completed_report, self.toolbox.leval)
            return self.completed_report
        active_stage = None
        report_repairs = []
        for step in range(self.max_steps):
            from self_curate.agents.stage_protocol import card, WORK_GUIDE
            stage_name = self.stage
            if active_stage != stage_name:
                if self.budget is not None:
                    self.budget.end_session()
                    self.budget.begin_session("leval:" + stage_name,
                                              max_calls=self.max_tool_calls)
                current = getattr(self.toolbox, "current", self.toolbox)
                if getattr(current, "stage_data", None) is not None:
                    current.stage_data.setdefault("scope", {})["stage"] = stage_name
                active_stage = stage_name
            # Deterministic checks are code-owned. Publish their real tool
            # observations before asking the model to interpret this stage.
            current = getattr(self.toolbox, "current", self.toolbox)
            inputs = getattr(current, "stage_data", {}).get("input_refs", {})
            required_tool = {"leval_nice_validity": "nice_validity",
                             "leval_distribution": "nice_distribution",
                             "leval_trace": "sample_path"}.get(stage_name)
            if (inputs.get("nice_ref") and required_tool
                    and not self._stage_has_success(stage_name)):
                request = {"nice_ref": inputs["nice_ref"]}
                if required_tool == "sample_path":
                    ranking = (getattr(self, "skill_feedback", None) or {}).get("skills_low_to_high", ())
                    sample_id = next((row["lowest"]["data_id"] for row in ranking if row.get("lowest")), None)
                    if not sample_id:
                        page = self.toolbox.call("leval", "representative_samples",
                            {**request, "strategy": "low_tail", "limit": 1}, source="stage_preflight")
                        self._collect_new_calls()
                        rows = page.get("rows") or []
                        if rows and isinstance(rows[0], dict):
                            sample_id = rows[0].get("sample_id") or rows[0].get("data_id")
                    if not sample_id:
                        self._end_session()
                        return self._insufficient(
                            "No evaluated representative sample is available for real trace evidence")
                    request = {"flow_ref": inputs.get("flow_ref"), "data_id": sample_id}
                self.toolbox.call("leval", required_tool, request, source="stage_preflight")
                self._collect_new_calls()
                self._checkpoint()
            interactive_card = card(stage_name)
            if not self.allow_trace:
                current = getattr(self.toolbox, "current", self.toolbox)
                denied = set(getattr(self.toolbox, "NO_TRACE_TOOLS", ()) or ()) | set(
                    getattr(current, "NO_TRACE_TOOLS", ()) or ()) | {
                        "sample_path", "node_samples", "node_summary",
                        "exclusion_reasons", "representative_samples",
                        "nice_sample_scores", "round_history"}
                interactive_card["tools"] = [
                    name for name in interactive_card.get("tools") or ()
                    if str(name) not in denied]
                interactive_card["card_hash"] = digest({
                    k: interactive_card.get(k) for k in
                    ("stage", "title", "body", "tools", "output_schema", "prompt_protocol")})
            interactive_card["output_schema"] = {
                "action": "call|final", "tool": "string|null",
                "request": "object|null", "report": "object|null"}
            interactive_card["body"] = (
                interactive_card["body"] +
                " In this interactive session use action=call to read a tool or "
                "action=final with the report object; do not return the final "
                "analysis schema directly. Keep the final report under 1000 tokens.")
            # Keep the latest successful observation of each mandatory tool
            # visible even after many optional calls. Never renumber citations.
            pinned = set()
            for tool in ("nice_validity", "nice_distribution", "sample_path"):
                valid = self._successful_observations((tool,))
                if valid:
                    pinned.add(valid[-1]["call"])
            visible = set(pinned)
            for index in reversed(range(len(self.observations))):
                if len(visible) >= 8:
                    break
                visible.add(index)
            citable = [i for i in sorted(visible) if self._strict_success(
                self.observations[i]["tool"], self.observations[i]["observation"],
                self.observations[i]["request"], inputs)]
            stage_data_scope = dict((getattr(getattr(self.toolbox, "current", self.toolbox),
                                             "stage_data", {}).get("scope") or {}))
            if not stage_data_scope:
                header = self.toolbox.flow.get("header") or {}
                stage_data_scope = {
                    "run": header.get("run_id"), "round": header.get("outer_round"),
                    "attempt": header.get("inner_attempt"),
                    "execution_id": header.get("execution_id"),
                    "program_hash": header.get("program_hash") or self.toolbox.flow.get("program_hash"),
                    "model_hash": header.get("model_hash"),
                    "snapshot_hash": header.get("input_snapshot_hash"),
                    "batch_id": self.toolbox.flow.get("batch_id")}
            # Keep the registered scope for evidence checks. KnowledgeFormSteps
            # projects the host path to logical_run only in model-facing cards.
            work = {
                "kind": "leval_interactive",
                "scope": stage_data_scope,
                "inputs": dict(getattr(getattr(self.toolbox, "current", self.toolbox),
                                       "stage_data", {}).get("input_refs", {})),
                "stage": stage_name,
                "task_card_id": stage_name,
                "task_card": interactive_card,
                "task_card_hash": interactive_card["card_hash"],
                "prompt_protocol": interactive_card.get("prompt_protocol"),
                "work_guide": WORK_GUIDE,
                "output_schema": interactive_card.get("output_schema"),
                "available_tools": list(interactive_card.get("tools") or ()),
                "history_refs": getattr(self, "history_refs", []),
                "trace_enabled": self.allow_trace,
                "inner_mode": getattr(self, "inner_mode", "nice"),
                "ablation_variant": getattr(self, "ablation_variant", None),
                "interactive_actions": ["call", "final"],
                "interactive_output_schema": {"action": "call|final",
                                              "tool": "string|null",
                                              "request": "object|null",
                                              "report": "object|null"},
                "final_report_contract": {
                    "observations": [{"call": "actual integer observation index", "conclusion": "short fact"}],
                    "hypotheses": [{"hypothesis": "tentative explanation", "against": "counter-evidence"}],
                    "unresolved": ["explicit gap"],
                    "recommended_changes": [{"action": "review_selection_path|review_output_failure_filter|keep_program|insufficient_evidence",
                                              "reason": "short reason", "requires_verification": True}],
                    "insufficient_evidence": "boolean",
                    "fixed_constraints": "Do not recommend increasing quota, changing main skills or scoring rules. Optional preference ranges/ratios may be investigated within those bounds.",
                    "training_exposure": "Training has not started. Do not request exposure.",
                },
                "step": step + 1,
                "report_validation_errors": list(report_repairs),
                "valid_observation_indexes": citable,
                "findings": compact_finding_rows(self._visible_findings()),
                "finding_catalog_required": self._findings_required(),
                "citation_guide": "Cite finding evidence_id values from work.findings for current aggregate findings; tool call indexes may also be cited when a stage tool supplied the fact.",
                "checklist": self.checklist,
                "allowed_actions": ["call", "final"],
                "tools": list(interactive_card["tools"]),
                "observations": [
                    {"call": i, "tool": o["tool"], "params": o["request"],
                     "observation": o["observation"]}
                    for i, o in enumerate(self.observations)
                    if i in visible
                ],
                "constraints": {
                    "numbers": "code-owned", "final_benchmark": "unavailable",
                    "correlation_is_not_causation": True,
                    "required_evidence_before_final": {
                        "leval_nice_validity": "Use the existing nice_validity observation. Request it only if missing.",
                        "leval_distribution": "Use the existing aggregate nice_distribution observation. Request it only if missing.",
                        "leval_trace": ("Trace tools are disabled in this variant; use only supplied aggregate findings."
                                        if not self.allow_trace else
                                        "Use the supplied representative sample path only as an example; request another bounded read only if necessary."),
                        "leval_evidence": "Cite visible aggregate finding IDs for supported facts; summarize instead of copying outputs",
                    }[stage_name],
                },
                "budget": {"tool_calls_left": self.max_tool_calls - len(self.observations)},
            }
            if getattr(self, "skill_feedback", None):
                work["skill_feedback"] = slim_skill_feedback(
                    self.skill_feedback, flow=self.toolbox.flow if self.allow_trace and
                    stage_name in ("leval_trace", "leval_evidence") else None)
            if (stage_name in ("leval_distribution", "leval_trace", "leval_evidence")
                    and getattr(self, "revision_memory", None)):
                from self_curate.agents.knowledge_forms import leval_history_cards
                work["leval_history"] = leval_history_cards(
                    self.revision_memory, self.skill_feedback.get("revision_comparison"),
                    trace_enabled=self.allow_trace, latest_only=stage_name != "leval_evidence")
            current_stage_data = getattr(getattr(self.toolbox, "current", self.toolbox),
                                         "stage_data", {}) or {}
            dev_report = current_stage_data.get("skill_report") or current_stage_data.get("development_result")
            if isinstance(dev_report, dict):
                work["dev_report"] = copy.deepcopy(dev_report)
            if getattr(self, "skill_feedback", None) and stage_name in ("leval_trace", "leval_evidence"):
                work["task_card"]["body"] += (
                    " Per-skill deterministic cards attach means, support, low-group values and available routes. "
                    "Use low_rate with its denominator n. Output position is not metric rank. "
                    "For revision_comparison use the previous cutoff. Never infer causation.")
            from .evidence import project_role_evidence_work
            work = project_role_evidence_work(work)
            reply = self.runtime.generate("leval", work, validator=self._validate_action,
                                          timeout_seconds=self.timeout_seconds)
            content = reply.content
            self._collect_new_calls()
            if content["action"] == "final":
                if not self._stage_inputs().get("nice_ref"):
                    # Legacy non-NICE investigation: no scoring reference was
                    # published, so there is no validity/distribution/trace
                    # protocol to walk. Keep this path explicit and separate.
                    self._end_session()
                    report = self._final_report(content)
                    report["stage_completion"] = [
                        {"stage": "leval_nice_validity", "status": "not_applicable"},
                        {"stage": "leval_distribution", "status": "not_applicable"},
                        {"stage": "leval_trace", "status": "not_applicable"},
                        {"stage": "leval_evidence", "status": "complete"},
                    ]
                    report["report_hash"] = _report_hash(report)
                    validate_report(report, self.toolbox.leval)
                    self._checkpoint(report)
                    return report
                if getattr(self, "inner_mode", "nice") == "candidate_sft":
                    self._end_session()
                    return self._final_report(content)
                if self.stage != "leval_evidence":
                    if not self._stage_has_success(self.stage):
                        self._end_session()
                        report = content.get("report") or {}
                        reason = ("Stage " + self.stage +
                                  " has no strict successful evidence observation")
                        detail = list(report.get("unresolved") or report.get("gaps") or [])
                        return self._insufficient(reason + (": " + "; ".join(map(str, detail))
                                                          if detail else ""))
                    self.stage_answers.append({"stage": self.stage,
                                               "report": content.get("report"),
                                               "observation_indexes": [
                                                   o["call"] for o in
                                                   self._successful_observations(
                                                       {"leval_nice_validity": ("nice_validity",),
                                                        "leval_distribution": ("nice_distribution",
                                                                               "nice_sample_scores"),
                                                        "leval_trace": ("sample_path",),
                                                        }.get(self.stage, ())) ]})
                    order = (["leval_nice_validity", "leval_distribution",
                              "leval_trace", "leval_evidence"]
                             if self.allow_trace else
                             ["leval_nice_validity", "leval_distribution",
                              "leval_evidence"])
                    self.stage = order[min(order.index(self.stage) + 1,
                                           len(order) - 1)]
                    self._checkpoint()
                    continue
                try:
                    report = self._final_report(content)
                except ContractError as exc:
                    if exc.code != ErrorCode.INVALID_RECORD:
                        raise
                    if len(report_repairs) >= 2:
                        return self._insufficient("Invalid evidence citations or report after repairs: " + str(exc))
                    report_repairs.append({"message": str(exc),
                                           "valid_indexes": citable})
                    self._checkpoint()
                    continue
                self._end_session()
                validity_ok = bool(self._successful_observations(("nice_validity",)))
                distribution_ok = bool(self._successful_observations(
                    ("nice_distribution", "nice_sample_scores")))
                trace_ok = bool(self._successful_observations(("sample_path",)))
                evidence_status = ("insufficient" if report.get("insufficient_evidence")
                                   else "complete")
                report["stage_completion"] = [
                    {"stage": "leval_nice_validity",
                     "status": "complete" if validity_ok else "missing"},
                    {"stage": "leval_distribution",
                     "status": "complete" if distribution_ok else "missing"},
                    {"stage": "leval_trace",
                     "status": ("disabled_by_variant" if not self.allow_trace
                                else ("complete" if trace_ok else "missing"))},
                    {"stage": "leval_evidence", "status": evidence_status},
                ]
                # Stage metadata is part of the immutable report body. Never
                # append it after hashing without recomputing and validating.
                report["stage_answers"] = list(self.stage_answers)
                report["report_hash"] = _report_hash(report)
                validate_report(report, self.toolbox.leval)
                self._checkpoint(report)
                return report
            if len(self.observations) >= self.max_tool_calls:
                self._end_session()
                return self._insufficient("Leval tool budget exhausted before final report")
            tool = content["tool"]
            request = content.get("request") or {}
            result = self.toolbox.call("leval", tool, request, source="session")
            self.observations.append({
                "call": len(self.observations), "tool": tool, "request": _bounded(request),
                "observation": _bounded(result, limit=12000), "observation_hash": digest(result),
            })
            inputs = self._stage_inputs()
            success = self._strict_success(tool, result, request, inputs)
            if success and self.stage == "leval_nice_validity" and tool == "nice_validity":
                self.stage = "leval_distribution"
            elif success and self.stage == "leval_distribution" and tool in (
                    "nice_distribution", "nice_sample_scores"):
                self.stage = ("leval_trace" if self.allow_trace
                              else "leval_evidence")
            elif success and self.stage == "leval_trace" and tool == "sample_path":
                self.stage = "leval_evidence"
            self._seen_calls = len(getattr(self.toolbox, "calls", []) or ())
            self._checkpoint()
        return self._insufficient("Leval step budget exhausted before final report")

    def _insufficient(self, reason):
        self._end_session()
        report = {
            "schema": SCHEMA_REPORT,
            "flow_id": self.toolbox.flow["flow_id"],
            "batch_id": self.toolbox.batch.batch_id,
            "observations": [q["observation"] for q in self.questions],
            "hypotheses": [],
            "unresolved": [str(reason)],
            "recommended_changes": [{"action": "insufficient_evidence",
                                     "reason": str(reason),
                                     "requires_verification": True}],
            "insufficient_evidence": True,
            "questions": self.questions,
        }
        validity_ok = bool(self._successful_observations(("nice_validity",)))
        distribution_ok = bool(self._successful_observations(
            ("nice_distribution", "nice_sample_scores")))
        trace_ok = bool(self._successful_observations(("sample_path",)))
        report["stage_completion"] = [
            {"stage": "leval_nice_validity",
             "status": "complete" if validity_ok else "insufficient"},
            {"stage": "leval_distribution",
             "status": "complete" if distribution_ok else "insufficient"},
            {"stage": "leval_trace",
             "status": ("disabled_by_variant" if not self.allow_trace
                        else ("complete" if trace_ok else "insufficient"))},
            {"stage": "leval_evidence", "status": "insufficient",
             "reason": str(reason)},
        ]
        normalized = json.loads(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))
        normalized["report_hash"] = _report_hash(normalized)
        validate_report(normalized, self.toolbox.leval)
        return normalized
