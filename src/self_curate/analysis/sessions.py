"""Agent-driven interactive investigation over the deterministic toolbox.

The production path lets the role model choose tools and observations in the
real harness.  Code owns the tool catalog, permissions, budgets, state and the
final fact/citation validation; the deterministic ``investigate`` functions
remain available as analysis tools and test baselines, but the formal V3 path
uses these sessions instead of calling them directly.
"""
from __future__ import annotations

import json

from self_curate.contracts import ContractError, ErrorCode, canonical_json, digest
from self_curate.contracts.types import require, text

from .evidence import SCHEMA_REPORT, _hash, _report_hash, validate_report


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
                 token_target=None):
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
        self.steps = []
        self.decisions = []
        self.observations = []
        self._seen_calls = 0
        self.budget = getattr(toolbox, "budget", None)

    def _collect_new_calls(self):
        calls = list(getattr(self.toolbox, "calls", []) or ())
        for entry in calls[self._seen_calls:]:
            self.observations.append({
                "call": len(self.observations),
                "role": entry.get("role", "lexec"),
                "tool": entry.get("tool"),
                "request": _bounded(entry.get("request") or {}),
                "observation": _bounded(entry.get("observation")),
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
            "output_ids": list(trace.output_ids[:3]),
            "exclusions": [
                {"data_id": data_id, "reason": reason}
                for data_id, reason, _ in trace.exclusions[:3]
            ],
            "exclusion_count": len(trace.exclusions),
            "duplicate_outputs": len(trace.output_ids) != len(set(trace.output_ids)),
            "params": (trace.details or {}).get("params") or {},
        }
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
            work = {
                "kind": "lexec_interactive",
                "stage": stage_name,
                "task_card_id": stage_name,
                "task_card": card(stage_name),
                "work_guide": WORK_GUIDE,
                "history_refs": getattr(self, "history_refs", []),
                "step": len(self.steps),
                "node": summary,
                "quota": self.quota,
                "token_target": self.token_target,
                "program_goal": "select the exact round quota; exclusions are expected",
                "allowed_actions": ["continue", "investigate", "diagnose",
                                    "request_recompute", "stop"],
                "tools": list(self.toolbox.NAMES["lexec"]),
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
            request = content.get("request") or {}
            result = self.toolbox.call("lexec", tool, request, source="session")
            observation = {
                "call": len(self.observations),
                "node_id": node.id,
                "tool": tool,
                "request": _bounded(request),
                "observation": _bounded(result),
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
                   max_tool_calls=10, timeout_seconds=30, history_refs=(), state_path=None):
        self.runtime = runtime
        self.toolbox = toolbox
        self.checklist = list(checklist or (
            "validity and denominator", "change scale and task flips",
            "output/truncation/format failures", "actual training exposure",
            "screening path", "hypotheses, counter-evidence and gaps",
        ))
        self.max_steps = int(max_steps)
        self.max_tool_calls = int(max_tool_calls)
        self.timeout_seconds = float(timeout_seconds)
        self.history_refs = list(history_refs)
        self.observations = []
        self.questions = []
        self.stage = "leval_nice_validity"
        self.stage_answers = []
        self._seen_calls = len(getattr(toolbox, "calls", []) or ())
        self.budget = getattr(toolbox, "budget", None)
        from pathlib import Path
        self.state_path = Path(state_path) if state_path else None
        self.session_identity = digest({
            "flow": self.toolbox.flow["flow_id"],
            "batch": self.toolbox.batch.batch_id,
            "inputs": getattr(getattr(toolbox, "current", toolbox),
                              "stage_data", {}).get("input_refs", {})})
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
                        ("leval_distribution", {"nice_distribution", "nice_sample_scores"}),
                        ("leval_trace", {"sample_path"})]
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
                "observation": _bounded(entry.get("observation")),
                "observation_hash": digest(entry.get("observation")),
            })
        self._seen_calls = len(calls)

    def _end_session(self):
        if self.budget is not None:
            self.budget.end_session()

    def _validate_action(self, content):
        require(type(content) is dict, "Leval step must be an object")
        require(content.get("action") in ("call", "final"), "Leval may only call a tool or finalize")
        if content["action"] == "call":
            require(content.get("tool") in self.toolbox.NAMES["leval"],
                    "Leval requested an unknown or unauthorized tool")
            require(isinstance(content.get("request") or {}, dict), "Tool request must be an object")
        else:
            require(isinstance(content.get("report"), dict), "Leval final report must be an object")
            self._collect_new_calls()
            required = {"leval_nice_validity": {"nice_validity"},
                        "leval_distribution": {"nice_distribution", "nice_sample_scores"},
                        "leval_trace": {"sample_path"}}
            inputs = getattr(getattr(self.toolbox, "current", self.toolbox),
                             "stage_data", {}).get("input_refs", {})
            if self.stage in required and inputs.get("nice_ref"):
                require(any(o.get("tool") in required[self.stage]
                            and not (isinstance(o.get("observation"), dict)
                                     and o["observation"].get("status") == "error")
                            for o in self.observations),
                        "Read this stage's evidence tool before finalizing: "
                        + ",".join(sorted(required[self.stage])))

    def _final_report(self, envelope):
        report = envelope["report"]
        allowed = {"observations", "hypotheses", "unresolved", "recommended_changes",
                   "insufficient_evidence", "gaps", "conclusion", "stage",
                   "scope", "validity", "comparable_skills",
                   "incomparable_or_unavailable", "missing_values_not_zero",
                   "counter_evidence", "skill_report", "output_failures",
                   "training_exposure", "comparable", "not_comparable",
                   "limitations", "next"}
        unknown = sorted(set(report) - allowed)
        stage_extra = {key: report[key] for key in unknown}
        citations = report.get("observations") or []
        if isinstance(citations, dict):
            citations = [json.dumps(citations, ensure_ascii=False, sort_keys=True)]
        require(type(citations) is list, "Leval observations must be a list")
        observations = []
        questions = []
        textual = bool(citations) and all(isinstance(item, str) for item in citations)
        if textual:
            observations = list(citations)
        for index, item in enumerate(citations if not textual else ()):
            require(type(item) is dict, "Each Leval observation must be an object")
            call_index = item.get("call")
            require(type(call_index) is int and 0 <= call_index < len(self.observations),
                    "Leval cited an unknown tool observation")
            call = self.observations[call_index]
            observed = {
                "call": call_index,
                "tool": call["tool"],
                "params": call["request"],
                "observation": call["observation"],
                "evidence": [
                    {"kind": "flow", "flow_id": self.toolbox.flow["flow_id"]},
                    {"kind": "tool_call", "index": call_index,
                     "observation_hash": call["observation_hash"]},
                ],
            }
            observations.append(item.get("conclusion") or observed)
            questions.append({
                "question": item.get("question") or call["tool"],
                "tool": call["tool"],
                "params": call["request"],
                "observation": call["observation"],
                "evidence": observed["evidence"],
                "conclusion": item.get("conclusion") or "observed",
                "needs_more": False,
            })
            self.questions.append(questions[-1])
        hypotheses = report.get("hypotheses") or []
        require(type(hypotheses) is list, "Leval hypotheses must be a list")
        if not textual:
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
        insufficient = report.get("insufficient_evidence")
        if insufficient is None:
            insufficient = textual and not hypotheses
        require(type(insufficient) is bool, "insufficient_evidence must be explicit")
        if insufficient:
            require(bool(unresolved), "Insufficient evidence needs an explicit gap list")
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
                    and not any(o.get("tool") == required_tool
                                and not (isinstance(o.get("observation"), dict)
                                         and o["observation"].get("status") == "error")
                                for o in self.observations)):
                request = {"nice_ref": inputs["nice_ref"]}
                if required_tool == "sample_path":
                    page = self.toolbox.call("leval", "representative_samples",
                        {**request, "strategy": "low_tail", "limit": 1}, source="stage_preflight")
                    rows = page.get("rows") or []
                    require(bool(rows), "No evaluated representative available for trace")
                    request = {"flow_ref": inputs["flow_ref"],
                               "data_id": rows[0].get("sample_id") or rows[0].get("data_id")}
                self.toolbox.call("leval", required_tool, request, source="stage_preflight")
                self._collect_new_calls()
                self._checkpoint()
            interactive_card = card(stage_name)
            interactive_card["output_schema"] = {
                "action": "call|final", "tool": "string|null",
                "request": "object|null", "report": "object|null"}
            interactive_card["body"] = (
                interactive_card["body"] +
                " In this interactive session use action=call to read a tool or "
                "action=final with the report object; do not return the final "
                "analysis schema directly. Keep the final report under 1000 tokens.")
            work = {
                "kind": "leval_interactive",
                "inputs": dict(getattr(getattr(self.toolbox, "current", self.toolbox),
                                       "stage_data", {}).get("input_refs", {})),
                "stage": stage_name,
                "task_card_id": stage_name,
                "task_card": interactive_card,
                "work_guide": WORK_GUIDE,
                "history_refs": getattr(self, "history_refs", []),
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
                "valid_observation_indexes": list(range(len(self.observations))),
                "citation_guide": "Use the explicit call integer from work.observations. Never guess indexes for new native tool calls. If needed return action=call and cite that observation on the next step.",
                "checklist": self.checklist,
                "allowed_actions": ["call", "final"],
                "tools": list(interactive_card["tools"]),
                "observations": [
                    {"call": i, "tool": o["tool"], "params": o["request"],
                     "observation": o["observation"]}
                    for i, o in enumerate(self.observations)
                    if i >= len(self.observations) - 8
                ],
                "constraints": {
                    "numbers": "code-owned", "final_benchmark": "unavailable",
                    "correlation_is_not_causation": True,
                    "required_evidence_before_final": {
                        "leval_nice_validity": "Use the existing nice_validity observation. Request it only if missing.",
                        "leval_distribution": "Use the existing nice_distribution observation. Request it only if missing.",
                        "leval_trace": "Use the supplied sample_path. Only request another representative if necessary.",
                        "leval_evidence": "Cite observed call indexes; summarize instead of copying outputs",
                    }[stage_name],
                },
                "budget": {"tool_calls_left": self.max_tool_calls - len(self.observations)},
            }
            reply = self.runtime.generate("leval", work, validator=self._validate_action,
                                          timeout_seconds=self.timeout_seconds)
            content = reply.content
            self._collect_new_calls()
            if content["action"] == "final":
                if self.stage != "leval_evidence":
                    self.stage_answers.append({"stage": self.stage,
                                               "report": content.get("report")})
                    order = ["leval_nice_validity", "leval_distribution",
                             "leval_trace", "leval_evidence"]
                    self.stage = order[min(order.index(self.stage) + 1,
                                           len(order) - 1)]
                    self._checkpoint()
                    continue
                try:
                    report = self._final_report(content)
                except ContractError as exc:
                    if exc.code != ErrorCode.INVALID_RECORD or len(report_repairs) >= 2:
                        raise
                    report_repairs.append({"message": str(exc),
                                           "valid_indexes": list(range(len(self.observations)))})
                    self._checkpoint()
                    continue
                self._end_session()
                report["stage_completion"] = [
                    {"stage": "leval_nice_validity", "status": "complete"},
                    {"stage": "leval_distribution", "status": "complete"},
                    {"stage": "leval_trace", "status": "complete"},
                    {"stage": "leval_evidence", "status": "complete"},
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
                "observation": _bounded(result), "observation_hash": digest(result),
            })
            if self.stage == "leval_nice_validity" and tool == "nice_validity":
                self.stage = "leval_distribution"
            elif self.stage == "leval_distribution" and tool in (
                    "nice_distribution", "nice_sample_scores"):
                self.stage = "leval_trace"
            elif self.stage == "leval_trace" and tool == "sample_path":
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
        normalized = json.loads(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))
        normalized["report_hash"] = _report_hash(normalized)
        validate_report(normalized, self.toolbox.leval)
        return normalized
