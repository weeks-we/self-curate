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
                 timeout_seconds=30, persist=None):
        self.runtime = runtime
        self.toolbox = toolbox
        self.toolbox_factory = toolbox_factory
        self.persist = persist
        self.max_model_calls_per_node = int(max_model_calls_per_node)
        self.max_tool_calls_per_node = int(max_tool_calls_per_node)
        self.timeout_seconds = float(timeout_seconds)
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
        require(content.get("action") in ("continue", "diagnose", "request_recompute", "stop"),
                "Lexec may only continue, inspect, request an authorized recompute, or stop")
        forbidden = sorted(set(content) & set(self.FORBIDDEN))
        require(not forbidden, "Lexec may not change program/budget/quality/objective",
                ErrorCode.ARTIFACT_MISMATCH, fields=forbidden)
        if content["action"] in ("diagnose", "request_recompute"):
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
            "output_ids": list(trace.output_ids[:24]),
            "exclusions": [
                {"data_id": data_id, "reason": reason}
                for data_id, reason, _ in trace.exclusions[:12]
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
            work = {
                "kind": "lexec_interactive",
                "step": len(self.steps),
                "node": summary,
                "allowed_actions": ["continue", "diagnose", "request_recompute", "stop"],
                "tools": list(self.toolbox.NAMES["lexec"]),
                "observations": self.observations[-6:],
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
                 max_tool_calls=10, timeout_seconds=30):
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
        self.observations = []
        self.questions = []
        self._seen_calls = len(getattr(toolbox, "calls", []) or ())
        self.budget = getattr(toolbox, "budget", None)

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

    def _final_report(self, envelope):
        report = envelope["report"]
        allowed = {"observations", "hypotheses", "unresolved", "recommended_changes",
                   "insufficient_evidence"}
        unknown = sorted(set(report) - allowed)
        require(not unknown, "Leval report contains fields the code does not own",
                ErrorCode.ARTIFACT_MISMATCH, unknown=unknown)
        citations = report.get("observations") or []
        require(type(citations) is list, "Leval observations must be a list")
        observations = []
        questions = []
        for index, item in enumerate(citations):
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
        for item in hypotheses:
            require(isinstance(item, dict)
                    and isinstance(item.get("hypothesis"), str) and item["hypothesis"].strip()
                    and isinstance(item.get("against"), str),
                    "A hypothesis needs text and counter-evidence")
        unresolved = report.get("unresolved") or []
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
        normalized = json.loads(json.dumps(full, ensure_ascii=False, sort_keys=True, allow_nan=False))
        normalized["report_hash"] = _report_hash(normalized)
        validate_report(normalized, self.toolbox.leval)
        return normalized

    def investigate(self):
        if self.budget is not None:
            self.budget.begin_session("leval", max_calls=self.max_tool_calls)
        for step in range(self.max_steps):
            work = {
                "kind": "leval_interactive",
                "step": step + 1,
                "checklist": self.checklist,
                "allowed_actions": ["call", "final"],
                "tools": list(self.toolbox.NAMES["leval"]),
                "observations": [
                    {"call": i, "tool": o["tool"], "params": o["request"],
                     "observation": o["observation"]}
                    for i, o in enumerate(self.observations[-8:])
                ],
                "constraints": {
                    "numbers": "code-owned", "final_benchmark": "unavailable",
                    "correlation_is_not_causation": True,
                },
                "budget": {"tool_calls_left": self.max_tool_calls - len(self.observations)},
            }
            reply = self.runtime.generate("leval", work, validator=self._validate_action,
                                          timeout_seconds=self.timeout_seconds)
            content = reply.content
            self._collect_new_calls()
            if content["action"] == "final":
                self._end_session()
                return self._final_report(content)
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
            self._seen_calls = len(getattr(self.toolbox, "calls", []) or ())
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
