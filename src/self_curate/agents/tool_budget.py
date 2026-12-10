"""One authoritative tool-call budget shared by native agent tools and sessions.

Every tool invocation — native ToolCallingAgent call, session-driven diagnostic,
failed call, or replay after resume — passes through :meth:`ToolBudget.reserve`
before the underlying function runs.  The ledger is persisted with the attempt
so a restart cannot reset consumed quota.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from time import perf_counter

from self_curate.contracts import canonical_json, digest
from self_curate.contracts.types import require, text
from self_curate.training.recovery import atomic_json


class ToolBudgetExceeded(RuntimeError):
    def __init__(self, message, *, record=None):
        super().__init__(message)
        self.record = record or {}


@dataclass
class ToolCallToken:
    call_id: str
    role: str
    tool: str
    request_hash: str
    scope: str
    source: str
    operation_id: str | None = None
    side_effect: bool = False
    replayed: bool = False
    resumed: bool = False
    observation: object = None
    started: float = field(default_factory=perf_counter)
    finished: float | None = None
    status: str = "reserved"
    operation_state: str | None = None
    request: object = None

    def to_dict(self):
        return {
            "call_id": self.call_id,
            "role": self.role,
            "tool": self.tool,
            "request_hash": self.request_hash,
            "scope": self.scope,
            "source": self.source,
            "operation_id": self.operation_id,
            "side_effect": self.side_effect,
            "operation_state": self.operation_state,
            "request": self.request,
            "replayed": self.replayed,
            "resumed": self.resumed,
            "status": self.status,
            "duration_ms": None if self.finished is None else round((self.finished - self.started) * 1000, 3),
        }


class ToolBudget:
    SCHEMA = "exp002-tool-budget-v1"

    def __init__(self, role, *, max_total, max_node=None, max_session=None,
                 path=None, synthetic=False):
        text(role, "tool budget role")
        require(type(max_total) is int and max_total > 0, "Tool budget needs a positive total")
        self.role = role
        self.max_total = int(max_total)
        self.max_node_default = max_node
        self.max_session_default = max_session
        self.path = Path(path) if path else None
        self.synthetic = bool(synthetic)
        self.records = []
        self.final_answers = []
        self._node_limits = {}
        self._session_limits = {}
        self._current_node = None
        self._current_session = None
        self._exceeded = []
        self._lock = RLock()
        self._resume_replay = False
        self.legacy_uncertain = []

    # ---------------------------------------------------------------- scopes
    def begin_node(self, node_id, *, max_calls=None):
        self._current_node = str(node_id)
        self._node_limits[self._current_node] = int(
            max_calls if max_calls is not None else (self.max_node_default or self.max_total)
        )

    def end_node(self):
        self._current_node = None

    def begin_session(self, session_id, *, max_calls=None):
        self._current_session = str(session_id)
        self._session_limits[self._current_session] = int(
            max_calls if max_calls is not None else (self.max_session_default or self.max_total)
        )

    def end_session(self):
        self._current_session = None

    def _scope(self, node_id=None, session_id=None):
        if node_id is not None:
            return "node:" + str(node_id)
        if session_id is not None:
            return "session:" + str(session_id)
        if self._current_node is not None:
            return "node:" + self._current_node
        if self._current_session is not None:
            return "session:" + self._current_session
        return "total"

    def _limit(self, scope):
        if scope.startswith("node:"):
            key = scope.split(":", 1)[1]
            return self._node_limits.get(key, self.max_node_default)
        if scope.startswith("session:"):
            key = scope.split(":", 1)[1]
            return self._session_limits.get(key, self.max_session_default)
        return self.max_total

    def _consumed(self, scope=None):
        rows = [r for r in self.records if r.get("status") in ("reserved", "running", "unknown",
                                                               "completed", "failed")
                and not r.get("replayed")]
        if scope is None:
            return len(rows)
        return sum(1 for r in rows if r.get("scope") == scope)

    @property
    def exceeded(self):
        return list(self._exceeded)

    # --------------------------------------------------------------- ledger
    def reserve(self, *, tool, request, source, node_id=None, session_id=None,
                side_effect=False, replay=True, max_per_response=None,
                response_id=None, role=None, new_operation=False):
        request_hash = digest({"tool": tool, "request": request or {}})
        scope = self._scope(node_id, session_id)
        actual_role = role or self.role
        with self._lock:
            if replay and not new_operation:
                prior = next(
                    (record for record in reversed(self.records)
                     if record.get("scope") == scope
                     and record.get("tool") == tool
                     and record.get("request_hash") == request_hash
                     and record.get("status") == "completed"),
                    None,
                )
                if prior is not None and (side_effect or (replay and self._resume_replay)):
                    token = ToolCallToken(
                        "replay-" + digest({"prior": prior.get("call_id"), "hash": request_hash})[:24],
                        actual_role, tool, request_hash, scope, source,
                        operation_id=prior.get("operation_id"),
                        side_effect=side_effect,
                        replayed=True, observation=prior.get("observation"),
                        status="replayed", operation_state="completed",
                    )
                    record = token.to_dict()
                    record["observation"] = prior.get("observation")
                    record["result_ref"] = prior.get("result_ref")
                    self.records.append(record)
                    self._save()
                    return token
            if side_effect and not new_operation:
                prior = next(
                    (record for record in reversed(self.records)
                     if record.get("scope") == scope
                     and record.get("tool") == tool
                     and record.get("request_hash") == request_hash
                     and record.get("status") in ("reserved", "running", "unknown",
                                                  "failed", "failed_confirmed",
                                                  "failed_before_execution")),
                    None,
                )
                if prior is not None and not prior.get("operation_id"):
                    self.legacy_uncertain.append({
                        "call_id": prior.get("call_id"),
                        "tool": tool, "scope": scope, "request_hash": request_hash,
                        "status": prior.get("status"),
                        "reason": "legacy uncertain side effect has no operation ID",
                    })
                    self._save()
                    raise ToolBudgetExceeded(
                        "Legacy uncertain side effect has no operation ID; refusing to replay",
                        record=self.legacy_uncertain[-1],
                    )
                if prior is not None and prior.get("operation_id"):
                    token = ToolCallToken(
                        prior.get("call_id"), actual_role, tool, request_hash, scope, source,
                        operation_id=prior["operation_id"], side_effect=True,
                        resumed=True, status=prior.get("status", "reserved"),
                        operation_state=prior.get("operation_state"),
                    )
                    return token
            total = self._consumed()
            scope_used = self._consumed(scope)
            limit = self._limit(scope)
            if total >= self.max_total or (limit is not None and scope_used >= limit):
                record = {
                    "call_id": "denied-" + digest({"role": actual_role, "tool": tool,
                                                   "scope": scope, "seq": len(self.records)})[:24],
                    "role": actual_role, "tool": tool, "request_hash": request_hash,
                    "scope": scope, "source": source, "status": "denied",
                    "duration_ms": 0.0, "error": "tool budget exhausted",
                }
                self.records.append(record)
                self._exceeded.append(record)
                self._save()
                raise ToolBudgetExceeded(
                    "Tool budget exhausted before execution", record=record
                )
            operation_id = None
            if side_effect:
                operation_id = "op-" + digest({
                    "role": actual_role, "tool": tool, "scope": scope,
                    "request_hash": request_hash, "seq": len(self.records),
                })[:24]
            token = ToolCallToken(
                "tool-" + digest({"role": actual_role, "tool": tool, "scope": scope,
                                  "seq": len(self.records), "hash": request_hash})[:24],
                actual_role, tool, request_hash, scope, source,
                operation_id=operation_id, side_effect=side_effect,
                operation_state="reserved" if side_effect else None,
                request=request or {},
            )
            self.records.append(token.to_dict())
            self._save()
            return token

    def complete(self, token, *, observation, result_ref=None):
        with self._lock:
            token.status = "completed"
            token.operation_state = "completed" if token.side_effect else token.operation_state
            token.finished = perf_counter()
            token.observation = observation
            for record in reversed(self.records):
                if record.get("call_id") == token.call_id:
                    record.update(token.to_dict())
                    record["observation"] = observation
                    record["result_ref"] = result_ref
                    break
            self._save()

    def mark_running(self, token):
        with self._lock:
            token.status = "running"
            token.operation_state = "running"
            for record in reversed(self.records):
                if record.get("call_id") == token.call_id:
                    record.update(token.to_dict())
                    break
            self._save()

    def mark_unknown(self, token, *, reason):
        with self._lock:
            token.status = "unknown"
            token.operation_state = "unknown"
            token.finished = perf_counter()
            for record in reversed(self.records):
                if record.get("call_id") == token.call_id:
                    record.update(token.to_dict())
                    record["error"] = str(reason)
                    break
            self._save()

    def fail(self, token, *, error, operation_state=None):
        with self._lock:
            token.status = "failed"
            if operation_state is not None:
                token.operation_state = operation_state
            token.finished = perf_counter()
            for record in reversed(self.records):
                if record.get("call_id") == token.call_id:
                    record.update(token.to_dict())
                    record["error"] = str(error)
                    break
            self._save()

    def record_final_answer(self, *, answer):
        with self._lock:
            self.final_answers.append({
                "role": self.role,
                "answer_hash": digest(answer),
                "status": "final_answer",
            })
            self._save()

    # -------------------------------------------------------------- receipts
    def to_dict(self):
        return {
            "schema": self.SCHEMA,
            "role": self.role,
            "synthetic": self.synthetic,
            "limits": {
                "total": self.max_total,
                "node_default": self.max_node_default,
                "session_default": self.max_session_default,
                "nodes": dict(self._node_limits),
                "sessions": dict(self._session_limits),
            },
            "consumed": self._consumed(),
            "records": list(self.records),
            "final_answers": list(self.final_answers),
            "legacy_uncertain": list(self.legacy_uncertain),
        }

    def _save(self):
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.path, self.to_dict())

    @classmethod
    def load(cls, path, *, role, max_total, max_node=None, max_session=None, synthetic=False):
        path = Path(path)
        budget = cls(role, max_total=max_total, max_node=max_node,
                     max_session=max_session, path=path, synthetic=synthetic)
        if path.is_file():
            payload = __import__("json").loads(path.read_text(encoding="utf-8"))
            if payload.get("schema") != cls.SCHEMA or payload.get("role") != role:
                raise ValueError("Tool budget belongs to another role/schema")
            budget.records = list(payload.get("records") or [])
            budget.final_answers = list(payload.get("final_answers") or [])
            budget.legacy_uncertain = list(payload.get("legacy_uncertain") or [])
            limits = payload.get("limits") or {}
            budget._node_limits = dict(limits.get("nodes") or {})
            budget._session_limits = dict(limits.get("sessions") or {})
            budget._resume_replay = True
        return budget

    def require_not_exhausted(self):
        if self.exceeded:
            raise ToolBudgetExceeded("Tool budget already exhausted in this attempt",
                                     record=self.exceeded[-1])
        if self._consumed() >= self.max_total:
            raise ToolBudgetExceeded("Tool budget total is already exhausted",
                                     record={"status": "exhausted", "consumed": self._consumed()})
