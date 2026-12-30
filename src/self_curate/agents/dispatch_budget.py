"""Thread-safe, atomic dispatch budget for real model HTTP requests.

Every chat-completion attempt reserves a slot immediately before the HTTP
transport call, receives a timeout bounded by min(global, case, request), and
is settled with either validated provider usage or an explicit unknown-usage
status.  A refusal happens before any HTTP bytes are sent.  The budget never
fills missing token counts with zero and never retries by itself.
"""
from __future__ import annotations

from copy import deepcopy
import math
import threading
import time


class DispatchBudgetExceeded(RuntimeError):
    """A model dispatch was refused before HTTP by the request/wall bound."""

    def __init__(self, message, *, reason, **details):
        super().__init__(message)
        self.reason = reason
        self.details = {"reason": reason, **details}


class DispatchBudget:
    def __init__(self, *, max_requests, deadline, max_case_seconds=None,
                 default_request_timeout=180.0, clock=time.monotonic,
                 label="model_chat_completion"):
        if type(max_requests) is not int or max_requests < 0:
            raise ValueError("max_requests must be a nonnegative integer")
        if not isinstance(deadline, (int, float)) or not math.isfinite(float(deadline)):
            raise ValueError("deadline must be a finite monotonic timestamp")
        if default_request_timeout is None or not (0 < float(default_request_timeout)):
            raise ValueError("default_request_timeout must be positive")
        self.max_requests = int(max_requests)
        self._deadline = float(deadline)
        self._max_case_seconds = (None if max_case_seconds is None
                                  else float(max_case_seconds))
        self._case_deadline = None
        self._default_request_timeout = float(default_request_timeout)
        self._clock = clock
        self.label = label
        self._started = float(clock())
        self._lock = threading.Lock()
        self._next_seq = 0
        self._records = []
        self._refusals = []
        self._non_model_requests = []

    # -- clock/deadline helpers ------------------------------------------------
    def now(self):
        return float(self._clock())

    def remaining_seconds(self):
        now = self.now()
        with self._lock:
            deadlines = [self._deadline]
            if self._case_deadline is not None:
                deadlines.append(self._case_deadline)
            return max(0.0, min(deadlines) - now)

    def _effective_deadline_locked(self):
        deadline = self._deadline
        if self._case_deadline is not None:
            deadline = min(deadline, self._case_deadline)
        return deadline

    def set_case_deadline(self, deadline):
        if deadline is not None and not math.isfinite(float(deadline)):
            raise ValueError("case deadline must be finite or None")
        with self._lock:
            self._case_deadline = None if deadline is None else float(deadline)

    def clear_case_deadline(self):
        with self._lock:
            self._case_deadline = None

    def remaining_requests(self):
        with self._lock:
            return max(0, self.max_requests - self._used_locked())

    def _used_locked(self):
        return sum(1 for row in self._records if row.get("counted"))

    def _relative(self, stamp):
        return round(float(stamp) - self._started, 6)

    # -- atomic reservation/dispatch/settle ------------------------------------
    def reserve(self, *, role=None, stage=None, request_id=None,
                timeout_seconds=None, kind=None):
        now = self.now()
        with self._lock:
            deadline = self._effective_deadline_locked()
            remaining = deadline - now
            if self._used_locked() >= self.max_requests:
                refusal = {
                    "seq": len(self._refusals) + 1,
                    "reason": "max_model_requests_exhausted",
                    "role": role, "stage": stage, "request_id": request_id,
                    "used": self._used_locked(),
                    "max_requests": self.max_requests,
                    "at_seconds": self._relative(now),
                }
                self._refusals.append(refusal)
                raise DispatchBudgetExceeded(
                    "Model request budget exhausted before HTTP dispatch",
                    reason=refusal["reason"], **{k: v for k, v in refusal.items()
                                                 if k != "reason"})
            if remaining <= 0:
                refusal = {
                    "seq": len(self._refusals) + 1,
                    "reason": "wall_deadline_exhausted",
                    "role": role, "stage": stage, "request_id": request_id,
                    "at_seconds": self._relative(now),
                    "effective_deadline_seconds": self._relative(deadline),
                }
                self._refusals.append(refusal)
                raise DispatchBudgetExceeded(
                    "Model request wall deadline exhausted before HTTP dispatch",
                    reason=refusal["reason"], **{k: v for k, v in refusal.items()
                                                 if k != "reason"})
            requested_timeout = (self._default_request_timeout
                                 if timeout_seconds is None else float(timeout_seconds))
            if requested_timeout <= 0:
                refusal = {
                    "seq": len(self._refusals) + 1,
                    "reason": "request_timeout_nonpositive",
                    "role": role, "stage": stage, "request_id": request_id,
                    "requested_timeout_seconds": requested_timeout,
                }
                self._refusals.append(refusal)
                raise DispatchBudgetExceeded(
                    "Model request timeout is not positive",
                    reason=refusal["reason"], **{k: v for k, v in refusal.items()
                                                 if k != "reason"})
            effective_timeout = min(requested_timeout, remaining)
            self._next_seq += 1
            seq = self._next_seq
            record = {
                "dispatch_id": f"dispatch-{seq:04d}",
                "seq": seq,
                "kind": kind or self.label,
                "role": role, "stage": stage, "request_id": request_id,
                "status": "reserved",
                "counted": True,
                "dispatched": False,
                "reserved_at_seconds": self._relative(now),
                "effective_deadline_seconds": self._relative(deadline),
                "requested_timeout_seconds": round(requested_timeout, 6),
                "timeout_seconds": round(effective_timeout, 6),
                "timeout_source": "min(global,case,request)",
                "deadline_capped": bool(remaining < requested_timeout),
                "started_at_seconds": None,
                "finished_at_seconds": None,
                "usage": None,
                "raw_usage": None,
                "usage_known": False,
                "error": None,
            }
            self._records.append(record)
            return deepcopy(record)

    def mark_dispatched(self, dispatch_id, timeout_seconds=None):
        now = self.now()
        with self._lock:
            record = self._record_locked(dispatch_id)
            if record["status"] != "reserved":
                raise RuntimeError("Dispatch is not reserved: " + str(dispatch_id))
            deadline = self._effective_deadline_locked()
            remaining = deadline - now
            if remaining <= 0:
                record["status"] = "cancelled_not_sent"
                record["counted"] = False
                record["dispatched"] = False
                record["finished_at_seconds"] = self._relative(now)
                record["released"] = True
                record["release_reason"] = "wall_deadline_exhausted_before_send"
                record["error"] = {
                    "type": "DispatchBudgetExceeded",
                    "message": "Model request wall deadline exhausted before HTTP send",
                }
                refusal = {
                    "seq": len(self._refusals) + 1,
                    "reason": "wall_deadline_exhausted_before_send",
                    "dispatch_id": dispatch_id,
                    "reserved_at_seconds": record.get("reserved_at_seconds"),
                    "at_seconds": self._relative(now),
                    "effective_deadline_seconds": self._relative(deadline),
                    "reservation_released": True,
                }
                self._refusals.append(refusal)
                raise DispatchBudgetExceeded(
                    "Model request wall deadline exhausted before HTTP send",
                    reason="wall_deadline_exhausted_before_send",
                    dispatch_id=dispatch_id, reservation_released=True)
            requested = (record["requested_timeout_seconds"]
                         if timeout_seconds is None else float(timeout_seconds))
            if not math.isfinite(requested) or requested <= 0:
                record["status"] = "cancelled_not_sent"
                record["counted"] = False
                record["dispatched"] = False
                record["finished_at_seconds"] = self._relative(now)
                record["released"] = True
                record["release_reason"] = "request_timeout_nonpositive"
                record["error"] = {
                    "type": "DispatchBudgetExceeded",
                    "message": "Model request timeout is not positive at dispatch time",
                }
                refusal = {
                    "seq": len(self._refusals) + 1,
                    "reason": "request_timeout_nonpositive",
                    "dispatch_id": dispatch_id,
                    "requested_timeout_seconds": requested,
                    "reservation_released": True,
                }
                self._refusals.append(refusal)
                raise DispatchBudgetExceeded(
                    "Model request timeout is not positive at dispatch time",
                    reason="request_timeout_nonpositive",
                    dispatch_id=dispatch_id, reservation_released=True)
            effective_timeout = min(requested, remaining)
            if effective_timeout <= 0:
                record["status"] = "cancelled_not_sent"
                record["counted"] = False
                record["dispatched"] = False
                record["finished_at_seconds"] = self._relative(now)
                record["released"] = True
                record["release_reason"] = "wall_deadline_exhausted_before_send"
                record["error"] = {
                    "type": "DispatchBudgetExceeded",
                    "message": "Model request wall deadline exhausted before HTTP send",
                }
                self._refusals.append({
                    "seq": len(self._refusals) + 1,
                    "reason": "wall_deadline_exhausted_before_send",
                    "dispatch_id": dispatch_id,
                    "reservation_released": True,
                })
                raise DispatchBudgetExceeded(
                    "Model request wall deadline exhausted before HTTP send",
                    reason="wall_deadline_exhausted_before_send",
                    dispatch_id=dispatch_id, reservation_released=True)
            record["dispatched"] = True
            record["status"] = "in_flight"
            record["started_at_seconds"] = self._relative(now)
            record["timeout_seconds"] = round(effective_timeout, 6)
            record["deadline_capped"] = bool(remaining < requested)
            record["released"] = False
            return deepcopy(record)

    def cancel_before_send(self, dispatch_id, reason="cancelled_before_send"):
        now = self.now()
        with self._lock:
            record = self._record_locked(dispatch_id)
            if record["dispatched"] or record["status"] != "reserved":
                raise RuntimeError("Dispatched or settled request cannot be cancelled as unsent")
            record["status"] = "cancelled_not_sent"
            record["counted"] = False
            record["dispatched"] = False
            record["finished_at_seconds"] = self._relative(now)
            record["released"] = True
            record["release_reason"] = str(reason)
            record["error"] = {"type": "Cancelled", "message": str(reason)}
            return deepcopy(record)

    @staticmethod
    def _normalize_usage(usage):
        if not isinstance(usage, dict):
            return None
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        for value in (prompt, completion):
            if type(value) is not int or value < 0:
                return None
        if total is None:
            total = prompt + completion
        if type(total) is not int or total < 0 or total != prompt + completion:
            return None
        return {"prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": total}

    def settle(self, dispatch_id, *, usage=None, error=None):
        now = self.now()
        with self._lock:
            record = self._record_locked(dispatch_id)
            if record["status"] not in ("in_flight", "reserved"):
                raise RuntimeError("Dispatch already settled: " + str(dispatch_id))
            if not record["dispatched"]:
                record["counted"] = False
            record["finished_at_seconds"] = self._relative(now)
            normalized = self._normalize_usage(usage)
            record["raw_usage"] = deepcopy(usage) if isinstance(usage, dict) else None
            record["usage"] = normalized
            record["usage_known"] = normalized is not None
            if error is not None:
                record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error)[:1000],
                }
                text = (type(error).__name__ + " " + str(error)).lower()
                record["status"] = ("timeout" if isinstance(error, TimeoutError)
                                    or "timeout" in text or "timed out" in text
                                    else "transport_error")
            elif normalized is not None:
                record["status"] = "completed"
            else:
                record["status"] = "completed_unknown_usage"
            return deepcopy(record)

    def _record_locked(self, dispatch_id):
        for row in self._records:
            if row["dispatch_id"] == dispatch_id:
                return row
        raise KeyError("Unknown dispatch id: " + str(dispatch_id))

    # -- non-model loopback probes (explicitly not chat dispatches) ------------
    def record_non_model_request(self, kind, *, duration_seconds=None, ok=None,
                                 detail=None):
        now = self.now()
        with self._lock:
            row = {
                "seq": len(self._non_model_requests) + 1,
                "kind": str(kind),
                "at_seconds": self._relative(now),
                "duration_seconds": (None if duration_seconds is None
                                     else round(float(duration_seconds), 6)),
                "ok": ok,
                "detail": detail,
                "counted_against_model_requests": False,
            }
            self._non_model_requests.append(row)
            return deepcopy(row)

    # -- receipts --------------------------------------------------------------
    def snapshot(self):
        with self._lock:
            rows = deepcopy(self._records)
            summary = {
                "schema": "ordinary-guided-dispatch-budget-v1",
                "label": self.label,
                "max_requests": self.max_requests,
                "used_requests": self._used_locked(),
                "remaining_requests": max(0, self.max_requests - self._used_locked()),
                "counts": {
                    status: sum(1 for row in rows if row["status"] == status)
                    for status in sorted({row["status"] for row in rows})
                },
                "dispatched_requests": sum(1 for row in rows if row["dispatched"]),
                "unknown_usage_requests": sum(
                    1 for row in rows if row["dispatched"]
                    and row["status"] in ("completed_unknown_usage", "timeout",
                                          "transport_error", "in_flight")),
                "completed_requests": sum(1 for row in rows if row["status"] == "completed"),
                "refused_count": len(self._refusals),
                "refusals": deepcopy(self._refusals),
                "non_model_requests": deepcopy(self._non_model_requests),
                "global_deadline_seconds": self._relative(self._deadline),
                "case_deadline_seconds": (None if self._case_deadline is None
                                          else self._relative(self._case_deadline)),
                "elapsed_seconds": round(self.now() - self._started, 6),
                "attempts": rows,
                "note": ("max_model_requests counts every chat-completion HTTP "
                         "dispatch attempt including retries/unknown usage; "
                         "health/models identity probes are recorded separately "
                         "and do not consume chat dispatch slots."),
            }
            return summary
