"""Side-effect service contract and recovery states.

A side-effect service should implement idempotent submission and receipt query
for a stable operation ID.  Legacy callables may be supplied explicitly; they
have no query capability, so an uncertain submission is blocked rather than
silently retried.
"""
from __future__ import annotations

from dataclasses import dataclass


class SideEffectError(RuntimeError):
    def __init__(self, message, *, operation_id=None, state="unknown", record=None):
        super().__init__(message)
        self.operation_id = operation_id
        self.state = state
        self.record = record or {}


class SideEffectUnknown(SideEffectError):
    pass


class SideEffectInFlight(SideEffectError):
    pass


@dataclass(frozen=True)
class SideEffectReceipt:
    status: str
    operation_id: str
    request_hash: str | None = None
    result: object = None
    result_hash: str | None = None
    detail: str | None = None

    def __post_init__(self):
        if self.status not in ("completed", "running", "not_executed", "unknown",
                               "failed_confirmed"):
            raise ValueError("Unknown side-effect receipt status")

    def to_dict(self):
        return {
            "status": self.status,
            "operation_id": self.operation_id,
            "request_hash": self.request_hash,
            "result": self.result,
            "result_hash": self.result_hash,
            "detail": self.detail,
        }


class LegacyCallableService:
    """Explicit adapter for an old callable with no query/idempotency support."""

    supports_query = False
    supports_idempotency = False

    def __init__(self, callable_):
        self.callable = callable_

    def submit(self, operation_id, request):
        return self.callable({"operation_id": operation_id, **dict(request)})

    def query(self, operation_id):
        return SideEffectReceipt("unknown", operation_id,
                                 detail="legacy service has no receipt query")
