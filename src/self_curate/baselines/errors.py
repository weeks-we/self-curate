"""Fail-closed error taxonomy for baseline execution."""

from __future__ import annotations


class Codes:
    INVALID_CONFIG = "invalid_config"
    INVALID_POOL = "invalid_pool"
    INVALID_SCORE = "invalid_score"
    INVALID_RECIPE = "invalid_recipe"
    INSUFFICIENT_POOL = "insufficient_pool"
    INFEASIBLE_QUOTA = "infeasible_quota"
    BLOCKED_RESOURCE = "blocked_resource"
    STALE_CACHE = "stale_cache"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INTEGRITY = "integrity"
    NOT_RUN = "not_run"


class BaselineError(RuntimeError):
    """An explicit, machine-readable refusal; never a silent fallback."""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_dict(self):
        return {
            "code": self.code,
            "message": self.message,
            "details": {k: v for k, v in self.details.items()},
        }

    def __str__(self):  # keeps CLI output single-line and greppable
        extra = ",".join(f"{k}={v}" for k, v in sorted(self.details.items()))
        return f"{self.code}: {self.message}" + (f" [{extra}]" if extra else "")
