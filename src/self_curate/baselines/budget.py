"""Append-only cost ledger and explicit budget stoppers.

Every stage that consumes GPU, tokens or API money writes one row.  Rows are
never rewritten, so a crashed run still shows what it spent.  Stoppers only
decide whether the next microbatch may run; they never trim a target answer to
fit a budget.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from .common import append_jsonl, canonical_json, read_jsonl
from .errors import BaselineError, Codes

LEDGER_SCHEMA = "baseline-budget-ledger-v1"

STAGES = (
    "data_preparation",
    "proxy_scoring",
    "sae_training",
    "warmup",
    "train_gradient",
    "dev_generation",
    "reward_execution",
    "dev_gradient",
    "matching",
    "recipe_search",
    "candidate_sft",
    "dev_evaluation",
    "final_retrain",
    "final_test",
    "agent_api",
)
TOKEN_FIELDS = ("input_tokens", "response_tokens", "scored_tokens", "api_input_tokens", "api_output_tokens")
COUNT_FIELDS = (
    "candidate_unique_ids",
    "selected_unique_ids",
    "trained_unique_ids",
    "trained_example_presentations",
    "optimizer_steps",
)


class Ledger:
    def __init__(self, path, *, producer_hash=None, run_id=None, require_lock=False):
        self.path = Path(path)
        self.producer_hash = producer_hash
        self.run_id = run_id
        self.require_lock = bool(require_lock)
        self._lock_handle = None

    @property
    def lock_path(self):
        return self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def exclusive(self):
        """One writer per ledger.  A second process is refused, not queued."""
        if self._lock_handle is not None:
            raise BaselineError(Codes.INTEGRITY, "Ledger is already locked by this process")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError as exc:
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "Another writer owns this ledger; do not run the same selection twice",
                lock=str(self.lock_path),
            ) from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(canonical_json({"pid": os.getpid(), "run_id": self.run_id}))
        self._lock_handle = True
        try:
            yield self
        finally:
            self._lock_handle = None
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass

    def rows(self):
        if not self.path.exists():
            return []
        return read_jsonl(self.path)

    def append(self, stage, *, status="completed", cache_hit=None, **values):
        if stage not in STAGES:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown ledger stage", stage=stage)
        if self.require_lock and not self._lock_handle:
            raise BaselineError(Codes.INTEGRITY, "Ledger requires exclusive() before appending")
        row = {
            "schema": LEDGER_SCHEMA,
            "run_id": self.run_id,
            "stage": stage,
            "status": status,
            "producer_hash": self.producer_hash,
        }
        if cache_hit is not None:
            if type(cache_hit) is not bool:
                raise BaselineError(Codes.INVALID_CONFIG, "cache_hit must be boolean")
            row["cache_hit"] = cache_hit
        for name in (*TOKEN_FIELDS, *COUNT_FIELDS):
            if name in values:
                value = values.pop(name)
                if value is None and name in TOKEN_FIELDS:
                    row[name] = None
                    continue
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise BaselineError(Codes.INVALID_CONFIG, "Ledger counter must be a nonnegative int", field=name, value=repr(value))
                row[name] = value
        row.update(values)
        append_jsonl(self.path, [row])
        return row

    @contextmanager
    def stage(self, stage, **values):
        started = time.time()
        wall_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
        try:
            yield
        except BaseException as exc:
            self.append(
                stage,
                status="failed",
                wall_start=wall_start,
                wall_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                wall_seconds=round(time.time() - started, 6),
                error_code=getattr(exc, "code", type(exc).__name__),
                error=str(exc)[:500],
                **values,
            )
            raise
        self.append(
            stage,
            status="completed",
            wall_start=wall_start,
            wall_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            wall_seconds=round(time.time() - started, 6),
            **values,
        )

    def spent(self) -> dict:
        totals = {name: 0 for name in (*TOKEN_FIELDS, *COUNT_FIELDS)}
        totals.update({"gpu_hours": 0.0, "api_usd": 0.0, "wall_seconds": 0.0, "cache_hits": 0, "rows": 0})
        for row in self.rows():
            totals["rows"] += 1
            totals["cache_hits"] += 1 if row.get("cache_hit") is True else 0
            for name in (*TOKEN_FIELDS, *COUNT_FIELDS):
                totals[name] += int(row.get(name, 0))
            totals["gpu_hours"] += float(row.get("gpu_hours", 0.0) or 0.0)
            totals["api_usd"] += float(row.get("api_usd", 0.0) or 0.0)
            totals["wall_seconds"] += float(row.get("wall_seconds", 0.0) or 0.0)
        return totals

    def resume_tokens(self):
        return int(self.spent()["response_tokens"])


class TokenStopper:
    """Stop on cumulative trained *response* tokens.

    ``allow_final_overrun`` implements the protocol's bounded final-microbatch
    rule: a microbatch is never split and a target answer is never truncated,
    so the last admitted microbatch may cross the target.  The overshoot is
    recorded by the caller.
    """

    def __init__(self, target: int, spent: int = 0, *, allow_final_overrun=True):
        if isinstance(target, bool) or not isinstance(target, int) or target < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "token budget must be a positive int", target=repr(target))
        self.target = target
        self.spent = int(spent)
        self.allow_final_overrun = allow_final_overrun
        self.closed = self.spent >= self.target
        self.overshoot = 0

    def admit(self, next_tokens: int) -> str:
        if isinstance(next_tokens, bool) or not isinstance(next_tokens, int) or next_tokens < 0:
            raise BaselineError(Codes.INVALID_CONFIG, "next_tokens must be a nonnegative int", value=repr(next_tokens))
        if self.closed:
            return "stop"
        if self.spent + next_tokens <= self.target:
            return "run"
        if self.allow_final_overrun and not self.overshoot:
            self.overshoot = self.spent + next_tokens - self.target
            return "final"
        return "stop"

    def commit(self, tokens: int):
        self.spent += int(tokens)
        if self.spent >= self.target:
            self.closed = True

    def state_dict(self):
        return {
            "target": self.target,
            "spent": self.spent,
            "closed": self.closed,
            "overshoot": self.overshoot,
            "allow_final_overrun": self.allow_final_overrun,
        }

    @classmethod
    def from_state(cls, state):
        stopper = cls(state["target"], state["spent"], allow_final_overrun=state.get("allow_final_overrun", True))
        stopper.closed = state.get("closed", stopper.closed)
        stopper.overshoot = state.get("overshoot", 0)
        return stopper


class StepStopper:
    """Optimizer-step budget.  Distinct from token budget; never reported as equal."""

    def __init__(self, target_steps: int, spent_steps: int = 0):
        if isinstance(target_steps, bool) or not isinstance(target_steps, int) or target_steps < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "step budget must be a positive int", value=repr(target_steps))
        self.target_steps = target_steps
        self.spent_steps = int(spent_steps)

    def admit(self, next_steps: int = 1) -> str:
        return "run" if self.spent_steps + next_steps <= self.target_steps else "stop"

    def commit(self, steps: int = 1):
        self.spent_steps += int(steps)

    def state_dict(self):
        return {"target_steps": self.target_steps, "spent_steps": self.spent_steps}


def reference_token_budget(pool_tokens_by_id: dict, ids, epochs: int) -> int:
    """B-track reference: the response-token volume of one Random-static run.

    The protocol defines the reference as the *actual* Random-static run volume.
    The caller must pass the exact sampled IDs, never "the first K"; the receipt
    still has to use the measured ledger value rather than this plan.
    """
    if epochs < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "epochs must be positive", epochs=epochs)
    ids = list(ids)
    if not ids:
        raise BaselineError(Codes.INFEASIBLE_QUOTA, "Empty reference selection")
    missing = [i for i in ids if i not in pool_tokens_by_id]
    if missing:
        raise BaselineError(Codes.INVALID_SCORE, "Reference ID has no token count", sample_id=missing[0])
    return epochs * sum(int(pool_tokens_by_id[i] or 0) for i in ids)
