"""The three extension points from the protocol: static, online, search.

These are structural protocols, not abstract base classes: a method may be a
plain object.  What matters is that the common runner can call exactly these
entry points and that the method cannot reach the trainer, evaluator or budget
ledger except through what the runner passes in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .contracts import Counts, ScoreTable


@dataclass(frozen=True)
class Context:
    """Everything a selector is allowed to know about one run."""

    method: str
    profile: str
    domain: str
    model: str
    seed: int
    quota: int
    pool_fingerprint: str
    pool_rows: int
    config_hash: str
    selection_dev: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    devices: int = 0
    synthetic: bool | None = None

    def to_dict(self):
        return {
            "method": self.method,
            "profile": self.profile,
            "domain": self.domain,
            "model": self.model,
            "seed": self.seed,
            "quota": self.quota,
            "pool_fingerprint": self.pool_fingerprint,
            "pool_rows": self.pool_rows,
            "config_hash": self.config_hash,
            "selection_dev": self.selection_dev,
            "budget": self.budget,
            "devices": self.devices,
            "synthetic": self.synthetic,
        }


class StaticSelection:
    """Result of a static method: exactly ``quota`` unique in-pool IDs, or a refusal."""

    def __init__(self, scores: ScoreTable, ids, *, status="completed", reason=None, counts=None, deviations=(), artifacts=None):
        self.scores = scores
        self.ids = tuple(ids)
        self.status = status
        self.reason = reason
        self.counts = counts or Counts()
        self.deviations = tuple(deviations)
        self.artifacts = artifacts or {}


@runtime_checkable
class StaticSelector(Protocol):
    def prepare(self, ctx: Context) -> None:
        """Warm up caches. Everything here must be charged to the ledger."""

    def score(self, pool, ctx: Context) -> ScoreTable:
        """Score every pool ID or mark it explicitly invalid."""

    def select(self, scores: ScoreTable, pool, ctx: Context) -> StaticSelection:
        """Return exactly ``ctx.quota`` unique IDs or raise/infeasible."""


class OnlineSelector(Protocol):
    def score_and_select(self, candidate_batch, model_state, ctx: Context):
        """Return indices/IDs to train on from one candidate microbatch."""

    def after_update(self, update_stats, ctx: Context) -> None:
        """Observe one optimizer step (tokens, loss, step)."""

    def state_dict(self) -> dict:
        """Queue, RNG and cursor state, complete enough for exact resume."""

    def load_state_dict(self, state: dict) -> None:
        """Refuse a state that belongs to another pool/model/alpha."""


class SearchController(Protocol):
    def propose(self, state, history, ctx: Context):
        """Emit a legal candidate recipe/program; the runner validates it."""


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str  # static | online | search | agent | reference
    track: str  # A | B | none
    status: str  # implemented | reference_checked | smoke_passed | blocked
    adapter: str | None
    upstream: str | None = None
    commit: str | None = None
    requires: tuple[str, ...] = ()
    notes: str = ""
    table: str = "static"

    def to_dict(self):
        return {
            "name": self.name,
            "family": self.family,
            "track": self.track,
            "status": self.status,
            "adapter": self.adapter,
            "upstream": self.upstream,
            "commit": self.commit,
            "requires": list(self.requires),
            "notes": self.notes,
            "table": self.table,
        }
