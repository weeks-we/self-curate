"""Versioned receipts and score containers shared by every baseline.

Nothing in this module computes a selection.  It fixes the shape of what a
method must hand to the common trainer/evaluator and the exact counting
definitions from the protocol document, so a method cannot report a smaller
denominator than it actually trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .common import digest, finite_or_none
from .errors import BaselineError, Codes

SCORE_SCHEMA = "baseline-score-v1"
RECEIPT_SCHEMA = "baseline-selection-v1"
MANIFEST_SCHEMA = "baseline-run-v1"
COUNT_SCHEMA = "baseline-counts-v1"


@dataclass(frozen=True)
class ScoreRow:
    sample_id: str
    value: float | None
    valid: bool
    reason: str | None = None
    provenance: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "sample_id": self.sample_id,
            "value": self.value,
            "valid": self.valid,
            "reason": self.reason,
            "provenance": self.provenance,
        }


class ScoreTable:
    """ID-keyed scores; a missing ID is a defect, never an implicit zero."""

    def __init__(self, method, values=None, provenance=None):
        self.method = method
        self._rows: dict[str, ScoreRow] = {}
        self.provenance = provenance or {}
        if values:
            for sample_id, value in values.items():
                self.set(sample_id, value)

    def set(self, sample_id, value, *, valid=True, reason=None, provenance=None):
        if not isinstance(sample_id, str) or not sample_id:
            raise BaselineError(Codes.INVALID_SCORE, "Score needs a string sample id", value=repr(sample_id))
        if sample_id in self._rows:
            raise BaselineError(Codes.INVALID_SCORE, "Duplicate score for one sample", sample_id=sample_id)
        value = finite_or_none(value)
        if valid and value is None:
            valid, reason = False, reason or "non_finite_or_missing"
        if not valid and reason is None:
            reason = "invalid"
        self._rows[sample_id] = ScoreRow(
            sample_id=sample_id,
            value=value,
            valid=bool(valid),
            reason=reason,
            provenance=provenance or {},
        )

    def get(self, sample_id) -> ScoreRow:
        try:
            return self._rows[sample_id]
        except KeyError as exc:
            raise BaselineError(Codes.INVALID_SCORE, "Sample was never scored", sample_id=sample_id) from exc

    def score(self, sample_id):
        return self.get(sample_id).value

    def __len__(self):
        return len(self._rows)

    def rows(self):
        return tuple(self._rows[i] for i in sorted(self._rows))

    def require_all(self, ids):
        missing = [i for i in ids if i not in self._rows]
        if missing:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Score table is incomplete for the pool",
                method=self.method,
                missing=len(missing),
                example=missing[0],
            )

    def eligible(self, ids):
        return [i for i in ids if self._rows.get(i) is not None and self._rows[i].valid]

    def invalid_counts(self, ids):
        counts: dict[str, int] = {}
        for i in ids:
            row = self._rows.get(i)
            if row is None:
                counts["unscored"] = counts.get("unscored", 0) + 1
            elif not row.valid:
                key = row.reason or "invalid"
                counts[key] = counts.get(key, 0) + 1
        return counts

    def ranked(self, ids, *, descending=True):
        """Deterministic ranking: value then sample_id.

        Ties break on the ID so that two runs with the same scores produce the
        same list even when the pool iteration order changes.
        """
        eligible = self.eligible(ids)
        return sorted(
            eligible,
            key=lambda i: (
                -(self._rows[i].value if descending else -self._rows[i].value),
                i,
            ),
        )

    def top_k(self, ids, k, *, descending=True):
        ranked = self.ranked(ids, descending=descending)
        if len(ranked) < k:
            return ranked, {
                "eligible": len(ranked),
                "requested": k,
                "shortfall": k - len(ranked),
            }
        return ranked[:k], {"eligible": len(ranked), "requested": k, "shortfall": 0}

    def checksum(self):
        return digest(
            {
                "schema": SCORE_SCHEMA,
                "method": self.method,
                "provenance": self.provenance,
                "rows": [r.to_dict() for r in self.rows()],
            }
        )

    def to_rows(self):
        return [
            {"schema": SCORE_SCHEMA, "method": self.method, **row.to_dict()}
            for row in self.rows()
        ]


@dataclass(frozen=True)
class Counts:
    """The seven exposure definitions the protocol distinguishes."""

    candidate_unique_ids: int = 0
    selected_unique_ids: int = 0
    trained_unique_ids: int = 0
    trained_example_presentations: int = 0
    trained_response_tokens: int = 0
    trained_total_tokens: int = 0
    scored_tokens: int = 0
    optimizer_steps: int = 0

    def to_dict(self):
        return {"schema": COUNT_SCHEMA, **self.__dict__}

    def merge_training(self, *, presentations, response_tokens, total_tokens, unique_ids, optimizer_steps=0):
        return Counts(
            candidate_unique_ids=self.candidate_unique_ids,
            selected_unique_ids=self.selected_unique_ids,
            trained_unique_ids=self.trained_unique_ids + unique_ids,
            trained_example_presentations=self.trained_example_presentations + presentations,
            trained_response_tokens=self.trained_response_tokens + response_tokens,
            trained_total_tokens=self.trained_total_tokens + total_tokens,
            scored_tokens=self.scored_tokens,
            optimizer_steps=self.optimizer_steps + optimizer_steps,
        )


@dataclass(frozen=True)
class SelectionReceipt:
    method: str
    profile: str
    domain: str
    model: str
    seed: int
    quota: int
    pool_hash: str
    pool_rows: int
    scores_hash: str
    selection_mode: str
    upstream_commit: str | None
    config_hash: str
    ids: tuple[str, ...]
    status: str = "completed"
    reason: str | None = None
    counts: Counts = field(default_factory=Counts)
    costs: dict = field(default_factory=dict)
    deviations: tuple[str, ...] = ()
    artifacts: dict = field(default_factory=dict)
    synthetic: bool | None = None
    selection_binding: dict | None = None
    schema: str = RECEIPT_SCHEMA

    def to_dict(self):
        body = {
            "schema": self.schema,
            "method": self.method,
            "profile": self.profile,
            "domain": self.domain,
            "model": self.model,
            "seed": self.seed,
            "quota": self.quota,
            "status": self.status,
            "reason": self.reason,
            "selection_mode": self.selection_mode,
            "pool_hash": self.pool_hash,
            "pool_rows": self.pool_rows,
            "scores_hash": self.scores_hash,
            "upstream_commit": self.upstream_commit,
            "config_hash": self.config_hash,
            "selected_unique_ids": len(self.ids),
            "ids": list(self.ids),
            "counts": self.counts.to_dict(),
            "costs": self.costs,
            "deviations": list(self.deviations),
            "artifacts": self.artifacts,
        }
        if self.synthetic is not None:
            body["synthetic"] = self.synthetic
        if self.selection_binding is not None:
            body["selection_binding"] = self.selection_binding
        body["receipt_hash"] = digest(body)
        return body


@dataclass(frozen=True)
class Deviation:
    method: str
    identifier: str
    changes_algorithm: bool
    summary: str
    table_name: str | None = None

    def to_dict(self):
        return {
            "method": self.method,
            "id": self.identifier,
            "changes_algorithm": self.changes_algorithm,
            "summary": self.summary,
            "table_name": self.table_name,
        }


def verify_receipt(receipt: dict):
    body = {k: v for k, v in receipt.items() if k != "receipt_hash"}
    if digest(body) != receipt.get("receipt_hash"):
        raise BaselineError(Codes.INTEGRITY, "Selection receipt hash mismatch", method=receipt.get("method"))
    ids = receipt.get("ids") or []
    if len(ids) != receipt.get("selected_unique_ids") or len(set(ids)) != len(ids):
        raise BaselineError(
            Codes.INTEGRITY,
            "Receipt ID list is not unique or disagrees with its count",
            method=receipt.get("method"),
        )
    if receipt.get("status") == "completed" and len(ids) != receipt.get("quota"):
        raise BaselineError(
            Codes.INFEASIBLE_QUOTA,
            "Completed selection does not fill the requested quota",
            method=receipt.get("method"),
            ids=len(ids),
            quota=receipt.get("quota"),
        )
    return receipt
