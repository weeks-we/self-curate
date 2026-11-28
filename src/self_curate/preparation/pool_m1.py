"""Frozen baseline pool -> existing M1 TrajectoryRecord/MetricView.

Reuses ``preparation.ordinary_m1.to_m1`` and ``data.view.MetricView``; no new
data schema.  The tokenizer backend is injectable: production passes the ordinary
renderer, tests pass a deterministic fixture backend with the same contract.
"""

from __future__ import annotations

import hashlib

from self_curate.contracts import TokenizerRef, digest
from self_curate.contracts.types import TokenizedConversation, TokenSpan
from self_curate.data.view import MetricView
from self_curate.preparation.ordinary_m1 import to_m1


class FixtureTokenizationBackend:
    """Deterministic fixture backend with the real TokenizedConversation contract."""

    def __init__(self, *, name="fixture-tokenizer"):
        self.identity = TokenizerRef(
            tokenizer_id=name,
            revision="fixture-v1",
            tokenizer_hash=digest({"name": name, "rule": "whitespace"}),
            template_id="fixture-template",
            template_hash=digest({"template": "user/assistant"}),
            backend="fixture",
        )

    def _ids(self, text):
        return [int.from_bytes(hashlib.sha256(part.encode()).digest()[:2], "big") for part in text.split()] or [0]

    def encode(self, messages, provided=None):
        input_ids, mask, spans = [], [], []
        for index, message in enumerate(messages):
            ids = self._ids(message.content)
            start = len(input_ids)
            input_ids.extend(ids)
            mask.extend([message.role == "assistant"] * len(ids))
            spans.append(TokenSpan(start=start, end=len(input_ids)))
        return TokenizedConversation(
            identity=self.identity,
            input_ids=tuple(input_ids),
            assistant_mask=tuple(mask),
            message_spans=tuple(spans),
        )


def pool_example(row, *, domain):
    """Existing ordinary-example-v1 view of one frozen pool row."""
    prompt = row["messages"][0]["content"]
    return {
        "schema": "ordinary-example-v1",
        "id": row["id"],
        "domain": domain,
        "question_hash": row.get("question_hash") or digest(prompt),
        "content_hash": digest(row),
        "source": {"repo": "frozen-pool", "revision": row.get("source_version") or "frozen-v1"},
        "skills": list(row.get("skills") or ()),
        "raw_labels": list(row.get("skills") or ()),
        "label_status": "native" if row.get("skills") else "missing",
        "label_version": "native-map-v2",
        "messages": row["messages"],
        "metadata": dict(row.get("metadata") or {}),
        "label_provenance": {},
    }


def frozen_pool_to_records(rows, *, domain, tokenization_backend=None, tokenizer=None):
    if tokenization_backend is None:
        if tokenizer is None:
            raise ValueError("Provide the ordinary HF tokenizer renderer or a declared test backend")
        from self_curate.preparation.ordinary_tokenization import renderer

        tokenization_backend = renderer(tokenizer)
    records = []
    for row in rows:
        example = pool_example(row, domain=domain)
        records.append(to_m1(example, tokenization_backend, declared_skills=tuple(example["skills"])))
    return tuple(records)


def frozen_pool_to_metric_view(rows, *, domain, tokenization_backend=None, tokenizer=None):
    return MetricView(
        frozen_pool_to_records(
            rows,
            domain=domain,
            tokenization_backend=tokenization_backend,
            tokenizer=tokenizer,
        )
    )
