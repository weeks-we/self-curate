"""Frozen candidate-pool view over the EXP001 ``ordinary-example-v1`` artifacts.

The baselines never rebuild a pool.  They consume the pool published by
``self_curate.preparation.ordinary.prepare`` and verify its manifest hash before
any score is computed.  All IDs are the pool's own content-derived IDs
(``<domain>-<question_hash>``), so a selection receipt stays valid across
models and seeds without a row-position join.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .common import digest, read_json, read_jsonl, seeded_order, sha256_file
from .errors import BaselineError, Codes

REQUIRED_MESSAGE_ROLES = ("user", "assistant")


@dataclass(frozen=True)
class Example:
    sample_id: str
    domain: str
    prompt: str
    answer: str
    skills: tuple[str, ...]
    content_hash: str
    question_hash: str
    source: dict
    metadata: dict
    answer_chars: int
    answer_tokens: int | None
    prompt_tokens: int | None
    full_tokens: int | None
    tokenizer_hash: str | None = None
    length_tokenization: dict | None = None
    messages: tuple = ()
    row_sha256: str | None = None

    @property
    def problem_group_id(self) -> str:
        """TACO expands one problem into one deterministic answer, so group == problem."""
        return self.question_hash


class PoolView:
    """Read-only, checksum-verified view.  Mutation is impossible by construction."""

    def __init__(self, root, manifest, examples):
        self.root = Path(root)
        self.manifest = manifest
        self._examples = examples
        self._by_id = {e.sample_id: e for e in examples}
        self._ids = tuple(sorted(self._by_id))

    # -- construction -------------------------------------------------
    @classmethod
    def load(cls, pool_dir):
        root = Path(pool_dir)
        manifest_path = root / "manifest.json"
        pool_path = root / "pool.jsonl"
        if not manifest_path.exists() or not pool_path.exists():
            raise BaselineError(
                Codes.INVALID_POOL,
                "Pool directory lacks manifest.json/pool.jsonl",
                path=str(root),
            )
        manifest = read_json(manifest_path)
        expected = manifest.get("pool_sha256")
        actual = sha256_file(pool_path)
        if expected != actual:
            raise BaselineError(
                Codes.INVALID_POOL,
                "Pool checksum does not match its manifest",
                path=str(pool_path),
                expected=expected,
                actual=actual,
            )
        rows = read_jsonl(pool_path)
        examples, seen, question_hashes = [], set(), {}
        for number, row in enumerate(rows, start=1):
            sample_id = row.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise BaselineError(Codes.INVALID_POOL, "Row without string id", line=number)
            if sample_id in seen:
                raise BaselineError(Codes.INVALID_POOL, "Duplicate pool id", sample_id=sample_id)
            seen.add(sample_id)
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) < 2
                or len(messages) % 2
                or tuple(m.get("role") for m in messages[::2])
                    != tuple("user" for _ in messages[::2])
                or tuple(m.get("role") for m in messages[1::2])
                    != tuple("assistant" for _ in messages[1::2])
            ):
                raise BaselineError(
                    Codes.INVALID_POOL,
                    "Expected alternating user/assistant messages ending with a final assistant answer",
                    sample_id=sample_id,
                )
            normalized_messages = []
            for message in messages:
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise BaselineError(
                        Codes.INVALID_POOL, "Empty message content", sample_id=sample_id,
                        role=message.get("role"),
                    )
                normalized_messages.append((message["role"], content))
            prompt, answer = messages[-2].get("content"), messages[-1].get("content")
            if not isinstance(prompt, str) or not isinstance(answer, str) or not prompt.strip() or not answer.strip():
                raise BaselineError(Codes.INVALID_POOL, "Empty supervision", sample_id=sample_id)
            source = row.get("source") or {}
            if isinstance(source, dict) and source.get("split") not in (None, "train"):
                raise BaselineError(
                    Codes.INVALID_POOL,
                    "Candidate pool must contain train rows only",
                    sample_id=sample_id,
                    split=source.get("split"),
                )
            question_hash = row.get("question_hash") or digest(prompt)
            if question_hash in question_hashes and question_hashes[question_hash] != sample_id:
                raise BaselineError(
                    Codes.INVALID_POOL,
                    "Two pool rows share one question hash; problem-level grouping is broken",
                    sample_id=sample_id,
                    other=question_hashes[question_hash],
                )
            question_hashes[question_hash] = sample_id
            metadata = row.get("metadata") or {}
            examples.append(
                Example(
                    sample_id=sample_id,
                    domain=row.get("domain") or manifest.get("domain"),
                    prompt=prompt,
                    answer=answer,
                    skills=tuple(row.get("skills") or ()),
                    content_hash=row.get("content_hash") or digest(row),
                    question_hash=question_hash,
                    source=source,
                    metadata=metadata,
                    answer_chars=int(row.get("answer_chars") or len(answer)),
                    answer_tokens=_optional_int(row.get("answer_tokens")),
                    prompt_tokens=_optional_int(row.get("prompt_tokens")),
                    full_tokens=_optional_int(row.get("length")),
                    tokenizer_hash=row.get("tokenizer_hash"),
                    length_tokenization=row.get("length_tokenization"),
                    messages=tuple(normalized_messages),
                    row_sha256=digest(row),
                )
            )
        if not examples:
            raise BaselineError(Codes.INVALID_POOL, "Pool is empty", path=str(root))
        return cls(root, manifest, examples)

    # -- access -------------------------------------------------------
    @property
    def ids(self):
        return self._ids

    @property
    def domain(self):
        return self.manifest.get("domain") or (self._examples[0].domain if self._examples else None)

    def __len__(self):
        return len(self._ids)

    def __contains__(self, sample_id):
        return sample_id in self._by_id

    def example(self, sample_id) -> Example:
        try:
            return self._by_id[sample_id]
        except KeyError as exc:
            raise BaselineError(Codes.INVALID_POOL, "Unknown sample id", sample_id=sample_id) from exc

    def prompt(self, sample_id) -> str:
        return self.example(sample_id).prompt

    def answer(self, sample_id) -> str:
        return self.example(sample_id).answer

    def answer_tokens(self, sample_id):
        return self.example(sample_id).answer_tokens

    def full_tokens(self, sample_id):
        return self.example(sample_id).full_tokens

    def require_token_lengths(self):
        missing = [i for i in self._ids if self.answer_tokens(i) is None]
        if missing:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Pool lacks real tokenizer answer lengths; run prepare with the target tokenizer",
                missing=len(missing),
                example=missing[0],
            )

    def examples(self):
        return tuple(self._examples)

    # -- identity -----------------------------------------------------
    def fingerprint(self) -> str:
        return digest(
            {
                "pool_sha256": self.manifest.get("pool_sha256"),
                "domain": self.domain,
                "rows": [(e.sample_id, e.content_hash) for e in sorted(self._examples, key=lambda x: x.sample_id)],
                # Tokenizer identity changes every token length, so it is part of
                # the pool identity even when the bytes are unchanged.
                "tokenizer_hashes": sorted({e.tokenizer_hash for e in self._examples if e.tokenizer_hash}),
                "length_tokenization": sorted(
                    {
                        digest(e.length_tokenization)
                        for e in self._examples
                        if e.length_tokenization
                    }
                ),
            }
        )

    def length_audit(self) -> dict:
        tokens = [e.answer_tokens for e in self._examples if e.answer_tokens is not None]
        full = [e.full_tokens for e in self._examples if e.full_tokens is not None]
        if not tokens:
            return {"count": len(self._examples), "tokenized": False}
        tokens_sorted = sorted(tokens)
        return {
            "count": len(self._examples),
            "tokenized": True,
            "answer_tokens": {
                "sum": sum(tokens),
                "min": tokens_sorted[0],
                "max": tokens_sorted[-1],
                "mean": sum(tokens) / len(tokens),
                "p50": tokens_sorted[len(tokens_sorted) // 2],
                "p95": tokens_sorted[max(0, math.ceil(0.95 * len(tokens_sorted)) - 1)],
            },
            "full_tokens": {
                "sum": sum(full),
                "max": max(full),
            }
            if full
            else None,
        }


def _optional_int(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def development_split(pool: PoolView, per_skill: int, seed, *, skills=None, strict=False) -> dict:
    """``selection_dev`` split from the training pool, disjoint across skills.

    Mirrors ``experiments.ordinary.workflow.development``: multi-label tasks may
    appear in several skill groups but are executed once; shortages are reported
    instead of being padded by duplication.  ``final_test`` never enters here.
    """
    if isinstance(per_skill, bool) or not isinstance(per_skill, int) or per_skill < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "per_skill must be a positive integer", value=repr(per_skill))
    by_skill, unknown = {}, []
    for example in pool.examples():
        if not example.skills:
            unknown.append(example.sample_id)
            continue
        for skill in example.skills:
            if skills is not None and skill not in skills:
                continue
            by_skill.setdefault(skill, []).append(example.sample_id)
    shortages = {skill: len(ids) for skill, ids in by_skill.items() if len(ids) < per_skill}
    if strict and shortages:
        raise BaselineError(Codes.INFEASIBLE_QUOTA, "Insufficient per-skill development coverage", shortages=shortages)
    groups = {}
    for skill, ids in sorted(by_skill.items()):
        groups[skill] = seeded_order(ids, f"{seed}:{skill}")[:per_skill]
    unique = sorted({i for ids in groups.values() for i in ids})
    return {
        "groups": groups,
        "unique_ids": unique,
        "per_skill": per_skill,
        "seed": seed,
        "shortages": shortages,
        "unlabeled_pool_ids": len(unknown),
        "source_split": "train_pool",
        "role": "selection_dev",
    }
