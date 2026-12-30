"""Length baseline: longest *supervised answer tokens* first.

Lengths must come from a validated per-model length asset bound to the exact
target model, revision, tokenizer files, chat template, frozen pool and sample
rows.  A shared single-column ``answer_tokens`` field is never trusted as
cross-model proof and character counts are never a fallback.
"""

from __future__ import annotations

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from ..length_identity import BINDING_SCHEMA


class LengthSelector:
    method = "length"
    selection_mode = "static"

    def __init__(self, length_field="answer_tokens", *, length_values=None,
                 length_identity=None):
        if length_field != "answer_tokens":
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length only accepts the supervised answer_tokens field",
                                field=length_field)
        self.length_field = length_field
        self.length_values = dict(length_values or {}) if length_values is not None else None
        self.length_identity = length_identity

    def _require_binding(self, pool):
        if self.length_values is None or not isinstance(self.length_identity, dict):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Length selection requires a validated target-model length asset; "
                "pool answer_tokens without bound tokenizer/template/model identity is refused",
                pool_sha256=pool.manifest.get("pool_sha256"),
            )
        binding = self.length_identity
        if binding.get("schema") != BINDING_SCHEMA or not binding.get("binding_hash"):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length selector received an invalid length binding")
        if binding.get("model") in (None, "") or binding.get("revision") in (None, ""):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length binding lacks target model/revision")
        if binding.get("tokenizer_files_hash") in (None, "") or \
                binding.get("tokenizer_hash") in (None, "") or \
                binding.get("template_hash") in (None, ""):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length binding lacks tokenizer/template identity")
        if binding.get("field") != self.length_field:
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length binding field differs from selector field")
        pool_ids = set(pool.ids)
        if set(self.length_values) != pool_ids:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Target-model length asset does not cover exactly the frozen pool IDs",
                missing=len(pool_ids - set(self.length_values)),
                extra=len(set(self.length_values) - pool_ids),
            )
        return binding

    def prepare(self, ctx):
        return None

    def score(self, pool, ctx):
        self._require_binding(pool)
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "descending_supervised_answer_tokens",
                "length_field": self.length_field,
                "model": self.length_identity.get("model"),
                "revision": self.length_identity.get("revision"),
                "tokenizer_hash": self.length_identity.get("tokenizer_hash"),
                "template_hash": self.length_identity.get("template_hash"),
                "length_binding_hash": self.length_identity.get("binding_hash"),
                "note": "lengths come only from the validated target-model length asset",
            },
        )
        for sample_id in pool.ids:
            length = self.length_values.get(sample_id)
            if isinstance(length, bool) or not isinstance(length, int) or length < 1:
                table.set(sample_id, None, valid=False, reason="missing_token_length")
            else:
                table.set(sample_id, float(length))
        return table

    def select(self, scores, pool, ctx):
        self._require_binding(pool)
        scores.require_all(pool.ids)
        ids, meta = scores.top_k(pool.ids, ctx.quota, descending=True)
        if meta["shortfall"]:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Not enough records with a real token length",
                requested=ctx.quota,
                eligible=meta["eligible"],
                invalid=scores.invalid_counts(pool.ids),
            )
        tokens = sum(int(self.length_values[i]) for i in ids)
        lengths = sorted(int(self.length_values[i]) for i in ids)

        def percentile(share):
            index = min(len(lengths) - 1, max(0, int(share * len(lengths) + 0.999999) - 1))
            return lengths[index]

        return StaticSelection(
            scores,
            ids,
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids)),
            artifacts={
                "ordering": "answer_tokens_desc_then_id",
                "length_field": self.length_field,
                "length_identity": dict(self.length_identity),
                "binding_hash": self.length_identity.get("binding_hash"),
                "selected_answer_tokens": tokens,
                "mean_answer_tokens": tokens / len(ids),
                "length_min": lengths[0],
                "length_p50": percentile(0.50),
                "length_p90": percentile(0.90),
                "length_max": lengths[-1],
                "max_tokens": scores.score(ids[0]),
                "min_tokens": scores.score(ids[-1]),
            },
        )
