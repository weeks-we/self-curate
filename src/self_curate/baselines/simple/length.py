"""Length baseline: longest *supervised answer tokens* first.

Character counts are not a substitute.  If the pool was prepared without the
target tokenizer this refuses, because silently falling back to characters
would change the ranking.
"""

from __future__ import annotations

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection


class LengthSelector:
    method = "length"
    selection_mode = "static"

    def __init__(self, length_field="answer_tokens"):
        self.length_field = length_field

    def prepare(self, ctx):
        return None

    def score(self, pool, ctx):
        pool.require_token_lengths()
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "descending_supervised_answer_tokens",
                "length_field": self.length_field,
                "note": "length is measured after the common max_length admission, i.e. what training actually keeps",
            },
        )
        for sample_id in pool.ids:
            length = pool.answer_tokens(sample_id)
            if isinstance(length, bool) or not isinstance(length, int) or length < 1:
                table.set(sample_id, None, valid=False, reason="missing_token_length")
            else:
                table.set(sample_id, float(length))
        return table

    def select(self, scores, pool, ctx):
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
        tokens = sum(pool.answer_tokens(i) or 0 for i in ids)
        lengths = sorted(pool.answer_tokens(i) or 0 for i in ids)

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
