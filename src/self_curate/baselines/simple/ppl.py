"""Optional static Max-NLL baseline from a precomputed response-only NLL cache.

This is *not* UDS or GREATS online max-loss: the NLL is computed once at M0 and
sorted.  It is not added to the main table automatically.

Cache format (JSONL, one row per pool ID):

    {"sample_id": ..., "nll": 1.23, "producer": {"model_hash": ..., "template_hash": ...,
     "max_length": 8192, "mask": "assistant_only", "reduction": "token_mean"}}
"""

from __future__ import annotations

from ..common import read_jsonl
from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection


class PPLSelector:
    method = "ppl_static"
    selection_mode = "static"

    def __init__(self, nll_path=None, expected_producer=None):
        self.nll_path = nll_path
        self.expected_producer = expected_producer or {}
        self._rows = None

    def prepare(self, ctx):
        if not self.nll_path:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Max-NLL baseline needs a response-only NLL cache")
        rows = read_jsonl(self.nll_path)
        seen = {}
        for row in rows:
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in seen:
                raise BaselineError(Codes.INVALID_SCORE, "NLL cache has a missing/duplicate id", sample_id=repr(sample_id))
            producer = row.get("producer") or {}
            for key, expected in self.expected_producer.items():
                if producer.get(key) != expected:
                    raise BaselineError(
                        Codes.STALE_CACHE,
                        "NLL cache was produced under another model/template/length",
                        field=key,
                        expected=expected,
                        actual=producer.get(key),
                    )
            seen[sample_id] = row
        self._rows = seen

    def score(self, pool, ctx):
        if self._rows is None:
            self.prepare(ctx)
        table = ScoreTable(
            self.method,
            provenance={"rule": "descending_response_nll", "cache": str(self.nll_path)},
        )
        for sample_id in pool.ids:
            row = self._rows.get(sample_id)
            if row is None:
                table.set(sample_id, None, valid=False, reason="missing_nll")
            elif row.get("nll") is None:
                table.set(sample_id, None, valid=False, reason=row.get("reason") or "missing_nll")
            else:
                table.set(sample_id, row["nll"])
        return table

    def select(self, scores, pool, ctx):
        ids, meta = scores.top_k(pool.ids, ctx.quota, descending=True)
        if meta["shortfall"]:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Not enough records with a valid NLL",
                requested=ctx.quota,
                eligible=meta["eligible"],
            )
        return StaticSelection(
            scores,
            ids,
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids), scored_tokens=0),
            deviations=("ppl_static.single_shot_max_nll",),
        )
