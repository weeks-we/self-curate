"""Full-pool reference.  Its budget is larger than every K-subset; say so."""

from __future__ import annotations

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection


class FullSelector:
    method = "full"
    selection_mode = "static_all_pool"

    def prepare(self, ctx):
        return None

    def score(self, pool, ctx):
        table = ScoreTable(self.method, provenance={"rule": "all_pool_rows", "pool_fingerprint": ctx.pool_fingerprint})
        for sample_id in pool.ids:
            table.set(sample_id, 1.0)
        return table

    def select(self, scores, pool, ctx):
        scores.require_all(pool.ids)
        if ctx.quota < len(pool):
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Full must train on the whole pool; the K quota is a different track",
                quota=ctx.quota,
                pool=len(pool),
            )
        ids = tuple(scores.ranked(pool.ids))
        return StaticSelection(
            scores,
            ids,
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids)),
            deviations=("full.budget_exception",),
            artifacts={"quota_exception": {"selected": len(ids), "static_quota": ctx.quota}},
        )
