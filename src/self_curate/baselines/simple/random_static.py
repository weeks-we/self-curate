"""Random-static: seeded uniform sample without replacement over sorted IDs."""

from __future__ import annotations

from ..common import seeded_order
from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection


class RandomStaticSelector:
    method = "random_static"
    selection_mode = "static"

    def __init__(self, seed=None):
        self.seed = seed

    def prepare(self, ctx):
        return None

    def score(self, pool, ctx):
        # The score is deliberately model-independent: the same pool + seed gives
        # the same IDs for every target model, which is what paired comparison needs.
        table = ScoreTable(
            self.method,
            provenance={"rule": "uniform_without_replacement", "seed": ctx.seed, "pool_fingerprint": ctx.pool_fingerprint},
        )
        for sample_id in pool.ids:
            table.set(sample_id, 1.0)
        return table

    def select(self, scores, pool, ctx):
        seed = ctx.seed if self.seed is None else self.seed
        order = seeded_order(pool.ids, seed)
        if len(order) < ctx.quota:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Fewer pool rows than the requested quota",
                quota=ctx.quota,
                pool=len(order),
            )
        ids = tuple(order[: ctx.quota])
        return StaticSelection(
            scores,
            ids,
            counts=Counts(candidate_unique_ids=len(order), selected_unique_ids=len(ids)),
            artifacts={"seed": seed, "sampling": "uniform_without_replacement", "order_hash": _order_hash(ids)},
        )


def _order_hash(ids):
    from ..common import digest

    return digest(list(ids))
