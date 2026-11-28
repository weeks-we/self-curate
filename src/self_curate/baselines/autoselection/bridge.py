"""Bridge from recipe search to the common static-selection interface.

The search itself (``prepare``) is charged as ``recipe_search``; the resulting
set is then treated like any other static selection, so the downstream trainer
and evaluator cannot tell which method produced it.
"""

from __future__ import annotations

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from .search import BudgetedRecipeSearch, LocalEditProposer
from .surrogate import GPRegressor  # noqa: F401  (re-exported for callers)


class AutoSelectionBridge:
    method = "autoselection_k"
    selection_mode = "static_searched"

    def __init__(
        self,
        *,
        pool,
        features,
        evaluator,
        k,
        seed=0,
        max_evaluations=3,
        proposer=None,
        use_ranker=True,
        ledger=None,
        sae_path=None,
        sae_identity=None,
        controller_model_id=None,
        preserve_original_search=True,
        utility_cost_weight=0.0,
        allow_local_edit_mock=False,
    ):
        if proposer is None:
            if not allow_local_edit_mock:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "AutoSelection formal path needs a controller-backed proposer; "
                    "LocalEditProposer and MockEvaluator are mock-only",
                    controller_model_id=controller_model_id,
                )
            proposer = LocalEditProposer(seed=seed)
        if sae_path and sae_identity is None:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "An SAE path without its identity (model, layer, dims, sha256) cannot be validated; "
                "refusing to attach unknown features",
                sae_path=str(sae_path),
            )
        self.pool = pool
        self.features = features
        self.evaluator = evaluator
        self.k = int(k)
        self.seed = int(seed)
        self.max_evaluations = int(max_evaluations)
        self.proposer = proposer
        self.allow_local_edit_mock = bool(allow_local_edit_mock)
        self.use_ranker = bool(use_ranker)
        self.ledger = ledger
        self.sae_path = sae_path
        self.sae_identity = sae_identity
        self.controller_model_id = controller_model_id
        self.preserve_original_search = bool(preserve_original_search)
        self.utility_cost_weight = float(utility_cost_weight)
        self.result = None
        self._ids = None

    def identity(self):
        return {
            "method": self.method,
            "k": self.k,
            "seed": self.seed,
            "max_evaluations": self.max_evaluations,
            "use_ranker": self.use_ranker,
            "sae_path": self.sae_path,
            "sae_sha256": getattr(self.sae_identity, "sha256", None),
            "controller_model_id": self.controller_model_id,
            "proposer": type(self.proposer).__name__,
            "mock_only": self.allow_local_edit_mock,
            "preserve_original_search": self.preserve_original_search,
            "catalog_version": "v4-subset",
        }

    def run(self, ctx=None):
        if self.sae_identity is not None:
            from .sae import validate

            target = ctx.model if ctx is not None else None
            validate(
                self.sae_identity,
                target_model_id=getattr(self.sae_identity, "base_model_id", None),
                target_revision=getattr(self.sae_identity, "revision", None),
            )
        # MONA/SAE operators are rejected inside recipe validation; an explicit
        # SAE identity only makes the error message concrete.
        search = BudgetedRecipeSearch(
            pool=self.pool,
            features=self.features,
            evaluator=self.evaluator,
            k=self.k,
            seed=self.seed,
            max_evaluations=self.max_evaluations,
            proposer=self.proposer,
            use_ranker=self.use_ranker,
            ledger=self.ledger,
            utility_cost_weight=self.utility_cost_weight,
        )
        result = search.run()
        best = result["best"]
        if best is None:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Search finished without a legal exact-K candidate",
                invalid=len(result["invalid"]),
            )
        self.result = result
        self._ids = tuple(best["ids"])
        return result

    # -- StaticSelector --------------------------------------------------
    def prepare(self, ctx):
        if self._ids is None:
            self.run(ctx)

    def score(self, pool, ctx):
        self.prepare(ctx)
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "recipe_search_membership",
                "search_hash": self.result["search_hash"],
                "best_recipe": self.result["best"]["recipe"],
                "identity": self.identity(),
            },
        )
        chosen = set(self._ids)
        for sample_id in pool.ids:
            table.set(sample_id, 1.0 if sample_id in chosen else 0.0)
        return table

    def select(self, scores, pool, ctx):
        self.prepare(ctx)
        ids = tuple(self._ids)
        if len(ids) != ctx.quota:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Searched selection does not fill the quota",
                got=len(ids),
                quota=ctx.quota,
            )
        deviations = [
            "autoselection.exact_k_terminal_cap",
            "autoselection.subset_catalog",
            "autoselection.no_paper_18d_state_vector",
        ]
        if not self.preserve_original_search:
            deviations.append("autoselection.search_modified")
        if self.result["max_evaluations"] != 15:
            deviations.append(f"autoselection.evaluations_{self.result['max_evaluations']}")
        if self.result["invalid_candidates"]:
            deviations.append("autoselection.invalid_candidates_reported")
        if self.allow_local_edit_mock:
            deviations.append("autoselection.mock_only")
        return StaticSelection(
            scores,
            ids,
            counts=Counts(candidate_unique_ids=len(pool), selected_unique_ids=len(ids)),
            deviations=tuple(deviations),
            artifacts={
                "best_recipe": self.result["best"]["recipe"],
                "search_hash": self.result["search_hash"],
                "evaluations": self.result["evaluated"],
                "invalid_candidates": self.result["invalid_candidates"],
                "reseeds": self.result["reseeds"],
            },
        )
