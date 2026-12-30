"""Budgeted recipe search, mirroring ``search/budgeted_search.py``.

Cold start evaluates an empty recipe and a MinHash-dedup recipe.  The loop then
proposes a recipe from the current incumbent, materializes it, applies the
exact-K quota adapter, ranks candidates (GP/UCB) and spends one full evaluation
on the chosen one.  Utility updates the incumbent; stagnation triggers a reseed.

Differences from upstream are explicit: the controller can be an LLM, a local
edit sampler or pure random; the encoder/state vector is this project's, not the
paper's 18-D vector; evaluation always resets to M0 through the broker.
"""

from __future__ import annotations

import copy
import math

from ..common import digest
from ..errors import BaselineError, Codes
from .operators import execute
from .quota_adapter import apply_quota
from .recipe import (
    ENABLED,
    OPERATOR_CATALOG,
    Recipe,
    RecipeStep,
    defaults,
    encode_recipe,
    validate_recipe,
)
from .surrogate import GPRegressor


class LocalEditProposer:
    """Seed + insert/delete/swap/tune edits, the upstream local-edit move set."""

    def __init__(self, *, seed=0, max_steps=4):
        import numpy as np

        self.rng = np.random.Generator(np.random.PCG64(int(seed)))
        self.max_steps = max_steps
        self.counter = 0

    def propose(self, state, history, ctx=None, *, incumbent=None):
        base = copy.deepcopy(incumbent) if incumbent is not None else Recipe(recipe_name="seed")
        steps = list(base.steps)
        move = self.rng.choice(["insert", "delete", "tune", "swap"])
        if move == "insert" or not steps:
            if len(steps) < self.max_steps:
                operator = str(self.rng.choice(ENABLED))
                steps.insert(int(self.rng.integers(0, len(steps) + 1)), RecipeStep(operator=operator, params=_random_params(self.rng, operator)))
        elif move == "delete":
            if len(steps) > 1:
                steps.pop(int(self.rng.integers(0, len(steps))))
        elif move == "tune":
            index = int(self.rng.integers(0, len(steps)))
            operator = steps[index].operator
            steps[index] = RecipeStep(operator=operator, params=_random_params(self.rng, operator))
        else:
            if len(steps) > 1:
                a, b = self.rng.choice(len(steps), size=2, replace=False)
                steps[int(a)], steps[int(b)] = steps[int(b)], steps[int(a)]
        self.counter += 1
        return Recipe(recipe_name=f"edit-{self.counter:03d}", steps=tuple(steps))


class RandomProposer:
    """Random legal recipe from the same catalog and ranges.  Used by the control."""

    def __init__(self, *, seed=0, max_steps=4):
        import numpy as np

        self.rng = np.random.Generator(np.random.PCG64(int(seed)))
        self.max_steps = max_steps
        self.counter = 0

    def propose(self, state, history, ctx=None, *, incumbent=None):
        count = int(self.rng.integers(1, self.max_steps + 1))
        steps = []
        for _ in range(count):
            operator = str(self.rng.choice(ENABLED))
            steps.append(RecipeStep(operator=operator, params=_random_params(self.rng, operator, respect_order=steps)))
        self.counter += 1
        return Recipe(recipe_name=f"random-{self.counter:03d}", steps=tuple(steps))


def _random_params(rng, operator, respect_order=None):
    spec = OPERATOR_CATALOG["operators"][operator]
    params = {}
    for name, param in spec["params"].items():
        if name == "source_recipe":
            continue
        kind = param["type"]
        if kind == "bool":
            params[name] = bool(rng.integers(0, 2))
        elif kind == "int":
            low, high = param.get("range") or (1, 10)
            if param.get("default") is None and low > 10:
                continue
            params[name] = int(rng.integers(low, high + 1))
        elif kind == "float":
            low, high = param.get("range") or (0.0, 1.0)
            params[name] = float(low + (high - low) * rng.random())
        elif kind == "str":
            choices = param.get("choices") or []
            executable = param.get("executable")
            if executable:
                choices = executable
            if choices:
                params[name] = str(rng.choice(choices))
    return params


class BudgetedRecipeSearch:
    def __init__(
        self,
        *,
        pool,
        features,
        evaluator,
        k,
        seed=0,
        max_evaluations=15,
        proposer=None,
        use_ranker=True,
        utility_cost_weight=0.0,
        ledger=None,
        ranker_beta=1.0,
        ranker_samples=3,
        reseed_after=3,
        prior_history=(),
        prior_invalid=(),
        prior_reseeds=0,
        prior_policy_failures=(),
        prior_search_stop=None,
        progress_hook=None,
    ):
        if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "max_evaluations must be a positive integer")
        self.pool = pool
        self.features = features
        self.evaluator = evaluator
        self.k = k
        self.seed = int(seed)
        self.max_evaluations = max_evaluations
        self.proposer = proposer or LocalEditProposer(seed=seed)
        self.use_ranker = use_ranker
        self.utility_cost_weight = float(utility_cost_weight)
        self.ledger = ledger
        self.ranker_beta = float(ranker_beta)
        self.ranker_samples = int(ranker_samples)
        self.reseed_after = int(reseed_after)
        self.history = list(prior_history)
        self.invalid = list(prior_invalid)
        self.policy_failures = list(prior_policy_failures)
        self.search_stop = prior_search_stop
        self.evaluated = len(self.history)
        self.reseeds = int(prior_reseeds)
        self.cumulative_cost = sum(float(row.get("cost") or 0) for row in self.history)
        self.progress_hook = progress_hook
        self._registry = {}
        for row in self.history:
            self._registry[row["recipe"]["recipe_name"]] = {
                "ids": list(row["ids"]),
                "recipe_hash": row["recipe_hash"],
            }

    # -- materialize ----------------------------------------------------
    def materialize(self, recipe):
        validate_recipe(recipe, registry_hashes=set(self._registry))
        result = execute(recipe, self.pool, self.features, union_lookup={k: v["ids"] for k, v in self._registry.items()})
        quota = apply_quota(result["ids"], self.k, self.pool.ids, seed=self.seed, recipe_name=recipe.recipe_name)
        return {
            **result,
            "quota": quota,
            "ids": quota["ids"],
            "candidate_hash": quota["candidate_hash"],
            "selection_hash": quota["selection_hash"],
        }

    # -- evaluate -------------------------------------------------------
    def _evaluate(self, recipe, materialized):
        if self.evaluated >= self.max_evaluations:
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "Evaluation budget is exhausted")
        result = self.evaluator.evaluate(
            recipe_name=recipe.recipe_name,
            ids=materialized["ids"],
            state=materialized["state"],
            selection_hash=materialized["selection_hash"],
        )
        cost = float(result.get("train_cost_gpu_hours", 0.0)) + float(result.get("eval_cost_gpu_hours", 0.0))
        self.cumulative_cost += cost
        utility = float(result["score"]) - self.utility_cost_weight * self.cumulative_cost
        entry = {
            "recipe": recipe.to_dict(),
            "recipe_hash": recipe.hash(),
            "encoding": encode_recipe(recipe),
            "ids": list(materialized["ids"]),
            "selection_hash": materialized["selection_hash"],
            "state": materialized["state"],
            "state_vector": materialized["state_vector"],
            "score": float(result["score"]),
            "utility": utility,
            "cost": cost,
            "synthetic": bool(result.get("synthetic", False)),
            "trace": materialized["trace"],
            "evaluation_completed": True,
            "evaluation_index": self.evaluated + 1,
        }
        self.evaluated += 1
        self._registry[recipe.recipe_name] = {"ids": list(materialized["ids"]), "recipe_hash": recipe.hash()}
        self.history.append(entry)
        if self.ledger is not None:
            self.ledger.append(
                "recipe_search",
                candidate_unique_ids=len(materialized["ids"]),
                selected_unique_ids=len(materialized["ids"]),
                gpu_hours=cost,
                recipe=recipe.recipe_name,
                score=float(result["score"]),
                post_evaluation=self.evaluated,
            )
        if self.progress_hook is not None:
            self.progress_hook(self)
        return entry

    def _record_invalid(self, recipe, reason, code):
        self.invalid.append(
            {
                "recipe": recipe.to_dict(),
                "recipe_hash": recipe.hash(),
                "reason": reason,
                "code": code,
                "counts_against_evaluations": False,
            }
        )
        if self.progress_hook is not None:
            self.progress_hook(self)

    def _record_policy_failure(self, exc, *, stage):
        """Save a local policy failure and stop remaining search boundedly."""
        self.policy_failures.append({
            "stage": stage,
            "code": getattr(exc, "code", type(exc).__name__),
            "reason": str(exc)[:1000],
            "counts_against_evaluations": False,
            "evaluated_at_stop": self.evaluated,
        })
        self.search_stop = {
            "schema": "autoselection-search-stop-v1",
            "reason": "local_policy_failure",
            "stage": stage,
            "code": getattr(exc, "code", type(exc).__name__),
            "detail": str(exc)[:1000],
            "evaluated": self.evaluated,
            "max_evaluations": self.max_evaluations,
            "best_recipe": self._best()["recipe"]["recipe_name"] if self._best() else None,
            "policy_failures": len(self.policy_failures),
            "not_retried_automatically": True,
        }
        if self.progress_hook is not None:
            self.progress_hook(self)

    # -- ranking --------------------------------------------------------
    def _rank(self, candidates):
        completed = [entry for entry in self.history if entry["evaluation_completed"]]
        if not self.use_ranker or len(completed) < 2 or len(candidates) <= 1:
            return candidates[0]
        X = [entry["encoding"] for entry in completed]
        y = [entry["utility"] for entry in completed]
        model = GPRegressor().fit(X, y)
        scored = []
        for recipe, materialized in candidates:
            ucb = float(model.ucb([encode_recipe(recipe)], beta=self.ranker_beta)[0])
            scored.append((ucb, recipe.recipe_name, recipe, materialized))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return scored[0][2], scored[0][3]

    # -- main loop ------------------------------------------------------
    def run(self):
        seeds = [
            Recipe(recipe_name="seed_baseline"),
            Recipe(
                recipe_name="seed_clean_dedup",
                steps=(RecipeStep(operator="semantic_dedup", params={"strategy": "minhash", "jaccard_threshold": 0.85}),),
            ),
        ]
        for recipe in seeds:
            if self.evaluated >= self.max_evaluations:
                break
            if self.evaluated and any(row["recipe"]["recipe_name"] == recipe.recipe_name for row in self.history):
                continue
            try:
                self._evaluate(recipe, self.materialize(recipe))
            except BaselineError as exc:
                if exc.code == Codes.INFEASIBLE_QUOTA:
                    self._record_invalid(recipe, exc.message, exc.code)
                else:
                    raise
        best = self._best()
        stagnation = 0
        proposals = 0
        max_proposals = 10 * self.max_evaluations + 10
        while self.evaluated < self.max_evaluations:
            if self.search_stop is not None:
                break
            if proposals > max_proposals:
                raise BaselineError(
                    Codes.BUDGET_EXHAUSTED,
                    "Too many invalid proposals without spending the evaluation budget",
                    proposals=proposals,
                    invalid=len(self.invalid),
                )
            candidates = []
            for _ in range(max(1, self.ranker_samples)):
                try:
                    recipe = self.proposer.propose(
                        {"best": best["recipe"] if best else None, "evaluated": self.evaluated},
                        self.history,
                        incumbent=Recipe.from_dict(best["recipe"]) if best else None,
                    )
                except Exception as exc:
                    from .llm_budget import PolicyResponseError

                    if isinstance(exc, PolicyResponseError):
                        self._record_policy_failure(exc, stage="propose")
                        break
                    raise
                proposals += 1
                try:
                    candidates.append((recipe, self.materialize(recipe)))
                except BaselineError as exc:
                    if exc.code in (Codes.INFEASIBLE_QUOTA, Codes.INVALID_RECIPE, Codes.BLOCKED_RESOURCE):
                        self._record_invalid(recipe, exc.message, exc.code)
                        if exc.code == Codes.BLOCKED_RESOURCE:
                            raise
                        continue
                    raise
            if self.search_stop is not None:
                break
            if not candidates:
                # stagnation reseed: random legal recipe rather than an endless edit loop
                self.reseeds += 1
                random_proposer = RandomProposer(seed=self.seed + 1000 + self.reseeds)
                recipe = random_proposer.propose({}, self.history)
                try:
                    candidates = [(recipe, self.materialize(recipe))]
                except BaselineError as exc:
                    self._record_invalid(recipe, exc.message, exc.code)
                    continue
            chosen = self._rank(candidates)
            recipe, materialized = chosen
            entry = self._evaluate(recipe, materialized)
            if best is None or entry["utility"] > best["utility"]:
                best = entry
                stagnation = 0
            else:
                stagnation += 1
                if stagnation >= self.reseed_after:
                    self.reseeds += 1
                    stagnation = 0
        return {
            "best": best,
            "history": self.history,
            "invalid": self.invalid,
            "evaluated": self.evaluated,
            "max_evaluations": self.max_evaluations,
            "invalid_candidates": len(self.invalid),
            "policy_failures": self.policy_failures,
            "search_stop": self.search_stop,
            "cumulative_cost": self.cumulative_cost,
            "reseeds": self.reseeds,
            "search_hash": digest(
                {
                    "best": best["selection_hash"] if best else None,
                    "history": [(h["recipe_hash"], h["utility"]) for h in self.history],
                    "invalid": [(i["recipe_hash"], i["code"]) for i in self.invalid],
                    "search_stop": self.search_stop,
                }
            ),
        }

    def _best(self):
        completed = [entry for entry in self.history if entry["evaluation_completed"]]
        if not completed:
            return None
        return max(completed, key=lambda entry: (entry["utility"], entry["recipe_hash"]))
