"""Formal AutoSelection runner: controller -> materialize -> candidate SFT -> publish.

The search loop itself is the locked ``BudgetedRecipeSearch``.  This module adds
persistent search history (resume), a controller-backed proposer and the final
immutable selection artifact.  Candidate training and development evaluation are
supplied by ``BrokerEvaluator`` (M0 reset, frozen dev split); a test double must
mark its results ``synthetic``.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..common import read_json, write_json
from ..errors import BaselineError, Codes
from ..reuse import selection_identity
from ..selection_artifact import publish_selection_artifact
from .search import BudgetedRecipeSearch


class AutoSelectionRunner:
    def __init__(
        self,
        *,
        pool,
        features,
        evaluator,
        proposer,
        k,
        seed=0,
        max_evaluations=15,
        output,
        ledger=None,
        resume=False,
        run_ranker=True,
    ):
        self.pool = pool
        self.features = features
        self.evaluator = evaluator
        self.proposer = proposer
        self.k = int(k)
        self.seed = int(seed)
        self.max_evaluations = int(max_evaluations)
        self.output = Path(output)
        self.ledger = ledger
        self.resume = bool(resume)
        self.run_ranker = bool(run_ranker)
        self.state_path = self.output / "search-state.json"

    def _load(self):
        if not self.state_path.exists():
            if self.resume:
                raise FileNotFoundError(f"resume requested but {self.state_path} is missing")
            return {"history": [], "invalid": [], "reseeds": 0, "evaluated": 0}
        payload = read_json(self.state_path)
        if payload.get("max_evaluations") != self.max_evaluations or payload.get("k") != self.k:
            raise BaselineError(Codes.INTEGRITY, "AutoSelection resume state changed k/budget", path=str(self.state_path))
        return payload

    def _save(self, search):
        payload = {
            "schema": "autoselection-state-v1",
            "k": self.k,
            "max_evaluations": self.max_evaluations,
            "evaluated": search.evaluated,
            "reseeds": search.reseeds,
            "history": search.history,
            "invalid": search.invalid,
            "cumulative_cost": search.cumulative_cost,
            "controller": self.proposer.identity() if hasattr(self.proposer, "identity") else None,
            "synthetic": any(row.get("synthetic") for row in search.history),
        }
        write_json(self.state_path, payload)

    def run(self):
        prior = self._load()
        self.output.mkdir(parents=True, exist_ok=True)
        search = BudgetedRecipeSearch(
            pool=self.pool,
            features=self.features,
            evaluator=self.evaluator,
            k=self.k,
            seed=self.seed,
            max_evaluations=self.max_evaluations,
            proposer=self.proposer,
            use_ranker=self.run_ranker,
            ledger=self.ledger,
            prior_history=prior.get("history") or (),
            prior_invalid=prior.get("invalid") or (),
            prior_reseeds=prior.get("reseeds") or 0,
            progress_hook=self._save,
        )
        result = search.run()
        best = result["best"]
        if best is None:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "AutoSelection ended without a legal exact-K candidate")
        identity = selection_identity(
            pool_sha256=self.pool.fingerprint(),
            selected_ids=best["ids"],
            quota=self.k,
            method="autoselection_k",
            algorithm="recipe_search",
            scorer=self.proposer.identity() if hasattr(self.proposer, "identity") else {"proposer": type(self.proposer).__name__},
            tokenizer_hashes=self.pool.manifest.get("tokenizer_hashes") or (),
            template_hash=self.pool.manifest.get("template_hash"),
            extra={"max_evaluations": self.max_evaluations, "mode": "autoselection_k_transfer"},
        )
        published = publish_selection_artifact(
            self.output / "selection",
            ids=best["ids"],
            identity=identity,
            method="autoselection_k",
            metadata={
                "recipe": best["recipe"],
                "score": best["score"],
                "evaluated": result["evaluated"],
                "synthetic": bool(best.get("synthetic")),
            },
        )
        from ..common import digest, write_json, write_jsonl

        write_jsonl(self.output / "selected_ids.jsonl", [{"sample_id": sample_id} for sample_id in best["ids"]])
        receipt = {
            "schema": "selection-receipt-v1",
            "method": "autoselection_k",
            "status": "completed",
            "profile": "transferred_core",
            "domain": getattr(self.pool, "domain", None),
            "model": "target_model",
            "seed": self.seed,
            "quota": self.k,
            "pool_hash": self.pool.fingerprint(),
            "pool_rows": len(self.pool),
            "scores_hash": digest({"search_hash": result["search_hash"]}),
            "selection_mode": "static_searched",
            "upstream_commit": None,
            "config_hash": None,
            "ids": list(best["ids"]),
            "selected_unique_ids": len(best["ids"]),
            "counts": {"candidate_unique_ids": len(self.pool), "selected_unique_ids": len(best["ids"])},
            "costs": {"search_cost": result["cumulative_cost"]},
            "deviations": ["autoselection.exact_k_terminal_cap", "autoselection.subset_catalog"],
            "artifacts": {"synthetic": bool(best.get("synthetic"))},
        }
        receipt["receipt_hash"] = digest(receipt)
        write_json(self.output / "selection_receipt.json", receipt)
        write_json(self.output / "identity.json", identity)
        write_json(
            self.output / "result.json",
            {
                "schema": "autoselection-result-v1",
                "best": best,
                "evaluated": result["evaluated"],
                "max_evaluations": result["max_evaluations"],
                "invalid": result["invalid_candidates"],
                "reseeds": result["reseeds"],
                "cumulative_cost": result["cumulative_cost"],
                "synthetic": bool(best.get("synthetic")),
                "selection": published,
            },
        )
        return {"search": result, "selection": published, "identity": identity}
