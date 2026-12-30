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

from ..common import digest, read_json, write_json
from ..errors import BaselineError, Codes
from ..reuse import pool_tokenization_identity, selection_identity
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
        model=None,
        domain=None,
        profile="transferred_core",
        config_hash=None,
        upstream_commit=None,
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
        self.model = model or "target_model"
        self.domain = domain or getattr(pool, "domain", None)
        self.profile = profile or "transferred_core"
        self.config_hash = config_hash
        self.upstream_commit = upstream_commit
        self.state_path = self.output / "search-state.json"

    def _load(self):
        if not self.state_path.exists():
            if self.resume:
                raise FileNotFoundError(f"resume requested but {self.state_path} is missing")
            return {"history": [], "invalid": [], "reseeds": 0, "evaluated": 0}
        payload = read_json(self.state_path)
        if payload.get("max_evaluations") != self.max_evaluations or payload.get("k") != self.k:
            raise BaselineError(Codes.INTEGRITY, "AutoSelection resume state changed k/budget", path=str(self.state_path))
        current_identity = self.proposer.identity() if hasattr(self.proposer, "identity") else None
        if payload.get("controller") != current_identity:
            raise BaselineError(Codes.INTEGRITY, "AutoSelection resume state changed controller identity",
                                path=str(self.state_path))
        if payload.get("seed") not in (None, self.seed) or payload.get("model") not in (None, self.model):
            raise BaselineError(Codes.INTEGRITY, "AutoSelection resume state changed seed/model",
                                path=str(self.state_path))
        return payload

    def _save(self, search):
        payload = {
            "schema": "autoselection-state-v1",
            "k": self.k,
            "seed": self.seed,
            "model": self.model,
            "domain": self.domain,
            "max_evaluations": self.max_evaluations,
            "evaluated": search.evaluated,
            "reseeds": search.reseeds,
            "history": search.history,
            "invalid": search.invalid,
            "policy_failures": getattr(search, "policy_failures", []),
            "search_stop": getattr(search, "search_stop", None),
            "cumulative_cost": search.cumulative_cost,
            "controller": self.proposer.identity() if hasattr(self.proposer, "identity") else None,
            "synthetic": any(row.get("synthetic") for row in search.history),
        }
        write_json(self.state_path, payload)

    def run(self):
        prior = self._load()
        self.output.mkdir(parents=True, exist_ok=True)
        if prior.get("search_stop") and self.resume:
            # A saved local-policy stop is terminal for this output directory;
            # reusing its already evaluated history avoids silent retries or
            # resetting the evaluation budget.  A fresh output may be started.
            prior_history = prior.get("history") or []
            if not prior_history:
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "Saved search stop has no evaluated historical candidate",
                                    stop=prior.get("search_stop"))
            best = max(prior_history,
                       key=lambda entry: (entry.get("utility", entry.get("score", 0.0)),
                                          entry.get("recipe_hash", "")))
            result = {
                "best": best,
                "history": prior_history,
                "invalid": prior.get("invalid") or [],
                "evaluated": prior.get("evaluated", len(prior_history)),
                "max_evaluations": self.max_evaluations,
                "invalid_candidates": len(prior.get("invalid") or []),
                "policy_failures": prior.get("policy_failures") or [],
                "search_stop": prior.get("search_stop"),
                "cumulative_cost": prior.get("cumulative_cost", 0.0),
                "reseeds": prior.get("reseeds", 0),
                "search_hash": read_json(self.output / "result.json").get("search_hash")
                if (self.output / "result.json").is_file() else None,
            }
            if result["search_hash"] is None:
                result["search_hash"] = digest({"reused_stop": prior.get("search_stop"),
                                                "best": best.get("selection_hash")})
        else:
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
                prior_policy_failures=prior.get("policy_failures") or (),
                prior_search_stop=prior.get("search_stop"),
                prior_reseeds=prior.get("reseeds") or 0,
                progress_hook=self._save,
            )
            result = search.run()
            best = result["best"]
        if best is None:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "AutoSelection ended without a legal exact-K candidate")
        tokenizer_hashes, template_hash = pool_tokenization_identity(self.pool)
        features = self.features if isinstance(self.features, dict) else {}
        features_identity = features.get("features_id") if isinstance(features.get("features_id"), str) else None
        identity = selection_identity(
            pool_sha256=self.pool.fingerprint(),
            selected_ids=best["ids"],
            quota=self.k,
            method="autoselection_k",
            algorithm="recipe_search",
            scorer=self.proposer.identity() if hasattr(self.proposer, "identity") else {"proposer": type(self.proposer).__name__},
            tokenizer_hashes=tokenizer_hashes,
            template_hash=template_hash,
            extra={
                "max_evaluations": self.max_evaluations,
                "mode": "autoselection_k_transfer",
                "seed": self.seed,
                "k": self.k,
                "run_ranker": self.run_ranker,
                "features_identity": features_identity,
                "features_sha256": features_identity or digest(self.features),
            },
        )
        synthetic = bool(best.get("synthetic"))
        published = publish_selection_artifact(
            self.output / "selection",
            ids=best["ids"],
            identity=identity,
            method="autoselection_k",
            metadata={
                "recipe": best["recipe"],
                "score": best["score"],
                "evaluated": result["evaluated"],
                "synthetic": synthetic,
                "search_stop": result.get("search_stop"),
            },
        )
        from ..common import write_json, write_jsonl

        write_jsonl(self.output / "selected_ids.jsonl", [{"sample_id": sample_id} for sample_id in best["ids"]])
        receipt = {
            "schema": "baseline-selection-v1",
            "method": "autoselection_k",
            "status": "completed",
            "profile": self.profile,
            "domain": self.domain,
            "model": self.model,
            "seed": self.seed,
            "quota": self.k,
            "pool_hash": self.pool.fingerprint(),
            "pool_rows": len(self.pool),
            "scores_hash": digest({"search_hash": result["search_hash"]}),
            "selection_mode": "static_searched",
            "upstream_commit": self.upstream_commit,
            "config_hash": self.config_hash,
            "ids": list(best["ids"]),
            "selected_unique_ids": len(best["ids"]),
            "counts": {"candidate_unique_ids": len(self.pool), "selected_unique_ids": len(best["ids"])},
            "costs": {"search_cost": result["cumulative_cost"]},
            "deviations": ["autoselection.exact_k_terminal_cap", "autoselection.subset_catalog"],
            "artifacts": {"synthetic": synthetic},
            "synthetic": synthetic,
        }
        if result.get("search_stop"):
            receipt["deviations"].append("autoselection.local_policy_stop_preserved_historical_best")
        receipt["receipt_hash"] = digest(receipt)
        write_json(self.output / "selection_receipt.json", receipt)
        write_json(self.output / "identity.json", identity)
        write_json(
            self.output / "result.json",
            {
                "schema": "autoselection-result-v1",
                "best": best,
                "search_hash": result["search_hash"],
                "evaluated": result["evaluated"],
                "max_evaluations": result["max_evaluations"],
                "invalid": result["invalid_candidates"],
                "policy_failures": result.get("policy_failures", []),
                "search_stop": result.get("search_stop"),
                "reseeds": result["reseeds"],
                "cumulative_cost": result["cumulative_cost"],
                "synthetic": synthetic,
                "selection": published,
            },
        )
        return {"search": result, "selection": published, "identity": identity,
                "search_stop": result.get("search_stop")}
