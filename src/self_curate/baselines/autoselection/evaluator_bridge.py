"""Evaluation bridges: a synthetic mock and a strict M0-reset broker.

The mock is for pipeline smoke only and says so in every returned row.  The
broker is the only path to a real candidate SFT: it verifies the initial
checkpoint hash, charges the ledger before training, and refuses to run when the
config is not approved.
"""

from __future__ import annotations

import hashlib

from ..errors import BaselineError, Codes


class MockEvaluator:
    synthetic = True

    def __init__(self, *, seed=0, hidden_bonus=0.0):
        self.seed = int(seed)
        self.hidden_bonus = float(hidden_bonus)
        self.calls = []

    def evaluate(self, *, recipe_name, ids, state, selection_hash):
        payload = f"{self.seed}|{selection_hash}|{'|'.join(sorted(ids))}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
        # A deterministic "dev score" in [0.05, 0.5] plus a weak size effect.
        score = 0.05 + 0.45 * value + self.hidden_bonus * float(state.get("output_ratio", 0.0))
        self.calls.append({"recipe": recipe_name, "selection_hash": selection_hash, "ids": len(ids)})
        return {
            "score": score,
            "task_scores": {"selection_dev": score},
            "train_cost_gpu_hours": 0.0,
            "eval_cost_gpu_hours": 0.0,
            "synthetic": True,
            "extra": {"source": "MockEvaluator; not an experiment result"},
        }


class BrokerEvaluator:
    """Wrap a real candidate-SFT + selection_dev evaluator.

    ``train_candidate(ids)`` must train from M0 with a fresh adapter/optimizer and
    return a model reference.  ``evaluate_dev(model_ref)`` must run the frozen
    selection_dev evaluator and return ``{"selection_dev": score, ...}``.
    """

    synthetic = False

    def __init__(
        self,
        *,
        config,
        ledger,
        train_candidate,
        evaluate_dev,
        verify_initial,
        expected_initial_hash,
        dev_metric="selection_dev",
    ):
        for name, value in (
            ("train_candidate", train_candidate),
            ("evaluate_dev", evaluate_dev),
            ("verify_initial", verify_initial),
        ):
            if not callable(value):
                raise BaselineError(Codes.INVALID_CONFIG, "BrokerEvaluator needs callables", field=name)
        self.config = config
        self.ledger = ledger
        self.train_candidate = train_candidate
        self.evaluate_dev = evaluate_dev
        self.verify_initial = verify_initial
        self.expected_initial_hash = expected_initial_hash
        self.dev_metric = dev_metric

    def evaluate(self, *, recipe_name, ids, state, selection_hash):
        from ..config import production_gate

        production_gate(self.config, method="autoselection_k", action="candidate_sft")
        actual = self.verify_initial()
        if actual != self.expected_initial_hash:
            raise BaselineError(
                Codes.INTEGRITY,
                "Candidate training would start from a different checkpoint than M0",
                expected=self.expected_initial_hash,
                actual=actual,
            )
        tokens = sum(int(state.get("output_rows", 0)) for _ in (0,))
        self.ledger.append(
            "candidate_sft",
            status="starting",
            selected_unique_ids=len(ids),
            recipe=recipe_name,
            selection_hash=selection_hash,
        )
        model_ref = self.train_candidate(list(ids))
        metrics = self.evaluate_dev(model_ref)
        score = metrics.get(self.dev_metric)
        if score is None:
            raise BaselineError(Codes.INVALID_SCORE, "Development evaluator returned no score", metric=self.dev_metric)
        self.ledger.append(
            "candidate_sft",
            status="completed",
            selected_unique_ids=len(ids),
            recipe=recipe_name,
            selection_hash=selection_hash,
        )
        return {
            "score": float(score),
            "task_scores": metrics,
            "train_cost_gpu_hours": float(metrics.get("train_cost_gpu_hours", 0.0)),
            "eval_cost_gpu_hours": float(metrics.get("eval_cost_gpu_hours", 0.0)),
            "synthetic": False,
            "extra": {"model": model_ref if isinstance(model_ref, str) else None},
        }
