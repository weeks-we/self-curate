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

    def evaluate(self, *, recipe_name, ids, state, selection_hash, artifact=None):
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

    def evaluate(self, *, recipe_name, ids, state, selection_hash, artifact=None):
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
        if artifact is not None and (list(artifact.get("ids") or []) != list(ids)
                                     or artifact.get("selection_hash") != selection_hash):
            raise BaselineError(
                Codes.INTEGRITY,
                "Candidate training IDs/selection hash differ from the evaluated materialization",
                materialization=artifact.get("materialization_id"),
            )
        self.ledger.append(
            "candidate_sft",
            status="starting",
            selected_unique_ids=len(ids),
            recipe=recipe_name,
            selection_hash=selection_hash,
            materialization_id=None if artifact is None else artifact.get("materialization_id"),
            materialization_sha256=None if artifact is None else artifact.get("file_sha256"),
        )
        model_ref = None
        try:
            import inspect
            train_kwargs = {"selection_hash": selection_hash}
            if "artifact" in inspect.signature(self.train_candidate).parameters:
                train_kwargs["artifact"] = artifact
            model_ref = self.train_candidate(list(ids), **train_kwargs)
            metrics = self.evaluate_dev(model_ref)
            score = metrics.get(self.dev_metric)
            if score is None:
                raise BaselineError(Codes.INVALID_SCORE, "Development evaluator returned no score", metric=self.dev_metric)
            train_cost = metrics.get("train_cost_gpu_hours")
            if train_cost is None:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Candidate training cost is missing; refusing zero")
            eval_cost = metrics.get("eval_cost_gpu_hours")
            if eval_cost is None:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Candidate evaluation cost is missing; refusing zero")
            self.ledger.append(
                "candidate_sft",
                status="completed",
                selected_unique_ids=len(ids),
                recipe=recipe_name,
                selection_hash=selection_hash,
                materialization_id=None if artifact is None else artifact.get("materialization_id"),
                materialization_sha256=None if artifact is None else artifact.get("file_sha256"),
                gpu_hours=float(train_cost) + float(eval_cost),
                cost_basis={
                    "train": metrics.get("train_cost_basis", "candidate_checkpoint_training-cost"),
                    "eval": metrics.get("eval_cost_basis", "unknown"),
                },
            )
            return {
                "score": float(score),
                "task_scores": metrics,
                "train_cost_gpu_hours": float(train_cost),
                "eval_cost_gpu_hours": float(eval_cost),
                "synthetic": False,
                "extra": {
                    "model": model_ref.get("identity") if isinstance(model_ref, dict) else None,
                    **({"materialization": artifact} if artifact is not None else {}),
                },
            }
        except BaseException as exc:
            gpu_hours = None
            if isinstance(model_ref, dict):
                value = (model_ref.get("training_cost") or {}).get("gpu_hours")
                gpu_hours = None if value is None else float(value)
            self.ledger.append(
                "candidate_sft",
                status="failed",
                selected_unique_ids=len(ids),
                recipe=recipe_name,
                selection_hash=selection_hash,
                materialization_id=None if artifact is None else artifact.get("materialization_id"),
                gpu_hours=gpu_hours,
                error=getattr(exc, "code", type(exc).__name__),
            )
            raise
