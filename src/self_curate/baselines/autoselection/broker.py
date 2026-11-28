"""Public candidate-SFT / development-evaluation broker for AutoSelection.

Each candidate starts from the exact M0 checkpoint: ``backend.train`` receives a
fresh output directory and no candidate checkpoint, so candidates are never
chained.  The frozen development evaluator is injected; it must not read the
final benchmark.
"""

from __future__ import annotations

from pathlib import Path

from ..common import sha256_file, write_jsonl
from ..errors import BaselineError, Codes
from .evaluator_bridge import BrokerEvaluator


class OrdinaryCandidateBroker:
    def __init__(self, *, backend, config, records, dev_evaluator, output, ledger, initial_hash):
        self.backend = backend
        self.config = config
        self.records = {row["id"]: row for row in records}
        self.dev_evaluator = dev_evaluator
        self.output = Path(output)
        self.ledger = ledger
        self.initial_hash = initial_hash
        self.calls = 0
        self.last_train_cost = 0.0

    def verify_initial(self):
        initial = self.backend.initial(self.config)
        return initial.get("identity")

    def _write_candidate(self, ids, index):
        missing = [sample_id for sample_id in ids if sample_id not in self.records]
        if missing:
            raise BaselineError(Codes.INTEGRITY, "Candidate ID is missing from the pool index", ids=missing[:5])
        folder = self.output / f"candidate-{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        data = folder / "selected.jsonl"
        write_jsonl(data, [self.records[sample_id] for sample_id in ids])
        return folder, data

    def train_candidate(self, ids):
        self.calls += 1
        folder, data = self._write_candidate(ids, self.calls)
        job = {
            "job_id": f"autoselection-candidate-{self.calls}",
            "model": self.config["model"],
            "domain": (self.config.get("domains") or ["coding"])[0],
            "method": "autoselection_k",
            "seed": self.config["seed"],
            "ids": list(ids),
            "count": len(ids),
            "data": str(data.resolve()),
            "data_sha256": sha256_file(data),
            "preview": False,
            "tokenized": True,
            "pool_max_length": self.config["training"].get("max_length"),
            "benchmarks": [],
            "supervised_tokens": sum(int(self.records[i].get("supervised_tokens") or self.records[i].get("answer_tokens") or 0) for i in ids),
            "learning_rate": self.config["training"].get("learning_rate"),
            "epochs": self.config["training"]["epochs"],
        }
        trained = self.backend.train(job, self.config, folder, resume=False)
        checkpoints = trained.get("epoch_checkpoints") or []
        if not checkpoints:
            raise BaselineError(Codes.INTEGRITY, "Candidate SFT returned no checkpoint")
        model = checkpoints[-1].get("model") or {}
        from ..common import read_json
        cost_path = Path(model.get("adapter") or model.get("base_path") or "") / "training-cost.json"
        if cost_path.exists():
            self.last_train_cost = float(read_json(cost_path).get("gpu_hours") or 0.0)
        model_ref = model.get("identity") or checkpoints[-1].get("path")
        if not model_ref:
            raise BaselineError(Codes.INTEGRITY, "Candidate SFT checkpoint lacks identity")
        trained_model = dict(model)
        trained_model.setdefault("identity", str(model_ref))
        trained_model.setdefault("adapter", trained_model.get("adapter") or str(model_ref))
        return trained_model

    def evaluate_dev(self, model_ref):
        metrics = self.dev_evaluator(model_ref)
        if isinstance(metrics, dict):
            metrics.setdefault("train_cost_gpu_hours", self.last_train_cost)
        if not isinstance(metrics, dict) or "selection_dev" not in metrics:
            raise BaselineError(Codes.INVALID_SCORE, "Development evaluator must return selection_dev")
        return metrics


def build_evaluator(*, config, pool, ledger, backend, dev_evaluator, output, initial_hash):
    records = []
    for line in (Path(pool.root) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            import json

            records.append(json.loads(line))
    broker = OrdinaryCandidateBroker(
        backend=backend,
        config=config,
        records=records,
        dev_evaluator=dev_evaluator,
        output=Path(output) / "candidates",
        ledger=ledger,
        initial_hash=initial_hash,
    )
    return BrokerEvaluator(
        config=config,
        ledger=ledger,
        train_candidate=broker.train_candidate,
        evaluate_dev=broker.evaluate_dev,
        verify_initial=broker.verify_initial,
        expected_initial_hash=initial_hash,
    )
