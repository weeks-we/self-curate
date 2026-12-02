"""Public candidate-SFT / development-evaluation broker for AutoSelection.

Each candidate starts from the exact M0 checkpoint: ``backend.train`` receives a
fresh output directory and no candidate checkpoint, so candidates are never
chained.  The frozen development evaluator is injected; it must not read the
final benchmark.
"""

from __future__ import annotations

from pathlib import Path

from ..common import digest, read_json, sha256_file, write_jsonl
from ..errors import BaselineError, Codes
from .evaluator_bridge import BrokerEvaluator


class OrdinaryCandidateBroker:
    def __init__(self, *, backend, config, records, dev_evaluator, output, ledger, initial_hash, resume=False):
        self.backend = backend
        self.config = config
        self.records = {row["id"]: row for row in records}
        self.dev_evaluator = dev_evaluator
        self.output = Path(output)
        self.ledger = ledger
        self.initial_hash = initial_hash
        self.resume = bool(resume)
        self.calls = 0
        self.last_train_cost = None

    def verify_initial(self):
        initial = self.backend.initial(self.config)
        return initial.get("identity")

    def _write_candidate(self, ids, index):
        missing = [sample_id for sample_id in ids if sample_id not in self.records]
        if missing:
            raise BaselineError(Codes.INTEGRITY, "Candidate ID is missing from the pool index", ids=missing[:5])
        folder = self.output / f"candidate-{index}"
        folder.mkdir(parents=True, exist_ok=True)
        data = folder / "selected.jsonl"
        write_jsonl(data, [self.records[sample_id] for sample_id in ids])
        return folder, data

    def train_candidate(self, ids, *, selection_hash=None, artifact=None):
        ids = list(ids)
        if artifact is not None:
            if list(artifact.get("ids") or []) != ids:
                raise BaselineError(Codes.INTEGRITY, "Candidate training IDs differ from the evaluated materialization")
            if artifact.get("selection_hash") != selection_hash:
                raise BaselineError(Codes.INTEGRITY, "Candidate training selection hash differs from the evaluated materialization")
        self.calls += 1
        key = digest({"ids": ids, "initial": self.initial_hash, "selection_hash": selection_hash,
                      "materialization_id": None if artifact is None else artifact.get("materialization_id"),
                      "materialization_sha256": None if artifact is None else artifact.get("file_sha256")})[:20]
        folder, data = self._write_candidate(ids, key)
        job = {
            "job_id": f"autoselection-candidate-{key}",
            "model": self.config["model"],
            "domain": (self.config.get("domains") or ["coding"])[0],
            "method": "autoselection_k",
            "seed": self.config["seed"],
            "ids": ids,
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
            "materialization_id": None if artifact is None else artifact.get("materialization_id"),
            "materialization_path": None if artifact is None else artifact.get("path"),
            "materialization_sha256": None if artifact is None else artifact.get("file_sha256"),
            "selection_hash": selection_hash,
        }
        request = folder / "candidate-job.json"
        identity = {"ids": ids, "selection_hash": selection_hash, "job": job,
                    "materialization_id": None if artifact is None else artifact.get("materialization_id"),
                    "materialization_sha256": None if artifact is None else artifact.get("file_sha256")}
        if request.exists():
            if read_json(request) != identity:
                raise BaselineError(Codes.STALE_CACHE, "Candidate training inputs changed on resume", candidate=key)
            if not self.resume:
                raise BaselineError(Codes.INTEGRITY, "Candidate directory already exists; request explicit resume", candidate=key)
        else:
            from ..common import write_json
            write_json(request, identity)
        trained = self.backend.train(job, self.config, folder, resume=bool(self.resume and request.exists()))
        checkpoints = trained.get("epoch_checkpoints") or []
        if not checkpoints:
            raise BaselineError(Codes.INTEGRITY, "Candidate SFT returned no checkpoint")
        model = checkpoints[-1].get("model") or {}
        model_path = model.get("adapter") or model.get("base_path")
        cost_path = Path(model_path or "") / "training-cost.json"
        if not cost_path.is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Candidate SFT lacks a training-cost receipt; refusing to record zero", candidate=key)
        payload = read_json(cost_path)
        if payload.get("gpu_hours") is None:
            raise BaselineError(Codes.INVALID_SCORE, "Candidate training cost has no gpu_hours", candidate=key)
        self.last_train_cost = float(payload["gpu_hours"])
        model_ref = model.get("identity") or checkpoints[-1].get("path")
        if not model_ref:
            raise BaselineError(Codes.INTEGRITY, "Candidate SFT checkpoint lacks identity")
        trained_model = dict(model)
        trained_model.setdefault("identity", str(model_ref))
        # Full-SFT stages have adapter=None; identity is never a loadable adapter path.
        trained_model.setdefault("adapter", None)
        trained_model["training_cost"] = payload
        trained_model["candidate_key"] = key
        return trained_model

    def evaluate_dev(self, model_ref):
        metrics = self.dev_evaluator(model_ref)
        if isinstance(metrics, dict):
            metrics.setdefault("train_cost_gpu_hours", self.last_train_cost)
        if not isinstance(metrics, dict) or "selection_dev" not in metrics:
            raise BaselineError(Codes.INVALID_SCORE, "Development evaluator must return selection_dev")
        return metrics


def build_evaluator(*, config, pool, ledger, backend, dev_evaluator, output, initial_hash, resume=False, ordinary_config=None):
    records = []
    for line in (Path(pool.root) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            import json

            records.append(json.loads(line))
    broker = OrdinaryCandidateBroker(
        backend=backend,
        config=ordinary_config if ordinary_config is not None else config,
        records=records,
        dev_evaluator=dev_evaluator,
        output=Path(output) / "candidates",
        ledger=ledger,
        initial_hash=initial_hash,
        resume=resume,
    )
    return BrokerEvaluator(
        config=config,
        ledger=ledger,
        train_candidate=broker.train_candidate,
        evaluate_dev=broker.evaluate_dev,
        verify_initial=broker.verify_initial,
        expected_initial_hash=initial_hash,
    )
