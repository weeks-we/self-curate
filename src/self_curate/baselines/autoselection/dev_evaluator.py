"""Frozen development evaluator for AutoSelection candidates.

Runs the project's ordinary backend on one pre-registered dev benchmark.  The
returned metric is ``selection_dev``; no final benchmark is accepted.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..common import read_json, digest
from ..errors import BaselineError, Codes

METRIC_KEYS = ("score", "accuracy", "pass@1", "pass_at_1", "selection_dev")


def task_identity(path):
    """Derive IDs/question hashes/sources from a real task JSONL file."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ids, hashes, sources = set(), set(), set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id"):
            ids.add(str(row["id"]))
        prompt = row.get("prompt")
        if prompt is None and row.get("messages"):
            prompt = row["messages"][0].get("content")
        if prompt is not None:
            normalized = re.sub(r"\s+", " ", str(prompt)).strip().lower()
            hashes.add(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
        source = row.get("source")
        if isinstance(source, dict):
            source = source.get("source_id") or source.get("repo")
        if source:
            sources.add(str(source))
    return {"file_sha256": digest, "task_ids": ids, "question_hashes": hashes, "sources": sources}


class FrozenDevEvaluator:
    def __init__(self, *, backend, config, dev_job, benchmark, output, metric_key=None):
        evaluation = config.get("evaluation") or {}
        final_names = set(evaluation.get("final_benchmarks") or ())
        final_identities = set((evaluation.get("benchmark_identities") or {}).values())
        dev_identity = dev_job.get("benchmark_sha256") or dev_job.get("tasks_sha256")
        for file in dev_job.get("task_file"), evaluation.get("dev_task_file"):
            if file:
                actual = task_identity(file)
                declared_hash = dev_job.get("tasks_sha256")
                if declared_hash and declared_hash != actual["file_sha256"]:
                    raise BaselineError(Codes.STALE_CACHE, "Declared dev task hash differs from the task file")
                dev_identity = actual["file_sha256"]
                dev_job = {**dev_job}
                for name in ("task_ids", "question_hashes", "sources"):
                    declared = set(dev_job.get(name) or ())
                    if declared and declared != actual[name]:
                        raise BaselineError(Codes.STALE_CACHE, f"Declared dev {name} differs from the task file")
                    dev_job[name] = actual[name]
        final_task_sets = {"task_ids": set(), "question_hashes": set(), "sources": set()}
        for file in evaluation.get("final_task_files") or ():
            actual = task_identity(file)
            final_identities.add(actual["file_sha256"])
            for name in final_task_sets:
                final_task_sets[name] |= actual[name]
        if benchmark in final_names:
            raise BaselineError(Codes.INVALID_CONFIG, "Development evaluator cannot use a final benchmark", benchmark=benchmark)
        if final_identities and not dev_identity:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Development job lacks a task-file identity; final/dev isolation is unverifiable",
                benchmark=benchmark,
            )
        if dev_identity and dev_identity in final_identities:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "Development task file is also a final benchmark",
                benchmark=benchmark,
                identity=dev_identity,
            )
        for name in ("task_ids", "question_hashes", "sources"):
            dev_values = set(dev_job.get(name) or ())
            final_values = set(evaluation.get(f"final_{name}") or ()) | final_task_sets[name]
            if final_values and not dev_values:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    f"Development job lacks {name}; final/dev overlap is unverifiable",
                    benchmark=benchmark,
                )
            overlap = dev_values & final_values
            if overlap:
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    f"Development and final sets overlap on {name}",
                    benchmark=benchmark,
                    examples=sorted(overlap)[:5],
                )
        self.backend = backend
        self.config = config
        self.dev_job = dict(dev_job)
        self.benchmark = benchmark
        self.output = Path(output)
        self.metric_key = metric_key

    def __call__(self, model):
        result = self.backend.evaluate(
            self.dev_job,
            self.config,
            model,
            self.benchmark,
            self.output / digest(model),
            resume=False,
        )
        payload = read_json(result["path"])
        if not isinstance(payload, dict):
            raise BaselineError(Codes.INVALID_SCORE, "Development result is not a JSON object")
        keys = [self.metric_key] if self.metric_key else list(METRIC_KEYS)
        value = next((payload[key] for key in keys if isinstance(payload.get(key), (int, float))), None)
        if value is None:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Development result has no recognized metric",
                benchmark=self.benchmark,
                keys=sorted(payload),
            )
        if not isinstance(model, dict):
            raise BaselineError(Codes.INTEGRITY, "Development evaluator needs the candidate model reference")
        train_cost = (model.get("training_cost") or {}).get("gpu_hours")
        if train_cost is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Candidate training cost evidence is missing; refusing zero")
        cost_path = result.get("cost_path")
        if not cost_path or not Path(cost_path).is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Development evaluation cost receipt is missing; refusing zero")
        eval_cost = read_json(cost_path)
        eval_basis = "receipt_gpu_hours"
        eval_gpu_hours = eval_cost.get("gpu_hours")
        if eval_gpu_hours is None:
            wall = eval_cost.get("generation_wall_seconds")
            replicas = int((self.config.get("evaluation") or {}).get("replicas") or 0)
            if not isinstance(wall, (int, float)) or replicas < 1:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Development evaluation cost has no usable GPU-hour basis")
            eval_gpu_hours = float(wall) * replicas / 3600.0
            eval_basis = "generation_wall_seconds_times_replicas"
        return {
            "selection_dev": float(value),
            "task_scores": {self.benchmark: float(value)},
            "train_cost_gpu_hours": float(train_cost),
            "eval_cost_gpu_hours": float(eval_gpu_hours),
            "train_cost_basis": "candidate_checkpoint_training-cost",
            "eval_cost_basis": eval_basis,
            "evaluation_cost": str(Path(cost_path).resolve()),
            "evaluation_cost_sha256": __import__("hashlib").sha256(Path(cost_path).read_bytes()).hexdigest(),
            "model_identity": model.get("identity") if isinstance(model, dict) else str(model),
        }
