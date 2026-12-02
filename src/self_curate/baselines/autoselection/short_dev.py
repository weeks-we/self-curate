"""Packaged frozen TACO development evaluator for the baseline short test."""
from pathlib import Path
from ..common import sha256_file
from ..errors import BaselineError, Codes
from .dev_evaluator import FrozenDevEvaluator


def build_dev_evaluator(config, backend):
    block = (config.get("runtime") or {}).get("short_dev") or {}
    path = Path(block.get("task_file") or "")
    if block.get("benchmark") != "taco_dev" or not path.is_file():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Short test needs frozen TACO train dev tasks")
    job = {"domain":"coding", "task_file":str(path), "tasks_sha256":sha256_file(path)}
    return FrozenDevEvaluator(backend=backend, config=config, dev_job=job,
                              benchmark="taco_dev", output=block["output"])
