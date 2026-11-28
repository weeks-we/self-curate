"""Bind a baseline selection to the existing common-SFT trainer job.

The baseline package does not train and does not own the hyperparameters.  The
project's own server flow already emits a trainer job (``execution=server``,
approved, GPU UUIDs, world size, FSDP2 settings).  This module takes that job,
binds the frozen selection to it, and refuses anything that would break the
comparison:

* the trainer job must be approved for server execution;
* the selection receipt and the selected-ID file must agree and fill K;
* the output directory must not already contain checkpoints (no accidental
  resume from a previous candidate/adapter);
* the M0 lineage is recorded explicitly and re-verified before launch.
"""

from __future__ import annotations

import re
from pathlib import Path

from .common import digest, read_json, read_jsonl, sha256_file, write_json
from .config import blocking_nulls
from .errors import BaselineError, Codes
from .registry import get as get_method

HASH = re.compile(r"^[0-9a-f]{64}$")

TRAINER_ENTRY = "self_curate.training.ordinary.train"

REQUIRED_TRAINER_FIELDS = (
    "execution",
    "approved",
    "model_path",
    "seed",
    "data",
    "data_sha256",
    "output",
    "training",
)
REQUIRED_TRAINING_KEYS = (
    "world_size",
    "micro_batch_size",
    "gradient_accumulation_steps",
    "global_batch_size",
    "max_length",
    "epochs",
    "learning_rate",
)


def _require_hash(value, field):
    if not isinstance(value, str) or not HASH.match(value):
        raise BaselineError(Codes.INVALID_CONFIG, "A 64-hex hash is required", field=field, value=repr(value))
    return value


def _load_trainer_job(trainer_job):
    if isinstance(trainer_job, dict):
        return dict(trainer_job)
    path = Path(trainer_job)
    if not path.exists():
        raise BaselineError(Codes.INTEGRITY, "Trainer job does not exist", path=str(path))
    return read_json(path)


def build_job(
    config,
    *,
    selection_dir,
    trainer_job,
    initial_model_hash,
    initial_revision,
    initial_checkpoint=None,
    epochs=None,
    output_dir=None,
):
    selection = Path(selection_dir)
    for name in ("complete.json", "selection_receipt.json", "selected_ids.jsonl"):
        if not (selection / name).exists():
            raise BaselineError(Codes.INTEGRITY, "Selection directory is incomplete", missing=name, path=str(selection))
    receipt = read_json(selection / "selection_receipt.json")
    if receipt.get("status") != "completed":
        raise BaselineError(Codes.INTEGRITY, "Selection receipt is not completed", status=receipt.get("status"))
    method = receipt["method"]
    spec = get_method(method)
    if spec.track != "A":
        raise BaselineError(Codes.INVALID_CONFIG, "Only track-A selections are retrained from M0", method=method)
    pending = blocking_nulls(config, method=method)
    if pending:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Training job needs a resolved config for this method",
            method=method,
            pending=[row["path"] for row in pending],
        )

    base = _load_trainer_job(trainer_job)
    missing = [field for field in REQUIRED_TRAINER_FIELDS if field not in base]
    if missing:
        raise BaselineError(Codes.INVALID_CONFIG, "Trainer job is missing required fields", missing=missing)
    if base.get("execution") != "server" or base.get("approved") is not True:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Trainer job must be approved for server execution; baselines do not bypass that gate",
        )
    training = base.get("training") or {}
    missing_training = [key for key in REQUIRED_TRAINING_KEYS if training.get(key) is None]
    if missing_training:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Trainer job has unresolved training parameters",
            missing=missing_training,
        )
    if training["micro_batch_size"] * training["gradient_accumulation_steps"] * training["world_size"] != training["global_batch_size"]:
        raise BaselineError(Codes.INVALID_CONFIG, "Trainer job global batch does not multiply out")

    data_path = selection / "selected_ids.jsonl"
    ids = [row["sample_id"] for row in read_jsonl(data_path)]
    if len(ids) != receipt["selected_unique_ids"] or len(set(ids)) != len(ids):
        raise BaselineError(Codes.INTEGRITY, "Selected ID file disagrees with the receipt", ids=len(ids))
    if method != "full" and len(ids) != receipt["quota"]:
        raise BaselineError(Codes.INFEASIBLE_QUOTA, "Selected IDs do not fill the quota", ids=len(ids))

    epochs_value = int(epochs if epochs is not None else training["epochs"])
    if epochs_value < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "epochs must be positive", value=epochs_value)
    declared = config["training"].get("epochs_static")
    if epochs is None and declared is not None and int(declared) != epochs_value:
        # The common config owns the epoch policy; a mismatch is a configuration
        # error, not something to silently override.
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Trainer epochs disagree with training.epochs_static",
            trainer=epochs_value,
            config=int(declared),
        )

    output = Path(output_dir or base["output"]).resolve()
    if any(output.glob("checkpoint-*")) or (output / "complete.json").exists():
        raise BaselineError(
            Codes.INTEGRITY,
            "Training output already contains checkpoints; use a fresh directory",
            output=str(output),
        )

    job = {
        **base,
        "data": str(data_path.resolve()),
        "data_sha256": sha256_file(data_path),
        "output": str(output),
        "training": {**training, "epochs": epochs_value},
        "baseline": {
            "method": method,
            "profile": receipt["profile"],
            "domain": receipt["domain"],
            "seed": receipt["seed"],
            "selection_dir": str(selection.resolve()),
            "receipt_hash": receipt["receipt_hash"],
            "selected_unique_ids": len(ids),
            "quota": receipt["quota"],
            "selection_mode": receipt["selection_mode"],
            "init_lineage": {
                "step": "m0",
                "checkpoint": str(initial_checkpoint or base["model_path"]),
                "revision": initial_revision,
                "model_hash": _require_hash(initial_model_hash, "initial_model_hash"),
                "adapter": None,
                "optimizer_state": None,
                "resume_from": None,
            },
            "trainer_entry": TRAINER_ENTRY,
            "config_hash": digest(config),
        },
    }
    job["baseline"]["job_hash"] = digest(
        {k: v for k, v in job.items() if k != "baseline"}
    )
    return job


def verify_job(job, *, current_model_hash=None, selection_dir=None):
    baseline = job.get("baseline") or {}
    if not baseline:
        raise BaselineError(Codes.INTEGRITY, "Job has no baseline block")
    expected = digest({k: v for k, v in job.items() if k != "baseline"})
    if baseline.get("job_hash") != expected:
        raise BaselineError(Codes.INTEGRITY, "Training job was modified")
    lineage = baseline.get("init_lineage") or {}
    if current_model_hash is not None and current_model_hash != lineage.get("model_hash"):
        raise BaselineError(
            Codes.STALE_CACHE,
            "Training would start from a different checkpoint than the job's M0 lineage",
            expected=lineage.get("model_hash"),
            actual=current_model_hash,
        )
    if lineage.get("adapter") or lineage.get("resume_from") or lineage.get("optimizer_state"):
        raise BaselineError(Codes.INTEGRITY, "Static baselines must train from M0, not a previous run")
    data_path = Path(job["data"])
    if selection_dir is not None:
        data_path = Path(selection_dir) / "selected_ids.jsonl"
    if sha256_file(data_path) != job["data_sha256"]:
        raise BaselineError(Codes.STALE_CACHE, "Selected data changed after the job was created", path=str(data_path))
    return job


def write_job(job, path):
    write_json(path, job)
    return path
