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
    pool=None,
    target_model=None,
    tokenizer_path=None,
    target_spec=None,
    formal=None,
    supervision_policy=None,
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

    artifact_dir = selection / "selection"
    loaded_artifact = None
    artifact_synthetic = None
    artifact_binding = None
    if artifact_dir.exists():
        from .selection_artifact import load_selection_artifact
        from .gip_sc.binding import binding_from_identity, strict_synthetic, verify_binding
        loaded_artifact = load_selection_artifact(artifact_dir)
        if loaded_artifact["ids"] != ids:
            raise BaselineError(Codes.INTEGRITY,
                                "Selection artifact order disagrees with selected_ids.jsonl")
        metadata = loaded_artifact.get("metadata") or {}
        if "synthetic" not in metadata:
            raise BaselineError(Codes.INTEGRITY,
                                "Selection artifact lacks an explicit synthetic marker")
        artifact_synthetic = strict_synthetic(metadata.get("synthetic"),
                                               field="selection metadata.synthetic")
        if receipt.get("synthetic") is not None:
            receipt_synthetic = strict_synthetic(receipt.get("synthetic"),
                                                  field="receipt.synthetic")
            if receipt_synthetic != artifact_synthetic:
                raise BaselineError(Codes.INTEGRITY,
                                    "Selection artifact synthetic conflicts with public receipt")
        if artifact_synthetic and config.get("approvals", {}).get("approved"):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Synthetic selection artifact is forbidden in an approved training job")
        if method == "gip_sc" or loaded_artifact["identity"].get("method") == "gip_sc":
            if method != "gip_sc" or loaded_artifact["identity"].get("method") != "gip_sc":
                raise BaselineError(Codes.INTEGRITY,
                                    "GIP+SC artifact/receipt method conflict")
            artifact_binding = receipt.get("selection_binding")
            if artifact_binding is None:
                artifact_binding = (receipt.get("artifacts") or {}).get("selection_binding")
            if artifact_binding is None:
                artifact_binding = ((receipt.get("artifacts") or {}).get("gip_sc") or {}).get("selection_binding")
            if not isinstance(artifact_binding, dict):
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "GIP+SC receipt lacks its frozen selection binding")
            verify_binding(artifact_binding, loaded=loaded_artifact,
                           formal=not artifact_synthetic)
            if artifact_binding.get("synthetic") is not artifact_synthetic:
                raise BaselineError(Codes.INTEGRITY,
                                    "GIP+SC binding synthetic conflicts with artifact metadata")

    if method == "gip_sc" or (loaded_artifact is not None
                              and loaded_artifact["identity"].get("method") == "gip_sc"):
        from .data import PoolView
        from .gip_sc.consumer import (normalize_training_contract,
                                      verify_target_training_job)
        from .gip_sc.training_gate import trainer_context_for
        from ..training.supervision import training_config
        if loaded_artifact is None or artifact_binding is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC training job needs the immutable selection artifact/binding")
        spec_dict = target_spec if isinstance(target_spec, dict) else {}
        if isinstance(target_spec, (str, Path)):
            spec_dict = read_json(target_spec)
        model_name = (target_model or spec_dict.get("target_model")
                      or spec_dict.get("model") or base.get("model")
                      or (config.get("experiment") or {}).get("primary_model")
                      or config.get("model"))
        if not model_name:
            raise BaselineError(Codes.INVALID_CONFIG,
                                "GIP+SC build_job needs an explicit target model alias")
        pool_path = (pool or spec_dict.get("pool") or spec_dict.get("pool_path")
                     or base.get("pool") or base.get("target_pool_path") or base.get("pool_path"))
        if not pool_path:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC build_job needs the frozen target pool directory",
                                model=model_name)
        target_pool = PoolView.load(pool_path)
        model_asset_path = (spec_dict.get("model_path") or spec_dict.get("path")
                            or base.get("model_path") or base.get("model_asset_path"))
        if not model_asset_path:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC build_job needs the actual target model asset path",
                                model=model_name)
        tok_path = (tokenizer_path or spec_dict.get("tokenizer_path")
                    or spec_dict.get("tokenizer") or base.get("tokenizer_path")
                    or base.get("tokenizer") or model_asset_path)
        formal_value = formal if formal is not None else spec_dict.get("formal")
        if formal_value is None:
            formal_value = not bool(artifact_synthetic)
        elif type(formal_value) is not bool:
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC formal marker must be boolean")
        if formal_value and artifact_synthetic:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Synthetic GIP+SC artifact cannot enter a formal trainer job")
        policy_value = (supervision_policy or spec_dict.get("supervision_policy")
                        or training.get("supervision_policy"))
        training_raw = {**dict(training), "epochs": epochs_value}
        if isinstance(spec_dict.get("training"), dict):
            training_raw.update(spec_dict["training"])
        job_training = normalize_training_contract(
            {"training": training_raw, "pool_max_length": base.get("pool_max_length", training.get("max_length"))},
            max_length=training["max_length"], supervision_policy=policy_value)
        # Materialize the exact selected rows so the baseline training job consumes
        # real records rather than the ID-only selected_ids.jsonl file.
        materialized_path = selection.parent / (selection.name + "-gip-training-data.jsonl")
        materialized = __import__("self_curate.baselines.integration", fromlist=["materialize_selection"]).materialize_selection(
            pool_path, selection, materialized_path)
        if materialized["ids"] != ids:
            raise BaselineError(Codes.INTEGRITY,
                                "Materialized GIP+SC rows differ from selected_ids.jsonl")
        if materialized.get("selection_binding") != artifact_binding:
            raise BaselineError(Codes.INTEGRITY,
                                "Materialized GIP+SC binding differs from receipt binding")
        job_id = base.get("job_id") or f"{model_name}-{receipt.get('domain')}-gip_sc-{selection.name}"
        plan_context = trainer_context_for(
            config, model=model_name, model_path=str(Path(model_asset_path).resolve()),
            tokenizer_path=str(Path(tok_path).resolve()), training=job_training,
            formal=bool(formal_value), synthetic=bool(artifact_synthetic))
        provisional = {
            **base,
            "job_id": job_id,
            "model": str(model_name),
            "target_model": str(model_name),
            "method": "gip_sc",
            "domain": receipt.get("domain"),
            "data": materialized["data"],
            "data_sha256": materialized["data_sha256"],
            "output": str(output),
            "training": job_training,
            "pool_max_length": int(job_training["max_length"]),
            "model_path": str(Path(model_asset_path).resolve()),
            "tokenizer_path": str(Path(tok_path).resolve()),
            "target_pool_path": str(target_pool.root.resolve()),
            "selection_artifact": str(artifact_dir.resolve()),
            "selection_identity": loaded_artifact["identity"],
            "selection_binding": artifact_binding,
            "selection_receipt_path": str((selection / "selection_receipt.json").resolve()),
            "control_receipt_hash": receipt.get("receipt_hash"),
            "synthetic": bool(artifact_synthetic),
            "formal": bool(formal_value),
        }
        provisional = verify_target_training_job(
            provisional,
            artifact_path=artifact_dir.resolve(),
            pool=target_pool,
            target_model=str(model_name),
            tokenizer_path=str(Path(tok_path).resolve()),
            max_length=int(job_training["max_length"]),
            supervision_policy=job_training["supervision_policy"],
            expected_binding=artifact_binding,
            expected_identity=loaded_artifact["identity"],
            trusted_receipt=selection / "selection_receipt.json",
            formal=bool(formal_value),
            model_path=str(Path(model_asset_path).resolve()),
            target_pool_path=str(target_pool.root.resolve()),
            plan_context=plan_context,
            require_data=True,
        )
        job = {
            **provisional,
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
            {k: v for k, v in job.items() if k != "baseline"})
        return job

    selection_artifact_extra = {}
    if artifact_dir.exists():
        if loaded_artifact["identity"].get("method") == "gip_sc":
            raise BaselineError(Codes.INTEGRITY, "GIP+SC artifact under non-GIP method")
        selection_artifact_extra = {
            "selection_artifact": str(artifact_dir.resolve()),
            "selection_identity": loaded_artifact["identity"],
            "selection_binding": None,
            "synthetic": artifact_synthetic,
        }
    job = {
        **base,
        "data": str(data_path.resolve()),
        "data_sha256": sha256_file(data_path),
        "output": str(output),
        "training": {**training, "epochs": epochs_value},
        **selection_artifact_extra,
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
    from .selection_artifact import job_declares_gip, verify_training_job
    if job.get("selection_artifact") or job_declares_gip(job):
        verify_training_job(job)
    return job


def write_job(job, path):
    write_json(path, job)
    return path
