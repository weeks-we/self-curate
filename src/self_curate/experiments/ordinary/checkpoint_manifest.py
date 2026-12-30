"""Versioned training checkpoint manifest, validation, fallback and replay accounting.

Checkpoints are committed only at optimizer-update boundaries.  A complete
checkpoint carries model/adapter weights, optimizer, scheduler, every rank RNG,
trainer state, cost publication marker and (for new runs) a manifest that binds
all files by SHA-256 to the scientific job identity, data/manifest order and
sampler position.  Corrupted or half-written newest checkpoints are preserved
(never deleted) and skipped in favour of a verifiable older checkpoint; if no
checkpoint is valid the restart point and estimated repeated work are reported
explicitly instead of pretending exact resume.
"""
from __future__ import annotations
import json
from pathlib import Path

from self_curate.experiments.ordinary.common import read, write, sha, digest, run_id

MANIFEST_SCHEMA = "training-checkpoint-manifest-v1"
RESUME_RECEIPT_SCHEMA = "training-resume-receipt-v1"


class CheckpointError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details


def science_identity(spec):
    """Job identity independent of physical GPU UUIDs / port / allocation."""
    excluded = {"output", "gpu_uuids", "device_history"}
    return {k: v for k, v in spec.items() if k not in excluded}


def science_hash(spec):
    return digest(science_identity(spec))


def checkpoint_interval(training):
    """Resolve configurable update-boundary checkpoint frequency."""
    value = training.get("checkpoint_interval_updates")
    if value is None:
        value = training.get("recovery_save_steps")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("checkpoint_interval_updates must be a positive integer")
    return value


def sampler_position(spec, global_step):
    from self_curate.experiments.ordinary.common import rows
    order_path = spec.get("data")
    order_ids = []
    if order_path and Path(order_path).is_file():
        try:
            order_ids = [r.get("id") for r in rows(order_path)]
        except Exception:
            order_ids = []
    world = int((spec.get("training") or {}).get("world_size", 1))
    micro = int((spec.get("training") or {}).get("micro_batch_size", 1))
    accum = int((spec.get("training") or {}).get("gradient_accumulation_steps", 1))
    global_batch = int((spec.get("training") or {}).get("global_batch_size", 32))
    epochs = float((spec.get("training") or {}).get("epochs", 1))
    total_rows = len(order_ids) if order_ids else int(spec.get("count") or 0)
    consumed = int(global_step) * global_batch
    total_steps = 0
    if total_rows:
        import math
        total_steps = math.ceil(total_rows * epochs / global_batch)
    return {
        "global_step": int(global_step),
        "microbatches_per_update": int(accum),
        "global_batch_size": global_batch,
        "world_size": world,
        "micro_batch_size": micro,
        "samples_consumed_at_boundary": consumed,
        "rows_per_epoch": total_rows,
        "epochs": epochs,
        "planned_total_updates": total_steps,
        "manifest_order_hash": digest(order_ids) if order_ids else None,
        "committed_rows_at_boundary_exact": bool(not order_ids or consumed <= total_rows * epochs),
        "note": "checkpoint at optimizer update boundary; uncommitted microsteps after boundary are replayed, not restored as gradients",
    }


def _component(files):
    weights = sorted(k for k in files if k in ("model.safetensors", "pytorch_model.bin",
                                               "adapter_model.safetensors", "adapter_model.bin") or
                     k.startswith(("model-", "adapter_model", "model.safetensors.index", "pytorch_model.bin.index")))
    optimizer = sorted(k for k in files if Path(k).name.startswith("optimizer"))
    scheduler = sorted(k for k in files if Path(k).name.startswith("scheduler"))
    rng = sorted(k for k in files if Path(k).name.startswith("rng_state"))
    method_state = sorted(k for k in files if Path(k).name.startswith(("uds-state-rank", "uds-budget"))
                          or Path(k).name in ("count-budget.json",))
    return {"weights": weights, "optimizer": optimizer, "scheduler": scheduler,
            "rng": rng, "method_state": method_state,
            "trainer_state": "trainer_state.json" if "trainer_state.json" in files else [],
            "training_cost": "training-cost.json" if "training-cost.json" in files else []}


def build_manifest(checkpoint_dir, spec, *, global_step=None, epoch=None, max_steps=None,
                   method_state=None, checkpoint_interval_updates=None):
    folder = Path(checkpoint_dir)
    state_path = folder / "trainer_state.json"
    if not state_path.is_file():
        raise CheckpointError("missing_trainer_state", "checkpoint lacks trainer_state.json", path=str(folder))
    state = read(state_path)
    step = int(state.get("global_step") if global_step is None else global_step)
    if step <= 0:
        raise CheckpointError("invalid_checkpoint_step", "checkpoint must be after a committed optimizer update",
                              step=step)
    files = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name == "checkpoint-manifest.json" or p.name.startswith("checkpoint-manifest."):
            continue
        if not p.resolve().is_relative_to(folder.resolve()):
            raise CheckpointError("unsafe_checkpoint_file", "checkpoint file escapes directory", path=str(p))
        files[str(p.relative_to(folder)).replace("\\", "/")] = {
            "bytes": p.stat().st_size, "sha256": sha(p)}
    components = _component(files)
    if not components["weights"]:
        raise CheckpointError("missing_weights", "checkpoint lacks model/adapter weights", path=str(folder))
    if not components["optimizer"]:
        raise CheckpointError("missing_optimizer", "checkpoint lacks optimizer state", path=str(folder))
    if not components["scheduler"]:
        raise CheckpointError("missing_scheduler", "checkpoint lacks scheduler state", path=str(folder))
    world = int((spec.get("training") or {}).get("world_size", 1))
    expected_rng = ["rng_state.pth"] if world == 1 else [f"rng_state_{i}.pth" for i in range(world)]
    if sorted(Path(p).name for p in components["rng"]) != sorted(expected_rng):
        raise CheckpointError("missing_rng", "checkpoint lacks every matching-rank RNG state",
                              expected=expected_rng, actual=components["rng"])
    if "training-cost.json" not in files:
        raise CheckpointError("missing_training_cost", "checkpoint lacks committed cost publication marker",
                              path=str(folder))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "checkpoint": folder.name,
        "global_step": step,
        "epoch": state.get("epoch", epoch),
        "max_steps": state.get("max_steps", max_steps),
        "world_size": world,
        "parameterization": spec.get("parameterization"),
        "science_identity_hash": science_hash(spec),
        "job_hash": digest(spec),
        "data": spec.get("data"),
        "data_sha256": spec.get("data_sha256"),
        "base_identity": spec.get("base_identity"),
        "sampler": sampler_position(spec, step),
        "components": components,
        "method_state": {
            "kind": ("uds" if (spec.get("training") or {}).get("uds") else
                     spec.get("parameterization", "full")),
            "extra": method_state or {},
            "uds_rank_states": sorted(k for k in components["method_state"]
                                      if Path(k).name.startswith("uds-state-rank")),
        },
        "checkpoint_interval_updates": checkpoint_interval_updates,
        "files": files,
        "complete": True,
        "published_at_run_id": run_id(),
        "note": "Committed at optimizer update boundary; optimizer gradients for uncommitted microsteps are not stored.",
    }
    manifest["manifest_hash"] = digest(manifest)
    write(folder / "checkpoint-manifest.json", manifest)
    return manifest


def validate_checkpoint_manifest(folder, spec, *, expected_step=None):
    folder = Path(folder)
    path = folder / "checkpoint-manifest.json"
    if not path.is_file():
        return {"manifest_present": False, "legacy": True}
    body = read(path)
    if not isinstance(body, dict) or body.get("schema") != MANIFEST_SCHEMA:
        raise CheckpointError("invalid_manifest_schema", "unsupported checkpoint manifest", path=str(path))
    if body.get("manifest_hash") != digest({k: v for k, v in body.items() if k != "manifest_hash"}):
        raise CheckpointError("manifest_tampered", "checkpoint manifest checksum changed", path=str(path))
    if body.get("science_identity_hash") != science_hash(spec):
        raise CheckpointError("science_identity_changed", "checkpoint belongs to another scientific job",
                              path=str(path), expected=science_hash(spec),
                              actual=body.get("science_identity_hash"))
    if body.get("data_sha256") != spec.get("data_sha256"):
        raise CheckpointError("data_changed", "checkpoint training data identity differs", path=str(path))
    step = int(body.get("global_step", -1))
    if expected_step is not None and step != int(expected_step):
        raise CheckpointError("step_mismatch", "manifest step differs from checkpoint name/state",
                              expected=expected_step, actual=step)
    expected_world = int((spec.get("training") or {}).get("world_size", 1))
    if int(body.get("world_size", -1)) != expected_world:
        raise CheckpointError("topology_world_changed",
                              "resume across world_size/shard topology changes is not supported without explicit conversion",
                              expected=expected_world, actual=body.get("world_size"))
    files = body.get("files") or {}
    if "checkpoint-manifest.json" in files:
        raise CheckpointError("manifest_lists_itself", "manifest must not bind itself")
    for rel, info in files.items():
        p = folder / rel
        if not p.is_file():
            raise CheckpointError("manifest_file_missing", "checkpoint file listed in manifest is missing",
                                  file=rel, path=str(p))
        if p.stat().st_size != info.get("bytes"):
            raise CheckpointError("manifest_file_size_changed", "checkpoint file size differs",
                                  file=rel, expected=info.get("bytes"), actual=p.stat().st_size)
        if sha(p) != info.get("sha256"):
            raise CheckpointError("manifest_file_hash_changed", "checkpoint file hash differs",
                                  file=rel)
    components = body.get("components") or {}
    for key in ("weights", "optimizer", "scheduler", "rng", "trainer_state", "training_cost"):
        if not components.get(key):
            raise CheckpointError("manifest_component_missing", "checkpoint manifest lacks component",
                                  component=key)
    if (spec.get("training") or {}).get("uds"):
        expected_ranks = [f"uds-state-rank{r}.json" for r in range(expected_world)]
        present = sorted(Path(x).name for x in components.get("method_state") or [])
        if not all(x in present for x in expected_ranks):
            raise CheckpointError("uds_rank_state_missing", "UDS checkpoint lacks every rank selector/budget state",
                                  expected=expected_ranks, actual=present)
    return {"manifest_present": True, "legacy": False, "manifest": body,
            "sampler": body.get("sampler"), "files": files}


def validate_checkpoint_folder(folder, spec, *, expected_step=None):
    """Validate all committed components; returns details or raises CheckpointError."""
    from self_curate.experiments.ordinary.epoch_checkpoints import has_weights
    folder = Path(folder)
    name_step = folder.name[11:]
    if not name_step.isdigit():
        raise CheckpointError("malformed_checkpoint_name", "checkpoint folder suffix is not a step", path=str(folder))
    step = int(name_step)
    if expected_step is not None and step != int(expected_step):
        raise CheckpointError("step_mismatch", "checkpoint name differs from expected step",
                              expected=expected_step, actual=step)
    state_path, cost_path = folder / "trainer_state.json", folder / "training-cost.json"
    if not state_path.is_file():
        raise CheckpointError("missing_trainer_state", "checkpoint lacks trainer_state.json", path=str(folder))
    if not cost_path.is_file():
        raise CheckpointError("missing_training_cost", "checkpoint lacks training-cost publication marker",
                              path=str(folder))
    state, cost = read(state_path), read(cost_path)
    if state.get("global_step") != step:
        raise CheckpointError("state_step_mismatch", "trainer_state.global_step differs from folder name",
                              expected=step, actual=state.get("global_step"))
    if cost.get("global_step") != step:
        raise CheckpointError("cost_step_mismatch", "training-cost.global_step differs from folder name",
                              expected=step, actual=cost.get("global_step"))
    if not has_weights(folder):
        raise CheckpointError("missing_weights", "checkpoint lacks model/adapter weights", path=str(folder))
    optimizer = [p for p in folder.iterdir() if p.name.startswith("optimizer") and p.is_file() and p.stat().st_size > 0]
    if not optimizer:
        raise CheckpointError("missing_optimizer", "checkpoint lacks nonempty optimizer state", path=str(folder))
    if not (folder / "scheduler.pt").is_file() or (folder / "scheduler.pt").stat().st_size <= 0:
        raise CheckpointError("missing_scheduler", "checkpoint lacks nonempty scheduler state", path=str(folder))
    world = int((spec.get("training") or {}).get("world_size", 1))
    expected_rng = ["rng_state.pth"] if world == 1 else [f"rng_state_{i}.pth" for i in range(world)]
    for rname in expected_rng:
        rp = folder / rname
        if not rp.is_file() or rp.stat().st_size <= 0:
            raise CheckpointError("missing_rng", "checkpoint lacks every matching-rank RNG state",
                                  missing=rname, world=world)
    if (spec.get("training") or {}).get("uds"):
        for r in range(world):
            up = folder / f"uds-state-rank{r}.json"
            if not up.is_file():
                raise CheckpointError("uds_rank_state_missing", "UDS checkpoint lacks rank state",
                                      rank=r, path=str(up))
            body = read(up)
            if body.get("schema") != "baseline-uds-state-v1":
                raise CheckpointError("invalid_uds_state", "UDS rank state schema invalid", rank=r)
            if int(body.get("global_step", -1)) != step:
                raise CheckpointError("uds_state_step_mismatch", "UDS rank state belongs to another step",
                                      rank=r, actual=body.get("global_step"), expected=step)
            if "count_budget" in body:
                cb = body["count_budget"]
                if cb.get("schema") != "uds-global-count-budget-state-v1":
                    raise CheckpointError("invalid_uds_budget_state", "UDS budget state schema invalid", rank=r)
                if cb.get("state_hash") != digest({k: v for k, v in cb.items() if k != "state_hash"}):
                    raise CheckpointError("uds_budget_tampered", "UDS budget state checksum changed", rank=r)
    manifest_info = validate_checkpoint_manifest(folder, spec, expected_step=step)
    files = {str(p.relative_to(folder)).replace("\\", "/"): sha(p)
             for p in sorted(folder.rglob("*")) if p.is_file()}
    return {
        "valid": True, "step": step, "epoch": state.get("epoch"),
        "max_steps": state.get("max_steps"), "path": str(folder.resolve()),
        "files": files, "manifest_present": manifest_info["manifest_present"],
        "manifest_hash": (manifest_info.get("manifest") or {}).get("manifest_hash"),
        "sampler": (manifest_info.get("sampler") or sampler_position(spec, step)),
        "legacy_manifest_absent": manifest_info.get("legacy", False),
        "world_size_original": (manifest_info.get("manifest") or {}).get("world_size", world),
    }


def _last_progress_numbers(root):
    updates = 0
    micro_batches = 0
    events = Path(root) / "events.jsonl"
    if events.is_file():
        for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("event") in ("train_step_progress", "train_log"):
                updates = max(updates, int(row.get("step") or 0))
            if row.get("event") == "train_microbatch_progress":
                micro_batches = max(micro_batches, int(row.get("micro_step") or 0))
    rank_events = list((Path(root) / "ranks").glob("*/events.jsonl"))
    for event_file in rank_events:
        for line in event_file.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("event") == "train_microbatch_progress":
                micro_batches = max(micro_batches, int(row.get("micro_step") or 0))
    return updates, micro_batches


def select_resumable_checkpoint(root, spec):
    """Select the newest verifiable checkpoint; record skipped/corrupt and replay loss."""
    root = Path(root).resolve()
    if sha(spec["data"]) != spec["data_sha256"]:
        raise CheckpointError("data_changed", "resume training data checksum changed", path=spec["data"])
    native_job = root / "job.json"
    if not native_job.is_file():
        raise CheckpointError("missing_native_job", "resume lacks native job.json identity")
    saved_job = read(native_job)
    # Job identity comparison separates science identity from physical GPU UUIDs.
    old_world = int((saved_job.get("training") or {}).get("world_size", 1))
    new_world = int((spec.get("training") or {}).get("world_size", 1))
    if old_world != new_world:
        raise CheckpointError("topology_world_changed",
                              "Resume across world_size/shard topology changes requires explicit conversion; refusing",
                              saved_world=old_world, requested_world=new_world)
    saved_science = {k: v for k, v in saved_job.items() if k not in ("output", "gpu_uuids", "device_history")}
    expected_science = science_identity(spec)
    if saved_science != expected_science:
        raise CheckpointError("science_identity_changed",
                              "Resume model/data/config scientific identity differs from native job",
                              differing=[k for k in sorted(set(saved_science) | set(expected_science))
                                         if saved_science.get(k) != expected_science.get(k)][:10])
    if (root / "complete.json").is_file():
        comp = read(root / "complete.json")
        accepted_hashes = {digest({k: v for k, v in spec.items() if k != "output"}),
                           science_hash(spec),
                           digest({**{k: v for k, v in saved_job.items() if k != "output"}})}
        if comp.get("job_hash") not in accepted_hashes:
            raise CheckpointError("completed_identity_changed", "Completed training identity changed")
        return {"status": "completed", "checkpoint": None, "skipped_checkpoints": [],
                "device_mapping_changed": saved_job.get("gpu_uuids") != spec.get("gpu_uuids")}
    folders = []
    for folder in root.glob("checkpoint-*"):
        if folder.is_symlink() or not folder.resolve().is_relative_to(root):
            raise CheckpointError("unsafe_checkpoint", "unsafe checkpoint path", path=str(folder))
        if not folder.name[11:].isdigit():
            continue
        folders.append((int(folder.name[11:]), folder))
    folders.sort(reverse=True)
    skipped = []
    selected = None
    last_updates, last_micro = _last_progress_numbers(root)
    for step, folder in folders:
        try:
            info = validate_checkpoint_folder(folder, spec, expected_step=step)
            selected = info
            break
        except CheckpointError as exc:
            fatal_codes = {"manifest_tampered", "science_identity_changed", "data_changed",
                           "topology_world_changed", "unsafe_checkpoint",
                           "completed_identity_changed", "manifest_lists_itself",
                           "invalid_manifest_schema"}
            if exc.code in fatal_codes:
                # Integrity/identity tampering is refused with zero new work;
                # never fall back or restart past a tampered declaration.
                raise
            skipped.append({"path": str(folder.resolve()), "step": step,
                            "code": exc.code, "error": str(exc)[:500],
                            "action": "preserved_read_only_skipped"})
        except Exception as exc:
            skipped.append({"path": str(folder.resolve()), "step": step,
                            "code": "checkpoint_unreadable",
                            "error": type(exc).__name__ + ": " + str(exc)[:300],
                            "action": "preserved_read_only_skipped"})
    device_changed = saved_job.get("gpu_uuids") != spec.get("gpu_uuids")
    if selected is None:
        # No committed valid checkpoint: explicit restart from initial, never fake resume.
        if folders or last_updates > 0 or last_micro > 0 or any((root / "ranks").glob("*/consumption/*.json")):
            return {
                "status": "restart_from_initial_required",
                "restart_from": "initial_model_and_data_start",
                "checkpoint": None,
                "global_step": 0,
                "committed_updates": 0,
                "skipped_checkpoints": skipped,
                "lost_work": {
                    "last_observed_update_step": last_updates,
                    "last_observed_micro_step": last_micro,
                    "estimated_repeated_updates": last_updates,
                    "estimated_repeated_microbatches": max(0, last_micro),
                    "reason": "no valid committed checkpoint before first complete save or all saves corrupted",
                },
                "device_mapping_changed": device_changed,
                "requires_explicit_restart_receipt": True,
            }
        raise CheckpointError("no_checkpoint_or_running_state",
                              "No native checkpoint or running evidence to resume; refusing silent restart")
    committed_updates = int(selected["step"])
    uncommitted_micro = max(0, last_micro - committed_updates * int((spec.get("training") or {}).get("gradient_accumulation_steps", 1)))
    lost = {
        "skipped_newer_checkpoints": skipped,
        "last_observed_update_step": max(last_updates, committed_updates),
        "last_observed_micro_step": last_micro,
        "uncommitted_microbatches_after_selected_checkpoint": uncommitted_micro,
        "uncommitted_compute_scope": "replayed from optimizer update boundary; gradients/optimizer state after checkpoint are not preserved",
        "estimated_replayed_examples": uncommitted_micro * int((spec.get("training") or {}).get("micro_batch_size", 1))
                                      * int((spec.get("training") or {}).get("world_size", 1)),
        "updates_replayed_from_selected_boundary": max(0, last_updates - committed_updates),
    }
    result = {
        "status": "resumable_fallback" if skipped else "resumable",
        "checkpoint": selected["path"],
        "global_step": committed_updates,
        "files": selected["files"],
        "sampler": selected["sampler"],
        "manifest_present": selected["manifest_present"],
        "manifest_hash": selected.get("manifest_hash"),
        "legacy_manifest_absent": selected.get("legacy_manifest_absent"),
        "skipped_checkpoints": skipped,
        "lost_work": lost,
        "device_mapping_changed": device_changed,
        "old_gpu_uuids": saved_job.get("gpu_uuids"),
        "new_gpu_uuids": spec.get("gpu_uuids"),
        "science_identity_hash": science_hash(spec),
        "world_size_original": selected.get("world_size_original"),
    }
    return result


def quarantine_unusable_checkpoints(root, spec, resume_result):
    """Preserve skipped/corrupt checkpoints and any invalid dirs before restart/fallback.

    Renames rather than deletes; returns the recorded actions.
    """
    root = Path(root).resolve()
    actions = []
    targets = list(resume_result.get("skipped_checkpoints") or [])
    if resume_result.get("status") == "restart_from_initial_required":
        for folder in root.glob("checkpoint-*"):
            if not folder.is_dir() or folder.is_symlink():
                continue
            if str(folder.resolve()) not in {x["path"] for x in targets}:
                targets.append({"path": str(folder.resolve()), "step": folder.name[11:] if folder.name[11:].isdigit() else None,
                                "code": "no_valid_checkpoint_restart", "action": "preserved_read_only_quarantined"})
    for row in targets:
        p = Path(row["path"])
        if not p.exists():
            actions.append({"source": str(p), "renamed_to": None, "already_moved": True})
            continue
        dest = root / ("unusable-" + p.name + "-" + run_id()[:8])
        p.rename(dest)
        actions.append({"source": str(p), "renamed_to": str(dest.resolve()),
                        "code": row.get("code"), "bytes_preserved": True})
    return actions


def record_resume_attempt(root, spec, resume_info, quarantine_actions=None, *, session_id=None):
    """Persist a resume/restart attempt without resetting retry counts on requeue."""
    root = Path(root)
    history_path = root / "resume-history.jsonl"
    prior = 0
    if history_path.is_file():
        prior = sum(1 for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())
    receipt = {
        "schema": RESUME_RECEIPT_SCHEMA,
        "attempt_index": prior + 1,
        "retry_count_not_reset_across_requeue": prior,
        "status": resume_info.get("status"),
        "checkpoint": resume_info.get("checkpoint"),
        "global_step": resume_info.get("global_step", 0),
        "skipped_checkpoints": resume_info.get("skipped_checkpoints") or [],
        "lost_work": resume_info.get("lost_work"),
        "quarantine_actions": quarantine_actions or [],
        "device_mapping_changed": resume_info.get("device_mapping_changed"),
        "old_gpu_uuids": resume_info.get("old_gpu_uuids"),
        "new_gpu_uuids": spec.get("gpu_uuids"),
        "science_identity_hash": science_hash(spec),
        "restart_from_initial_recorded": resume_info.get("status") == "restart_from_initial_required",
        "fresh_optimizer_gradients_claimed": False,
        "session_id": session_id,
    }
    receipt["receipt_hash"] = digest(receipt)
    write(root / "resume-receipt.json", receipt)
    with history_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({**receipt, "event": "resume_preflight"}, ensure_ascii=False) + "\n")
    return receipt
