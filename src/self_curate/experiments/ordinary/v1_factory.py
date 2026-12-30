"""Production adapters for the V1 outer loop.

The state machine lives in ``v1_experiment.py``.  This module builds the three
real services it needs:

* selector: executes the frozen ``ProgramSpec`` through ``execute_program``
  using an ``ExecutionContext`` supplied per round (data/model snapshot);
* trainer: writes the selected records and calls the ordinary backend, carrying
  the returned model identity forward;
* refresher: calls ``FocusedRefreshService.run_round`` with the frozen skill set.

External assets (weights, tokenizer, GPU backend, refresh scorer) are injected;
their absence blocks execution, not the adapter.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from self_curate.data.view import MetricBatch, MetricView

from self_curate.contracts import digest
from self_curate.contracts.program import ProgramSpec
from self_curate.operators import ExecutionContext, execute_program
from self_curate.signals.refresh_contracts import SkillFocus
from self_curate.signals.metric_snapshot import build_snapshot


class SnapshotView(MetricView):
    """V1-only historical metric view, bound to its frozen per-row mapping."""

    def __init__(self, view, snapshot, *, allow_model_mismatch=False):
        from self_curate.signals.metric_snapshot import validate_snapshot
        records = tuple(view.record(i) for i in view.data_ids)
        validate_snapshot(snapshot, records)
        super().__init__(records)
        self.snapshot = snapshot
        self.allow_model_mismatch = bool(allow_model_mismatch)
        self.selection_snapshot_hash = snapshot.snapshot_hash

    def signal_batch(self, data_ids, model_ref, spec, *, fields=(), missing="error", percentile_reference=None):
        from self_curate.signals.metric_snapshot import metric_key, definition_hash
        if not self.allow_model_mismatch and model_ref.model_hash != self.snapshot.model_hash:
            raise ValueError("Historical metric snapshot belongs to another selection model")
        if percentile_reference is not None or any(f not in ("nll", "entropy") for f in fields):
            raise ValueError("V1 historical metrics currently require raw NLL/entropy; no foreign CDF reuse")
        ids = tuple(data_ids)
        columns = {name: [] for name in fields}
        absent = []
        for data_id in ids:
            self.record(data_id)
            for name in fields:
                entry = self.snapshot.mapping.get(data_id, {}).get(metric_key(name, spec))
                if entry is not None and entry.definition_hash != definition_hash(spec):
                    raise ValueError("Metric definition differs from the frozen historical value")
                value = None if entry is None else entry.value
                columns[name].append(value)
                if value is None:
                    absent.append((data_id, name))
        if absent and missing == "error":
            raise ValueError(f"Frozen metric snapshot misses {absent[:5]}")
        return MetricBatch(ids, tuple(self.record(i).content_hash for i in ids),
                           {k: tuple(v) for k,v in columns.items()}, tuple(absent),
                           {"reference_hash": self.snapshot.snapshot_hash, "snapshot": True,
                            "feature_keys": tuple(digest({"snapshot":self.snapshot.snapshot_hash,"data_id":i,"spec":spec.spec_hash}) for i in ids)})


from .common import read, sha, write
from .training_consumption import (
    manifest_hash_for, validate_training_consumption,
)
from .v1_experiment import V1Runner
from self_curate.baselines.common import write_jsonl, read_jsonl
from self_curate.baselines.errors import BaselineError, Codes


class V1ContextBuilder:
    """Build a version-checked ExecutionContext for one V1 round.

    ``view`` retains the frozen pool content; refresh replaces only metrics.
    Historical values are explicitly bound by a per-row snapshot. No refresh
    result implicitly shrinks the selector's candidate set.
    """

    def __init__(self, *, view, quality, budget, model_ref_for, signals_for_round, signal_versions, snapshot=None, max_nodes=128, training_seed=42, allow_snapshot_round_mismatch=False):
        self.view = view
        self.snapshot = snapshot
        self.quality = quality
        self.budget = budget
        self.model_ref_for = model_ref_for
        self.signals_for_round = signals_for_round
        self.signal_versions = dict(signal_versions)
        self.max_nodes = int(max_nodes)
        self.training_seed = int(training_seed)
        self.allow_snapshot_round_mismatch = bool(allow_snapshot_round_mismatch)
        self.view_version = digest(list(view.data_ids))

    def __call__(self, *, program, round_index, model_ref, excluded_ids, quota, refresh=None):
        if digest(list(self.view.data_ids)) != self.view_version:
            raise BaselineError(Codes.STALE_CACHE, "Frozen pool view changed during V1")
        if refresh and refresh.get("records_path"):
            from self_curate.signals.io import read_records
            if sha(refresh["records_path"]) != refresh["records_sha256"]:
                raise BaselineError(Codes.STALE_CACHE, "Refresh records changed")
            refreshed = MetricView(read_records(refresh["records_path"]))
            if tuple(refreshed.data_ids) != tuple(self.view.data_ids):
                raise BaselineError(Codes.STALE_CACHE, "Refresh changed the frozen pool IDs")
            for data_id in refreshed.data_ids:
                old = self.view.record(data_id); new = refreshed.record(data_id)
                if old.content_hash != new.content_hash or old.tokenization != new.tokenization:
                    raise BaselineError(Codes.STALE_CACHE, "Refresh changed pool content/tokenization")
            self.view = refreshed
        expected_version = self.signal_versions.get(round_index)
        if expected_version is None and self.snapshot is None and not (refresh and refresh.get("snapshot")):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Missing signal version for this V1 round", round=round_index)
        signals = self.signals_for_round(round_index)
        actual_version = digest([signal.to_dict() for signal in signals])
        if expected_version is not None and actual_version != expected_version:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Signal version does not match the frozen V1 round",
                round=round_index,
                expected=expected_version,
                actual=actual_version,
            )
        excluded = set(excluded_ids)
        if refresh is not None:
            snapshot = refresh.get("snapshot")
            if snapshot is None:
                raise BaselineError(Codes.STALE_CACHE, "Refresh result has no metric snapshot")
            if isinstance(snapshot, dict):
                from self_curate.signals.metric_snapshot import MetricSnapshot

                snapshot = MetricSnapshot.from_dict(snapshot)
            self.snapshot = snapshot
            # Refresh updates metrics only; candidate range remains the fixed program + unexposed IDs.
        if self.snapshot is not None:
            model = self.model_ref_for(model_ref)
            if ((not self.allow_snapshot_round_mismatch and self.snapshot.model_hash != model.model_hash)
                or self.snapshot.program_hash != program.recipe_hash
                or (not self.allow_snapshot_round_mismatch and self.snapshot.round_index != round_index)
                or (not self.allow_snapshot_round_mismatch and self.snapshot.exposure_hash != digest({"excluded": sorted(excluded)}))):
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Metric snapshot model/program/round/exposure changed",
                    snapshot_model=self.snapshot.model_hash,
                    model=model.model_hash,
                    snapshot_program=self.snapshot.program_hash,
                    program=program.recipe_hash,
                    snapshot_round=self.snapshot.round_index,
                    round=round_index,
                    snapshot_exposure=self.snapshot.exposure_hash,
                    exposure=digest({"excluded": sorted(excluded)}),
                    allow_round_mismatch=self.allow_snapshot_round_mismatch,
                )
        quality = replace(self.quality, excluded_ids=tuple(sorted(excluded)))
        context_view = (SnapshotView(self.view, self.snapshot,
                                     allow_model_mismatch=self.allow_snapshot_round_mismatch)
                        if self.snapshot is not None else self.view)
        return ExecutionContext(
            view=context_view,
            quality=quality,
            budget=self.budget,
            model_ref=self.model_ref_for(model_ref),
            signals=tuple(signals),
            training_seed=self.training_seed,
            max_nodes=self.max_nodes,
        )


def validate_batch_manifest(batch, context):
    expected_model = context.model_ref.model_hash if context.model_ref else None
    if batch.model_hash != expected_model:
        raise BaselineError(Codes.STALE_CACHE, "BatchManifest belongs to another model")
    if batch.snapshot_hash != context.snapshot_hash:
        raise BaselineError(Codes.STALE_CACHE, "BatchManifest snapshot does not match the execution context")
    for member in batch.members:
        record = context.view.record(member.data_id)
        proofs = context._proofs[member.data_id]
        if (
            member.content_hash != proofs[0]
            or member.record_hash != proofs[1]
            or member.tokenization_hash != proofs[2]
            or member.supervised_tokens != proofs[3]
            or member.content_hash != record.content_hash
        ):
            raise BaselineError(Codes.STALE_CACHE, "BatchManifest member identity changed", data_id=member.data_id)
    if set(batch.selection_order) != set(batch.training_order):
        raise BaselineError(Codes.INTEGRITY, "BatchManifest selection/training orders differ")
    from self_curate.operators.handlers import stable_order

    expected_training = (
        batch.selection_order
        if context.training_order == "selection"
        else stable_order(tuple(sorted(batch.selection_order)), context.training_seed)
    )
    if batch.training_order != expected_training:
        raise BaselineError(Codes.INTEGRITY, "BatchManifest training order changed")
    return True


class ProgramSelector:
    """Run the frozen program; the caller owns the physical context snapshot."""

    def __init__(self, context_for_round):
        if not callable(context_for_round):
            raise BaselineError(Codes.INVALID_CONFIG, "ProgramSelector needs context_for_round")
        self.context_for_round = context_for_round
        self.last_batch = None

    def __call__(self, *, program, round_index, model_ref, excluded_ids, quota, refresh=None):
        context = self.context_for_round(
            program=program,
            round_index=round_index,
            model_ref=model_ref,
            excluded_ids=excluded_ids,
            quota=quota,
            refresh=refresh,
        )
        result = execute_program(program, context)
        self.last_batch = result.batch
        if result.status != "feasible" or result.batch is None:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Frozen V1 program produced no feasible batch",
                reason=result.reason,
            )
        batch = result.batch
        if batch is not None:
            validate_batch_manifest(batch, context)
        ids = list(result.batch.selection_order)
        if len(ids) != quota:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Frozen V1 program selected fewer rows than the round budget",
                selected=len(ids),
                quota=quota,
            )
        unknown = sorted(set(ids) - set(context.view.data_ids))
        if unknown:
            raise BaselineError(Codes.INTEGRITY, "Program selected IDs outside its context", ids=unknown[:5])
        repeated = sorted(set(ids) & set(excluded_ids))
        if repeated:
            raise BaselineError(Codes.INTEGRITY, "Program selected already exposed IDs", ids=repeated[:5])
        return ids


class BackendTrainer:
    """Write selected records and call the ordinary backend."""

    def __init__(self, *, backend, config, records, output):
        self.backend = backend
        self.config = config
        self.records = {row["id"]: row for row in records}
        self.output = Path(output)

    def __call__(self, *, model_ref, ids, round_index, output, training_order=None, batch_manifest=None, resume=False):
        if not isinstance(model_ref, dict):
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "V1 trainer needs the full model reference, not an identity string",
                value=repr(model_ref),
            )
        if (getattr(self.backend,'kind',None)=='real'
                and isinstance(model_ref.get('model_ref'),dict)):
            from self_curate.contracts.parsing import model_ref as parse_parent_ref
            pinned_parent=parse_parent_ref(model_ref['model_ref'])
            if pinned_parent.model_hash!=model_ref.get('identity'):
                raise ValueError('Training parent identity differs from its pinned ModelRef before launch')
        if model_ref.get("adapter"):
            loaded_path = model_ref["adapter"]
        else:
            loaded_path = model_ref.get("base_path")
        if not loaded_path:
            raise BaselineError(Codes.INVALID_CONFIG, "V1 model reference has no base_path/adapter")
        missing = [sample_id for sample_id in ids if sample_id not in self.records]
        if missing:
            raise BaselineError(Codes.INTEGRITY, "Selected record is missing from the V1 record index", ids=missing[:5])
        round_dir = Path(output) / f"round-{round_index}"
        round_dir.mkdir(parents=True, exist_ok=True)
        data = round_dir / "selected.jsonl"
        if training_order is None:
            order = list(ids)
        else:
            if not isinstance(training_order, (list, tuple)):
                raise BaselineError(Codes.INTEGRITY, "training_order must be an explicit sequence")
            order = list(training_order)
        if not order:
            raise BaselineError(Codes.INTEGRITY, "training_order may not be empty")
        if len(order) != len(ids) or len(set(order)) != len(order) or set(order) != set(ids):
            raise BaselineError(Codes.INTEGRITY, "Training order differs from selected IDs or repeats records")
        rows = [self.records[sample_id] for sample_id in order]
        invocation = {"model": model_ref, "ids": list(ids), "order": order,
                      "rows": digest(rows), "config": digest(self.config), "batch": batch_manifest}
        request_path = round_dir / "v1-training-request.json"
        if request_path.exists():
            if read(request_path) != invocation:
                raise BaselineError(Codes.STALE_CACHE, "Training inputs/model/config changed during recovery")
            if not data.exists() or [row["id"] for row in read_jsonl(data)] != order:
                raise BaselineError(Codes.STALE_CACHE, "Saved training data/order changed")
            # Compare semantic rows as well as order; serialization is owned by write_jsonl.
            if read_jsonl(data) != rows:
                raise BaselineError(Codes.STALE_CACHE, "Saved training rows changed")
        else:
            if resume:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "No frozen training invocation to resume")
            write_jsonl(data, rows)
            write(request_path, invocation)
        if batch_manifest is not None:
            manifest_path = round_dir / "batch-manifest.json"
            if manifest_path.exists():
                if read(manifest_path) != batch_manifest:
                    raise BaselineError(Codes.STALE_CACHE, "Saved BatchManifest changed")
            elif resume:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Saved BatchManifest is missing")
            else:
                write(manifest_path, batch_manifest)
        job = {
            "job_id": f"v1-round-{round_index}",
            "model": self.config["model"],
            "init_model": model_ref,
            "domain": self.config.get("domains", [self.config["model"]])[0],
            "method": "v1",
            "seed": self.config["seed"],
            "ids": list(ids),
            "count": len(ids),
            "data": str(data.resolve()),
            "data_sha256": sha(data),
            "preview": False,
            "tokenized": True,
            "pool_max_length": self.config["training"].get("max_length"),
            "benchmarks": [],
            "supervised_tokens": (int(batch_manifest["supervised_tokens"]) if batch_manifest is not None else sum(int(row.get("supervised_tokens") or row.get("answer_tokens") or 0) for row in rows)),
            "learning_rate": self.config["training"].get("learning_rate"),
            "epochs": self.config["training"]["epochs"],
        }
        if resume and hasattr(self.backend, "prepare_training_resume"):
            self.backend.prepare_training_resume(job, self.config, round_dir)
        trained = self.backend.train(job, self.config, round_dir, resume=resume)
        # The backend must return both the canonical order from materialized
        # data and independent per-epoch/rank access evidence produced by the
        # trainer/loader path.  Never copy the planned order into the receipt.
        materialized_order = [row.get("id") for row in read_jsonl(data)]
        if materialized_order != order:
            raise BaselineError(Codes.INTEGRITY, "Materialized training data order changed")
        try:
            raw_evidence = validate_training_consumption(
                trained, expected_order=materialized_order)
        except ValueError as exc:
            raise BaselineError(
                Codes.INTEGRITY,
                "Trainer lacks valid independent training-consumption evidence: " + str(exc)) from exc
        consumption = dict(trained.get("training_consumption") or {})
        if batch_manifest is not None:
            if not isinstance(batch_manifest, dict):
                raise BaselineError(Codes.INTEGRITY, "BatchManifest must be an object")
            manifest_order = batch_manifest.get("training_order")
            if list(manifest_order or []) != materialized_order:
                raise BaselineError(
                    Codes.INTEGRITY,
                    "BatchManifest training_order differs from materialized training data")
            batch_id = batch_manifest.get("batch_id")
            manifest_digest = manifest_hash_for(batch_manifest)
            if consumption.get("batch_id") not in (None, batch_id):
                raise BaselineError(Codes.INTEGRITY, "Trainer consumption batch_id conflicts with BatchManifest")
            if consumption.get("batch_manifest_hash") not in (None, manifest_digest):
                raise BaselineError(Codes.INTEGRITY, "Trainer consumption manifest hash conflicts with BatchManifest")
            consumption["batch_id"] = batch_id
            consumption["batch_manifest_hash"] = manifest_digest
            try:
                validate_training_consumption(
                    {**trained, "training_consumption": consumption},
                    batch=batch_manifest,
                    expected_order=materialized_order)
            except ValueError as exc:
                raise BaselineError(
                    Codes.INTEGRITY,
                    "Trainer consumption evidence does not bind the BatchManifest: " + str(exc)) from exc
        checkpoints = trained.get("epoch_checkpoints") or []
        if not checkpoints:
            raise BaselineError(Codes.INTEGRITY, "V1 training returned no checkpoint")
        last = checkpoints[-1]
        model = last.get("model") or {}
        if model.get("adapter"):
            model_path = model["adapter"]
        elif model.get("base_path"):
            model_path = model["base_path"]
        else:
            raise BaselineError(Codes.INTEGRITY, "V1 checkpoint lacks base_path/adapter")
        model_hash = model.get("identity")
        if not model_path or not model_hash:
            raise BaselineError(Codes.INTEGRITY, "V1 training checkpoint lacks model identity")
        cost_file = Path(model_path) / "training-cost.json"
        if not cost_file.exists():
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "V1 checkpoint has no training-cost receipt",
                path=str(cost_file),
            )
        payload = read(cost_file)
        lora = self.config["training"].get("parameterization") == "lora"
        parent = model_ref.get("model_ref")
        if lora or (model.get("parent_identity") and parent):
            from self_curate.training.artifacts import checkpoint_fingerprint
            checkpoint_fp = checkpoint_fingerprint(Path(model_path))[0]
        if model.get("parent_identity") and parent:
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            parent_ref = parse_model_ref(parent)
            if parent_ref.model_hash != model_ref["identity"]:
                raise ValueError("Training parent identity differs from its pinned ModelRef")
            if model["parent_identity"] != model_ref["identity"]:
                raise ValueError("Checkpoint belongs to another training parent")
            updated = dict(parent)
            if lora:
                updated["adapter_hash"] = checkpoint_fp
            else:
                updated["weights_hash"] = checkpoint_fp
            child_ref = parse_model_ref(updated)
            # Keep the native checkpoint digest as provenance, not ModelRef identity.
            # The original checkpoint/cost/publication files remain untouched.
            model = dict(model, checkpoint_identity=model_hash,
                         identity=child_ref.model_hash,
                         model_hash=child_ref.model_hash,
                         weights_hash=child_ref.weights_hash,
                         adapter_hash=child_ref.adapter_hash,
                         parameterization=child_ref.parameterization,
                         model_ref=child_ref.to_dict())
            model_hash = child_ref.model_hash
        if lora:
            adapter_fp = checkpoint_fp
        cost = payload.get("monetary_cost")
        gpu_hours = payload.get("gpu_hours")
        if gpu_hours is None:
            raise BaselineError(Codes.INVALID_SCORE, "V1 cost receipt has no gpu_hours")
        cost_hash = sha(cost_file)
        return {
            "training_order": list(materialized_order),
            "training_consumption": consumption,
            "batch_manifest_hash": sha(manifest_path) if batch_manifest is not None else None,
            "batch_manifest_path": str(manifest_path.resolve()) if batch_manifest is not None else None,
            "model_ref": {
                **model, "identity": str(model_hash),
                **({"weights_hash": (parent or {}).get("weights_hash") or model.get("weights_hash") or model.get("base_identity"),
                    "adapter_hash": adapter_fp,
                    "parameterization": "lora"}
                   if self.config["training"].get("parameterization") == "lora"
                   else {}),
                "base_path": model.get("base_path"), "adapter": model.get("adapter"),
            },
            "model_hash": str(model_hash),
            "supervised_tokens": job["supervised_tokens"],
            "cost_usd": cost,
            "gpu_hours": gpu_hours,
            "cost_receipt_hash": cost_hash,
            "cost_receipt": str(cost_file.resolve()),
        }


class RefreshAdapter:
    """Call the real FocusedRefreshService with the frozen skill set."""

    def __init__(self, *, service, records, history, model_ref_for, feedback_ref, program_hash, branch_id="v1", backend="mock", initial_snapshot=None):
        from self_curate.data.outer_usage import OuterExposureHistory

        self.service = service
        self.records = tuple(records)
        self.history = history if history is not None else OuterExposureHistory(branch_id=branch_id, backend=backend)
        self.model_ref_for = model_ref_for
        self.feedback_ref = feedback_ref
        self.program_hash = program_hash
        self.initial_snapshot = initial_snapshot

    def __call__(self, *, model_ref, skills, excluded_ids, round_index, previous_refresh=None, training_records=()):
        from self_curate.data.outer_usage import OuterExposureHistory, parse_outer_exposures
        from self_curate.signals.io import read_records
        from self_curate.signals.metric_snapshot import MetricSnapshot
        if previous_refresh and previous_refresh.get("records_path"):
            if sha(previous_refresh["records_path"]) != previous_refresh["records_sha256"]:
                raise BaselineError(Codes.STALE_CACHE, "Previous refresh records changed")
            self.records = read_records(previous_refresh["records_path"])
        model = self.model_ref_for(model_ref)
        service = self.service(model) if callable(self.service) else self.service
        if service.scorer.model_ref != model:
            raise BaselineError(Codes.STALE_CACHE, "Refresh scorer must bind the updated model")
        history = (parse_outer_exposures(previous_refresh["exposure_history"])
                   if previous_refresh and previous_refresh.get("exposure_history") else self.history)
        if not isinstance(history, OuterExposureHistory):
            raise BaselineError(Codes.INVALID_CONFIG, "Refresh needs typed OuterExposureHistory")
        from self_curate.data.outer_usage import OuterTrainingExposure
        from self_curate.contracts import ArtifactRef
        events = {e.training_id:e for e in history.events}
        by_id = {r.data_id:r for r in self.records}
        for row in training_records:
            receipt_path = row.get("cost_receipt")
            if not receipt_path or sha(receipt_path) != row.get("cost_receipt_hash"):
                raise BaselineError(Codes.STALE_CACHE, "Refresh requires verified outer training receipts")
            cost = read(receipt_path)
            batch = row.get("batch_manifest")
            if not batch:
                raise BaselineError(Codes.INTEGRITY, "Outer exposure requires the saved BatchManifest")
            before_model = self.model_ref_for(row["model_before"])
            after_model = self.model_ref_for(row["model_after"])
            event = OuterTrainingExposure(
                training_id=f"v1-round-{row['round']}", attempt_id=f"v1-round-{row['round']}",
                handoff_hash=digest(batch),batch_id=batch["batch_id"],
                members=tuple((i,by_id[i].content_hash) for i in row["ids"]),
                starting_model_hash=before_model.model_hash,candidate_model_hash=after_model.model_hash,
                processed_supervised_tokens=int(cost["supervised_tokens"]),optimizer_steps=int(cost["global_step"]),
                receipt=ArtifactRef(Path(receipt_path).resolve().as_uri(),row["cost_receipt_hash"]),backend=history.backend)
            if event.training_id in events and events[event.training_id] != event:
                raise BaselineError(Codes.STALE_CACHE, "Outer exposure changed")
            events[event.training_id] = event
        history = replace(history,events=tuple(events.values()))
        if set(excluded_ids) - {i for e in history.events for i,_ in e.members}:
            raise BaselineError(Codes.INTEGRITY, "Excluded data lacks completed outer exposure evidence")
        self.history = history
        outer_round = int(round_index) + 1
        focus = SkillFocus(outer_round=outer_round, model_ref=model, skills=tuple(skills),
                           feedback=self.feedback_ref(model_ref, round_index),
                           rationale="V1 frozen program skill direction; no round_policy")
        excluded = set(excluded_ids)
        # Preserve the full pool, but only request scoring for unexposed records.
        eligible_records = tuple(r for r in self.records if r.data_id not in excluded)
        result = service.run_round(eligible_records, outer_round=outer_round, history=history, focus=focus)
        if result.status != "completed":
            raise BaselineError(Codes.BLOCKED_RESOURCE, "V1 refresh did not complete", status=result.status)
        updated = {r.data_id: r for r in result.records}
        self.records = tuple(updated.get(r.data_id, r) for r in self.records)
        previous = MetricSnapshot.from_dict(previous_refresh["snapshot"]) if previous_refresh and previous_refresh.get("snapshot") else self.initial_snapshot
        snapshot = build_snapshot(self.records, round_index=outer_round, model_hash=model.model_hash,
                                  program_hash=self.program_hash, exposure_hash=digest({"excluded": sorted(excluded)}), previous=previous)
        from self_curate.contracts import canonical_json
        # Keep the verified service directory immutable: publish the merged pool alongside it.
        records_path = result.output.with_name(result.output.name + "-v1-pool.jsonl")
        records_path.write_text("".join(canonical_json(r.to_dict()) + "\n" for r in self.records), encoding="utf-8")
        return {"plan_hash": result.plan.plan_hash, "metric_version": snapshot.snapshot_hash,
                "snapshot": snapshot, "exposure_history": history.to_dict(), "records_path": str(records_path.resolve()),
                "records_sha256": sha(records_path), "skills": tuple(focus.skills),
                "excluded_by_runner": sorted(excluded)}



def build_v1_runner(
    *,
    program: ProgramSpec,
    skill_catalog,
    pool_ids,
    total_budget,
    config,
    backend,
    records,
    context_for_round,
    refresh_service,
    model_ref_for,
    feedback_ref,
    output,
    initial_model_ref,
    initial_model_hash,
    resume=False,
    history=None,
    refresh_records=None,
    initial_metric_snapshot=None,
    refresh=True,
):
    selector = ProgramSelector(context_for_round)
    trainer = BackendTrainer(backend=backend, config=config, records=records, output=output)
    refresher = None
    if refresh:
        refresher = RefreshAdapter(
            service=refresh_service,
            records=refresh_records if refresh_records is not None else records,
            history=history,
            model_ref_for=model_ref_for,
            feedback_ref=feedback_ref,
            program_hash=program.recipe_hash,
            initial_snapshot=initial_metric_snapshot or getattr(context_for_round, "snapshot", None),
        )
    return V1Runner(
        program=program,
        skill_catalog=skill_catalog,
        pool_ids=pool_ids,
        total_budget=total_budget,
        selector=selector,
        trainer=trainer,
        refresher=refresher,
        output=output,
        initial_model_ref=initial_model_ref,
        initial_model_hash=initial_model_hash,
        resume=resume,
        refresh=refresh,
        initial_metric_snapshot=initial_metric_snapshot or getattr(context_for_round, "snapshot", None),
    )


def build_v0_runner(**kwargs):
    """V0 is the same fixed-program/training loop with no refresh stage."""
    kwargs["refresh"] = False
    if kwargs.get("initial_metric_snapshot") is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "V0 requires the initial frozen MetricSnapshot")
    return build_v1_runner(**kwargs)
