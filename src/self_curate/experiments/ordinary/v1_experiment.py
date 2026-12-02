"""V1 outer loop: fixed program, three select/train rounds, no acceptance.

Flow (V1 only):

    frozen program
      round 1: select unexposed -> SFT -> refresh frozen skill directions
      round 2: select unexposed -> SFT -> refresh
      round 3: select unexposed -> SFT -> report final model

The model is carried forward unconditionally: there is no accept/reject or
rollback in this module.  V0/V3 acceptance is untouched.  The selector, trainer
and refresher are injected so a CPU fixture can run the exact state machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.program import ProgramSpec
from self_curate.operators import ExecutionContext
from self_curate.search.skill_direction import SkillDirection, freeze_skill_direction

SCHEMA = "ordinary-v1-state-v1"
ROUNDS = 3


def split_round_budget(total, *, rounds=ROUNDS):
    if isinstance(total, bool) or not isinstance(total, int) or total < rounds:
        raise ValueError("total selection budget must be an integer >= rounds")
    base = total // rounds
    values = [base] * (rounds - 1) + [total - base * (rounds - 1)]
    if sum(values) != total:
        raise AssertionError("round budget split does not sum to the total")
    return values


@dataclass(frozen=True)
class RoundRecord:
    round_index: int
    model_before: object
    model_after: object
    model_hash_after: str
    ids: tuple[str, ...]
    quota: int
    supervised_tokens: int | None
    cost_usd: float | None
    metric_version: str | None
    refresh_skills: tuple[str, ...]
    cost_receipt_hash: str | None = None
    cost_receipt: str | None = None
    gpu_hours: float | None = None
    incremental_gpu_hours: float | None = None
    batch_manifest: dict | None = None
    batch_manifest_hash: str | None = None
    batch_manifest_path: str | None = None
    selection_order: tuple[str, ...] = ()
    training_order: tuple[str, ...] = ()

    def to_dict(self):
        return {
            "round": self.round_index,
            "model_before": self.model_before,
            "model_after": self.model_after,
            "model_hash_after": self.model_hash_after,
            "ids": list(self.ids),
            "quota": self.quota,
            "supervised_tokens": self.supervised_tokens,
            "cost_usd": self.cost_usd,
            "metric_version": self.metric_version,
            "refresh_skills": list(self.refresh_skills),
            "cost_receipt_hash": self.cost_receipt_hash,
            "cost_receipt": self.cost_receipt,
            "gpu_hours": self.gpu_hours,
            "incremental_gpu_hours": self.incremental_gpu_hours,
            "batch_manifest": self.batch_manifest,
            "batch_manifest_hash": self.batch_manifest_hash,
            "batch_manifest_path": self.batch_manifest_path,
            "selection_order": list(self.selection_order),
            "training_order": list(self.training_order),
        }


class V1Runner:
    def __init__(
        self,
        *,
        program: ProgramSpec,
        skill_catalog,
        pool_ids,
        total_budget,
        selector,
        trainer,
        refresher,
        output,
        initial_model_ref,
        initial_model_hash,
        resume=False,
        refresh=True,
        initial_metric_snapshot=None,
    ):
        if not isinstance(program, ProgramSpec):
            raise TypeError("V1Runner needs a validated ProgramSpec")
        self.program = program
        self.direction: SkillDirection = freeze_skill_direction(program, skill_catalog=skill_catalog)
        self.pool_ids = tuple(pool_ids)
        if len(set(self.pool_ids)) != len(self.pool_ids):
            raise ValueError("pool_ids must be unique")
        self.round_budgets = split_round_budget(total_budget)
        self.selector = selector
        self.trainer = trainer
        self.refresher = refresher
        self.output = Path(output)
        self.state_path = self.output / "v1-state.json"
        self.initial_model_ref = initial_model_ref
        self.initial_model_hash = str(initial_model_hash)
        self.resume = bool(resume)
        self.refresh = bool(refresh)
        self.mode = "v1" if self.refresh else "v0"
        self.initial_metric_snapshot = initial_metric_snapshot
        if not self.refresh and initial_metric_snapshot is None:
            raise ValueError("V0 needs the initial frozen metric snapshot; no-refresh does not mean 'no metrics'")
        self.records: list[RoundRecord] = []
        self.exposed: set[str] = set()
        self.model_ref = self.initial_model_ref
        self.spent_cost = 0.0
        self.last_refresh = None
        self.pending = None
        self.cumulative_gpu_hours = 0.0
        self.in_progress = None

    # -- state ---------------------------------------------------------
    def _expected_header(self):
        return {
            "schema": SCHEMA,
            "mode": self.mode,
            "refresh": self.refresh,
            "program_hash": self.program.recipe_hash,
            "direction_hash": self.direction.direction_hash,
            "pool_fingerprint": digest(list(self.pool_ids)),
            "total_budget": sum(self.round_budgets),
            "round_budgets": list(self.round_budgets),
            "initial_model_hash": self.initial_model_hash,
            "initial_metric_hash": getattr(self.initial_metric_snapshot, "snapshot_hash", self.initial_metric_snapshot if isinstance(self.initial_metric_snapshot, str) else None),
        }

    def _load(self):
        if not self.state_path.exists():
            if self.resume:
                raise FileNotFoundError(f"resume requested but {self.state_path} is missing")
            return
        if not self.resume:
            raise FileExistsError(f"{self.state_path} exists; pass resume=True or choose a fresh output")
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        saved_snapshot = payload.get("initial_metric_snapshot")
        if saved_snapshot is not None:
            from self_curate.signals.metric_snapshot import MetricSnapshot

            self.initial_metric_snapshot = MetricSnapshot.from_dict(saved_snapshot)
        expected = self._expected_header()
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"V1 resume state changed {key}: {payload.get(key)!r} != {value!r}")
        self.records = [
            RoundRecord(
                round_index=row["round"],
                model_before=row["model_before"],
                model_after=row["model_after"],
                model_hash_after=row["model_hash_after"],
                ids=tuple(row["ids"]),
                quota=int(row["quota"]),
                supervised_tokens=row.get("supervised_tokens"),
                cost_usd=row.get("cost_usd"),
                metric_version=row.get("metric_version"),
                refresh_skills=tuple(row.get("refresh_skills") or ()),
                cost_receipt_hash=row.get("cost_receipt_hash"),
                cost_receipt=row.get("cost_receipt"),
                gpu_hours=row.get("gpu_hours"),
                incremental_gpu_hours=row.get("incremental_gpu_hours"),
                batch_manifest=row.get("batch_manifest"),
                batch_manifest_hash=row.get("batch_manifest_hash"),
                batch_manifest_path=row.get("batch_manifest_path"),
                selection_order=tuple(row.get("selection_order") or ()),
                training_order=tuple(row.get("training_order") or ()),
            )
            for row in payload["rounds"]
        ]
        if [row.round_index for row in self.records] != list(range(1, len(self.records) + 1)):
            raise ValueError("V1 resume rounds are not contiguous")
        for row in self.records:
            if row.cost_receipt_hash:
                from self_curate.baselines.common import sha256_file

                if not row.cost_receipt or not Path(row.cost_receipt).exists():
                    raise FileNotFoundError(f"V1 cost receipt is missing for round {row.round_index}")
                if sha256_file(row.cost_receipt) != row.cost_receipt_hash:
                    raise ValueError(f"V1 cost receipt changed for round {row.round_index}")
            if row.batch_manifest_hash:
                from self_curate.baselines.common import sha256_file

                if not row.batch_manifest_path or not Path(row.batch_manifest_path).exists():
                    raise FileNotFoundError(f"V1 batch manifest is missing for round {row.round_index}")
                if sha256_file(row.batch_manifest_path) != row.batch_manifest_hash:
                    raise ValueError(f"V1 batch manifest changed for round {row.round_index}")
            overlap = self.exposed.intersection(row.ids)
            if overlap:
                raise ValueError(f"V1 resume state repeats exposed IDs: {sorted(overlap)}")
            self.exposed.update(row.ids)
            self.model_ref = row.model_after
            self.spent_cost += float(row.cost_usd or 0)
            self.cumulative_gpu_hours += float(row.gpu_hours or 0)
        self.pending = payload.get("pending_refresh")
        self.in_progress = payload.get("in_progress")
        if self.refresher is not None and self.initial_metric_snapshot is not None:
            self.refresher.initial_snapshot = self.initial_metric_snapshot
        if self.pending and self.pending.get("round") != len(self.records) + 1:
            raise ValueError("V1 pending refresh does not follow the completed rounds")
        if self.pending:
            row = self.pending["record"]
            self.exposed.update(row["ids"])
            self.model_ref = row["model_after"]
            self.spent_cost += float(row.get("cost_usd") or 0)
            self.cumulative_gpu_hours += float(row.get("gpu_hours") or 0)
            self.last_refresh = payload.get("last_refresh")
            self._verify_saved_files(row)
        else:
            self.last_refresh = payload.get("last_refresh")
        header_model = payload.get("current_model_ref")
        if header_model is not None and header_model != self.model_ref:
            raise ValueError("V1 resume current model differs from the last round")

    @staticmethod
    def _verify_saved_files(row):
        from .common import sha
        for path_key, hash_key in (("batch_manifest_path","batch_manifest_hash"),("cost_receipt","cost_receipt_hash")):
            expected = row.get(hash_key)
            if expected and (not row.get(path_key) or not Path(row[path_key]).is_file() or sha(row[path_key]) != expected):
                raise ValueError(f"Saved {path_key} changed or is missing")

    def _save(self):
        payload = {
            **self._expected_header(),
            "skill_direction": self.direction.to_dict(),
            "current_model_ref": self.model_ref,
            "exposed_ids": sorted(self.exposed),
            "spent_cost_usd": self.spent_cost,
            "total_gpu_hours": self.cumulative_gpu_hours,
            "initial_metric_snapshot": (self.initial_metric_snapshot.to_dict()
                                        if hasattr(self.initial_metric_snapshot, "to_dict") else None),
            "last_refresh": self.last_refresh,
            "pending_refresh": self.pending,
            "in_progress": self.in_progress,
            "rounds": [row.to_dict() for row in self.records],
            "complete": len(self.records) == ROUNDS,
            "acceptance": "not_applied_v1_carries_model_forward",
        }
        self.output.mkdir(parents=True, exist_ok=True)
        from self_curate.training.recovery import atomic_json
        atomic_json(self.state_path, payload)

    # -- execution -----------------------------------------------------
    def _validate_selection(self, ids, *, quota):
        ids = list(ids)
        if len(ids) != quota:
            raise ValueError(f"selector returned {len(ids)} IDs, expected {quota}")
        if len(set(ids)) != len(ids):
            raise ValueError("selector returned duplicate IDs")
        unknown = [item for item in ids if item not in set(self.pool_ids)]
        if unknown:
            raise ValueError(f"selector returned IDs outside the pool: {unknown[:5]}")
        repeated = sorted(set(ids) & self.exposed)
        if repeated:
            raise ValueError(f"selector reused exposed IDs: {repeated[:5]}")
        return tuple(ids)

    def _refresh_and_finish(self, round_index, record):
        if not self.refresh:
            metric_version = getattr(self.initial_metric_snapshot, "snapshot_hash", None)
            if metric_version is None:
                raise ValueError("V0 initial metric snapshot has no snapshot_hash")
            completed = replace(record, metric_version=metric_version, refresh_skills=())
            self.records.append(completed)
            self.pending = None
            self._save()
            return
        import inspect
        extra = {"previous_refresh": self.last_refresh} if "previous_refresh" in inspect.signature(self.refresher).parameters else {}
        if "training_records" in inspect.signature(self.refresher).parameters:
            extra["training_records"] = [r.to_dict() for r in self.records] + [record.to_dict()]
        refreshed = self.refresher(
            model_ref=record.model_after,
            skills=self.direction.skills,
            excluded_ids=tuple(sorted(self.exposed)),
            round_index=round_index,
            **extra,
        )
        if not isinstance(refreshed, dict) or not refreshed.get("metric_version"):
            raise ValueError("refresher must return metric_version")
        metric_version = str(refreshed["metric_version"])
        refresh_skills = tuple(sorted(refreshed.get("skills") or self.direction.skills))
        if not set(refresh_skills).issubset(set(self.direction.skills)):
            raise ValueError("refresher changed the frozen skill direction")
        stored = {k: v for k, v in refreshed.items() if k != "records"}
        snapshot = stored.get("snapshot")
        if hasattr(snapshot, "to_dict"):
            stored["snapshot"] = snapshot.to_dict()
        self.last_refresh = stored
        completed = replace(record, metric_version=metric_version, refresh_skills=refresh_skills)
        self.records.append(completed)
        self.pending = None
        self._save()

    def run(self):
        self._load()
        for round_index in range(len(self.records) + 1, ROUNDS + 1):
            if self.pending is not None:
                if self.pending["round"] != round_index:
                    raise ValueError("V1 pending refresh belongs to another round")
                record = self._record_from_pending(self.pending)
                if round_index < ROUNDS:
                    self._refresh_and_finish(round_index, record)
                else:
                    if not self.refresh:
                        record = replace(record, metric_version=getattr(self.initial_metric_snapshot, "snapshot_hash", None), refresh_skills=())
                    self.records.append(record)
                    self.pending = None
                    self._save()
                continue
            quota = self.round_budgets[round_index - 1]
            if self.in_progress is not None:
                if self.in_progress["round"] != round_index:
                    raise ValueError("V1 in-progress training belongs to another round")
                ids = tuple(self.in_progress["ids"])
                training_order = tuple(self.in_progress["training_order"])
                self._validate_selection(ids, quota=quota)
                if len(training_order) != len(ids) or set(training_order) != set(ids):
                    raise ValueError("In-progress training order changed")
                batch = None
                before = self.in_progress["model_before"]
                trained = self.trainer(
                    model_ref=before,
                    ids=training_order,
                    round_index=round_index,
                    output=self.output,
                    training_order=training_order,
                    batch_manifest=self.in_progress.get("batch_manifest"),
                    resume=True,
                )
            else:
                selected = self.selector(
                    program=self.program,
                    round_index=round_index,
                    model_ref=self.model_ref,
                    excluded_ids=tuple(sorted(self.exposed)),
                    quota=quota,
                    refresh=self.last_refresh,
                )
                ids = self._validate_selection(selected, quota=quota)
                batch = getattr(self.selector, "last_batch", None)
                training_order = tuple(batch.training_order) if batch is not None else ids
                if set(training_order) != set(ids) or len(training_order) != len(ids):
                    raise ValueError("training_order does not match the selected IDs")
                before = self.model_ref
                self.in_progress = {
                    "round": round_index,
                    "ids": list(ids),
                    "training_order": list(training_order),
                    "model_before": before,
                    "batch_manifest": batch.to_dict() if batch is not None else None,
                }
                self._save()
                trained = self.trainer(
                    model_ref=before,
                    ids=training_order,
                    round_index=round_index,
                    output=self.output,
                    training_order=training_order,
                    batch_manifest=batch.to_dict() if batch is not None else None,
                    resume=False,
                )
            saved_manifest = self.in_progress.get("batch_manifest")
            self.in_progress = None
            if not isinstance(trained, dict) or not trained.get("model_ref") or not trained.get("model_hash"):
                raise ValueError("trainer must return model_ref and model_hash")
            before = self.model_ref
            self.model_ref = trained["model_ref"]
            self.exposed.update(ids)
            self.spent_cost += float(trained.get("cost_usd") or 0)
            round_gpu = float(trained.get("gpu_hours") or 0)
            self.cumulative_gpu_hours += round_gpu
            record = RoundRecord(
                round_index=round_index,
                model_before=before,
                model_after=self.model_ref,
                model_hash_after=str(trained["model_hash"]),
                ids=ids,
                quota=quota,
                supervised_tokens=trained.get("supervised_tokens"),
                cost_usd=trained.get("cost_usd"),
                metric_version=None,
                refresh_skills=(),
                cost_receipt_hash=trained.get("cost_receipt_hash"),
                cost_receipt=trained.get("cost_receipt"),
                gpu_hours=round_gpu,
                incremental_gpu_hours=round_gpu,
                batch_manifest=batch.to_dict() if batch is not None else saved_manifest,
                selection_order=tuple(ids),
                training_order=tuple(training_order),
                batch_manifest_hash=trained.get("batch_manifest_hash"),
                batch_manifest_path=trained.get("batch_manifest_path"),
            )
            self.pending = {"round": round_index, "record": record.to_dict()}
            self._save()
            if round_index < ROUNDS:
                self._refresh_and_finish(round_index, record)
            else:
                if not self.refresh:
                    record = replace(record, metric_version=getattr(self.initial_metric_snapshot, "snapshot_hash", None), refresh_skills=())
                self.records.append(record)
                self.pending = None
                self._save()
            if self.program.recipe_hash != self._expected_header()["program_hash"]:
                raise AssertionError("V1 program changed during the loop")
        return self.state_path

    def _record_from_pending(self, pending):
        row = pending["record"]
        return RoundRecord(
            round_index=row["round"],
            model_before=row["model_before"],
            model_after=row["model_after"],
            model_hash_after=row["model_hash_after"],
            ids=tuple(row["ids"]),
            quota=int(row["quota"]),
            supervised_tokens=row.get("supervised_tokens"),
            cost_usd=row.get("cost_usd"),
            metric_version=row.get("metric_version"),
            refresh_skills=tuple(row.get("refresh_skills") or ()),
            cost_receipt_hash=row.get("cost_receipt_hash"),
            cost_receipt=row.get("cost_receipt"),
            gpu_hours=row.get("gpu_hours"),
            incremental_gpu_hours=row.get("incremental_gpu_hours"),
            batch_manifest=row.get("batch_manifest"),
            batch_manifest_hash=row.get("batch_manifest_hash"),
            batch_manifest_path=row.get("batch_manifest_path"),
            selection_order=tuple(row.get("selection_order") or ()),
            training_order=tuple(row.get("training_order") or ()),
        )


def summarize(state_path):
    payload = json.loads(Path(state_path).read_text(encoding="utf-8"))
    return {
        "program_hash": payload["program_hash"],
        "direction_hash": payload["direction_hash"],
        "model_refs": [row["model_after"] for row in payload["rounds"]],
        "ids": [row["ids"] for row in payload["rounds"]],
        "exposed": len(payload["exposed_ids"]),
        "complete": payload["complete"],
        "spent_cost_usd": payload["spent_cost_usd"],
    }
