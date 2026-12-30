"""V3 orchestration: Lopt policy -> refresh -> <=5 inner attempts -> outer train.

This module is deliberately an orchestration adapter, not a second search
implementation.  ``inner_factory`` is expected to return the project's existing
``InnerSearch`` (or an object with the same ``run``/``result`` contract);
``outer_train`` is expected to be the existing outer training/acceptance
adapter.  All experimental decisions (round budgets, inner mode, acceptance
policy) are explicit protocol fields; there are no approval defaults.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from contextlib import nullcontext
from pathlib import Path

from self_curate.contracts import ArtifactRef, digest
from self_curate.contracts.program import ProgramSpec, parse_program
from self_curate.experiments.ordinary.observability import current_observer
from self_curate.search.skill_direction import SkillDirection, freeze_skill_direction
from types import SimpleNamespace

SCHEMA = "ordinary-v3-state-v1"


def _canonical_model_value(value):
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _model_identity(value):
    value = _canonical_model_value(value)
    if not isinstance(value, dict):
        return None
    for key in ("identity", "model_hash"):
        if isinstance(value.get(key), str) and value[key]:
            return value[key]
    nested = value.get("model_ref")
    if isinstance(nested, dict):
        for key in ("identity", "model_hash", "weights_hash", "adapter_hash"):
            if isinstance(nested.get(key), str) and nested[key]:
                return nested[key]
    for key in ("weights_hash", "adapter_hash"):
        if isinstance(value.get(key), str) and value[key]:
            return value[key]
    return None


def validate_trained_receipt(trained, *, batch, round_index, program_hash,
                             model_before):
    """Bind one training receipt to the exact selected best and parent model.

    This is the shared resume/first-run gate before any acceptance decision,
    model promotion or success publication.  It requires the trainer's
    canonical order, independent epoch/rank consumption evidence, parent model
    identity, round/attempt/program evidence and a checksummed cost receipt.
    """
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.experiments.ordinary.training_consumption import (
        model_ref_identity, validate_training_consumption,
    )
    if not isinstance(trained, dict):
        raise ValueError("Trained receipt must be an object")
    if trained.get("training_complete") is not True:
        raise ValueError("Trained receipt is incomplete")
    try:
        consumption = validate_training_consumption(trained, batch=batch)
    except ValueError as exc:
        raise ValueError("Invalid training consumption evidence: " + str(exc)) from exc
    metadata = trained.get("evidence")
    if (not isinstance(metadata, dict)
            or metadata.get("round") != round_index
            or metadata.get("attempt") != "best"
            or metadata.get("program_hash") != program_hash):
        raise ValueError(
            "Trained receipt round/attempt/program evidence differs from the selected best")
    before = trained.get("model_before")
    if before is None:
        raise ValueError("Trained receipt lacks model_before binding")
    if digest(_canonical_model_value(before)) != digest(_canonical_model_value(model_before)):
        raise ValueError("Trained receipt model_before differs from the current round model")
    model_ref = trained.get("model_ref")
    model_hash = trained.get("model_hash")
    if not isinstance(model_ref, dict) or not isinstance(model_hash, str) or not model_hash:
        raise ValueError("Trained receipt lacks a complete model_ref/model_hash")
    reference_identity = model_ref_identity(model_ref)
    if reference_identity is None or str(reference_identity) != str(model_hash):
        raise ValueError("Trained receipt model_hash differs from model_ref identity")
    cost_path = trained.get("cost_receipt")
    cost_hash = trained.get("cost_receipt_hash")
    if (not isinstance(cost_path, str) or not cost_path
            or not isinstance(cost_hash, str) or not cost_hash):
        raise ValueError("Trained receipt lacks an explicit cost receipt path/hash")
    cost_file = Path(cost_path)
    if not cost_file.is_file() or sha(cost_file) != cost_hash:
        raise ValueError("Trained receipt cost receipt is missing or changed")
    try:
        cost_body = read(cost_file)
    except Exception as exc:
        raise ValueError("Trained receipt cost is unreadable") from exc
    if not isinstance(cost_body, dict):
        raise ValueError("Trained receipt cost must be an object")
    if "gpu_hours" in trained and trained.get("gpu_hours") != cost_body.get("gpu_hours"):
        raise ValueError("Trained receipt gpu_hours differs from cost receipt")
    if "cost_usd" in trained and trained.get("cost_usd") != cost_body.get("monetary_cost"):
        raise ValueError("Trained receipt cost_usd differs from cost receipt")
    if "training_cost" in model_ref and model_ref.get("training_cost") is not None:
        if digest(_canonical_model_value(model_ref["training_cost"])) != digest(
                _canonical_model_value(cost_body)):
            raise ValueError("Trained receipt model_ref.training_cost differs from cost receipt")
    return {
        **consumption,
        "consumed_order_hash": consumption["manifest_order_hash"],
        "trained_model_ref": model_ref,
        "trained_model_hash": model_hash,
        "cost_receipt": cost_path,
        "cost_receipt_hash": cost_hash,
    }


def snapshot_metric_versions(snapshot, *, s0_model_hash=None):
    """Exact per-sample/per-metric provenance from the frozen snapshot cells.

    Signal tuple order is a storage detail and must not decide whether a metric
    is labelled s0 or a later accepted model.  The snapshot mapping is the
    authoritative read source for the round.
    """
    result = {}
    for data_id, row in snapshot.mapping.items():
        out = {}
        for metric in ("nll", "entropy"):
            entry = row.get(metric)
            if entry is None:
                candidates = sorted(key for key in row if key.startswith(metric + "@"))
                entry = row.get(candidates[0]) if candidates else None
            if entry is None:
                continue
            source = "s0" if entry.model_hash == s0_model_hash else entry.model_hash
            out[metric] = source
            pentry = row.get(metric + "_percentile")
            if pentry is not None:
                out[metric + "_percentile"] = (
                    "s0" if pentry.model_hash == s0_model_hash else pentry.model_hash)
            else:
                out[metric + "_percentile"] = source
        if out:
            result[data_id] = out
    return result


def validate_snapshot_history_state(payload, *, variant):
    """Validate persisted per-round metric snapshots for a saved state.

    Used by V3 resume/load and by completed-state shortcuts so an old or
    tampered state with missing/truncated snapshot history cannot be accepted
    merely because a previous writer marked ``complete=true``.
    """
    from self_curate.signals.metric_snapshot import MetricSnapshot
    history = payload.get("snapshot_history")
    needs_history = bool(payload.get("shared_init")) or variant in (
        "v0", "v1", "v3_no_trace", "v3")
    if needs_history and (not isinstance(history, list) or not history):
        raise ValueError("Saved state is missing its metric snapshot history")
    if not isinstance(history, list) or not history:
        return None, []
    snapshots = []
    for item in history:
        if not isinstance(item, dict) or not isinstance(item.get("snapshot"), dict):
            raise ValueError("Saved metric snapshot history entry is malformed")
        snapshot = MetricSnapshot.from_dict(item["snapshot"])
        round_no = int(item.get("round", 0))
        if round_no < 1 or snapshot.round_index != round_no:
            raise ValueError("Saved metric snapshot round identity changed")
        snapshots.append((round_no, snapshot))
    rounds_present = [round_no for round_no, _ in snapshots]
    if rounds_present != list(range(1, len(rounds_present) + 1)):
        raise ValueError("Saved metric snapshot history rounds are not contiguous")
    rounds = payload.get("rounds") or []
    if variant == "v0":
        if rounds_present != [1]:
            raise ValueError("v0 must retain exactly the frozen round-1 S0 snapshot")
    else:
        completed = len(rounds)
        if rounds_present[-1] not in (completed, completed + 1):
            raise ValueError(
                "Saved metric snapshot history does not match completed rounds: "
                f"{rounds_present} vs completed={completed}")
    last = snapshots[-1][1]
    if last.snapshot_hash != payload.get("metric_snapshot_hash"):
        raise ValueError("Saved metric snapshot hash differs from state")
    shared_init = payload.get("shared_init") or {}
    if shared_init:
        from self_curate.experiments.ordinary.ablation_shared import load_s0_snapshot
        try:
            s0_snapshot = load_s0_snapshot(shared_init)
        except Exception as exc:
            raise ValueError("Saved state cannot validate frozen shared S0 snapshot: "
                             + str(exc)) from exc
        if snapshots[0][1].snapshot_hash != s0_snapshot.snapshot_hash:
            raise ValueError("Saved round-1 metric snapshot differs from frozen shared S0")
    return last, list(history)


class V3BudgetBlocked(RuntimeError):
    """A shared API/tool budget refusal, not a selection-program failure."""

    def __init__(self, status, round_index, detail):
        super().__init__(status + " at round " + str(round_index) + ": " + str(detail))
        self.status = status
        self.round_index = int(round_index)
        self.detail = str(detail)


class V3RoundBlocked(RuntimeError):
    """No feasible/comparable batch after the fixed inner attempts."""

    def __init__(self, round_index, attempts):
        super().__init__("blocked_no_feasible_batch at round " + str(round_index))
        self.round_index = int(round_index)
        self.attempts = list(attempts)


class _SavedBatch:
    """Rebuild the exact saved BatchManifest view without a new search call."""

    def __init__(self, value):
        self.value = dict(value)
        self.batch_id = value["batch_id"]
        self.training_order = tuple(value["training_order"])

    def to_dict(self):
        return dict(self.value)


class _SavedCandidate:
    def __init__(self, record):
        candidate = record["candidate"]
        self.score = candidate.get("score")
        self.request = SimpleNamespace(batch=_SavedBatch(candidate["batch"]))
        self.validation = SimpleNamespace(status=candidate.get("validation_status"))

    @property
    def feasible(self):
        return self.validation.status == "valid"


@dataclass(frozen=True)
class V3Protocol:
    rounds: int
    round_budgets: tuple[int, ...]
    max_inner_attempts: int
    inner_mode: str
    acceptance_policy: ArtifactRef
    epoch_policy: dict
    dev_count: int
    improvement_threshold: float
    synthetic_interaction: bool = False

    def __post_init__(self):
        if self.synthetic_interaction:
            if self.rounds != 1 or self.max_inner_attempts != 2:
                raise ValueError("Synthetic interaction check is one round with two evaluated attempts")
        elif self.rounds != 3:
            raise ValueError("V3 is fixed to three outer rounds")
        if len(self.round_budgets) != self.rounds or any(type(v) is not int or v < 1 for v in self.round_budgets):
            raise ValueError("V3 needs one explicit positive selection budget per round")
        if not self.synthetic_interaction and self.max_inner_attempts != 5:
            raise ValueError("V3 needs exactly five inner attempts (user-confirmed protocol)")
        if self.inner_mode not in ("nice", "candidate_sft"):
            raise ValueError("V3 inner_mode must be explicitly nice or candidate_sft")
        if not isinstance(self.acceptance_policy, ArtifactRef):
            raise ValueError("V3 acceptance policy must be an explicit ArtifactRef")
        if not isinstance(self.epoch_policy, dict) or not self.epoch_policy:
            raise ValueError("V3 epoch policy is a required protocol field")
        if type(self.dev_count) is not int or self.dev_count < 1:
            raise ValueError("V3 dev_count is a required positive protocol field")
        if not 0 <= self.improvement_threshold < 1:
            raise ValueError("V3 improvement_threshold is a required protocol field")

    def to_dict(self):
        return {"rounds": self.rounds, "round_budgets": list(self.round_budgets),
                "max_inner_attempts": self.max_inner_attempts, "inner_mode": self.inner_mode,
                **({"synthetic_interaction": True} if self.synthetic_interaction else {}),
                "acceptance_policy": self.acceptance_policy.to_dict(), "epoch_policy": self.epoch_policy,
                "dev_count": self.dev_count, "improvement_threshold": self.improvement_threshold}


class V3Runner:
    def __init__(self, *, program: ProgramSpec, skill_catalog, pool_ids, protocol: V3Protocol,
                 policy_provider, refresh_service, inner_factory, outer_train, acceptance,
                 output, initial_model_ref, initial_model_hash, resume=False,
                 model_sync=None, variant="v3", fixed_factory=None, s0_refresh=None,
                 shared_init=None, ablation_profile=None, plan_hash=None,
                 branch_key=None, restored_refresh_view=None, snapshot_sync=None):
        if not isinstance(program, ProgramSpec):
            raise TypeError("V3 needs the same validated initial ProgramSpec as V0/V1")
        if not isinstance(protocol, V3Protocol):
            raise TypeError("V3 needs an explicit V3Protocol")
        for name, value in (("policy_provider", policy_provider), ("outer_train", outer_train),
                            ("acceptance", acceptance)):
            if not callable(value):
                raise TypeError(f"V3 {name} must be callable")
        fixed = str(variant) in ("v0", "v1")
        if fixed and not callable(fixed_factory):
            raise TypeError("Fixed ablations need an explicit fixed_execution factory")
        if (not fixed) and not callable(inner_factory):
            raise TypeError("V3 search needs an inner_factory")
        if (not fixed) and not callable(refresh_service):
            raise TypeError("V3 search needs a refresh_service")
        if str(variant) == "v0" and not callable(s0_refresh):
            raise TypeError("v0 needs an explicit frozen S0 refresh context")
        self.program = program
        self.direction: SkillDirection = freeze_skill_direction(program, skill_catalog=skill_catalog)
        self.pool_ids = tuple(pool_ids)
        if len(set(self.pool_ids)) != len(self.pool_ids):
            raise ValueError("V3 pool IDs must be unique")
        self.protocol = protocol
        self.policy_provider = policy_provider
        self.refresh_service = refresh_service
        self.inner_factory = inner_factory
        self.outer_train = outer_train
        self.acceptance = acceptance
        self.model_sync = model_sync
        self.output = Path(output)
        self.initial_model_ref = initial_model_ref
        self.initial_model_hash = str(initial_model_hash)
        self.resume = bool(resume)
        self.variant = str(variant)
        if self.variant not in ("v0", "v1", "v3_no_trace", "v3"):
            raise ValueError("Unknown ablation variant: " + self.variant)
        self.fixed = self.variant in ("v0", "v1")
        self.fixed_factory = fixed_factory
        self.s0_refresh = s0_refresh
        self.shared_init = dict(shared_init or {})
        self.snapshot_sync = snapshot_sync
        self.metric_snapshot = None
        self.snapshot_history = []
        if self.shared_init:
            from self_curate.experiments.ordinary.ablation_shared import (
                load_s0_snapshot,
            )
            self.metric_snapshot = load_s0_snapshot(self.shared_init)
            self.snapshot_history = [{
                "round": 1, "snapshot": self.metric_snapshot.to_dict()}]
        self.ablation_profile = ablation_profile
        self.plan_hash = plan_hash
        self.branch_key = branch_key
        self.restored_refresh_view = restored_refresh_view
        if self.fixed:
            # P0 is the frozen shared program; never ask Lopt for a revision.
            self._fixed_program = program
        else:
            self._fixed_program = None
        self._sync_snapshot()
        self.state_path = self.output / "v3-state.json"
        self.current = initial_model_ref
        self.exposed: set[str] = set()
        self.rounds: list[dict] = []
        self.attempts: list[dict] = []
        self.blocked = None

    def _sync_snapshot(self):
        """Expose the currently visible bound snapshot to the production runtime."""
        if callable(self.snapshot_sync) and self.metric_snapshot is not None:
            self.snapshot_sync(self.metric_snapshot)

    def _header(self):
        header = {"schema": SCHEMA, "program_hash": self.program.recipe_hash,
                  "direction_hash": self.direction.direction_hash,
                  "pool_fingerprint": digest(list(self.pool_ids)),
                  "initial_model_hash": self.initial_model_hash,
                  "protocol": self.protocol.to_dict()}
        if self.ablation_profile or self.shared_init or self.variant != "v3":
            header.update({
                "ablation_profile": self.ablation_profile,
                "selection_rule": ("fixed_program" if self.fixed
                                   else "evaluated_best"),
                "shared_init_hash": (self.shared_init.get("manifest_hash")
                                     if self.shared_init else None),
                "plan_hash": self.plan_hash,
                "branch_key": self.branch_key,
            })
        return header

    def _restored_snapshot_refresh(self, round_index):
        from types import SimpleNamespace
        from dataclasses import replace
        from collections.abc import Mapping
        from self_curate.experiments.ordinary.v1_factory import SnapshotView

        restored_view = None
        restored_signals = None

        def focus(template):
            nonlocal restored_view, restored_signals
            view, signals = None, None
            if callable(getattr(self, "restored_refresh_view", None)):
                restored = self.restored_refresh_view(round_index)
                if isinstance(restored, tuple) and len(restored) == 2:
                    view, signals = restored
                else:
                    view = restored
            restored_view, restored_signals = view, signals
            result = replace(template, view=SnapshotView(
                view if view is not None else template.view,
                self.metric_snapshot, allow_model_mismatch=False))
            if signals is not None:
                result = replace(result, signals=tuple(signals))
            return result

        # Resume may restore several completed rounds before advancing to the
        # next round.  A refresh adapter kept in memory must carry the exact
        # restored merged record view forward, otherwise a later round would
        # score/merge from only the initial M0 records and lose earlier-round
        # frozen cells.  Rebuild the adapter's evolving state from the same
        # checksum-verified saved refresh outputs used for flow verification.
        if callable(getattr(self, "restored_refresh_view", None)):
            restored = self.restored_refresh_view(round_index)
            view = restored[0] if isinstance(restored, tuple) and len(restored) == 2 else restored
            restored_view = view
            if isinstance(restored, tuple) and len(restored) == 2:
                restored_signals = restored[1]
            mapping = getattr(view, "_records", None)
            if isinstance(mapping, Mapping) and hasattr(self.refresh_service, "records"):
                records = tuple(mapping.values())
                if records:
                    self.refresh_service.records = records
            if self.metric_snapshot is not None and hasattr(self.refresh_service, "_last_versions"):
                first = ((self.snapshot_history[0].get("snapshot") or {})
                         if self.snapshot_history else {})
                s0_hash = first.get("model_hash") or self.metric_snapshot.model_hash
                self.refresh_service._last_versions = snapshot_metric_versions(
                    self.metric_snapshot, s0_model_hash=s0_hash)

        def focused_context(template):
            view, signals = restored_view, restored_signals
            if view is None:
                restored = self.restored_refresh_view(round_index)
                if isinstance(restored, tuple) and len(restored) == 2:
                    view, signals = restored
                else:
                    view = restored
            result = replace(template, view=SnapshotView(
                view if view is not None else template.view,
                self.metric_snapshot, allow_model_mismatch=False))
            if signals is not None:
                result = replace(result, signals=tuple(signals))
            return result

        return SimpleNamespace(
            focused_context=focused_context,
            metrics_source="refreshed",
            metric_versions={},
            refreshed=(),
            snapshot=self.metric_snapshot,
            allow_model_mismatch=False,
            status="completed")

    def _save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        from self_curate.training.recovery import atomic_json
        atomic_json(self.state_path, {**self._header(), "current_model": self.current,
                                      "exposed_ids": sorted(self.exposed),
                                      "rounds": self.rounds, "attempts": self.attempts,
                                      "blocked": self.blocked,
                                      "ablation_variant": self.variant,
                                      "ablation_profile": self.ablation_profile,
                                      "plan_hash": self.plan_hash,
                                      "branch_key": self.branch_key,
                                      "shared_init": self.shared_init,
                                      "snapshot_history": self.snapshot_history,
                                      "metric_snapshot_hash": (
                                          self.metric_snapshot.snapshot_hash
                                          if self.metric_snapshot is not None else None),
                                      "fixed_program": (self._fixed_program.to_dict()
                                                        if self._fixed_program else None),
                                      "complete": (len(self.rounds) == self.protocol.rounds
                                                   and self.blocked is None)})

    def _load(self):
        if not self.state_path.exists():
            # A resume may follow an interruption before the first attempt was
            # saved (e.g. after policy/refresh). The immutable run profile and
            # preflight receipts still bind the run; starting the round again is
            # deterministic and does not erase prior evidence.
            return
        if not self.resume:
            raise FileExistsError("V3 output exists; use resume")
        cache = getattr(self, "_io_cache", None)
        payload = (cache.read_json(self.state_path) if cache is not None
                   else json.loads(self.state_path.read_text(encoding="utf-8")))
        for key, value in self._header().items():
            if payload.get(key) != value:
                raise ValueError(f"V3 resume changed {key}")
        self.current = payload["current_model"]
        self.exposed = set(payload["exposed_ids"])
        self.rounds = list(payload["rounds"])
        self.attempts = list(payload["attempts"])
        self.blocked = payload.get("blocked")
        last, history = validate_snapshot_history_state(payload, variant=self.variant)
        if last is not None:
            self.metric_snapshot = last
            self.snapshot_history = history
            if int(history[-1].get("round", 0)) > len(self.rounds):
                self._restored_snapshot_round = int(history[-1].get("round"))
            self._sync_snapshot()
        if payload.get("fixed_program") is not None:
            self._fixed_program = parse_program(payload["fixed_program"])
        self._validate_saved_state(payload)

    def _validate_saved_state(self, payload):
        """Self-consistent saved state cannot replace the historical best manifest."""
        from self_curate.contracts.selection import parse_batch_manifest
        attempts = payload.get("attempts") or []
        rounds = payload.get("rounds") or []
        if not isinstance(attempts, list) or not isinstance(rounds, list):
            raise ValueError("Saved V3 attempts/rounds are malformed")
        by_round = {}
        seen_slots = set()
        for row in attempts:
            if not isinstance(row, dict):
                raise ValueError("Saved V3 attempt is malformed")
            rnd, att = row.get("round"), row.get("attempt")
            if type(rnd) is not int or type(att) is not int or rnd < 1 or not 1 <= att <= 5:
                raise ValueError("Saved V3 attempt has an invalid round/attempt slot")
            if (rnd, att) in seen_slots:
                raise ValueError("Saved V3 attempt slot is duplicated")
            seen_slots.add((rnd, att))
            by_round.setdefault(rnd, []).append(row)
            if row.get("program") is None:
                raise ValueError("Saved V3 attempt lacks its program")
            program = parse_program(row["program"])
            if (not isinstance(row.get("program_hash"), str)
                    or row.get("program_hash") != program.recipe_hash):
                raise ValueError("Saved attempt program hash differs from its program")
            if row.get("feasibility_receipt"):
                import hashlib
                receipt = row["feasibility_receipt"]
                path = Path(receipt["path"])
                cache = getattr(self, "_io_cache", None)
                actual_sha = (cache.sha256(path) if cache is not None
                              else hashlib.sha256(path.read_bytes()).hexdigest()
                              if path.is_file() else None)
                if (not path.is_file() or actual_sha != receipt.get("sha256")):
                    raise ValueError("Saved feasibility receipt changed or is missing")
                failure = (cache.read_json(path) if cache is not None
                           else json.loads(path.read_text(encoding="utf-8")))
                if (row.get("valid") or row.get("candidate") is not None
                        or row.get("search_status") != "infeasible"
                        or failure.get("program") != program.to_dict()
                        or failure.get("selection_status") != "infeasible"):
                    raise ValueError("Saved feasibility receipt differs from its rejected attempt")
            if row.get("candidate") is not None:
                candidate = row["candidate"]
                if not isinstance(candidate, dict) or not isinstance(candidate.get("batch"), dict):
                    raise ValueError("Saved V3 candidate lacks its BatchManifest")
                batch = parse_batch_manifest(candidate["batch"])
                if digest(batch.to_dict()) != digest(candidate["batch"]):
                    raise ValueError("Saved candidate manifest differs from parsed BatchManifest")
                if (batch.batch_id != candidate.get("batch_id")
                        or batch.batch_id != candidate["batch"].get("batch_id")):
                    raise ValueError("Saved candidate batch ID differs from its manifest")
                if (tuple(batch.training_order) != tuple(candidate["batch"].get("training_order") or ())
                        or len(set(batch.training_order)) != len(batch.training_order)):
                    raise ValueError("Saved candidate manifest order is invalid")
            if row.get("search_stop"):
                stop = row["search_stop"]
                receipt = row.get("search_stop_receipt") or {}
                path = Path(receipt.get("path") or "")
                if (not row.get("valid") or row.get("next_program") is not None
                        or stop.get("round") != row.get("round")
                        or stop.get("attempt") != row.get("attempt")
                        or stop.get("parent_hash") != program.recipe_hash
                        or stop.get("reason") != "lopt_model_correction_exhausted"
                        or not path.is_file()
                        or hashlib.sha256(path.read_bytes()).hexdigest() != receipt.get("sha256")
                        or json.loads(path.read_text(encoding="utf8")) != stop):
                    raise ValueError("Saved inner-search stop binding changed")
        for rnd, rows in by_round.items():
            rows.sort(key=lambda row: row["attempt"])
            if [row["attempt"] for row in rows] != list(range(1, len(rows) + 1)):
                raise ValueError("Saved V3 attempts are not contiguous from 1")
            for index, row in enumerate(rows[:-1]):
                nxt = rows[index + 1]
                if row.get("next_program") is None:
                    raise ValueError("Saved V3 attempt misses next_program before a following attempt")
                next_program = parse_program(row["next_program"])
                following = parse_program(nxt.get("program")) if nxt.get("program") else None
                if following is None or following.to_dict() != next_program.to_dict():
                    raise ValueError("Saved next_program was ignored by the following attempt")
        expected_exposed = set()
        expected_before = self.initial_model_ref
        for index, record in enumerate(rounds):
            rnd = record.get("round")
            if rnd != index + 1:
                raise ValueError("Saved V3 rounds are not contiguous")
            rows = by_round.get(rnd, [])
            if record.get("status") == "blocked_no_feasible_batch":
                if (any(row.get("valid") or row.get("candidate") is not None for row in rows)
                        or record.get("training_order")):
                    raise ValueError("Blocked V3 round contains a prepared batch")
                continue
            valid = [row for row in rows if row.get("valid") and row.get("candidate")]
            if not valid:
                raise ValueError("Saved completed V3 round has no valid candidate")
            if self.fixed:
                if len(valid) != 1:
                    raise ValueError("Fixed V3 round must contain exactly one valid attempt")
                best_row = valid[0]
                expected_best_score = None
            else:
                def key(row):
                    return (float(row["candidate"].get("score")),
                            tuple(row["candidate"]["batch"]["training_order"]))
                best_row = max(valid, key=key)
                expected_best_score = float(best_row["candidate"].get("score"))
            candidate = best_row["candidate"]
            batch = parse_batch_manifest(candidate["batch"])
            if digest(batch.to_dict()) != digest(candidate["batch"]):
                raise ValueError("Saved best candidate manifest differs from parsed BatchManifest")
            if record.get("best_attempt") != best_row["attempt"]:
                raise ValueError("Saved round best_attempt differs from the verified maximum")
            if record.get("batch_id") != batch.batch_id or batch.batch_id != candidate.get("batch_id"):
                raise ValueError("Saved round batch_id differs from the historical best manifest")
            if list(record.get("training_order") or []) != list(batch.training_order):
                raise ValueError("Saved round training_order differs from the historical best manifest")
            order_hash = digest(list(batch.training_order))
            verification = record.get("best_verification") or {}
            expected_rule = "fixed_program" if self.fixed else "evaluated_best"
            if record.get("selection_rule") != expected_rule:
                raise ValueError("Saved round selection_rule differs from variant protocol")
            if (verification.get("round") != rnd
                    or verification.get("best_attempt") != best_row["attempt"]
                    or verification.get("best_batch_id") != batch.batch_id
                    or verification.get("manifest_order_hash") != order_hash
                    or verification.get("consumed_order_hash") != order_hash
                    or verification.get("valid_attempt_count") != len(valid)
                    or verification.get("selection_rule") != expected_rule):
                raise ValueError("Saved best_verification does not bind the exact consumed manifest")
            if self.fixed:
                if verification.get("best_score") is not None:
                    raise ValueError("Fixed round best_verification must not invent a score")
            elif (verification.get("best_score") is None
                  or float(verification.get("best_score")) != expected_best_score):
                raise ValueError("Saved best_verification score differs from verified maximum")
            if (not isinstance(record.get("program_hash"), str)
                    or record.get("program_hash") != best_row.get("program_hash")):
                raise ValueError("Saved round program_hash differs from the best attempt")
            decision = record.get("decision")
            if decision not in ("accept", "reject"):
                raise ValueError("Saved round decision is invalid")
            if "model_before" not in record or "model_after" not in record:
                raise ValueError("Saved round lacks model_before/model_after")
            if digest(_canonical_model_value(record["model_before"])) != digest(
                    _canonical_model_value(expected_before)):
                raise ValueError("Saved round model_before breaks the accepted model chain")
            stage_path = self.output / f"round-{rnd}" / "v3-stage.json"
            if not stage_path.is_file():
                raise ValueError("Saved completed V3 round lacks its round stage receipt")
            stage = json.loads(stage_path.read_text(encoding="utf-8"))
            if not isinstance(stage, dict):
                raise ValueError("Saved V3 round stage is malformed")
            if stage.get("stage") not in ("committed", "evaluated_pending_commit"):
                raise ValueError("Saved completed V3 round stage is not evaluated/committed")
            expected_identity = {
                "batch_id": batch.batch_id,
                "training_order": list(batch.training_order),
                "program_hash": best_row.get("program_hash"),
                "round": rnd,
            }
            if stage.get("identity") != expected_identity:
                raise ValueError("Saved round stage identity differs from the verified best batch")
            trained = stage.get("trained")
            info = validate_trained_receipt(
                trained, batch=batch, round_index=rnd,
                program_hash=best_row.get("program_hash"),
                model_before=expected_before)
            stage_decision = stage.get("decision")
            if (not isinstance(stage_decision, dict)
                    or stage_decision.get("outcome") != decision):
                raise ValueError("Saved round stage decision differs from v3-state")
            expected_after = info["trained_model_ref"] if decision == "accept" else expected_before
            if digest(_canonical_model_value(record["model_after"])) != digest(
                    _canonical_model_value(expected_after)):
                raise ValueError("Saved round model_after differs from trained/rejected model")
            if (record.get("cost_receipt") != info["cost_receipt"]
                    or record.get("cost_receipt_hash") != info["cost_receipt_hash"]):
                raise ValueError("Saved round training cost differs from the committed best receipt")
            if digest(_canonical_model_value(record["model_before"])) != digest(
                    _canonical_model_value(trained.get("model_before"))):
                raise ValueError("Saved round model_before differs from stage trained receipt")
            if expected_exposed & set(batch.training_order):
                raise ValueError("Saved V3 rounds reuse an exposed training ID")
            expected_exposed.update(batch.training_order)
            expected_before = record["model_after"]
        if set(payload.get("exposed_ids") or []) != expected_exposed:
            raise ValueError("Saved exposed_ids differ from the committed round training orders")
        if digest(_canonical_model_value(payload.get("current_model"))) != digest(
                _canonical_model_value(expected_before)):
            raise ValueError("Saved current_model differs from the accepted round model chain")

    def _reconcile_committed_stages(self):
        """Finish publishing a stage whose round state was already committed."""
        from self_curate.training.recovery import atomic_json
        for record in self.rounds:
            if record.get("status") == "blocked_no_feasible_batch":
                continue
            round_index = record.get("round")
            path = self.output / f"round-{round_index}" / "v3-stage.json"
            if not path.is_file():
                raise ValueError("Committed round stage is missing during resume")
            stage = json.loads(path.read_text(encoding="utf-8"))
            if stage.get("stage") == "evaluated_pending_commit":
                atomic_json(path, {
                    "stage": "committed",
                    "identity": stage.get("identity"),
                    "trained": stage.get("trained"),
                    "decision": stage.get("decision"),
                })

    def _fault_trigger(self, name, round_index, attempt):
        value = os.environ.get(name)
        if not value:
            return False
        return value == str(round_index) or value == f"{round_index}:{attempt}"

    def _evidence_sha(self, path):
        path = Path(path)
        if path.is_dir():
            path = path / "flow.json"
        if not path.is_file():
            raise ValueError("Pending attempt evidence file is missing: " + str(path))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _pending_attempt_path(self):
        return self.output / "pending-nice-attempt.json"

    def _attempt_evidence_map(self, *, flow_root, round_index, attempt, extra_files=()):
        flow_root = Path(flow_root)
        files = {}
        for path in sorted(flow_root.rglob("*")):
            if path.is_file():
                files[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        for root in (
            self.output / "roles" / f"search-r{round_index}-a{attempt}",
            self.output / "roles" / f"exec-r{round_index}-a{attempt}",
        ):
            if root.is_dir():
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        files[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        for path in extra_files:
            path = Path(path)
            if not path.is_file():
                raise ValueError("Cannot persist pending attempt without evidence: " + str(path))
            files[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not files:
            raise ValueError("Pending NICE attempt has no persisted evidence files")
        return files

    def _write_pending_attempt(self, *, round_index, attempt, record):
        from self_curate.training.recovery import atomic_json
        required = [
            Path(record.get("flow_path") or "") / "flow.json",
            Path(record.get("lexec_path") or ""),
            Path(record.get("leval_path") or ""),
        ]
        for path in required:
            if str(path) in ("", ".") or not path.is_file():
                raise ValueError("Cannot persist pending attempt without evidence: " + str(path))
        flow_root = required[0].parent.parent
        for name in ("nice-analysis.json", "nice-distribution.json"):
            if not (flow_root / name).is_file():
                raise ValueError("Cannot persist pending attempt without NICE evidence: " + str(flow_root / name))
        evidence = self._attempt_evidence_map(
            flow_root=flow_root, round_index=round_index, attempt=attempt)
        body = {
            "schema": "v3-pending-nice-attempt-v1",
            "header": self._header(),
            "current_model": self.current,
            "exposed_ids": sorted(self.exposed),
            "round": int(round_index),
            "attempt": int(attempt),
            "record": record,
            "metric_snapshot": (self.metric_snapshot.to_dict()
                                if self.metric_snapshot is not None else None),
            "snapshot_history": self.snapshot_history,
            "evidence_files": evidence,
        }
        body["pending_hash"] = digest(body)
        atomic_json(self._pending_attempt_path(), body)
        return body

    def _recover_pending_attempt(self):
        """Fail-closed recovery of persisted NICE attempt before/after state commit."""
        path = self._pending_attempt_path()
        if not path.is_file():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "v3-pending-nice-attempt-v1":
            raise ValueError("Unsupported pending NICE attempt schema")
        if payload.get("pending_hash") != digest({k: v for k, v in payload.items()
                                                    if k != "pending_hash"}):
            raise ValueError("Pending NICE attempt hash changed")
        if payload.get("header") != self._header():
            raise ValueError("Pending NICE attempt belongs to another V3 identity")
        if payload.get("current_model") != self.current:
            raise ValueError("Pending NICE attempt belongs to another current model")
        if payload.get("exposed_ids") != sorted(self.exposed):
            raise ValueError("Pending NICE attempt exposure state changed")
        round_index = int(payload.get("round", 0))
        attempt = int(payload.get("attempt", 0))
        if round_index != len(self.rounds) + 1:
            raise ValueError("Pending NICE attempt round is not the next uncommitted round")
        existing = [row for row in self.attempts if row.get("round") == round_index]
        record = payload.get("record")
        already_committed = (existing and existing[-1].get("attempt") == attempt
                             and existing[-1] == record)
        if attempt != len(existing) + 1 and not already_committed:
            raise ValueError("Pending NICE attempt is not the next attempt")
        if not isinstance(record, dict) or record.get("round") != round_index or record.get("attempt") != attempt:
            raise ValueError("Pending NICE record round/attempt mismatch")
        if not isinstance(record.get("candidate"), dict) or not isinstance(record.get("program"), dict):
            raise ValueError("Pending NICE record lacks program/candidate")
        flow_path = Path(record.get("flow_path") or "")
        flow_dir = flow_path if flow_path.is_dir() else flow_path
        flow_file = flow_dir / "flow.json"
        if not flow_file.is_file():
            raise ValueError("Pending NICE flow is missing")
        flow = json.loads(flow_file.read_text(encoding="utf-8"))
        if flow.get("flow_id") != record.get("flow_id"):
            raise ValueError("Pending NICE flow identity differs from record")
        candidate = record["candidate"]
        if flow.get("batch_id") != candidate.get("batch_id"):
            raise ValueError("Pending NICE flow batch differs from candidate")
        batch = candidate.get("batch") or {}
        if list(flow.get("final_order") or []) != list(batch.get("training_order") or []):
            raise ValueError("Pending NICE flow order differs from candidate batch")
        if (flow.get("header", {}).get("program_id") != record["program"].get("program_id")):
            raise ValueError("Pending NICE flow program differs from record")
        # Verify the full hashed evidence set, including tool/role/context/ledger files.
        evidence = payload.get("evidence_files")
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("Pending NICE attempt lacks hashed evidence files")
        flow_root = (flow_dir.parent if flow_path.name == "flow" else
                     (flow_path.parent if flow_path.is_file() else flow_path))
        # Normalize expected file universe from current flow root and role directories.
        current_files = {}
        for current_root in (
            flow_root,
            self.output / "roles" / f"search-r{round_index}-a{attempt}",
            self.output / "roles" / f"exec-r{round_index}-a{attempt}",
        ):
            if Path(current_root).is_dir():
                for item in sorted(Path(current_root).rglob("*")):
                    if item.is_file():
                        current_files[str(item.resolve())] = hashlib.sha256(item.read_bytes()).hexdigest()
        if set(current_files) != set(evidence):
            raise ValueError("Pending NICE evidence file set changed")
        for evidence_path, expected_sha in evidence.items():
            if current_files.get(evidence_path) != expected_sha:
                raise ValueError("Pending NICE evidence changed or is incomplete: " + str(evidence_path))
        normalized_evidence = {str(Path(k).resolve()): v for k, v in evidence.items()}
        for required in (flow_file, Path(record.get("lexec_path") or ""),
                         Path(record.get("leval_path") or ""),
                         flow_root / "nice-analysis.json",
                         flow_root / "nice-distribution.json",
                         flow_root / "tool-budget.json",
                         flow_root / "tool-calls.json"):
            if str(required.resolve()) not in normalized_evidence:
                raise ValueError("Pending NICE evidence is missing required file: " + str(required))
        nice_report = json.loads((flow_root / "nice-analysis.json").read_text(encoding="utf-8"))
        if (nice_report.get("batch_id") != candidate.get("batch_id")
                or list(nice_report.get("training_order") or []) != list(batch.get("training_order") or [])):
            raise ValueError("Pending NICE report does not bind candidate batch")
        if nice_report.get("optimizer_step_called") is not False or nice_report.get("comparable") is not True:
            raise ValueError("Pending NICE report is not a valid read-only comparable score")
        if candidate.get("score") is None or nice_report.get("batch_surrogate") is None:
            raise ValueError("Pending NICE score missing")
        if abs(float(candidate["score"]) - float(nice_report["batch_surrogate"])) > 1e-12:
            raise ValueError("Pending NICE candidate score differs from published report")
        snapshot_payload = payload.get("metric_snapshot")
        if snapshot_payload is not None:
            from self_curate.signals.metric_snapshot import MetricSnapshot
            snapshot = MetricSnapshot.from_dict(snapshot_payload)
            history = payload.get("snapshot_history") or []
            if not history or history[-1].get("snapshot", {}).get("snapshot_hash") != snapshot.snapshot_hash:
                raise ValueError("Pending NICE snapshot history/current snapshot disagree")
            if self.snapshot_history and self.snapshot_history != history:
                raise ValueError("Pending NICE snapshot history differs from saved state")
            self.metric_snapshot = snapshot
            self._sync_snapshot()
        self.snapshot_history = list(payload.get("snapshot_history") or [])
        self._restored_snapshot_round = round_index
        same_slot = [row for row in self.attempts
                     if row.get("round") == round_index and row.get("attempt") == attempt]
        if same_slot:
            if same_slot[0] != record:
                raise ValueError("Committed V3 attempt differs from pending NICE record")
        else:
            self.attempts.append(record)
            self._save()
        self._clear_pending_attempt(record, pending_hash=payload["pending_hash"],
                                    evidence_files=payload.get("evidence_files"),
                                    recovered=True)
        return True

    def _clear_pending_attempt(self, record, *, pending_hash, evidence_files=None,
                               recovered=False):
        from self_curate.training.recovery import atomic_json
        pending_path = self._pending_attempt_path()
        already = self.output / "pending-nice-attempt-committed.json"
        marker = {
            "schema": "v3-pending-nice-attempt-committed-v1",
            "pending_hash": pending_hash,
            "record_round": record.get("round"), "record_attempt": record.get("attempt"),
            "flow_id": record.get("flow_id"),
            "evidence_files": evidence_files,
            "committed_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        }
        if recovered:
            atomic_json(already, marker)
        atomic_json(self.output / (
            f"pending-nice-attempt-committed-r{int(record.get('round', 0)):02d}"
            f"-a{int(record.get('attempt', 0)):02d}.json"), marker)
        try:
            pending_path.unlink()
        except FileNotFoundError:
            pass
        # Preserve the operation/publication journals as attempt evidence.
        return marker

    def _persist_pending_attempt(self, *, round_index, attempt, record):
        if not (self.protocol.inner_mode == "nice" and record.get("valid")
                and isinstance(record.get("candidate"), dict)):
            return None
        if not record.get("leval_path") or not Path(record["leval_path"]).is_file():
            raise ValueError("Valid NICE attempt has no persisted Leval evidence for pending checkpoint")
        return self._write_pending_attempt(round_index=round_index, attempt=attempt, record=record)

    def _report_inner_completed(self, *, round_index, attempt, record):
        observer = current_observer()
        if observer is None:
            return
        candidate = record.get("candidate") or {}
        batch = candidate.get("batch") or {}
        effective = len(batch.get("training_order") or ())
        score = candidate.get("score")
        distribution = None
        flow_path = record.get("flow_path")
        if flow_path:
            distribution_path = Path(flow_path).resolve().parent / "nice-distribution.json"
            if distribution_path.is_file():
                try:
                    distribution = json.loads(distribution_path.read_text(encoding="utf-8"))
                except Exception:
                    distribution = None
        rows = [row for row in self.attempts
                if row.get("round") == round_index and row.get("valid")
                and isinstance(row.get("candidate"), dict)]
        best_score = None
        updated_best = False
        scored = [row for row in rows if row["candidate"].get("score") is not None]
        if scored:
            def order_key(row):
                value = row["candidate"].get("score")
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = float("-inf")
                order = tuple((row["candidate"].get("batch") or {}).get("training_order") or ())
                return number, order
            best_row = max(scored, key=order_key)
            best_score = best_row["candidate"].get("score")
            updated_best = (best_row is record or
                            (best_row.get("attempt") == attempt
                             and best_row.get("candidate", {}).get("batch_id")
                             == candidate.get("batch_id")))
        try:
            observer.inner_completed(
                round_index=round_index, total_rounds=self.protocol.rounds,
                attempt=attempt, max_attempts=self.protocol.max_inner_attempts,
                effective_samples=effective, distribution=distribution,
                score=score, best_score=best_score, updated_best=updated_best)
        except Exception:
            pass

    def _cost_summary(self, trained):
        cost = {
            "gpu_hours": trained.get("gpu_hours"),
            "cost_usd": trained.get("cost_usd"),
            "cost_receipt": trained.get("cost_receipt"),
        }
        if (cost["gpu_hours"] is None or cost["cost_usd"] is None) and cost["cost_receipt"]:
            try:
                payload = json.loads(Path(cost["cost_receipt"]).read_text(encoding="utf-8"))
                if cost["gpu_hours"] is None:
                    cost["gpu_hours"] = payload.get("gpu_hours")
                if cost["cost_usd"] is None:
                    cost["cost_usd"] = payload.get("monetary_cost")
            except Exception:
                pass
        return cost

    def run(self):
        self._load()
        if self.resume:
            self._reconcile_committed_stages()
            self._recover_pending_attempt()
        observer = current_observer()
        if observer is not None and self.resume:
            completed_rounds = len(self.rounds)
            total_rounds = self.protocol.rounds
            completed_attempts = len(self.attempts)
            remaining_rounds = max(0, total_rounds - completed_rounds)
            remaining_attempts = max(
                0, total_rounds * self.protocol.max_inner_attempts - completed_attempts)
            try:
                observer.resume_summary(
                    completed_rounds=completed_rounds, total_rounds=total_rounds,
                    completed_attempts=completed_attempts,
                    skipped_attempts=completed_attempts,
                    remaining_rounds=remaining_rounds,
                    remaining_attempts=remaining_attempts)
            except Exception:
                pass
        if self.blocked is not None:
            if str(self.blocked.get("status", "")).startswith("blocked_budget"):
                raise V3BudgetBlocked(self.blocked["status"],
                                      self.blocked.get("round", 1),
                                      self.blocked.get("detail", ""))
            if str(self.blocked.get("status", "")).startswith("blocked_usage"):
                raise V3BudgetBlocked(self.blocked["status"],
                                      self.blocked.get("round", 1),
                                      self.blocked.get("detail", ""))
            raise V3RoundBlocked(self.blocked.get("round", 1), self.attempts)
        for round_index in range(len(self.rounds) + 1, self.protocol.rounds + 1):
            quota = self.protocol.round_budgets[round_index - 1]
            if observer is not None:
                try:
                    observer.round_started(
                        round_index, self.protocol.rounds,
                        max_inner_attempts=self.protocol.max_inner_attempts)
                except Exception:
                    pass
            p0 = self.shared_init.get("p0") or {}
            program_focus = (p0.get("program_focus")
                             or self.shared_init.get("p0_focus")
                             or list(self.direction.skills))
            policy_focus = p0.get("focus") or program_focus
            policy_ctx = (observer.stage(f"第{round_index}轮 策略/初始程序")
                          if observer is not None else nullcontext())
            with policy_ctx:
                if self.fixed:
                    policy = {"program": self._fixed_program,
                              "focus": program_focus,
                              "focus_source": "program_focus",
                              "selection_rule": "fixed_program",
                              "final_benchmark_visible": False}
                elif self.shared_init and round_index == 1:
                    # First search round consumes Lopt's actual policy focus; the
                    # frozen program's parsed skills stay a separate identity.
                    policy = {"program": self.program, "focus": policy_focus,
                              "focus_source": "lopt_policy",
                              "selection_rule": "shared_first_round",
                              "final_benchmark_visible": False}
                    if hasattr(self.policy_provider, "current_skills"):
                        self.policy_provider.current_skills = tuple(policy_focus)
                else:
                    self._sync_snapshot()
                    policy = self.policy_provider(model_ref=self.current, round_index=round_index,
                                                  history=tuple(self.rounds), skills=self.direction.skills)
                if not isinstance(policy, dict) or not isinstance(policy.get("program"), ProgramSpec):
                    raise ValueError("V3 Lopt policy must provide a validated ProgramSpec")
                if policy.get("final_benchmark_visible") is not False:
                    raise ValueError("V3 policy/agent must explicitly deny final-benchmark access")
            if os.environ.get("SELF_CURATE_FAULT_AFTER_POLICY") == str(round_index):
                raise RuntimeError("injected interruption after round policy")
            refresh_ctx = (observer.stage("信号刷新")
                           if observer is not None else nullcontext())
            with refresh_ctx:
                if (self.variant == "v0"
                        or (self.shared_init and round_index == 1)):
                    # Frozen M0/S0 context: v0 always, and every ablation first
                    # round. Never call the refresh service on this path.
                    refresh = self.s0_refresh(round_index=round_index,
                                              excluded_ids=tuple(sorted(self.exposed)))
                elif getattr(self, "_restored_snapshot_round", None) == round_index:
                    # The mixed snapshot was persisted before the interruption.
                    # Restore it directly and never re-score/refresh candidates.
                    refresh = self._restored_snapshot_refresh(round_index)
                else:
                    refresh = self.refresh_service(
                        model_ref=self.current, round_index=round_index,
                        focus=policy.get("focus"), excluded_ids=tuple(sorted(self.exposed)))
            # Shared ablation first round keeps the published S0 snapshot;
            # every other V3 search/fixed-refresh round (including non-shared
            # Full bundles) builds an explicit mixed snapshot and passes it to
            # the execution view.  This preserves the full legal candidate set
            # while two non-focus skills keep their prior model's frozen cells.
            if (self.variant != "v0"
                    and not (self.shared_init and round_index == 1)):
                if getattr(self, "_restored_snapshot_round", None) == round_index:
                    setattr(refresh, "snapshot", self.metric_snapshot)
                    if hasattr(refresh, "allow_model_mismatch"):
                        refresh.allow_model_mismatch = False
                    self._restored_snapshot_round = None
                else:
                    from self_curate.signals.metric_snapshot import build_snapshot
                    records = getattr(refresh, "records", None)
                    if records:
                        current = self.current
                        if hasattr(current, "model_hash"):
                            current_hash = current.model_hash
                        else:
                            from self_curate.contracts.parsing import model_ref as parse_model_ref
                            current_hash = parse_model_ref(
                                current.get("model_ref", current)).model_hash
                        snapshot = build_snapshot(
                            records, round_index=round_index,
                            model_hash=current_hash,
                            program_hash=policy["program"].recipe_hash,
                            exposure_hash=digest({"excluded": sorted(self.exposed)}),
                            previous=self.metric_snapshot)
                        self.metric_snapshot = snapshot
                        self._sync_snapshot()
                        self.snapshot_history = [
                            item for item in self.snapshot_history
                            if int(item.get("round", 0)) < round_index]
                        self.snapshot_history.append({
                            "round": round_index, "snapshot": snapshot.to_dict()})
                        setattr(refresh, "snapshot", snapshot)
                        if hasattr(refresh, "allow_model_mismatch"):
                            refresh.allow_model_mismatch = (self.variant == "v0")
                        # Persist the round snapshot before any attempt executes:
                        # crash windows inside inner_factory can restore the exact
                        # same snapshot/history without recomputation.
                        self._save()
                        if os.environ.get("SELF_CURATE_FAULT_AFTER_SNAPSHOT") == str(round_index):
                            raise RuntimeError("injected interruption after round snapshot persisted")
                        self._restored_snapshot_round = None
            context = getattr(refresh, "focused_context", None)
            if context is None:
                context = refresh.get("context") if isinstance(refresh, dict) else None
            if context is None:
                raise ValueError("V3 refresh produced no inner-search context")
            metrics_source = (getattr(refresh, "metrics_source", None)
                              or ("s0" if self.variant == "v0" else "refreshed"))
            metric_versions = getattr(refresh, "metric_versions", None)
            if self.metric_snapshot is not None:
                first_snapshot = ((self.snapshot_history[0].get("snapshot") or {})
                                  if self.snapshot_history else {})
                s0_model_hash = first_snapshot.get("model_hash") or self.metric_snapshot.model_hash
                metric_versions = snapshot_metric_versions(
                    self.metric_snapshot, s0_model_hash=s0_model_hash)
            expected_metric_source = ("s0" if self.variant == "v0"
                                      or (self.shared_init and round_index == 1)
                                      else "refreshed")
            if metrics_source != expected_metric_source:
                raise ValueError("Metric source differs from variant protocol")
            attempt_program = policy["program"]
            best_program = None
            best_score = None
            if self.fixed:
                existing = {row["attempt"]: row for row in self.attempts
                            if row["round"] == round_index}
                record = existing.get(1)
                if record is not None:
                    candidate = _SavedCandidate(record) if record.get("candidate") else None
                else:
                    result = self.fixed_factory(
                        program=policy["program"], context=context,
                        round_index=round_index, attempt=1,
                        excluded_ids=tuple(sorted(self.exposed)), quota=quota,
                        variant=self.variant)
                    candidate = getattr(result, "best", None)
                    if candidate is None:
                        raise RuntimeError("fixed_execution returned no selected batch")
                    candidate_program = getattr(
                        getattr(candidate, "request", None), "program", None)
                    recorded_program = (candidate_program.to_dict()
                                        if candidate_program is not None
                                        else policy["program"].to_dict())
                    record = {
                        "round": round_index, "attempt": 1,
                        "search_status": "fixed_execution",
                        "selection_rule": "fixed_program",
                        "inner_evaluation_calls": 0,
                        "nice_calls": 0,
                        "leval_calls": 0,
                        "revision_calls": 0,
                        "program": recorded_program,
                        "next_program": None,
                        "program_hash": (candidate_program.recipe_hash
                                         if candidate_program is not None
                                         else policy["program"].recipe_hash),
                        "flow_path": None, "flow_id": None,
                        "lexec_path": None, "leval_path": None,
                        "metrics_source": metrics_source,
                        "metric_versions": metric_versions,
                        "s0_hash": ((self.shared_init.get("s0") or {}).get("s0_hash")
                                    or self.shared_init.get("s0_hash")),
                        "s0_values_hash": getattr(refresh, "s0_values_hash", None),
                        "s0_value_count": getattr(refresh, "s0_value_count", None),
                        "m0_hash": ((self.shared_init.get("m0") or {}).get("fingerprint")
                                    or self.shared_init.get("m0_fingerprint")),
                        "selection_receipt": getattr(result, "selection_receipt", None),
                        "candidate": {
                            "batch": candidate.request.batch.to_dict(),
                            "batch_id": candidate.request.batch.batch_id,
                            "score": None,
                            "validation_status": "valid",
                        },
                        "valid": True,
                    }
                    self.attempts.append(record)
                    self._save()
                best = candidate
                best_score = None
                best_program = (parse_program(record["program"])
                                if record.get("program") else policy["program"])
                if best is None:
                    raise RuntimeError("fixed_execution saved selection is missing")
            else:
                existing = {row["attempt"]: row for row in self.attempts if row["round"] == round_index}
                best = None
                attempt_program = policy["program"]
                attempt_limit = self.protocol.max_inner_attempts
                if observer is not None and existing:
                    try:
                        observer.resume_round(
                            round_index=round_index,
                            total_rounds=self.protocol.rounds,
                            total_attempts=attempt_limit,
                            completed_attempts=len(existing),
                            skipped_attempts=len(existing),
                            remaining_attempts=max(0, attempt_limit - len(existing)))
                    except Exception:
                        pass
                for attempt in range(1, attempt_limit + 1):
                    next_program = None
                    if observer is not None:
                        try:
                            observer.set_inner(attempt, attempt_limit)
                        except Exception:
                            pass
                    if attempt in existing:
                        record = existing[attempt]
                        candidate = _SavedCandidate(record) if record.get("candidate") else None
                        if record.get("next_program"):
                            attempt_program = parse_program(record["next_program"])
                        elif record.get("program"):
                            attempt_program = parse_program(record["program"])
                    else:
                        attempt_stage = (observer.stage(
                            f"内层尝试 {attempt}/{attempt_limit}")
                            if observer is not None else nullcontext())
                        with attempt_stage:
                            try:
                                search = self.inner_factory(program=attempt_program, context=context,
                                                            round_index=round_index, attempt=attempt,
                                                            excluded_ids=tuple(sorted(self.exposed)), quota=quota)
                                result = search.run() if hasattr(search, "run") else search()
                            except Exception as exc:
                                text_error = str(exc).lower()
                                chain = []
                                cursor = exc
                                for _ in range(8):
                                    chain.append(type(cursor).__name__ + ":" + str(cursor))
                                    cursor = getattr(cursor, "__cause__", None) or getattr(cursor, "__context__", None)
                                    if cursor is None:
                                        break
                                joined = " | ".join(chain).lower()
                                if ("budget_exhausted" in joined
                                        or "unresolved unknown api call" in joined
                                        or "api call budget exhausted" in joined):
                                    status = ("blocked_usage_unresolved"
                                              if "unknown api call" in joined
                                              else "blocked_budget")
                                    self.blocked = {"round": round_index, "status": status,
                                                    "attempt": attempt,
                                                    "detail": str(exc)[:1000]}
                                    self._save()
                                    raise V3BudgetBlocked(status, round_index, exc) from exc
                                raise
                        candidate = getattr(result, "best", None)
                        candidate_program = getattr(getattr(candidate, "request", None), "program", None)
                        recorded_program = (candidate_program.to_dict()
                                            if candidate_program is not None else attempt_program.to_dict())
                        score = None
                        if candidate is not None:
                            score = getattr(candidate, "score", None)
                            if score is None:
                                score = getattr(getattr(candidate, "validation", None), "total_value", None)
                        record = {"round": round_index, "attempt": attempt,
                                  "search_status": getattr(result, "status", None),
                                  "program": recorded_program,
                                  "next_program": (result.next_program.to_dict()
                                                   if getattr(result, "next_program", None) is not None else None),
                                  "revision_no_change": bool(
                                      (getattr(result, "revision_result", None) or {}).get("no_change"))
                                  if getattr(result, "revision_result", None) is not None else None,
                                  "program_hash": (candidate_program.recipe_hash
                                                   if candidate_program is not None else attempt_program.recipe_hash),
                                  "flow_path": getattr(result, "flow_path", None),
                                  "flow_id": getattr(result, "flow_id", None),
                                  "lexec_path": getattr(result, "lexec_path", None),
                                  "leval_path": getattr(result, "leval_path", None),
                                  "metrics_source": metrics_source,
                                  "metric_versions": metric_versions,
                                  "s0_hash": ((self.shared_init.get("s0") or {}).get("s0_hash")
                                              or self.shared_init.get("s0_hash")),
                                  "s0_values_hash": getattr(refresh, "s0_values_hash", None),
                                  "s0_value_count": getattr(refresh, "s0_value_count", None),
                                  "m0_hash": ((self.shared_init.get("m0") or {}).get("fingerprint")
                                              or self.shared_init.get("m0_fingerprint")),
                                  "candidate": None if candidate is None else {
                                      "batch": candidate.request.batch.to_dict(),
                                      "batch_id": candidate.request.batch.batch_id,
                                      "score": score,
                                      "validation_status": candidate.validation.status},
                                  "valid": candidate is not None and getattr(getattr(candidate, "validation", None), "status", None) == "valid"}
                        if getattr(result, "search_stop", None):
                            record["search_stop"] = result.search_stop
                            record["search_stop_receipt"] = result.search_stop_receipt
                        if getattr(result, "revision_link", None):
                            record["revision_link"] = result.revision_link
                        if getattr(result, "feasibility_receipt", None):
                            record["feasibility_receipt"] = result.feasibility_receipt
                        next_program = getattr(result, "next_program", None)
                        pending_payload = self._persist_pending_attempt(
                            round_index=round_index, attempt=attempt, record=record)
                        if (pending_payload is not None
                                and self._fault_trigger("SELF_CURATE_FAULT_NICE_BEFORE_COMMIT",
                                                        round_index, attempt)):
                            raise RuntimeError("injected interruption after NICE published before attempt commit")
                        self.attempts.append(record)
                        self._save()
                        self._report_inner_completed(
                            round_index=round_index, attempt=attempt, record=record)
                        if (pending_payload is not None
                                and self._fault_trigger("SELF_CURATE_FAULT_NICE_AFTER_STATE",
                                                        round_index, attempt)):
                            raise RuntimeError("injected interruption after NICE state commit before pending cleanup")
                        if pending_payload is not None:
                            self._clear_pending_attempt(
                                record, pending_hash=pending_payload["pending_hash"],
                                evidence_files=pending_payload.get("evidence_files"))
                        if self._fault_trigger("SELF_CURATE_FAULT_AFTER_NICE", round_index, attempt):
                            raise RuntimeError("injected interruption after NICE evaluation")
                    valid = bool(record.get("valid")) and candidate is not None
                    if valid:
                        score = record["candidate"].get("score")
                        if best is None:
                            best = candidate
                            best_score = score
                            best_batch_id = candidate.request.batch.batch_id
                            best_program = (parse_program(record["program"])
                                            if record.get("program") else attempt_program)
                        else:
                            candidate_batch_id = record["candidate"]["batch_id"]
                            if (score, tuple(candidate.request.batch.training_order)) > (
                                    best_score, tuple(best.request.batch.training_order)):
                                best, best_score, best_batch_id = (candidate, score,
                                                                   candidate_batch_id)
                                best_program = (parse_program(record["program"])
                                                if record.get("program") else attempt_program)
                    if record.get("search_stop"):
                        # The just-evaluated candidate is already committed and
                        # included in best selection above. Resume sees the same stop.
                        break
                    if next_program is not None:
                        attempt_program = next_program
            if best is None:
                self.blocked = {"round": round_index,
                                "status": "blocked_no_feasible_batch",
                                "attempts": self.protocol.max_inner_attempts}
                self.rounds.append({"round": round_index,
                                    "status": "blocked_no_feasible_batch",
                                    "training_order": [],
                                    "decision": "blocked_no_feasible_batch"})
                self._save()
                raise V3RoundBlocked(round_index, self.attempts)
            # Verify the selected manifest and, for search variants, that it is
            # the maximum valid evaluated score.
            valid_rows = [row for row in self.attempts
                          if row["round"] == round_index and row.get("valid")
                          and row.get("candidate")]
            if not valid_rows:
                raise RuntimeError("V3 best selection has no valid candidate")
            if self.fixed:
                best_row = valid_rows[0]
                if len(valid_rows) != 1:
                    raise ValueError("fixed_execution must record exactly one selection")
                max_score = None
            else:
                valid_scores = [(float(row["candidate"].get("score")), row)
                                for row in valid_rows]
                max_score = max(score for score, _ in valid_scores)
                if float(best_score) != max_score:
                    raise ValueError("V3 best score is not the maximum valid attempt score")
                best_row = max(valid_rows, key=lambda row: (
                    float(row["candidate"]["score"]),
                    tuple(row["candidate"]["batch"]["training_order"])))
                if best_row["candidate"]["batch_id"] != best.request.batch.batch_id:
                    raise ValueError("V3 selected manifest differs from the verified best attempt")
            if tuple(best_row["candidate"]["batch"]["training_order"]) != tuple(
                    best.request.batch.training_order):
                raise AssertionError("V3 best candidate and saved manifest order differ")
            best_verification = {
                "round": round_index, "best_score": max_score,
                "selection_rule": ("fixed_program" if self.fixed
                                   else "evaluated_best"),
                "best_attempt": best_row["attempt"],
                "best_batch_id": best.request.batch.batch_id,
                "manifest_order_hash": digest(list(best.request.batch.training_order)),
                "valid_attempt_count": len(valid_rows),
            }
            # The exact historical best BatchManifest, never a re-materialized list.
            batch = best.request.batch
            if len(batch.training_order) != quota:
                raise ValueError(
                    "V3 best batch does not contain the exact round quota: "
                    + str(quota) + " vs " + str(len(batch.training_order)))
            if len(set(batch.training_order)) != quota:
                raise ValueError("V3 best batch contains duplicate IDs")
            unknown = set(batch.training_order) - set(self.pool_ids)
            if unknown:
                raise ValueError("V3 best batch contains IDs outside the frozen pool")
            repeated = set(batch.training_order) & self.exposed
            if repeated:
                raise ValueError("V3 best batch reuses already exposed IDs")
            import json
            from self_curate.training.recovery import atomic_json
            round_stage = self.output / f"round-{round_index}" / "v3-stage.json"
            stage_identity = {"batch_id": batch.batch_id,
                              "training_order": list(batch.training_order),
                              "program_hash": (best_program or policy["program"]).recipe_hash,
                              "round": round_index}
            trained = None
            decision = None
            saved_stage = None
            if round_stage.is_file():
                saved_stage = json.loads(round_stage.read_text(encoding="utf-8"))
                if saved_stage.get("identity") != stage_identity:
                    raise ValueError("V3 round stage identity differs from the selected batch")
                stage = saved_stage.get("stage")
                if stage in ("trained_pending_evaluation", "evaluated_pending_commit", "committed"):
                    trained = saved_stage.get("trained")
                if stage in ("evaluated_pending_commit", "committed"):
                    decision = saved_stage.get("decision")
            if trained is None:
                # No completed training receipt exists: resume the trainer from its
                # own checkpoint set instead of blindly restarting the branch.
                resume_training = bool(saved_stage
                                       and saved_stage.get("stage") == "in_progress")
                atomic_json(round_stage, {"stage": "in_progress", "identity": stage_identity})
                train_stage = (observer.stage("训练")
                               if observer is not None else nullcontext())
                with train_stage:
                    trained = self.outer_train(model_ref=self.current, batch=batch, round_index=round_index,
                                               attempt="best", program=(best_program or policy["program"]),
                                               epoch_policy=self.protocol.epoch_policy,
                                               dev_count=self.protocol.dev_count,
                                               inner_mode=self.protocol.inner_mode,
                                               resume=resume_training)
                # Validate before publishing any pending trained receipt or
                # invoking acceptance/model promotion.
                validate_trained_receipt(
                    trained, batch=batch, round_index=round_index,
                    program_hash=stage_identity["program_hash"],
                    model_before=self.current)
                atomic_json(round_stage, {"stage": "trained_pending_evaluation",
                                          "identity": stage_identity, "trained": trained})
                if os.environ.get("SELF_CURATE_FAULT_BEFORE_DEV") == str(round_index):
                    raise RuntimeError("injected interruption after training, before dev")
            # Validate both fresh and resumed trained receipts (including
            # trained_pending_evaluation) before acceptance or publication.
            validated_training = validate_trained_receipt(
                trained, batch=batch, round_index=round_index,
                program_hash=stage_identity["program_hash"],
                model_before=self.current)
            best_verification["consumed_order_hash"] = validated_training["consumed_order_hash"]
            consumed = tuple(validated_training["training_order"])
            if decision is None:
                acceptance_ctx = (observer.stage("验收")
                                  if observer is not None else nullcontext())
                with acceptance_ctx:
                    decision = self.acceptance(model_ref=self.current, trained=trained,
                                               threshold=self.protocol.improvement_threshold,
                                               policy=self.protocol.acceptance_policy,
                                               round_index=round_index)
                if not isinstance(decision, dict) or decision.get("outcome") not in ("accept", "reject"):
                    raise ValueError("V3 acceptance must return accept/reject with evidence")
                # Persist the decision before the commit so a crash cannot repeat
                # development evaluation, exposure accounting or billing.
                atomic_json(round_stage, {"stage": "evaluated_pending_commit",
                                          "identity": stage_identity, "trained": trained,
                                          "decision": decision})
                if os.environ.get("SELF_CURATE_FAULT_BEFORE_COMMIT") == str(round_index):
                    raise RuntimeError("injected interruption after dev, before commit")
            if not isinstance(decision, dict) or decision.get("outcome") not in ("accept", "reject"):
                raise ValueError("Saved V3 acceptance decision is invalid")
            if decision["outcome"] == "accept":
                self.current = trained["model_ref"]
                if self.model_sync is not None:
                    self.model_sync(self.current)
            excluded_before = tuple(sorted(self.exposed))
            self.exposed.update(batch.training_order)
            best_attempt = best_row
            self.rounds.append({"round": round_index, "batch_id": batch.batch_id,
                                "program_hash": best_attempt.get("program_hash", policy["program"].recipe_hash),
                                "policy_program_hash": policy["program"].recipe_hash,
                                "selection_rule": ("fixed_program" if self.fixed
                                                   else "evaluated_best"),
                                "focus": list(policy.get("focus") or ()),
                                "focus_source": policy.get("focus_source", "replan"),
                                "best_score": (None if self.fixed else best_verification["best_score"]),
                                "metrics_source": best_attempt.get("metrics_source",
                                                                   "refreshed"),
                                "metric_versions": best_attempt.get("metric_versions"),
                                "s0_hash": best_attempt.get("s0_hash"),
                                "s0_values_hash": best_attempt.get("s0_values_hash"),
                                "s0_value_count": best_attempt.get("s0_value_count"),
                                "m0_hash": best_attempt.get("m0_hash"),
                                "inner_evaluation_calls": (0 if self.fixed else
                                                           self.protocol.max_inner_attempts),
                                "nice_calls": (0 if self.fixed else None),
                                "leval_calls": (0 if self.fixed else None),
                                "revision_calls": (0 if self.fixed else None),
                                "baseline_model": trained.get("model_before"),
                                "refresh_excluded_hash": digest(list(excluded_before)),
                                "evidence_report": best_attempt.get("leval_path"),
                                "flow_id": best_attempt.get("flow_id"),
                                "training_order": list(batch.training_order),
                                "inner_attempts": (0 if self.fixed
                                                   else self.protocol.max_inner_attempts),
                                "best_attempt": best_attempt["attempt"],
                                "model_before": trained.get("model_before"),
                                "model_after": self.current,
                                "decision": decision["outcome"], "decision_evidence": decision.get("evidence"),
                                "cost_receipt": trained.get("cost_receipt"),
                                "cost_receipt_hash": trained.get("cost_receipt_hash"),
                                "best_verification": best_verification})
            self._save()
            atomic_json(round_stage, {"stage": "committed", "identity": stage_identity,
                                      "trained": trained, "decision": decision})
            if observer is not None:
                evidence = decision.get("evidence") if isinstance(decision, dict) else {}
                evidence = evidence if isinstance(evidence, dict) else {}
                dev_before = trained.get("dev_before")
                dev_after = trained.get("dev_after")
                if dev_before is None:
                    dev_before = evidence.get("before")
                if dev_after is None:
                    dev_after = evidence.get("after")
                try:
                    observer.round_completed(
                        round_index=round_index, total_rounds=self.protocol.rounds,
                        trained_count=len(trained["training_order"]),
                        dev_before=dev_before, dev_after=dev_after,
                        decision=decision.get("outcome"), cost=self._cost_summary(trained))
                except Exception:
                    pass
        return self.state_path
