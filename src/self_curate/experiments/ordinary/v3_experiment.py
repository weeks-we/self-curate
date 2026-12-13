"""V3 orchestration: Lopt policy -> refresh -> <=5 inner attempts -> outer train.

This module is deliberately an orchestration adapter, not a second search
implementation.  ``inner_factory`` is expected to return the project's existing
``InnerSearch`` (or an object with the same ``run``/``result`` contract);
``outer_train`` is expected to be the existing outer training/acceptance
adapter.  All experimental decisions (round budgets, inner mode, acceptance
policy) are explicit protocol fields; there are no approval defaults.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from self_curate.contracts import ArtifactRef, digest
from self_curate.contracts.program import ProgramSpec, parse_program
from self_curate.search.skill_direction import SkillDirection, freeze_skill_direction
from types import SimpleNamespace

SCHEMA = "ordinary-v3-state-v1"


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
                 model_sync=None):
        if not isinstance(program, ProgramSpec):
            raise TypeError("V3 needs the same validated initial ProgramSpec as V0/V1")
        if not isinstance(protocol, V3Protocol):
            raise TypeError("V3 needs an explicit V3Protocol")
        for name, value in (("policy_provider", policy_provider), ("refresh_service", refresh_service),
                            ("inner_factory", inner_factory), ("outer_train", outer_train),
                            ("acceptance", acceptance)):
            if not callable(value):
                raise TypeError(f"V3 {name} must be callable")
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
        self.state_path = self.output / "v3-state.json"
        self.current = initial_model_ref
        self.exposed: set[str] = set()
        self.rounds: list[dict] = []
        self.attempts: list[dict] = []
        self.blocked = None

    def _header(self):
        return {"schema": SCHEMA, "program_hash": self.program.recipe_hash,
                "direction_hash": self.direction.direction_hash,
                "pool_fingerprint": digest(list(self.pool_ids)),
                "initial_model_hash": self.initial_model_hash,
                "protocol": self.protocol.to_dict()}

    def _save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        from self_curate.training.recovery import atomic_json
        atomic_json(self.state_path, {**self._header(), "current_model": self.current,
                                      "exposed_ids": sorted(self.exposed),
                                      "rounds": self.rounds, "attempts": self.attempts,
                                      "blocked": self.blocked,
                                      "complete": (len(self.rounds) == self.protocol.rounds
                                                   and self.blocked is None)})

    def _load(self):
        if not self.state_path.exists():
            if self.resume:
                raise FileNotFoundError("V3 resume requested without state")
            return
        if not self.resume:
            raise FileExistsError("V3 output exists; use resume")
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        for key, value in self._header().items():
            if payload.get(key) != value:
                raise ValueError(f"V3 resume changed {key}")
        self.current = payload["current_model"]
        self.exposed = set(payload["exposed_ids"])
        self.rounds = list(payload["rounds"])
        self.attempts = list(payload["attempts"])
        self.blocked = payload.get("blocked")

    def run(self):
        self._load()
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
            policy = self.policy_provider(model_ref=self.current, round_index=round_index,
                                          history=tuple(self.rounds), skills=self.direction.skills)
            if not isinstance(policy, dict) or not isinstance(policy.get("program"), ProgramSpec):
                raise ValueError("V3 Lopt policy must provide a validated ProgramSpec")
            if policy.get("final_benchmark_visible") is not False:
                raise ValueError("V3 policy/agent must explicitly deny final-benchmark access")
            refresh = self.refresh_service(model_ref=self.current, round_index=round_index,
                                           focus=policy.get("focus"), excluded_ids=tuple(sorted(self.exposed)))
            context = getattr(refresh, "focused_context", None)
            if context is None:
                context = refresh.get("context") if isinstance(refresh, dict) else None
            if context is None:
                raise ValueError("V3 refresh produced no inner-search context")
            existing = {row["attempt"]: row for row in self.attempts if row["round"] == round_index}
            best = None
            attempt_program = policy["program"]
            best_program = None
            for attempt in range(1, self.protocol.max_inner_attempts + 1):
                next_program = None
                if attempt in existing:
                    record = existing[attempt]
                    candidate = _SavedCandidate(record) if record.get("candidate") else None
                    if record.get("next_program"):
                        attempt_program = parse_program(record["next_program"])
                    elif record.get("program"):
                        attempt_program = parse_program(record["program"])
                else:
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
                              "program_hash": (candidate_program.recipe_hash
                                               if candidate_program is not None else attempt_program.recipe_hash),
                              "flow_path": getattr(result, "flow_path", None),
                              "flow_id": getattr(result, "flow_id", None),
                              "lexec_path": getattr(result, "lexec_path", None),
                              "leval_path": getattr(result, "leval_path", None),
                              "candidate": None if candidate is None else {
                                  "batch": candidate.request.batch.to_dict(),
                                  "batch_id": candidate.request.batch.batch_id,
                                  "score": score,
                                  "validation_status": candidate.validation.status},
                              "valid": candidate is not None and getattr(getattr(candidate, "validation", None), "status", None) == "valid"}
                    next_program = getattr(result, "next_program", None)
                    self.attempts.append(record)
                    self._save()
                valid = bool(record.get("valid")) and candidate is not None
                if valid:
                    score = record["candidate"].get("score")
                    if best is None:
                        best = candidate
                        best_score = score
                        best_batch_id = candidate.request.batch.batch_id
                        best_program = parse_program(record["program"]) if record.get("program") else attempt_program
                    else:
                        candidate_batch_id = record["candidate"]["batch_id"]
                        if (score, candidate_batch_id) > (best_score, best_batch_id):
                            best, best_score, best_batch_id = candidate, score, candidate_batch_id
                            best_program = parse_program(record["program"]) if record.get("program") else attempt_program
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
            # Verify the best is the maximum valid score and is the saved manifest.
            valid_rows = [row for row in self.attempts
                          if row["round"] == round_index and row.get("valid")
                          and row.get("candidate")]
            valid_scores = [(float(row["candidate"].get("score")), row) for row in valid_rows]
            if not valid_scores:
                raise RuntimeError("V3 best selection has no valid scored candidate")
            max_score = max(score for score, _ in valid_scores)
            if float(best_score) != max_score:
                raise ValueError("V3 best score is not the maximum valid attempt score")
            best_row = next(row for row in valid_rows
                            if row["candidate"]["batch_id"] == best.request.batch.batch_id)
            if tuple(best_row["candidate"]["batch"]["training_order"]) != tuple(
                    best.request.batch.training_order):
                raise AssertionError("V3 best candidate and saved manifest order differ")
            best_verification = {
                "round": round_index, "best_score": max_score,
                "best_attempt": best_row["attempt"],
                "best_batch_id": best.request.batch.batch_id,
                "manifest_order_hash": digest(list(best.request.batch.training_order)),
                "valid_attempt_count": len(valid_rows),
            }
            # The exact historical best BatchManifest, never a re-materialized list.
            batch = best.request.batch
            if len(batch.training_order) != quota:
                raise ValueError("V3 best batch does not contain the exact round quota", expected=quota, actual=len(batch.training_order))
            if tuple(batch.training_order) != tuple(best.request.batch.training_order):
                raise AssertionError("V3 best batch order changed")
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
                trained = self.outer_train(model_ref=self.current, batch=batch, round_index=round_index,
                                           attempt="best", program=(best_program or policy["program"]),
                                           epoch_policy=self.protocol.epoch_policy,
                                           dev_count=self.protocol.dev_count,
                                           inner_mode=self.protocol.inner_mode,
                                           resume=resume_training)
                atomic_json(round_stage, {"stage": "trained_pending_evaluation",
                                          "identity": stage_identity, "trained": trained})
            if not isinstance(trained, dict) or not trained.get("model_ref"):
                raise ValueError("V3 outer training returned no model reference")
            consumed = tuple(trained.get("training_order") or batch.training_order)
            if consumed != tuple(batch.training_order):
                raise ValueError("V3 training consumption differs from the best manifest")
            best_verification["consumed_order_hash"] = digest(list(consumed))
            if decision is None:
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
            if not isinstance(decision, dict) or decision.get("outcome") not in ("accept", "reject"):
                raise ValueError("Saved V3 acceptance decision is invalid")
            if decision["outcome"] == "accept":
                self.current = trained["model_ref"]
                if self.model_sync is not None:
                    self.model_sync(self.current)
            excluded_before = tuple(sorted(self.exposed))
            self.exposed.update(batch.training_order)
            best_attempt = next(a for a in self.attempts
                                if a["round"] == round_index and a["candidate"]
                                and a["candidate"]["batch_id"] == batch.batch_id)
            self.rounds.append({"round": round_index, "batch_id": batch.batch_id,
                                "program_hash": best_attempt.get("program_hash", policy["program"].recipe_hash),
                                "policy_program_hash": policy["program"].recipe_hash,
                                "baseline_model": trained.get("model_before"),
                                "refresh_excluded_hash": digest(list(excluded_before)),
                                "evidence_report": best_attempt.get("leval_path"),
                                "flow_id": best_attempt.get("flow_id"),
                                "training_order": list(batch.training_order),
                                "inner_attempts": self.protocol.max_inner_attempts,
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
        return self.state_path
