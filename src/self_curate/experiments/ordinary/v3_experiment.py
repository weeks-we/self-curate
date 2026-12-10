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
from self_curate.contracts.program import ProgramSpec
from self_curate.search.skill_direction import SkillDirection, freeze_skill_direction
from types import SimpleNamespace

SCHEMA = "ordinary-v3-state-v1"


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

    def __post_init__(self):
        if self.rounds != 3:
            raise ValueError("V3 is fixed to three outer rounds")
        if len(self.round_budgets) != self.rounds or any(type(v) is not int or v < 1 for v in self.round_budgets):
            raise ValueError("V3 needs one explicit positive selection budget per round")
        if self.max_inner_attempts != 5:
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
                "acceptance_policy": self.acceptance_policy.to_dict(), "epoch_policy": self.epoch_policy,
                "dev_count": self.dev_count, "improvement_threshold": self.improvement_threshold}


class V3Runner:
    def __init__(self, *, program: ProgramSpec, skill_catalog, pool_ids, protocol: V3Protocol,
                 policy_provider, refresh_service, inner_factory, outer_train, acceptance,
                 output, initial_model_ref, initial_model_hash, resume=False):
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
        self.output = Path(output)
        self.initial_model_ref = initial_model_ref
        self.initial_model_hash = str(initial_model_hash)
        self.resume = bool(resume)
        self.state_path = self.output / "v3-state.json"
        self.current = initial_model_ref
        self.exposed: set[str] = set()
        self.rounds: list[dict] = []
        self.attempts: list[dict] = []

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
                                      "complete": len(self.rounds) == self.protocol.rounds})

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

    def run(self):
        self._load()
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
            for attempt in range(1, self.protocol.max_inner_attempts + 1):
                if attempt in existing:
                    record = existing[attempt]
                    candidate = _SavedCandidate(record) if record.get("candidate") else None
                else:
                    search = self.inner_factory(program=policy["program"], context=context,
                                                round_index=round_index, attempt=attempt,
                                                excluded_ids=tuple(sorted(self.exposed)), quota=quota)
                    result = search.run() if hasattr(search, "run") else search()
                    candidate = getattr(result, "best", None)
                    score = None
                    if candidate is not None:
                        score = getattr(candidate, "score", None)
                        if score is None:
                            score = getattr(getattr(candidate, "validation", None), "total_value", None)
                    record = {"round": round_index, "attempt": attempt,
                              "search_status": getattr(result, "status", None),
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
                    self.attempts.append(record)
                    self._save()
                valid = bool(record.get("valid")) and candidate is not None
                if valid:
                    score = record["candidate"].get("score")
                    if best is None:
                        best = candidate
                        best_score = score
                        best_batch_id = candidate.request.batch.batch_id
                    else:
                        candidate_batch_id = record["candidate"]["batch_id"]
                        if (score, candidate_batch_id) > (best_score, best_batch_id):
                            best, best_score, best_batch_id = candidate, score, candidate_batch_id
            if best is None:
                raise RuntimeError("V3 produced no feasible validated inner candidate")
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
            trained = self.outer_train(model_ref=self.current, batch=batch, round_index=round_index,
                                       attempt="best", program=policy["program"],
                                       epoch_policy=self.protocol.epoch_policy,
                                       dev_count=self.protocol.dev_count,
                                       inner_mode=self.protocol.inner_mode)
            if not isinstance(trained, dict) or not trained.get("model_ref"):
                raise ValueError("V3 outer training returned no model reference")
            decision = self.acceptance(model_ref=self.current, trained=trained,
                                       threshold=self.protocol.improvement_threshold,
                                       policy=self.protocol.acceptance_policy, round_index=round_index)
            if not isinstance(decision, dict) or decision.get("outcome") not in ("accept", "reject"):
                raise ValueError("V3 acceptance must return accept/reject with evidence")
            if decision["outcome"] == "accept":
                self.current = trained["model_ref"]
            self.exposed.update(batch.training_order)
            best_attempt = next(a for a in self.attempts
                                if a["round"] == round_index and a["candidate"]
                                and a["candidate"]["batch_id"] == batch.batch_id)
            self.rounds.append({"round": round_index, "batch_id": batch.batch_id,
                                "program_hash": policy["program"].recipe_hash,
                                "evidence_report": best_attempt.get("leval_path"),
                                "flow_id": best_attempt.get("flow_id"),
                                "training_order": list(batch.training_order),
                                "inner_attempts": self.protocol.max_inner_attempts,
                                "best_attempt": best_attempt["attempt"],
                                "model_before": trained.get("model_before"),
                                "model_after": self.current,
                                "decision": decision["outcome"], "decision_evidence": decision.get("evidence"),
                                "cost_receipt": trained.get("cost_receipt"),
                                "cost_receipt_hash": trained.get("cost_receipt_hash")})
            self._save()
        return self.state_path
