"""Versioned production assembly for EXP002 V3 on an explicit local CPU bundle.

The pipeline is the project's existing one:

    Lopt proposal -> Focused refresh contract -> InnerSearch/role loop
      -> outer SFT through BackendTrainer -> deterministic acceptance

Only leaf assets (the tiny local model and deterministic development scoring) are
substituted for a CPU acceptance run.  A server bundle uses the same assembly
with real role clients, validators, and training services injected from the
executing site; this module never asks an executor to write a Python factory.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from self_curate.agents import RoleTeam, build_feedback, propose_program
from self_curate.contracts import (
    ArtifactRef,
    ComputeCost,
    ConstraintResult,
    ObjectiveSpec,
    ResourceUsage,
    SkillValue,
    SkillWeight,
    digest,
)
from self_curate.contracts.feedback import EditPolicy, ValidationRequest, ValidationResult
from self_curate.contracts.program import parse_program
from self_curate.data import MetricView
from self_curate.experiments.ordinary.common import read, sha
from self_curate.experiments.ordinary.local_runtime import (
    LocalModelStore,
    LocalTinyBackend,
)
from self_curate.experiments.ordinary.v1_factory import BackendTrainer
from self_curate.experiments.ordinary.v3_experiment import V3Protocol, V3Runner
from self_curate.operators import BudgetPolicy, ExecutionContext, QualityPolicy, prepare_selection
from self_curate.preparation.pool_m1 import FixtureTokenizationBackend, frozen_pool_to_records
from self_curate.search import InnerSearch, StopDecision

SCHEMA = "exp002-v3-bundle-v1"


class LocalRoleClient:
    """Deterministic role client for local CPU assembly only."""

    synthetic = True

    def __init__(self, model_ref):
        self.model_ref = model_ref
        self.calls = []

    def generate_json(self, *, role, system_prompt, payload, timeout_seconds):
        self.calls.append(role)
        work = payload.get("work") or {}
        if role == "lexec":
            return {"content": {"action": "execute", "program_hash": work.get("program_hash"),
                                "context_hash": work.get("context_hash")}}
        if role == "leval":
            return {"content": {"source_feedback_hash": work.get("feedback_hash"),
                                "commentary": "local deterministic role output",
                                "hypotheses": ["revalidate the current program"]}}
        parent = work.get("input", {}).get("parent_program")
        if not parent:
            raise ValueError("local Lopt role has no parent program")
        return {"content": {
            "program": parent,
            "rationale": "keep the frozen parent program",
            "hypothesis": "local deterministic no-op proposal",
            "cited_feedback_id": work["input"]["feedback"]["feedback_id"],
        }}


class LocalValidator:
    """Deterministic development value used only by the local bundle."""

    synthetic = True
    backend = "mock"

    def __init__(self, *, skills, objective):
        self.skills = tuple(skills)
        self.objective = objective
        self.calls = []

    def evaluate(self, request):
        self.calls.append(request)
        value = 0.5 + int(digest({"batch": request.batch.batch_id, "model": request.model_ref.model_hash})[:8], 16) / 2**32 / 10
        return ValidationResult(
            "local-validation-" + digest(request.to_dict()),
            request.request_hash,
            "valid",
            tuple(SkillValue(skill, value) for skill in self.skills),
            value,
            tuple(ConstraintResult(c.name, value, True) for c in self.objective.constraints),
            None,
            ArtifactRef("mock://exp002-v3/local-validation/" + request.request_hash, request.request_hash),
            ResourceUsage(ComputeCost(0.0, 0, 0), scoring_tokens=1),
            "mock",
        )


class LocalPolicy:
    """Use the actual Lopt proposal function, falling back to the parent on a block."""

    def __init__(self, program, *, edit_policy, skills):
        self.program = program
        self.edit_policy = edit_policy
        self.skills = tuple(skills)
        self.last_request = None
        self.last_result = None

    def __call__(self, *, model_ref, round_index, history, skills):
        program = self.program
        if self.last_request is not None and self.last_result is not None:
            try:
                feedback = build_feedback(self.last_request, self.last_result, memory_namespace="v3-leval")
                proposal, _attempts = propose_program(
                    self.last_request, self.last_result, feedback, self.edit_policy,
                    method="rule", memory_namespace="v3-lopt",
                )
                if proposal.status == "proposed" and proposal.program is not None:
                    program = proposal.program
            except Exception:
                # A blocked rule proposal is evidence, not a reason to invent an edit.
                program = self.program
        return {"program": program, "focus": (tuple(skills) if round_index > 1 else None),
                "final_benchmark_visible": False}


class LocalRefresh:
    """Small production-shaped refresh boundary for the local bundle."""

    synthetic = True

    def __init__(self, *, records, skills):
        self.records = tuple(records)
        self.skills = tuple(skills)

    def __call__(self, *, model_ref, round_index, focus, excluded_ids):
        excluded = set(excluded_ids)
        eligible = tuple(r for r in self.records if r.data_id not in excluded)
        return SimpleNamespace(focused_context={"round": round_index, "eligible_ids": [r.data_id for r in eligible],
                                                 "skills": tuple(focus or self.skills)})


class LocalAcceptance:
    synthetic = True

    def __init__(self, *, threshold, dev_count):
        self.threshold = float(threshold)
        self.dev_count = int(dev_count)
        self.calls = []

    def _score(self, model_ref, round_index):
        return 0.5 + 0.05 * int(round_index) + int(digest({"model": model_ref, "round": round_index})[:8], 16) / 2**32 / 100

    def __call__(self, *, model_ref, trained, threshold, policy, round_index):
        before = self._score(model_ref, round_index)
        after = self._score(trained.get("model_ref"), round_index)
        accept = after - before >= float(threshold)
        self.calls.append({"round": round_index, "before": before, "after": after, "accept": accept})
        if accept and getattr(self, "runtime", None) is not None:
            from self_curate.contracts import ModelRef

            runtime = self.runtime
            runtime.current_model_ref = ModelRef(
                base_model_id=runtime.model_ref.base_model_id, revision=runtime.model_ref.revision,
                weights_hash=trained["model_hash"], tokenizer=runtime.model_ref.tokenizer,
                parameterization="full",
            )
        return {"outcome": "accept" if accept else "reject",
                "evidence": {"before": before, "after": after, "threshold": threshold,
                             "dev_count": self.dev_count, "synthetic": True},
                "reason": "local deterministic threshold acceptance"}


class V3BundleRuntime:
    def __init__(self, bundle, output, resume=False):
        if bundle.get("schema") != SCHEMA:
            raise ValueError("Unsupported EXP002 V3 bundle schema")
        if bundle.get("execution") != "local_tiny":
            raise ValueError("This local runtime only accepts execution=local_tiny; server assets belong in the site bundle")
        self.bundle = bundle
        self.output = Path(output)
        self.resume = bool(resume)
        self.pool = Path(bundle["pool"])
        rows = [json.loads(line) for line in (self.pool / "pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenization = FixtureTokenizationBackend(name=bundle.get("tokenizer_name", "exp002-v3-fixture"))
        self.records = frozen_pool_to_records(rows, domain=bundle["domain"], tokenization_backend=self.tokenization)
        self.program = parse_program(read(bundle["program"]))
        self.skills = tuple(bundle["skill_catalog"])
        self.backend = LocalTinyBackend(
            initial_path=bundle["model_path"], tokenization_backend=self.tokenization,
            steps=int(bundle.get("local_steps", 1)), learning_rate=float(bundle.get("local_learning_rate", 1e-2)),
        )
        config = read(bundle["config"]) if isinstance(bundle["config"], str) else dict(bundle["config"])
        self.config = config
        self.initial = self.backend.initial(config)
        self.store = LocalModelStore({})
        from self_curate.contracts import ModelRef

        self.model_ref = ModelRef(
            base_model_id=bundle.get("model_id") or config.get("model", "local_tiny"),
            revision=bundle.get("revision", "local"),
            weights_hash=self.initial["identity"], tokenizer=self.tokenization.identity,
            parameterization="full",
        )
        self.store.register(self.model_ref.model_hash, self.initial["base_path"])
        self.current_model_ref = self.model_ref
        self.initial_model_ref = {
            "model_ref": self.model_ref.to_dict(), "identity": self.model_ref.model_hash,
            "base_path": self.initial["base_path"], "loader": self.initial["loader"], "adapter": None,
        }
        self.initial_hash = self.model_ref.model_hash
        self.budget = BudgetPolicy(**bundle["budget"])
        self.objective = ObjectiveSpec(
            "exp002-v3-local", tuple(SkillWeight(s, 1.0 / len(self.skills)) for s in self.skills),
            (), ArtifactRef("mock://exp002-v3/estimator", "a" * 64),
            ArtifactRef("mock://exp002-v3/acceptance", "b" * 64),
        )
        self.edit_policy = EditPolicy(0.125, 0.01, 0.99, 1, 4, 128, 2, 30)
        self.protocol = V3Protocol(
            rounds=3,
            round_budgets=tuple(int(v) for v in bundle["round_budgets"]),
            max_inner_attempts=5,
            inner_mode=bundle["inner_mode"],
            acceptance_policy=ArtifactRef("mock://exp002-v3/acceptance", "b" * 64),
            epoch_policy=dict(bundle["epoch_policy"]),
            dev_count=int(bundle["dev_count"]),
            improvement_threshold=float(bundle["improvement_threshold"]),
        )
        self.policy = LocalPolicy(self.program, edit_policy=self.edit_policy, skills=self.skills)
        self.refresh = LocalRefresh(records=self.records, skills=self.skills)
        self.acceptance = LocalAcceptance(threshold=self.protocol.improvement_threshold,
                                          dev_count=self.protocol.dev_count)
        self.acceptance.runtime = self
        self.trainer = BackendTrainer(backend=self.backend, config=config,
                                      records=rows, output=self.output)
        self.records_by_id = {row["id"]: row for row in rows}

    def _context(self, *, round_index, model_ref, excluded_ids, quota):
        view = MetricView(tuple(r for r in self.records if r.data_id not in set(excluded_ids)))
        return ExecutionContext(
            view, QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), self.budget,
            self.current_model_ref, (), training_seed=int(self.config.get("seed", 42)), max_nodes=128,
        )

    def inner_factory(self, *, program, context, round_index, attempt, excluded_ids, quota):
        ctx = self._context(round_index=round_index, model_ref=self.current_model_ref,
                            excluded_ids=excluded_ids, quota=quota)
        prepared = prepare_selection(program, ctx, self.objective, backend="mock",
                                     attempt_id=f"v3-r{round_index}-a{attempt}",
                                     invocation_id=f"v3-r{round_index}-a{attempt}-select")
        if prepared.status != "feasible" or prepared.workflow is None:
            raise RuntimeError("V3 local prepared selection is infeasible")
        request = ValidationRequest(
            f"v3-r{round_index}-a{attempt}", self.current_model_ref, prepared.program,
            prepared.workflow.batch, self.objective, ctx.context_hash,
            "predicted_gain", ArtifactRef("mock://exp002-v3/valuation", "c" * 64), "mock",
        )
        client = LocalRoleClient(self.current_model_ref)
        team = RoleTeam(client, model=self.current_model_ref, session_id=f"v3-r{round_index}-a{attempt}",
                        attempt_id=f"v3-r{round_index}-a{attempt}", backend="mock")
        validator = LocalValidator(skills=self.skills, objective=self.objective)
        search = InnerSearch(team, prepared, request, self.edit_policy,
                             search_id=f"v3-r{round_index}-a{attempt}", use_model=True)
        search.step(validator)
        result = search.stop(reason="one local inner attempt complete")
        self.policy.last_request, self.policy.last_result = request, validator.calls[0]
        return _FixedResult(result)

    def outer_train(self, *, model_ref, batch, round_index, attempt, program, **kwargs):
        trained = self.trainer(
            model_ref=model_ref, ids=tuple(batch.training_order), round_index=round_index,
            output=self.output, training_order=tuple(batch.training_order),
            batch_manifest=batch.to_dict(), resume=False,
        )
        self.store.register(trained["model_hash"], trained["model_ref"].get("base_path"))
        return {
            **trained,
            "model_before": model_ref,
            "evidence": {"round": round_index, "attempt": attempt, "program_hash": program.recipe_hash},
        }

    def run(self):
        runner = V3Runner(
            program=self.program, skill_catalog=self.skills,
            pool_ids=tuple(r.data_id for r in self.records), protocol=self.protocol,
            policy_provider=self.policy, refresh_service=self.refresh,
            inner_factory=self.inner_factory, outer_train=self.outer_train,
            acceptance=self.acceptance, output=self.output,
            initial_model_ref=self.initial_model_ref, initial_model_hash=self.initial_hash,
            resume=self.resume,
        )
        return runner.run()


class _FixedResult:
    def __init__(self, result):
        self.result = result

    def run(self):
        return self.result


def build_v3_bundle(bundle_path, *, output, resume=False):
    bundle = read(bundle_path)
    return V3BundleRuntime(bundle, output, resume=resume).run()
