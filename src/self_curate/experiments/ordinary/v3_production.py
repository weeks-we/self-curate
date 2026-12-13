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
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from self_curate.agents import RoleTeam, build_feedback, propose_program
from self_curate.agents.context import ContextPolicy, TokenAccount, char_token_counter
from self_curate.agents.tool_budget import ToolBudget
from self_curate.agents.prompts import load_prompts
from self_curate.analysis import (
    EvidenceToolbox, LevalSession, LexecSession, LoptEvidenceRunner, LoptRevisionBlocked,
    analyze_nice, analyze_sft, build_dev_report, build_flow, build_partial_flow,
    evolve_program_from_report, load_flow, publish_flow, validate_report,
)
from self_curate.contracts import (
    ArtifactRef,
    ComputeCost,
    ConstraintResult,
    ContractError,
    ObjectiveSpec,
    ResourceUsage,
    SkillValue,
    SkillWeight,
    digest,
)
from self_curate.contracts.feedback import EditPolicy, ValidationRequest, ValidationResult
from self_curate.contracts.program import parse_program
from self_curate.data import MetricView
from self_curate.experiments.ordinary.common import read, sha, write
from self_curate.experiments.ordinary.local_runtime import (
    LocalModelStore,
    LocalTinyBackend,
)
from self_curate.experiments.ordinary.v1_factory import BackendTrainer
from self_curate.baselines.errors import BaselineError, Codes
from self_curate.experiments.ordinary.v3_experiment import V3Protocol, V3Runner
from self_curate.operators import BudgetPolicy, ExecutionContext, QualityPolicy, prepare_selection
from self_curate.preparation.pool_m1 import FixtureTokenizationBackend, frozen_pool_to_records
from self_curate.search import InnerSearch, StopDecision

SCHEMA = "exp002-v3-bundle-v1"


class LocalRoleClient:
    """Deterministic role client for local CPU assembly only.

    It speaks the same interactive work schema as the production harness, but it
    is an explicit test double: the server path injects a real shared role
    client instead.  It never reads files, shell, Python or final benchmarks.
    """

    synthetic = True

    def __init__(self, model_ref, *, toolbox=None):
        self.model_ref = model_ref
        self.calls = []
        self.toolbox = toolbox

    def _lexec(self, work):
        node = work.get("node") or {}
        observations = work.get("observations") or []
        if node.get("duplicate_outputs"):
            return {"action": "stop", "reason": "duplicate output IDs at " + str(node.get("node_id"))}
        if observations:
            return {"action": "continue"}
        if node.get("exclusion_count") and "exclusion_reasons" in (work.get("tools") or ()):
            return {"action": "diagnose", "tool": "exclusion_reasons",
                    "request": {"node_id": node.get("node_id")}}
        return {"action": "continue"}

    def _leval(self, work):
        observations = work.get("observations") or []
        step = int(work.get("step") or 1)
        if step == 1:
            return {"action": "call", "tool": "evaluation_summary", "request": {},
                    "reason": "validity and denominator"}
        if step == 2:
            return {"action": "call", "tool": "output_failures", "request": {},
                    "reason": "output failure slice"}
        return {"action": "final", "report": {
            "observations": [
                {"call": 0, "question": "Is the development evaluation valid and complete?",
                 "conclusion": "validity checked from the code-owned report"},
                {"call": 1, "question": "Are output failures concentrated enough to explain the change?",
                 "conclusion": "output failure slice checked"},
            ],
            "hypotheses": [{
                "hypothesis": "output failures may contribute to the observed change",
                "support": "truncation/format slice",
                "against": "single-run correlation; no intervention",
            }],
            "unresolved": [],
            "recommended_changes": [{
                "action": "review_selection_path", "field": "skills",
                "reason": "controlled selection rerun needed", "requires_verification": True,
            }],
            "insufficient_evidence": False,
        }}

    def _lopt(self, work):
        parent = work.get("parent_program")
        if not parent:
            raise ValueError("local Lopt role has no parent program")
        report_hash = (work.get("evidence_report") or {}).get("report_hash")
        citations = [row["id"] for row in (work.get("observations") or [])][:1]
        raw = json.loads(json.dumps(parent))
        changed = []
        for node in raw["nodes"]:
            if node["op"] == "SampleSelect" and node["params"].get("method") == "uniform":
                node["params"]["method"] = "ranked"
                changed.append(node["id"])
                break
        if changed:
            raw["program_id"] = "local-evidence-" + digest({"parent": parent.get("program_id"),
                                                            "report": report_hash})[:16]
            raw["parent_id"] = parent["program_id"]
            return {
                "task": "inner_revision",
                "parent_program_id": parent["program_id"],
                "parent_recipe_hash": (work.get("parent_recipe_hash")),
                "program": raw,
                "change_summary": "rank the SampleSelect node instead of uniform sampling",
                "hypothesis": "ranking should change the next batch composition",
                "cited_feedback_id": report_hash,
                "cited_report_hash": report_hash,
                "cited_observation_ids": citations,
                "expected_flow_change": "SampleSelect emits ranked rather than uniform IDs",
                "validation_metric": work.get("validation_metric") or "selection_dev",
                "no_change": False,
            }
        return {
            "task": "inner_revision",
            "parent_program_id": parent["program_id"],
            "parent_recipe_hash": work.get("parent_recipe_hash"),
            "program": parent,
            "change_summary": "no evidence-backed change",
            "hypothesis": "current program remains appropriate",
            "cited_feedback_id": report_hash,
            "cited_report_hash": report_hash,
            "cited_observation_ids": citations,
            "expected_flow_change": "none",
            "validation_metric": work.get("validation_metric") or "selection_dev",
            "no_change": True,
        }

    def generate_json(self, *, role, system_prompt, payload, timeout_seconds):
        self.calls.append(role)
        work = payload.get("work") or {}
        kind = work.get("kind")
        if kind == "lexec_interactive":
            return {"content": self._lexec(work)}
        if kind == "leval_interactive":
            return {"content": self._leval(work)}
        if kind == "lopt_inner_revision":
            return {"content": self._lopt(work)}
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

    def __init__(self, *, skills, objective, candidate_trainer=None, model_ref=None,
                 round_index=None, attempt=None, output=None, inner_mode="candidate_sft",
                 resume=False):
        self.skills = tuple(skills)
        self.objective = objective
        self.calls = []
        self.last_report = None
        self.last_exposure = None
        self.candidate_trainer = candidate_trainer
        self.model_ref = model_ref
        self.round_index = round_index
        self.attempt = attempt
        self.output = output
        self.inner_mode = inner_mode
        self.resume = bool(resume)

    def evaluate(self, request):
        self.calls.append(request)
        trained = None
        if self.inner_mode == "candidate_sft" and self.candidate_trainer is not None:
            candidate_output = Path(self.output) / "candidate-sft" / f"attempt-{self.attempt}"
            trained = self.candidate_trainer(
                model_ref=self.model_ref, ids=tuple(request.batch.training_order),
                round_index=self.round_index,
                output=candidate_output,
                training_order=tuple(request.batch.training_order),
                batch_manifest=request.batch.to_dict(),
                resume=bool(self.resume and candidate_output.exists()),
            )
            self.last_exposure = {
                "available": True, "kind": "candidate_sft",
                "ids": list(request.batch.training_order),
                "selection_hash": request.batch.batch_id,
                "model_before": self.model_ref.get("identity") if isinstance(self.model_ref, dict) else self.model_ref,
                "model_after": trained.get("model_hash"),
                "cost_receipt": trained.get("cost_receipt"),
                "cost_receipt_hash": trained.get("cost_receipt_hash"),
            }
        value = 0.5 + int(digest({"batch": request.batch.batch_id, "model": request.model_ref.model_hash})[:8], 16) / 2**32 / 10
        tasks = []
        for index, task_id in enumerate(request.batch.training_order):
            tasks.append({
                "task_id": task_id,
                "skills": [self.skills[index % len(self.skills)]],
                "passed": bool(int(digest({"batch": request.batch.batch_id, "task": task_id})[:2], 16) % 3),
                "output_tokens": 32, "max_tokens": 32,
                "truncated": index == 0,
                "empty": False, "format_error": False, "score": value,
            })
        self.last_report = build_dev_report(
            model_hash=(trained or {}).get("model_hash") or request.model_ref.model_hash,
            benchmark="selection_dev", tasks=tasks,
        )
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
    """Use the actual Lopt task path; local fallback is an explicit test double."""

    def __init__(self, program, *, edit_policy, skills, runtime_builder=None, strict=False):
        self.program = program
        self.edit_policy = edit_policy
        self.skills = tuple(skills)
        self.runtime_builder = runtime_builder
        self.strict = bool(strict)
        self.last_request = None
        self.last_result = None
        self.report = None
        self.last_report = None
        self.last_flow = None
        self.evidence_result = None
        self.evidence_error = None

    def __call__(self, *, model_ref, round_index, history, skills):
        if self.report is not None and self.last_flow is not None and self.runtime_builder is not None:
            try:
                runtime = self.runtime_builder(model_ref, round_index)
                evidence = LoptEvidenceRunner(
                    runtime, parent_program=self.program, report=self.report,
                    flow=self.last_flow, skills=self.skills, edit_policy=self.edit_policy,
                    max_attempts=self.edit_policy.max_model_attempts,
                    validation_metric="selection_dev",
                ).propose()
                self.evidence_result = evidence
                self.evidence_error = None
                self.program = evidence["program"]
                return {"program": evidence["program"],
                        "focus": (tuple(skills) if round_index > 1 else None),
                        "evidence_program": evidence, "final_benchmark_visible": False}
            except Exception as exc:
                # The local bundle records the failed evidence consumption; the
                # server policy is strict and refuses to synthesize a revision.
                self.evidence_error = {"type": type(exc).__name__, "message": str(exc)}
                if self.strict:
                    raise
        program = self.program
        if self.report is not None:
            evidence = evolve_program_from_report(program, self.report, skills=self.skills)
            if evidence is not None:
                self.evidence_result = evidence
                return {"program": evidence["program"],
                        "focus": (tuple(skills) if round_index > 1 else None),
                        "evidence_program": evidence, "final_benchmark_visible": False}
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


class LocalRefreshResult:
    """Same focused_context(template) semantics as RefreshResult."""

    def __init__(self, records, *, round_index, skills):
        self.records = tuple(records)
        self.round_index = round_index
        self.skills = tuple(skills)

    @property
    def eligible_ids(self):
        return tuple(record.data_id for record in self.records)

    def focused_context(self, template):
        return replace(template, view=MetricView(self.records))


class LocalRefresh:
    """Small production-shaped refresh boundary for the local bundle."""

    synthetic = True

    def __init__(self, *, records, skills):
        self.records = tuple(records)
        self.skills = tuple(skills)

    def __call__(self, *, model_ref, round_index, focus, excluded_ids):
        excluded = set(excluded_ids)
        eligible = tuple(r for r in self.records if r.data_id not in excluded)
        return LocalRefreshResult(eligible, round_index=round_index,
                                  skills=tuple(focus or self.skills))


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
            if trained.get("model_ref", {}).get("base_path"):
                runtime.store.register(runtime.current_model_ref.model_hash,
                                       trained["model_ref"]["base_path"])
        return {"outcome": "accept" if accept else "reject",
                "evidence": {"before": before, "after": after, "threshold": threshold,
                             "dev_count": self.dev_count, "synthetic": True},
                "reason": "local deterministic threshold acceptance"}


class EngineeringAcceptCompleted:
    """Engineering-smoke acceptance: accept a completed valid checkpoint, not a score gate."""

    synthetic = False

    def __init__(self):
        self.runtime = None
        self.calls = []

    def __call__(self, *, model_ref, trained, threshold, policy, round_index):
        import math
        model = trained.get("model_ref") or {}
        identity = model.get("identity") or model.get("model_hash") or trained.get("model_hash")
        if not identity:
            raise ValueError("Engineering acceptance needs a completed model identity")
        if trained.get("training_complete") is not True:
            raise ValueError("Engineering acceptance needs a complete training receipt")
        if trained.get("status") in ("failed", "cancelled", "unknown"):
            raise ValueError("Engineering acceptance cannot accept an incomplete training status")
        base_path = model.get("base_path") or model.get("adapter")
        if base_path and not Path(base_path).exists():
            raise ValueError("Engineering acceptance checkpoint path is missing")
        cost = trained.get("cost_receipt")
        if cost and (not Path(cost).is_file()
                     or trained.get("cost_receipt_hash") != sha(cost)):
            raise ValueError("Engineering acceptance cost receipt changed")
        before = trained.get("dev_before")
        after = trained.get("dev_after")
        if before is None or after is None:
            raise ValueError("Engineering acceptance needs before/after development values")
        if not (math.isfinite(float(before)) and math.isfinite(float(after))):
            raise ValueError("Engineering acceptance development value is non-finite")
        improved = bool(float(after) >= float(before))
        self.calls.append({"round": round_index, "identity": identity,
                           "before": before, "after": after})
        if self.runtime is not None:
            from self_curate.contracts import ModelRef
            ref = ModelRef(
                base_model_id=self.runtime.model_ref.base_model_id,
                revision=self.runtime.model_ref.revision,
                weights_hash=identity, tokenizer=self.runtime.model_ref.tokenizer,
                parameterization="full",
            )
            self.runtime.current_model_ref = ref
            if model.get("base_path"):
                self.runtime.store.register(ref.model_hash, model["base_path"])
        return {
            "outcome": "accept",
            "evidence": {"acceptance_reason": "engineering_smoke_accept_completed",
                         "before": before, "after": after, "improved": improved,
                         "threshold_ignored": float(threshold),
                         "synthetic": False, "round": round_index},
            "reason": "engineering_smoke_accept_completed",
        }


class _EmptyBatch:
    def __init__(self, batch_id):
        self.batch_id = str(batch_id)
        self.training_order = ()
        self.selection_order = ()


class V3BundleRuntime:
    def __init__(self, bundle, output, resume=False):
        if bundle.get("schema") != SCHEMA:
            raise ValueError("Unsupported EXP002 V3 bundle schema")
        if bundle.get("execution") != "local_tiny":
            raise ValueError("This local runtime only accepts execution=local_tiny; server assets belong in the site bundle")
        self.bundle = bundle
        self.output = Path(output)
        self.resume = bool(resume)
        self.test_profile = True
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
        self.quality = QualityPolicy()
        self.objective = ObjectiveSpec(
            "exp002-v3-local", tuple(SkillWeight(s, 1.0 / len(self.skills)) for s in self.skills),
            (), ArtifactRef("mock://exp002-v3/estimator", "a" * 64),
            ArtifactRef("mock://exp002-v3/acceptance", "b" * 64),
        )
        self.edit_policy = EditPolicy(0.125, 0.01, 0.99, 1, 4, 128, 2,
                                          float(bundle.get("role_timeout_seconds", 30)))
        self.context_policy = ContextPolicy(
            limit=int(bundle.get("context_tokens", 8192)),
            output_reserve=int(bundle.get("context_output_reserve", 1024)),
            margin_tokens=int(bundle.get("context_margin", 64)),
        )
        self.token_counter = char_token_counter
        self.prompts = load_prompts(bundle.get("prompts") or Path(__file__).resolve().parents[4] / "configs" / "ordinary" / "prompts")
        self.prompt_hashes = {role: prompt.prompt_hash for role, prompt in self.prompts.items()}
        self.run_profile = {
            "schema": "exp002-run-profile-v1",
            "profile": "local_tiny",
            "synthetic": True,
            "model_hash": self.model_ref.model_hash,
            "tokenizer_hash": getattr(self.model_ref.tokenizer, "tokenizer_hash", None),
            "prompt_hashes": self.prompt_hashes,
            "bundle_hash": digest(bundle),
            "context_policy": self.context_policy.to_dict(),
        }
        minimal_interaction = bool(bundle.get("synthetic_minimal_interaction", False))
        if minimal_interaction and not (bundle.get("test_profile")
                and bundle.get("synthetic") and bundle.get("external_proxy_test")):
            raise ValueError("Minimal interaction requires explicit synthetic external proxy profile")
        self.protocol = V3Protocol(
            rounds=1 if minimal_interaction else 3,
            round_budgets=tuple(int(v) for v in bundle["round_budgets"]),
            max_inner_attempts=2 if minimal_interaction else 5,
            synthetic_interaction=minimal_interaction,
            inner_mode=bundle["inner_mode"],
            acceptance_policy=ArtifactRef("mock://exp002-v3/acceptance", "b" * 64),
            epoch_policy=dict(bundle["epoch_policy"]),
            dev_count=int(bundle["dev_count"]),
            improvement_threshold=float(bundle["improvement_threshold"]),
        )
        self.policy = LocalPolicy(self.program, edit_policy=self.edit_policy, skills=self.skills,
                                  runtime_builder=self._policy_runtime,
                                  strict=bool(bundle.get("strict_evidence", False)))
        self.refresh = LocalRefresh(records=self.records, skills=self.skills)
        self.acceptance = LocalAcceptance(threshold=self.protocol.improvement_threshold,
                                          dev_count=self.protocol.dev_count)
        self.acceptance.runtime = self
        self.trainer = BackendTrainer(backend=self.backend, config=config,
                                      records=rows, output=self.output)
        self.records_by_id = {row["id"]: row for row in rows}

    def _accept(self, *, model_ref, trained, threshold, policy, round_index):
        decision = (
            self._site_acceptance(model_ref=model_ref, trained=trained,
                                  threshold=threshold, policy=policy,
                                  round_index=round_index)
            if callable(self._site_acceptance)
            else self._site_acceptance(model_ref=model_ref, trained=trained,
                                       threshold=threshold, policy=policy,
                                       round_index=round_index)
        )
        if decision.get("outcome") == "accept":
            self._sync_current(trained.get("model_ref"))
            accepted_report = trained.get("dev_report")
            if accepted_report is not None:
                if accepted_report.get("model_hash") != trained.get("model_hash"):
                    raise ValueError("Accepted development report belongs to another model")
                self.policy.last_report = accepted_report
        return decision

    def _tool_definitions(self):
        return {
            role: [{"name": name, "description": "Deterministic EXP002 evidence query: " + name,
                    "inputs": {"request": {"type": "string"}}}
                   for name in names]
            for role, names in EvidenceToolbox.NAMES.items()
        }

    def _policy_runtime(self, model_ref, round_index):
        client = LocalRoleClient(model_ref)
        team = RoleTeam(
            client, model=model_ref, session_id=f"v3-policy-r{round_index}",
            prompts=self.prompts, backend="mock",
            tool_names={}, context_policy=self.context_policy,
            token_counter=self.token_counter, tool_definitions={},
        )
        return team.runtime

    def _context(self, *, round_index, model_ref, excluded_ids, quota):
        view = MetricView(tuple(r for r in self.records if r.data_id not in set(excluded_ids)))
        return ExecutionContext(
            view, QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), self.budget,
            self.current_model_ref, (), training_seed=int(self.config.get("seed", 42)), max_nodes=128,
        )

    def _inner_context(self, context, *, round_index, excluded_ids):
        template = self._context(round_index=round_index, model_ref=self.current_model_ref,
                                 excluded_ids=excluded_ids, quota=None)
        if callable(context):
            # RefreshResult.focused_context(template) is the real contract.
            try:
                ctx = context(template)
            except Exception:
                raise
        elif isinstance(context, dict) and context.get("eligible_ids") is not None:
            allowed = set(context["eligible_ids"])
            ctx = replace(template, view=MetricView(
                tuple(r for r in self.records if r.data_id in allowed)))
        elif isinstance(context, ExecutionContext):
            ctx = context
        elif hasattr(context, "view") and hasattr(context, "model_ref"):
            ctx = context
        else:
            ctx = template
        if ctx.model_ref != self.current_model_ref:
            raise ValueError("Refresh context model differs from the current model")
        return ctx

    def inner_factory(self, *, program, context, round_index, attempt, excluded_ids, quota):
        def record_history(**kwargs):
            recorder = getattr(self.policy, "_record_history", None)
            if recorder is not None:
                recorder(**kwargs)

        ctx = self._inner_context(context, round_index=round_index,
                                  excluded_ids=excluded_ids)
        partial_execution = digest({"program": program.recipe_hash, "context": ctx.context_hash,
                                    "round": round_index, "attempt": attempt})

        def partial_toolbox(traces):
            partial = build_partial_flow(
                traces=traces, view=ctx.view, run_id=f"v3-r{round_index}-a{attempt}",
                program_hash=program.recipe_hash, execution_hash=partial_execution,
                outer_round=round_index, inner_attempt=attempt,
                base_model=self.initial_hash, reference_model=self.current_model_ref.model_hash,
            )
            return EvidenceToolbox(
                flow=partial, view=ctx.view, batch=_EmptyBatch(partial["batch_id"]),
                output=None, max_calls_per_role=32, max_result_chars=6000,
            )

        client = LocalRoleClient(self.current_model_ref)
        execution_team = RoleTeam(
            client, model=self.current_model_ref, session_id=f"v3-r{round_index}-a{attempt}-exec",
            attempt_id=f"v3-r{round_index}-a{attempt}", prompts=self.prompts, backend="mock",
            tool_names=EvidenceToolbox.NAMES, context_policy=self.context_policy,
            token_counter=self.token_counter, tool_definitions=self._tool_definitions(),
        )
        lexec_session = LexecSession(
            execution_team.runtime, toolbox_factory=partial_toolbox,
            max_model_calls_per_node=4, max_tool_calls_per_node=4,
        )
        prepared = prepare_selection(program, ctx, self.objective, backend="mock",
                                     attempt_id=f"v3-r{round_index}-a{attempt}",
                                     invocation_id=f"v3-r{round_index}-a{attempt}-select",
                                     step_callback=lexec_session)
        if prepared.status != "feasible" or prepared.workflow is None:
            raise RuntimeError(f"V3 local prepared selection is infeasible: {prepared.status} {prepared.error}")
        request = ValidationRequest(
            f"v3-r{round_index}-a{attempt}", self.current_model_ref, prepared.program,
            prepared.workflow.batch, self.objective, ctx.context_hash,
            "predicted_gain", ArtifactRef("mock://exp002-v3/valuation", "c" * 64), "mock",
        )
        flow_root = self.output / "evidence" / f"round-{round_index:02d}" / f"attempt-{attempt:02d}"
        flow = build_flow(
            prepared, run_id=f"v3-r{round_index}-a{attempt}", branch="v3", outer_round=round_index,
            inner_attempt=attempt, base_model=self.initial_hash,
            reference_model=self.current_model_ref.model_hash,
            budget_policy=self.budget.to_dict(), quality_policy=self.quality.to_dict(),
        )
        publish_flow(flow_root / "flow", flow, resume=self.resume)
        validator = LocalValidator(
            skills=self.skills, objective=self.objective,
            candidate_trainer=self.trainer,
            model_ref={"model_ref": self.current_model_ref.to_dict(),
                       "identity": self.current_model_ref.model_hash,
                       "base_path": self.store.paths.get(self.current_model_ref.model_hash),
                       "adapter": None},
            round_index=round_index, attempt=attempt,
            output=self.output / "candidate-sft" / f"round-{round_index:02d}",
            inner_mode=self.protocol.inner_mode, resume=self.resume,
        )
        toolbox = EvidenceToolbox(
            flow=flow, view=ctx.view, batch=prepared.workflow.batch,
            dev_report=None, before_report=self.policy.last_report,
            training_exposure=None, output=flow_root,
            dry_run_context=ctx, dry_run_objective=self.objective,
            replay_calls=None,
        )
        search_client = LocalRoleClient(self.current_model_ref)
        team = RoleTeam(
            search_client, model=self.current_model_ref,
            session_id=f"v3-r{round_index}-a{attempt}",
            attempt_id=f"v3-r{round_index}-a{attempt}", prompts=self.prompts, backend="mock",
            tool_names=EvidenceToolbox.NAMES, context_policy=self.context_policy,
            token_counter=self.token_counter, tool_definitions=self._tool_definitions(),
        )
        toolbox.runtime = team.runtime
        search = InnerSearch(team, prepared, request, self.edit_policy,
                             search_id=f"v3-r{round_index}-a{attempt}", use_model=False)
        search.step(validator)
        result = search.stop(reason="one local inner attempt complete")
        toolbox.devs = validator.last_report
        toolbox.training_exposure = validator.last_exposure
        toolbox.leval.after = validator.last_report
        toolbox.leval.training_exposure = validator.last_exposure
        leval_report = LevalSession(team.runtime, toolbox).investigate()
        diagnostic = toolbox.lexec.diagnose()
        diagnostic["lexec_steps"] = lexec_session.steps
        diagnostic["lexec_decisions"] = lexec_session.decisions
        team.runtime.set_task_state("lexec", {
            "round": round_index, "attempt": attempt, "flow_id": flow["flow_id"],
            "status": diagnostic["status"], "problems": diagnostic["problems"],
            "next_action": diagnostic["problems"][0]["allowed_actions"] if diagnostic["problems"] else ["publish_batch"],
        })
        execution_team.runtime.set_task_state("lexec", {
            "round": round_index, "attempt": attempt, "flow_id": flow["flow_id"],
            "status": diagnostic["status"], "problems": diagnostic["problems"],
            "next_action": diagnostic["problems"][0]["allowed_actions"] if diagnostic["problems"] else ["publish_batch"],
        })
        team.runtime.set_task_state("leval", {
            "round": round_index, "attempt": attempt, "checklist": [q["question"] for q in leval_report["questions"]],
            "unresolved": leval_report["unresolved"], "recommendations": leval_report["recommended_changes"],
        })
        team.runtime.set_task_state("lopt", {
            "parent_program": prepared.program.program_id, "parent_hash": prepared.program.recipe_hash,
            "evidence_report": leval_report["report_hash"], "proposed_program": None,
        })
        write(flow_root / "lexec-diagnostic.json", diagnostic)
        write(flow_root / "leval-report.json", leval_report)
        write(flow_root / "tool-calls.json", {"calls": lexec_session.observations + toolbox.calls})
        write(flow_root / "role-states.json", {
            "execution": {r: execution_team.runtime.task_state(r) for r in ("lexec",)},
            "investigation": {r: team.runtime.task_state(r) for r in ("leval", "lopt")},
            "prompt_hashes": self.prompt_hashes,
        })
        if self.policy.last_report is not None:
            sft_analysis = analyze_sft(
                flow=flow, before_report=self.policy.last_report,
                after_report=validator.last_report, training_exposure=validator.last_exposure,
            )
            write(flow_root / "sft-analysis.json", sft_analysis)
        if self.protocol.inner_mode == "nice":
            nice_evaluator = _site_value(self.site, "nice_evaluator")
            if nice_evaluator is None:
                nice_report = {
                    "schema": "framework-nice-report-v1", "status": "blocked",
                    "missing": ["missing_scoring_checkpoint_or_adam"],
                    "batch_id": prepared.workflow.batch.batch_id,
                    "training_order": list(prepared.workflow.batch.training_order),
                    "influence_available": False, "optimizer_step_called": False,
                    "weights_updated": False,
                }
            else:
                nice_report = nice_evaluator(
                    request=request, batch=prepared.workflow.batch,
                    model_ref=self.current_model_ref.to_dict(),
                )
                if nice_report.get("batch_id") != prepared.workflow.batch.batch_id or list(
                        nice_report.get("training_order") or []) != list(
                        prepared.workflow.batch.training_order):
                    raise ValueError("Framework NICE report does not bind the exact BatchManifest")
                if nice_report.get("optimizer_step_called") is not False:
                    raise ValueError("Framework NICE may not call optimizer.step")
            write(flow_root / "nice-analysis.json", nice_report)
            sample_scores = nice_report.get("sample_scores") or {}
            influence = {sample_id: row.get("max") for sample_id, row in sample_scores.items()
                         if isinstance(row, dict) and row.get("max") is not None}
            analysis = analyze_nice(
                flow=flow, influence_scores=influence,
                task_directions=nice_report.get("task_ids") or (),
                excluded_ids=(), training_exposure=validator.last_exposure,
                batch_surrogate=nice_report.get("batch_surrogate"),
                influence_available=bool(influence) if nice_report.get("comparable") else False,
            )
            write(flow_root / "nice-influence-analysis.json", analysis)
        self.policy.last_request, self.policy.last_result = request, validator.calls[0]
        self.policy.report = leval_report
        self.policy.last_report = validator.last_report
        self.policy.last_flow = flow
        next_program = prepared.program
        revision_result = None
        if attempt >= self.protocol.max_inner_attempts:
            fixed = _FixedResult(result)
            fixed.flow_path = str(flow_root / "flow")
            fixed.flow_id = flow["flow_id"]
            fixed.lexec_path = str(flow_root / "lexec-diagnostic.json")
            fixed.leval_path = str(flow_root / "leval-report.json")
            fixed.next_program = prepared.program
            return fixed
        try:
            revision = LoptEvidenceRunner(
                team.runtime, parent_program=prepared.program, report=leval_report,
                flow=flow, skills=self.skills, edit_policy=self.edit_policy,
                max_attempts=self.edit_policy.max_model_attempts,
            ).propose()
            next_program = revision["program"]
            revision_result = revision
        except Exception:
            next_program = prepared.program
        record_history(
            round_index=round_index, attempt=attempt, role="lopt",
            stage="inner_revision", action="inner_revision",
            result={"parent_hash": prepared.program.recipe_hash,
                    "next_hash": (next_program.recipe_hash
                                  if next_program is not None else None),
                    "no_change": (revision_result or {}).get("no_change")},
            impact="candidate program for the next attempt",
            limitations="revision is validated before execution",
            next_attention="do not exceed five attempts",
            evidence_refs=[leval_report["report_hash"]])
        fixed = _FixedResult(result)
        fixed.flow_path = str(flow_root / "flow")
        fixed.flow_id = flow["flow_id"]
        fixed.lexec_path = str(flow_root / "lexec-diagnostic.json")
        fixed.leval_path = str(flow_root / "leval-report.json")
        fixed.next_program = next_program
        return fixed

    def outer_train(self, *, model_ref, batch, round_index, attempt, program, **kwargs):
        trained = self.trainer(
            model_ref=model_ref, ids=tuple(batch.training_order), round_index=round_index,
            output=self.output, training_order=tuple(batch.training_order),
            batch_manifest=batch.to_dict(), resume=bool(kwargs.get("resume")),
        )
        self.store.register(trained["model_hash"], trained["model_ref"].get("base_path"))
        result = {
            **trained,
            "model_before": model_ref,
            "training_complete": True,
            "evidence": {"round": round_index, "attempt": attempt, "program_hash": program.recipe_hash},
            "training_order": list(batch.training_order),
        }
        if self.test_profile:
            report = self.policy.last_report or {}
            value = (report.get("counts") or {}).get("passed", 0) / max(1, report.get("denominator") or 1)
            result.setdefault("dev_before", value)
            result.setdefault("dev_after", value)
        return result

    def _initial_development(self):
        return

    def _check_run_profile(self):
        path = self.output / "run-profile.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != self.run_profile:
                raise ValueError("Run profile changed across resume")
        else:
            write(path, self.run_profile)

    def _validate_saved_evidence(self):
        state_path = self.output / "v3-state.json"
        if not state_path.exists():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for attempt in state.get("attempts", []):
            path = attempt.get("flow_path")
            if not path:
                continue
            flow = load_flow(path)
            if flow.get("flow_id") != attempt.get("flow_id"):
                raise ValueError("Saved attempt flow identity changed")
            if not attempt.get("leval_path") or not Path(attempt["leval_path"]).is_file():
                raise ValueError("Saved attempt evidence report is missing")
            report = json.loads(Path(attempt["leval_path"]).read_text(encoding="utf-8"))
            validate_report(report, flow_id=flow["flow_id"])
            if not attempt.get("lexec_path") or not Path(attempt["lexec_path"]).is_file():
                raise ValueError("Saved Lexec diagnostic is missing")

    def run(self):
        self._check_run_profile()
        if self.resume:
            self._validate_saved_evidence()
        runner = V3Runner(
            program=self.program, skill_catalog=self.skills,
            pool_ids=tuple(r.data_id for r in self.records), protocol=self.protocol,
            policy_provider=self.policy, refresh_service=self.refresh,
            inner_factory=self.inner_factory, outer_train=self.outer_train,
            acceptance=self.acceptance, output=self.output,
            initial_model_ref=self.initial_model_ref, initial_model_hash=self.initial_hash,
            resume=self.resume, model_sync=self._sync_current,
        )
        if self.resume:
            runner._load()
            state_path = self.output / "v3-state.json"
            if state_path.is_file():
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                self._sync_current(saved["current_model"])
            else:
                self._sync_current(runner.current)
        self._initial_development()
        return runner.run()

    def _sync_current(self, value):
        if isinstance(value, ModelRef):
            self.current_model_ref = value
        elif (isinstance(value, dict) and value.get("base_model_id")
              and value.get("schema_version")):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            self.current_model_ref = parse_model_ref(value)
        elif (isinstance(value, dict)
              and isinstance(value.get("model_ref"), dict)
              and (value["model_ref"].get("weights_hash")
                   or value["model_ref"].get("identity"))):
            nested = value["model_ref"]
            nested_parameterization = nested.get("parameterization",
                                                 self.model_ref.parameterization)
            if nested_parameterization == "lora" and not nested.get("adapter_hash"):
                raise ValueError("New LoRA model reference has no adapter identity")
            self.current_model_ref = ModelRef(
                base_model_id=self.model_ref.base_model_id, revision=self.model_ref.revision,
                weights_hash=nested.get("weights_hash") or nested.get("identity"),
                tokenizer=self.model_ref.tokenizer,
                parameterization=nested_parameterization,
                adapter_hash=nested.get("adapter_hash"),
            )
        elif isinstance(value, dict) and value.get("identity"):
            parameterization = value.get("parameterization",
                                         self.model_ref.parameterization)
            adapter_hash = value.get("adapter_hash")
            if parameterization == "lora" and not adapter_hash:
                raise ValueError("New LoRA model reference has no adapter identity")
            self.current_model_ref = ModelRef(
                base_model_id=self.model_ref.base_model_id, revision=self.model_ref.revision,
                weights_hash=value.get("weights_hash") or value["identity"],
                tokenizer=self.model_ref.tokenizer,
                parameterization=parameterization,
                adapter_hash=adapter_hash,
            )
        path = value.get("base_path") if isinstance(value, dict) else None
        if path and hasattr(self.store, "paths") and hasattr(self.store, "register"):
            if self.current_model_ref.model_hash not in self.store.paths:
                self.store.register(self.current_model_ref.model_hash, path)


class _FixedResult:
    def __init__(self, result):
        self.result = result
        self.status = result.status
        self.best = result.best
        self.flow_path = None
        self.flow_id = None
        self.lexec_path = None
        self.leval_path = None
        self.next_program = None

    def run(self):
        return self


import importlib.util
import sys as _sys

from self_curate.agents.ordinary import build_team
from self_curate.agents.lopt_tasks import validate_initial_program, validate_round_policy
from self_curate.agents.replay import ReplayClient
from self_curate.contracts import ModelRef
from self_curate.analysis import LiveToolbox


def _site_value(site, name):
    if isinstance(site, dict):
        return site.get(name)
    return getattr(site, name, None)


def _load_site_module(spec):
    path = Path(spec)
    if path.is_file():
        module_name = "self_curate_site_" + digest(str(path.resolve()))[:12]
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(module_spec)
        _sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        return module
    if path.suffix == ".py" or "/" in str(spec) or "\\" in str(spec):
        raise FileNotFoundError(f"Site module does not exist: {spec}")
    return __import__(spec, fromlist=["build_site"])


class ServerValidator:
    """Convert a site-owned development evaluation into existing P1 contracts."""

    synthetic = False
    backend = "real"

    def __init__(self, evaluator, *, skills, objective, round_index, attempt,
                 output, inner_mode, resume=False, backend="real", test_profile=False):
        self.evaluator = evaluator
        self.skills = tuple(skills)
        self.objective = objective
        self.round_index = round_index
        self.attempt = attempt
        self.output = output
        self.inner_mode = inner_mode
        self.resume = bool(resume)
        self.backend = backend
        self.test_profile = bool(test_profile)
        self.calls = []
        self.last_report = None
        self.last_exposure = None
        self.last_error = None

    def evaluate(self, request):
        self.calls.append(request)
        payload = {
            "request": request,
            "model_ref": request.model_ref.to_dict(),
            "round_index": self.round_index,
            "attempt": self.attempt,
            "inner_mode": self.inner_mode,
            "output": str(self.output),
            "resume": self.resume,
        }
        try:
            value = (
                self.evaluator.evaluate(**payload)
                if hasattr(self.evaluator, "evaluate")
                else self.evaluator(**payload)
            )
        except Exception as exc:
            self.last_error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        if not isinstance(value, dict):
            raise ValueError("Server development evaluator must return an object")
        synthetic = value.get("synthetic")
        if self.test_profile:
            if synthetic is not True:
                raise ValueError("Test-profile development result must be explicitly synthetic")
        elif synthetic is not False:
            raise ValueError("Formal server development result must explicitly deny synthetic output")
        tasks = value.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Server development evaluator must return task-level rows")
        report = build_dev_report(
            model_hash=value.get("model_hash") or request.model_ref.model_hash,
            benchmark=value.get("benchmark") or "selection_dev",
            tasks=tasks,
        )
        self.last_report = report
        self.last_exposure = value.get("training_exposure") or value.get("exposure")
        total = value.get("value")
        if total is None:
            total = (report.get("counts") or {}).get("passed", 0) / max(1, report.get("denominator") or 1)
        usage = value.get("usage")
        if isinstance(usage, dict):
            row = dict(usage)
            if isinstance(row.get("compute"), dict):
                row["compute"] = ComputeCost(**row["compute"])
            usage = ResourceUsage(**row)
        elif not isinstance(usage, ResourceUsage):
            if not self.test_profile:
                raise ValueError("Server development usage is missing; refusing zero cost")
            usage = ResourceUsage(ComputeCost(0.0, 0, 0), scoring_tokens=1)
        per_skill = value.get("per_skill") or value.get("skill_values") or {}
        report_counts = report.get("skill_counts") or {}
        missing = [skill for skill in self.skills
                   if skill not in per_skill and skill not in report_counts]
        if missing:
            raise ValueError("Development report misses per-skill values: " + str(missing))
        skill_values = {}
        for skill in self.skills:
            raw = per_skill.get(skill)
            if raw is None:
                raw = report_counts[skill].get("rate")
            if raw is None:
                raise ValueError("Development report has no denominator for skill: " + skill)
            skill_values[skill] = float(raw)
        weight_map = {w.skill: w.weight for w in self.objective.weights}
        total = sum(weight_map[skill] * skill_values[skill] for skill in self.skills)
        artifact = value.get("artifact") or {}
        return ValidationResult(
            "server-validation-" + digest(request.to_dict()),
            request.request_hash,
            "valid",
            tuple(SkillValue(skill, skill_values[skill]) for skill in self.skills),
            float(total),
            tuple(ConstraintResult(c.name, float(total), True) for c in self.objective.constraints),
            None,
            ArtifactRef(artifact.get("uri") or "site://exp002-v3/dev/" + request.request_hash,
                       artifact.get("sha256") or digest(value)),
            usage,
            self.backend,
        )


class CachedDevValidator:
    """Reuse one frozen ability report for all five inner attempts of a round."""

    def __init__(self, validator):
        self.validator = validator
        self.result = None
        self.calls = 0

    def evaluate(self, request):
        if self.result is None:
            self.result = self.validator.evaluate(request)
        self.calls += 1
        return self.result

    @property
    def last_report(self):
        return getattr(self.validator, "last_report", None)

    @property
    def last_exposure(self):
        return getattr(self.validator, "last_exposure", None)

    @property
    def last_error(self):
        return getattr(self.validator, "last_error", None)

    @property
    def synthetic(self):
        return bool(getattr(self.validator, "synthetic", False))

    @property
    def backend(self):
        return getattr(self.validator, "backend", "real")


class NiceValidationProvider:
    """Expose a framework-NICE batch score as the inner ValidationProvider.

    The dev evaluator is still run for capability/Leval evidence, but its score
    never replaces the NICE score used for inner best selection.
    """

    def __init__(self, *, nice_evaluator, dev_validator, skills, objective,
                 model_ref, batch, round_index, attempt, output, test_profile=False,
                 main_skills=()):
        self.nice_evaluator = nice_evaluator
        self.dev_validator = dev_validator
        self.skills = tuple(skills)
        self.objective = objective
        self.model_ref = model_ref
        self.batch = batch
        self.round_index = round_index
        self.attempt = attempt
        self.output = output
        self.test_profile = test_profile
        self.main_skills = tuple(main_skills)
        self.calls = []
        self.last_report = None
        self.last_exposure = None
        self.last_nice = None
        self.last_error = None

    def evaluate(self, request):
        self.calls.append(request)
        if self.nice_evaluator is None:
            raise ValueError("NICE inner provider has no scoring service")
        try:
            dev_result = self.dev_validator.evaluate(request)
        except Exception as exc:
            self.last_error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        self.last_error = getattr(self.dev_validator, "last_error", None)
        import inspect
        arguments = dict(request=request, batch=self.batch,
                         model_ref=self.model_ref.to_dict(),
                         main_skills=self.main_skills)
        signature = inspect.signature(self.nice_evaluator)
        if ("main_skills" not in signature.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values())):
            arguments.pop("main_skills")
        try:
            report = self.nice_evaluator(**arguments)
        except Exception as exc:
            self.last_error = {"stage": "nice_evaluator", "type": type(exc).__name__,
                               "message": str(exc)}
            raise
        if report.get("batch_id") != self.batch.batch_id or list(
                report.get("training_order") or []) != list(self.batch.training_order):
            raise ValueError("NICE report does not bind the exact BatchManifest")
        if report.get("comparable") is False or report.get("status") == "blocked":
            raise ValueError("NICE report is not comparable: " + str(report.get("reason")))
        if report.get("optimizer_step_called") is not False:
            raise ValueError("NICE provider called optimizer.step")
        skill_scores = report.get("skill_scores") or {}
        import math
        weights = {w.skill: w.weight for w in self.objective.weights}
        missing = [s for s in self.skills if s not in skill_scores]
        required_missing = [s for s in missing if weights.get(s, 0) > 0]
        if required_missing:
            raise ValueError("NICE report misses required skill values: "
                             + str(required_missing))
        values = {s: float(skill_scores[s]) for s in self.skills if s in skill_scores}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("NICE skill value is non-finite")
        reported_values = [SkillValue(s, values.get(s)) for s in self.skills]
        if "nice_batch" in weights:
            batch = report.get("batch_surrogate")
            if batch is None:
                raise ValueError("NICE report misses the batch surrogate")
            batch = float(batch)
            if not math.isfinite(batch):
                raise ValueError("NICE batch surrogate is non-finite")
            reported_values.insert(0, SkillValue("nice_batch", batch))
            total = weights["nice_batch"] * batch
        else:
            total = 0.0
        total += sum(weights[s] * values[s] for s in self.skills if s in values)
        constraints = tuple(ConstraintResult(c.name, values.get(c.skill, total), True)
                            for c in self.objective.constraints)
        self.last_report = self.dev_validator.last_report
        self.last_exposure = self.dev_validator.last_exposure
        self.last_nice = report
        evidence = ArtifactRef("framework://nice/" + digest(report), digest(report))
        usage = dev_result.usage
        nice_usage = report.get("usage")
        if nice_usage is not None:
            if isinstance(nice_usage, dict):
                row = dict(nice_usage)
                if isinstance(row.get("compute"), dict):
                    row["compute"] = ComputeCost(**row["compute"])
                usage = ResourceUsage(**row)
            elif isinstance(nice_usage, ResourceUsage):
                usage = nice_usage
            else:
                raise ValueError("NICE usage is not a ResourceUsage")
        return ValidationResult(
            "framework-nice-" + digest({"request": request.request_hash,
                                         "report": digest(report)}),
            request.request_hash, "valid",
            tuple(reported_values),
            float(total), constraints, None, evidence,
            usage, dev_result.backend,
        )


"""V3 Lopt policy/revision through the shared role model."""


class ServerPolicy:
    """Per-round Lopt policy, initial program and evidence revision.

    New protocol (``skill_conditioned_v1``): every outer round emits exactly
    one ``round_policy`` and one ``initial_program`` (parent_id=null) before
    any inner attempt.  Both are persisted before returning, so a resume never
    repeats policy, program, development evaluation or training.  The old
    "one initial program per run" behaviour remains available only for legacy
    bundles whose protocol is not the new one.
    """

    ROUND_STATE = "round-protocol-state.json"
    HISTORY_STATE = "round-history.json"

    def __init__(self, program, *, edit_policy, skills, runtime_factory,
                 strict=True, validation_metric="selection_dev", model_ref_parser=None,
                 round_budgets=(), epochs=1, state_dir=None, protocol=None,
                 quota=None):
        self.program = program
        self.base_program = program
        self.edit_policy = edit_policy
        self.skills = tuple(skills)
        self.runtime_factory = runtime_factory
        self.strict = bool(strict)
        self.validation_metric = validation_metric
        self.model_ref_parser = model_ref_parser or (lambda value: value)
        self.report = None
        self.last_report = None
        self.last_flow = None
        self.evidence_result = None
        self.last_policy = None
        self.current_skills = None
        self.initial_generated = False
        self.round_budgets = tuple(int(v) for v in round_budgets)
        self._initial_saved = False
        self.epochs = int(epochs)
        self.state_dir = Path(state_dir) if state_dir else None
        self.protocol = protocol or "exp002-v3"
        self.quota = dict(quota or {})
        from self_curate.agents.stage_history import StageHistory
        self.stage_history = (StageHistory(Path(state_dir) / "history",
                                           run_id=digest({"state": str(state_dir)}))
                              if state_dir else None)
        self.round_state = {"schema": "framework-round-protocol-v1",
                            "protocol": self.protocol, "rounds": {}}
        self.history_entries = []
        if self.state_dir:
            state_path = self.state_dir / self.ROUND_STATE
            if state_path.is_file():
                self.round_state = read(state_path)
                if (self.round_state.get("schema")
                        != "framework-round-protocol-v1"):
                    raise ValueError("Unsupported round protocol state")
                for value in self.round_state.get("rounds", {}).values():
                    if value.get("initial_program"):
                        self.program = parse_program(value["initial_program"])
                        self.initial_generated = True
            history_path = self.state_dir / self.HISTORY_STATE
            if history_path.is_file():
                self.history_entries = list(
                    read(history_path).get("entries") or [])
            legacy = self.state_dir / "initial-program.json"
            if (self.protocol != "skill_conditioned_v1"
                    and legacy.is_file() and not self.round_state["rounds"]):
                saved = read(legacy)
                self.program = parse_program(saved["program"])
                self.last_policy = saved.get("policy")
                self.initial_generated = True

    def _save_round_state(self):
        if self.state_dir is None:
            return
        from self_curate.training.recovery import atomic_json
        atomic_json(self.state_dir / self.ROUND_STATE, self.round_state)

    def _save_history(self):
        if self.state_dir is None:
            return
        from self_curate.training.recovery import atomic_json
        atomic_json(self.state_dir / self.HISTORY_STATE,
                    {"schema": "framework-round-history-v1",
                     "protocol": "structured_round_v1",
                     "entries": self.history_entries})

    def _save_initial(self):
        if self.state_dir is None:
            return
        write(self.state_dir / "initial-program.json", {
            "program": self.program.to_dict(),
            "policy": self.last_policy,
            "initial_generated": True,
        })

    def _history_for_round(self, round_index):
        from self_curate.experiments.ordinary.framework_skill_protocol import (
            structured_history,
        )
        return structured_history(self.history_entries,
                                  outer_round=int(round_index))

    def _record_history(self, *, round_index, attempt, action, result,
                        impact, limitations, next_attention, evidence_refs,
                        role="lopt", stage="history_record", facts=None):
        from self_curate.experiments.ordinary.framework_skill_protocol import (
            append_history_entry,
        )
        append_history_entry(
            self.history_entries, round=round_index, attempt=attempt,
            role=role, situation="round policy/program/evidence step",
            action=action, result=result, impact=impact,
            limitations=limitations, next_attention=next_attention,
            evidence_refs=evidence_refs)
        self._save_history()
        if self.stage_history is not None:
            self.stage_history.append(
                round=round_index, attempt=attempt, role=role, stage=stage,
                model=(self.last_report or {}).get("model_hash"),
                program=(result or {}).get("program_hash"),
                batch=(result or {}).get("batch_id"),
                facts=dict(facts or {"result": result}),
                explanation={"situation": "stage completed by the coordinator",
                             "action": action,
                             "result": "code-owned facts attached",
                             "impact": impact,
                             "limitations": limitations,
                             "next_attention": next_attention},
                evidence_refs=evidence_refs)

    def _round_policy_work(self, *, model_ref, round_index):
        from self_curate.agents.stage_protocol import build_work
        feedback = "round-policy-" + digest(
            {"model": model_ref.model_hash, "round": round_index,
             "protocol": self.protocol})
        stage_work = build_work(
            stage="round_policy",
            scope={"run": str(self.state_dir), "round": round_index,
                   "stage": "round_policy", "model_hash": model_ref.model_hash},
            inputs=dict(getattr(self, "stage_input_refs", {})),
            history_refs=[],
            budget={"quota": self.quota, "rounds": list(self.round_budgets)},
            feedback_id=feedback)
        return {
            **stage_work,
            "kind": "lopt_round_policy",
            "task": "round_policy",
            "outer_round": int(round_index),
            "mode": "V3",
            "accepted_model_ref": {"model_hash": model_ref.model_hash},
            "development_result": {
                "result_id": (self.last_report or {}).get("report_hash"),
                "model_hash": (self.last_report or {}).get("model_hash"),
                "overall": (self.last_report or {}).get("counts"),
                "per_skill": (self.last_report or {}).get("skill_counts"),
            },
            "history": self._history_for_round(round_index),
            "system_state": {
                "quota": self.quota, "budgets": list(self.round_budgets),
                "epochs": self.epochs, "protocol": self.protocol,
            },
            "skill_catalog": list(self.skills),
            "metric_catalog": [self.validation_metric],
            "budget": {"per_round_selected_records": (
                list(self.round_budgets) if self.round_budgets else None),
                "epochs": self.epochs},
            "prompt_version": "framework-skill-protocol-v1",
            "feedback_id": feedback,
            "constraints": {"final_benchmark": "unavailable",
                            "frozen_skill_set": True,
                            "prior_round_history": "excluded"},
        }

    def _initial_program_work(self, *, model_ref, round_index, policy):
        from self_curate.agents.stage_protocol import build_work
        feedback = "initial-program-r" + str(round_index) + "-" + digest(
            {"model": model_ref.model_hash, "round": round_index,
             "policy": digest(policy or {}), "protocol": self.protocol})
        stage_work = build_work(
            stage="initial_program",
            scope={"run": str(self.state_dir), "round": round_index,
                   "stage": "initial_program", "model_hash": model_ref.model_hash,
                   "policy_hash": digest(policy or {})},
            inputs=dict(getattr(self, "stage_input_refs", {})),
            history_refs=[self.stage_history.ref(role="lopt", round=round_index)
                          ] if self.stage_history else [],
            budget={"quota": self.quota, "epochs": self.epochs},
            feedback_id=feedback)
        return {
            **stage_work,
            "kind": "lopt_initial_program",
            "task": "initial_program",
            "outer_round": int(round_index),
            "mode": "V3",
            "accepted_model_ref": {"model_hash": model_ref.model_hash},
            "base_program": self.base_program.to_dict(),
            "round_policy": dict(policy or {}),
            "history": self._history_for_round(round_index),
            "development_result": {
                "result_id": (self.last_report or {}).get("report_hash"),
                "model_hash": (self.last_report or {}).get("model_hash"),
                "overall": (self.last_report or {}).get("counts"),
                "per_skill": (self.last_report or {}).get("skill_counts"),
            },
            "skill_catalog": list(self.skills),
            "metric_catalog": [self.validation_metric],
            "budget": {"per_round_selected_records": (
                list(self.round_budgets) if self.round_budgets else None),
                "epochs": self.epochs},
            "prompt_version": "framework-skill-protocol-v1",
            "feedback_id": feedback,
            "constraints": {"final_benchmark": "unavailable",
                            "parent_id": None, "one_program_per_round": True},
        }

    def __call__(self, *, model_ref, round_index, history, skills):
        model_ref = self.model_ref_parser(model_ref)
        if self.protocol != "skill_conditioned_v1":
            return self._legacy_call(model_ref=model_ref, round_index=round_index,
                                     history=history, skills=skills)
        key = str(int(round_index))
        saved = (self.round_state.get("rounds") or {}).get(key)
        if saved and saved.get("initial_program"):
            self.program = parse_program(saved["initial_program"])
            self.last_policy = saved.get("policy")
            self.current_skills = tuple(saved.get("main_skills") or ())
            return {"program": self.program, "focus": self.current_skills,
                    "final_benchmark_visible": False, "restored": True,
                    "round_policy": self.last_policy}
        if int(round_index) > 1 and not (self.round_state.get("rounds") or {}):
            raise ValueError("New protocol cannot resume from legacy V3 state")
        runtime = self.runtime_factory(model_ref, round_index, "policy")
        saved_policy = (saved or {}).get("policy")
        work = self._round_policy_work(model_ref=model_ref,
                                       round_index=round_index)
        feedback_id = work["feedback_id"]

        def validate_policy(content):
            result = validate_round_policy(content, skill_ids=self.skills)
            if result["cited_feedback_id"] != feedback_id:
                raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                    "Round policy cites another feedback record")
            return result

        if saved_policy:
            # Crash after policy persistence: reuse it, never call the model again.
            policy = saved_policy
        else:
            try:
                reply = runtime.generate("lopt", work,
                                         timeout_seconds=self.edit_policy.model_timeout_seconds,
                                         validator=validate_policy)
                policy = reply.content
            except Exception:
                if self.strict:
                    raise
                policy = {"task": "round_policy", "main_skills": list(self.skills),
                          "policy": "strict fallback", "rationale": "strict disabled",
                          "cited_feedback_id": feedback_id}
        self.last_policy = policy
        main_skills = tuple(policy["main_skills"])
        # Persist the policy before generating its program: a crash cannot
        # repeat the policy call or silently pick a second direction.
        entry = (self.round_state["rounds"].setdefault(
            key, {"round": int(round_index)}))
        entry.update({"policy": policy, "main_skills": list(main_skills),
                      "policy_feedback_id": feedback_id})
        self._save_round_state()
        if ((self.state_dir / "FAULT_INITIAL_PROGRAM").exists()
                and int(round_index) == 2):
            raise RuntimeError("injected failure after round policy persistence")
        initial_work = self._initial_program_work(
            model_ref=model_ref, round_index=round_index, policy=policy)
        initial_feedback = initial_work["feedback_id"]

        def validate_initial(content):
            validate_initial_program(content)
            if content.get("cited_feedback_id") != initial_feedback:
                raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                    "Initial program cites another feedback record")
            program = parse_program(content["program"])
            if program.parent_id is not None:
                raise ValueError("Round initial program must have parent_id=null")
            return program

        try:
            reply = runtime.generate(
                "lopt", initial_work,
                timeout_seconds=self.edit_policy.model_timeout_seconds,
                validator=validate_initial)
            program = parse_program(reply.content["program"])
            initial_content = reply.content
        except Exception:
            if self.strict:
                raise
            program = self.base_program
            initial_content = {"task": "initial_program",
                               "program": program.to_dict(),
                               "rationale": "strict fallback",
                               "hypothesis": "strict disabled",
                               "cited_feedback_id": initial_feedback}
        self.program = program
        self.initial_generated = True
        entry.update({"initial_program": program.to_dict(),
                      "initial_program_hash": program.recipe_hash,
                      "initial_feedback_id": initial_feedback,
                      "initial_content": initial_content})
        self._save_round_state()
        self._save_initial()
        self._record_history(
            round_index=round_index, attempt=0, action="round_policy+initial_program",
            result={"main_skills": list(main_skills),
                    "program_hash": program.recipe_hash,
                    "round_policy_calls": 1, "initial_program_calls": 1},
            impact="initializes the round; no inner attempt consumed yet",
            limitations="policy/program are model products, validated by code",
            next_attention="inner revision must start from this program",
            evidence_refs=[feedback_id, initial_feedback])
        self.current_skills = main_skills
        return {"program": program, "focus": main_skills,
                "evidence_program": initial_content,
                "round_policy": policy,
                "final_benchmark_visible": False}

    def _legacy_call(self, *, model_ref, round_index, history, skills):
        runtime = self.runtime_factory(model_ref, round_index, "policy")
        feedback_id = "round-policy-" + digest({"model": model_ref.model_hash, "round": round_index})
        if not self.initial_generated:
            initial_work = {
                "kind": "lopt_initial_program",
                "task": "initial_program",
                "mode": "V3",
                "accepted_model_ref": {"model_hash": model_ref.model_hash},
                "base_program": self.program.to_dict(),
                "history": list(history),
                "development_result": {
                    "result_id": (self.last_report or {}).get("report_hash"),
                    "model_hash": (self.last_report or {}).get("model_hash"),
                    "overall": (self.last_report or {}).get("counts"),
                    "per_skill": (self.last_report or {}).get("skill_counts"),
                },
                "skill_catalog": list(self.skills),
                "operator_catalog": sorted(__import__(
                    "self_curate.operators.handlers", fromlist=["HANDLERS"]).HANDLERS),
                "metric_catalog": [self.validation_metric],
                "budget": {
                    "per_round_selected_records": (
                        list(self.round_budgets) if self.round_budgets else None),
                    "epochs": self.epochs,
                },
                "prompt_version": "exp002-role-manual-v1",
                "feedback_id": feedback_id,
                "constraints": {"final_benchmark": "unavailable"},
            }

            def validate_initial(content):
                validate_initial_program(content)
                if content.get("cited_feedback_id") != feedback_id:
                    raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                        "Initial program cites another feedback record")
                parse_program(content["program"])

            try:
                reply = runtime.generate(
                    "lopt", initial_work,
                    timeout_seconds=self.edit_policy.model_timeout_seconds,
                    validator=validate_initial)
            except Exception:
                if self.strict:
                    raise
            else:
                self.program = parse_program(reply.content["program"])
                self.last_policy = reply.content
                self.initial_generated = True
                self._save_initial()
                return {"program": self.program, "focus": None,
                        "evidence_program": reply.content, "final_benchmark_visible": False}
            self.initial_generated = True
            self._save_initial()
            return {"program": self.program, "focus": None, "final_benchmark_visible": False}
        work = {
            "kind": "lopt_round_policy",
            "task": "round_policy",
            "outer_round": int(round_index),
            "mode": "V3",
            "accepted_model_ref": {"model_hash": model_ref.model_hash},
            "development_result": {
                "result_id": (self.last_report or {}).get("report_hash", feedback_id),
                "model_hash": (self.last_report or {}).get("model_hash"),
                "source": ("accepted_model_report" if self.last_report
                           and self.last_report.get("model_hash") == model_ref.model_hash
                           else "inner_proxy_or_missing"),
                "overall": (self.last_report or {}).get("counts"),
                "per_skill": (self.last_report or {}).get("skill_counts"),
            },
            "history": list(history),
            "skill_catalog": list(self.skills),
            "metric_catalog": [self.validation_metric],
            "budget": {
                "per_round_selected_records": (
                    list(self.round_budgets) if self.round_budgets else None),
                "epochs": self.epochs,
            },
            "prompt_version": "exp002-role-manual-v1",
            "feedback_id": feedback_id,
            "constraints": {"final_benchmark": "unavailable"},
        }

        def validate(content):
            result = validate_round_policy(content, skill_ids=self.skills)
            if result["cited_feedback_id"] != feedback_id:
                raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                    "Round policy cites another feedback record")

        focus = None
        try:
            reply = runtime.generate("lopt", work, timeout_seconds=self.edit_policy.model_timeout_seconds,
                                     validator=validate)
            content = reply.content
            self.last_policy = content
            focus = tuple(content["main_skills"])
        except Exception:
            if self.strict:
                raise
        if self.report is not None and self.last_flow is not None:
            evidence = LoptEvidenceRunner(
                runtime, parent_program=self.program, report=self.report,
                flow=self.last_flow, skills=self.skills, edit_policy=self.edit_policy,
                max_attempts=self.edit_policy.max_model_attempts,
                validation_metric=self.validation_metric,
            ).propose()
            self.evidence_result = evidence
            self.program = evidence["program"]
            return {"program": evidence["program"], "focus": focus,
                    "evidence_program": evidence, "final_benchmark_visible": False}
        return {"program": self.program, "focus": focus, "final_benchmark_visible": False}


class ServerV3BundleRuntime:
    """Server V3 assembly driven by an explicit site factory contract.

    The core Lopt -> Lexec -> BatchManifest -> candidate evaluation -> Leval ->
    Lopt revision -> outer train/acceptance flow is implemented here.  The site
    supplies only assets and service bindings (backend, trainer, dev evaluator,
    role client, refresh, acceptance); it does not rewrite the core flow.
    """

    def __init__(self, bundle, site, output, resume=False):
        if bundle.get("schema") != SCHEMA or bundle.get("execution") != "server":
            raise ValueError("Unsupported server V3 bundle")
        required = ("backend", "records", "initial", "store", "model_ref", "trainer",
                    "dev_evaluator", "role_client_factory", "refresh", "acceptance")
        missing = [name for name in required if _site_value(site, name) is None]
        if missing:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Server site is incomplete",
                                missing=missing)
        self.bundle = bundle
        self.site = site
        self.output = Path(output)
        self.resume = bool(resume)
        self.test_profile = bundle.get("test_profile") is True
        self.synthetic = self.test_profile
        self._dev_cache = {}
        self.round_best = {}
        from self_curate.agents.stage_artifacts import ArtifactStore
        from self_curate.agents.stage_history import StageHistory
        self.artifacts = ArtifactStore(self.output / "artifacts",
                                       run_id=digest({"output": str(self.output)}))
        self.stage_history = StageHistory(self.output / "history",
                                          run_id=digest({"output": str(self.output)}))
        from self_curate.agents.problem_tracker import ProblemTracker
        self.problem_tracker = ProblemTracker(
            self.output / "problem-state.json",
            max_per_stage=32 if self.test_profile else 8)
        self.records = list(_site_value(site, "records"))
        self.rows = list(_site_value(site, "rows") or ())
        self.program = parse_program(read(bundle["program"]) if isinstance(bundle["program"], str) else bundle["program"])
        self.skills = tuple(bundle["skill_catalog"])
        self.config = read(bundle["config"]) if isinstance(bundle["config"], str) else dict(bundle["config"])
        self.backend = _site_value(site, "backend")
        self.initial = dict(_site_value(site, "initial"))
        self.store = _site_value(site, "store")
        self.model_ref = _site_value(site, "model_ref")
        if not isinstance(self.model_ref, ModelRef):
            raise ValueError("Server site model_ref must be a pinned ModelRef")
        self.current_model_ref = self.model_ref
        self.initial_hash = self.model_ref.model_hash
        self.proxy_test = bool(_site_value(site, "proxy_test"))
        self.fixture_tokenizer = getattr(self.model_ref.tokenizer, "backend", None) == "fixture"
        self.site_synthetic = bool(_site_value(site, "synthetic"))
        backend_kind = str(getattr(self.backend, "kind", "") or "").lower()
        self.backend_kind = backend_kind
        if self.test_profile:
            if not (self.proxy_test or self.fixture_tokenizer or self.site_synthetic
                    or backend_kind in ("local", "mock", "tiny")):
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    "test_profile requires an explicit proxy/fixture/tiny site declaration",
                )
            self.execution_backend = "mock"
        else:
            forbidden = []
            if self.proxy_test:
                forbidden.append("proxy_test")
            if self.fixture_tokenizer:
                forbidden.append("fixture_tokenizer")
            if self.site_synthetic:
                forbidden.append("site_synthetic")
            if backend_kind in ("local", "mock", "tiny"):
                forbidden.append("backend_kind=" + backend_kind)
            for name in ("trainer", "dev_evaluator", "refresh", "role_client_factory"):
                value = _site_value(site, name)
                if bool(getattr(value, "synthetic", False)):
                    forbidden.append(name + "_synthetic")
            fixture_records = [
                getattr(record, "data_id", "?") for record in self.records
                if getattr(getattr(getattr(record, "tokenization", None), "identity", None),
                           "backend", None) == "fixture"
            ]
            if fixture_records:
                forbidden.append("fixture_records=" + str(len(fixture_records)))
            if forbidden:
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    "Formal server bundle cannot use test-only assets; set test_profile=true explicitly",
                    forbidden=forbidden,
                )
            self.execution_backend = "real"
        self.run_profile = {
            "schema": "exp002-run-profile-v1",
            "profile": "test_profile" if self.test_profile else "server_real",
            "synthetic": bool(self.synthetic),
            "model_hash": self.model_ref.model_hash,
            "tokenizer_hash": getattr(self.model_ref.tokenizer, "tokenizer_hash", None),
            "prompt_hashes": {},  # filled after prompts load
            "site_module": str(bundle.get("site_module")),
            "bundle_hash": digest(bundle),
        }
        self.initial_model_ref = _site_value(site, "initial_model_ref") or {
            "model_ref": self.model_ref.to_dict(), "identity": self.model_ref.model_hash,
            "base_path": self.initial.get("base_path"), "loader": self.initial.get("loader"),
            "adapter": None,
        }
        self.trainer = _site_value(site, "trainer")
        self.dev_evaluator = _site_value(site, "dev_evaluator")
        self.refresh = _site_value(site, "refresh")
        self._site_acceptance = _site_value(site, "acceptance")
        self.acceptance = self._accept
        self.role_client_factory = _site_value(site, "role_client_factory")
        if hasattr(self._site_acceptance, "runtime"):
            self._site_acceptance.runtime = self
        self.prompts_dir = _site_value(site, "prompts") or Path(__file__).resolve().parents[4] / "configs" / "ordinary" / "prompts"
        self.prompts = load_prompts(self.prompts_dir)
        self.prompt_hashes = {role: prompt.prompt_hash for role, prompt in self.prompts.items()}
        self.run_profile["prompt_hashes"] = self.prompt_hashes
        self.budget = BudgetPolicy(**bundle["budget"])
        self.quality = QualityPolicy()
        if bundle["inner_mode"] == "nice":
            # Main rank is the NICE batch mean.  Domain skills are explanatory
            # zero-weight values, never a replacement weighted average.
            weights = (SkillWeight("nice_batch", 1.0),) + tuple(
                SkillWeight(s, 0.0) for s in self.skills)
        else:
            weights = tuple(SkillWeight(s, 1.0 / len(self.skills)) for s in self.skills)
        self.objective = ObjectiveSpec(
            bundle.get("objective_id", "exp002-v3-server") + (
                "-nice" if bundle["inner_mode"] == "nice" else ""),
            weights,
            (), ArtifactRef("site://exp002-v3/estimator", digest({"estimator": "site"})),
            ArtifactRef("site://exp002-v3/acceptance", digest({"acceptance": "site"})),
        )
        self.edit_policy = EditPolicy(0.125, 0.01, 0.99, 1, 4, 128, 2,
                                          float(bundle.get("role_timeout_seconds", 30)))
        self.context_policy = _site_value(site, "context_policy") or ContextPolicy(
            limit=int(bundle.get("context_tokens", 16384)),
            output_reserve=int(bundle.get("context_output_reserve", 2048)),
            margin_tokens=int(bundle.get("context_margin", 64)),
        )
        self.token_counter = _site_value(site, "token_counter") or char_token_counter
        self.context_fallback = (_site_value(site, "context_fallback")
                                 or bundle.get("context_fallback", "error"))
        self.run_profile["context_policy"] = self.context_policy.to_dict()
        self.run_profile["context_fallback"] = self.context_fallback
        minimal_interaction = bool(bundle.get("synthetic_minimal_interaction", False))
        if minimal_interaction and not (bundle.get("test_profile")
                and bundle.get("synthetic") and bundle.get("external_proxy_test")):
            raise ValueError("Minimal interaction requires explicit synthetic external proxy profile")
        self.protocol = V3Protocol(
            rounds=1 if minimal_interaction else 3,
            round_budgets=tuple(int(v) for v in bundle["round_budgets"]),
            max_inner_attempts=2 if minimal_interaction else 5,
            synthetic_interaction=minimal_interaction,
            inner_mode=bundle["inner_mode"],
            acceptance_policy=ArtifactRef("site://exp002-v3/acceptance",
                                          digest({"acceptance": "site"})),
            epoch_policy=dict(bundle["epoch_policy"]),
            dev_count=int(bundle["dev_count"]),
            improvement_threshold=float(bundle["improvement_threshold"]),
        )
        self.policy = ServerPolicy(
            self.program, edit_policy=self.edit_policy, skills=self.skills,
            runtime_factory=self._policy_runtime,
            strict=not bool(bundle.get("test_profile")),
            model_ref_parser=self._as_model_ref,
            round_budgets=tuple(int(v) for v in bundle["round_budgets"]),
            epochs=int(bundle.get("epoch_policy", {}).get("epochs", 1)),
            state_dir=self.output,
            protocol=bundle.get("protocol") or "exp002-v3",
            quota=bundle.get("quota") or {},
        )
        self.stage_history = self.policy.stage_history

    def _after_training_review(self, *, trained, round_index, supersede_incomplete=False):
        if not self.bundle.get("after_training_model", True):
            return None
        from self_curate.agents.stage_protocol import build_work, validate
        model_ref = self._as_model_ref(trained.get("model_ref"))
        review_path = self.output / f"after-training-r{round_index}.json"
        review_body = {
            "model": model_ref.model_hash,
            "before": self.policy.last_report,
            "after": trained.get("dev_report"),
            "training_order": trained.get("training_order"),
        }
        legacy_identity = digest(review_body)
        v2_identity = digest({**review_body, "review_protocol": "bound_evidence_tools_v2"})
        v3_identity = digest({**review_body, "review_protocol": "bound_evidence_tools_v3"})
        v4_identity = digest({**review_body, "review_protocol": "bound_evidence_tools_v4"})
        review_identity = digest({**review_body, "review_protocol": "dev_summary_v5"})
        if review_path.is_file():
            saved = read(review_path)
            if saved.get("review_identity") not in (review_identity, legacy_identity, v2_identity, v3_identity, v4_identity):
                raise ValueError("Saved after-training review belongs to another evaluation")
            if saved.get("report_hash") != digest({k: v for k, v in saved.items() if k != "report_hash"}):
                raise ValueError("Saved after-training report integrity changed")
            if not (supersede_incomplete and (saved.get("content", {}).get("action") == "insufficient"
                    or saved.get("review_identity") != review_identity)):
                self._record_after_training_history(saved, trained, model_ref, round_index)
                return saved
            write(review_path.with_name(review_path.stem + "-superseded-" + saved["report_hash"][:16] + ".json"), saved)
        from self_curate.agents.smol_client import bind_role_tool
        before = self.policy.last_report or {}
        after = trained.get("dev_report") or {}
        if after.get("model_hash") != model_ref.model_hash:
            raise ValueError("After-training development report model mismatch")
        if trained.get("model_before"):
            parent_ref = self._as_model_ref(trained["model_before"])
            if before.get("model_hash") != parent_ref.model_hash:
                raise ValueError("Before-training development report parent mismatch")
        old = {r["task_id"]: r for r in before.get("tasks", [])}
        new = {r["task_id"]: r for r in after.get("tasks", [])}
        common = sorted(set(old) & set(new))
        facts = {
            "before_model_hash": before.get("model_hash"),
            "after_model_hash": after.get("model_hash"),
            "binding_explanation": "Before is the parent model; after is the trained model. Different model hashes are expected, not a mismatch.",
            "common_task_count": len(common),
            "before_counts": before.get("counts"), "after_counts": after.get("counts"),
            "task_flips": [{"task_id": i, "before_passed": old[i].get("passed"),
                            "after_passed": new[i].get("passed")} for i in common
                           if old[i].get("passed") != new[i].get("passed")],
            "output_failures": [r for r in new.values() if r.get("format_error")
                                or r.get("checker_error") or r.get("empty") or r.get("truncated")
                                or r.get("status") in ("failed", "error")],
            "training_order": list(trained.get("training_order") or []),
            "cost_receipt": trained.get("cost_receipt"),
            "cost_receipt_hash": trained.get("cost_receipt_hash"),
            "synthetic": bool(self.test_profile),
        }
        from self_curate.agents.stage_artifacts import ArtifactStore, described_tools
        review_store = ArtifactStore(self.output / "after-training-artifacts")
        review_scope = {"round": round_index, "stage": "after_training", "model_hash": model_ref.model_hash}
        bound_refs = {
            "before_ref": review_store.register(kind="ability_dev", value=before, scope=review_scope, roles=("leval",)),
            "after_ref": review_store.register(kind="ability_dev", value=after, scope=review_scope, roles=("leval",)),
            "training_ref": review_store.register(kind="training_exposure", value={"training_order": facts["training_order"], "cost_receipt_hash": facts["cost_receipt_hash"]}, scope=review_scope, roles=("leval",)),
        }
        trace_toolbox = None
        stage_path = self.output / f"round-{round_index}" / "v3-stage.json"
        state_path = self.output / "v3-state.json"
        if stage_path.is_file() and state_path.is_file() and hasattr(self, "records"):
            pinned = read(stage_path).get("identity") or {}
            for attempt_record in read(state_path).get("attempts", []):
                if attempt_record.get("round") != round_index or not attempt_record.get("flow_path"):
                    continue
                candidate_flow = load_flow(attempt_record["flow_path"])
                if (candidate_flow["batch_id"] == pinned.get("batch_id")
                        and attempt_record.get("program_hash") == pinned.get("program_hash")
                        and candidate_flow["flow_id"] == attempt_record.get("flow_id")
                        and candidate_flow["final_order"] == facts["training_order"]):
                    from self_curate.contracts import parse_batch_manifest
                    trace_toolbox = EvidenceToolbox(
                        flow=candidate_flow, view=MetricView(tuple(self.records)),
                        batch=parse_batch_manifest(candidate_flow["final_batch"]),
                        artifacts=review_store, stage_data={"scope": review_scope})
                    bound_refs["flow_ref"] = review_store.register(
                        kind="flow", value=candidate_flow, scope=review_scope, roles=("leval",))
                    facts["selection_trace"] = {"available": True,
                        "flow_id": candidate_flow["flow_id"], "batch_id": candidate_flow["batch_id"],
                        "program_hash": attempt_record["program_hash"],
                        "executed_program_hash": candidate_flow["program_hash"],
                        "node_counts": [{"node_id": n["node_id"], "operator": n["operator"],
                                         "counts": n["counts"], "params": n["params"]}
                                        for n in candidate_flow["nodes"]],
                        "trained_sample_paths": [{"data_id": sample_id,
                            "path": trace_toolbox.query.sample_path(sample_id)}
                            for sample_id in facts["training_order"][:3]],
                        "historical_reference": "selection was evaluated at the parent model before training"}
                    break
            if trace_toolbox is None:
                raise ValueError("After-training trace cannot resolve the pinned historical best manifest")
        write(self.output / f"after-training-r{round_index}-evidence.json", facts)
        evidence_ref = review_store.register(kind="after_training_evidence", value=facts,
                                            scope=review_scope, roles=("leval",))
        # Audit evidence above retains manifests, per-task reports and sample paths.
        # The reviewer needs paired dev outcomes, not a second training manifest.
        comparison = development_comparison(before, after, facts)
        def review_tool(name, request):
            allowed = set(described_tools().get(name) or {}) | {"limit", "cursor"}
            if set(request) - allowed:
                raise ValueError("Unknown after-training query fields")
            for key, expected_ref in bound_refs.items():
                supplied = request.get(key)
                if supplied is not None and supplied not in (expected_ref, expected_ref["artifact_id"]):
                    raise ValueError("After-training query names another bound artifact")
            if name in ("sample_path", "node_summary", "exclusion_reasons"):
                if trace_toolbox is None:
                    return {"status": "unavailable", "reason": "No pinned selection trace supplied"}
                return trace_toolbox.call("leval", name, request)
            if name == "round_history":
                if request.get("role", "leval") != "leval" or request.get("round", round_index) != round_index:
                    raise ValueError("After-training history is bound to Leval/current round")
                if request.get("history_ref") not in (None, self.stage_history.ref(role="leval", round=round_index)):
                    raise ValueError("After-training query names another history")
                rows = []
                offset = 0
                while True:
                    history = self.stage_history.read(role="leval", round=round_index,
                        stages=request.get("stage_filter"), offset=offset, limit=50)
                    rows.extend(history["rows"])
                    if not history["has_more"]:
                        break
                    offset = history["next_cursor"]
            elif name == "skill_report":
                supplied = request.get("report_ref")
                if supplied is not None and supplied not in (
                        bound_refs["before_ref"], bound_refs["after_ref"],
                        bound_refs["before_ref"]["artifact_id"], bound_refs["after_ref"]["artifact_id"]):
                    raise ValueError("Skill report names another comparison")
                rows = [{"skill": k, **v} for k, v in comparison["skills"].items()]
            elif name == "task_changes":
                rows = facts["task_flips"]
            elif name == "output_failures":
                rows = [{k: row[k] for k in ("task_id", "status", "format_error",
                        "empty", "truncated", "checker_error") if k in row}
                        for row in facts["output_failures"]]
            elif name == "training_exposure":
                rows = [{"position": i, "data_id": sample}
                        for i, sample in enumerate(facts["training_order"])]
            else:
                raise ValueError("Unknown after-training tool")
            limit = int(request.get("limit", 10))
            if limit < 1 or limit > 50:
                raise ValueError("After-training tool limit must be 1..50")
            page = review_store.page(evidence_ref, role="leval", rows=rows,
                limit=limit, cursor=request.get("cursor"), scope=review_scope,
                query={"tool": name, **{k: v for k, v in request.items() if k not in ("cursor", "limit")}})
            return {**page, "common_task_count": len(common), "evidence_hash": digest(facts)}
        tool_names = ("task_changes", "output_failures", "training_exposure", "skill_report", "round_history",
                      "sample_path", "node_summary", "exclusion_reasons")
        tools = {"leval": [bind_role_tool(name, "Read the bound before/after training evidence; omit optional refs. "
                    "Use limit for paging. Before and after belong to different expected model hashes.",
                    lambda request, name=name: review_tool(name, request)) for name in tool_names]}
        work = build_work(
            stage="after_training",
            scope=review_scope,
            inputs={"evidence_ref": evidence_ref["artifact_id"]},
            history_refs=[self.stage_history.ref(role="leval", round=round_index)],
            feedback_id="after-training-r" + str(round_index),
            extra={"deterministic_comparison": comparison,
                   "dev_before": trained.get("dev_before"),
                   "dev_after": trained.get("dev_after")})
        work["kind"] = "leval_after_training"
        team = build_team(
            model_ref, endpoint=_site_value(self.site, "endpoint"),
            model_id=_site_value(self.site, "model_id"),
            output=self.output / "roles" / f"after-training-r{round_index}",
            session_id=f"v3-after-training-r{round_index}",
            identity_check=_site_value(self.site, "identity_check"),
            tools_by_role=tools, prompts_directory=self.prompts_dir,
            proxy_test=bool(_site_value(self.site, "proxy_test")),
            context_policy=self.context_policy, token_counter=self.token_counter,
            attempt_id=f"v3-after-r{round_index}",
            token_account=None if not hasattr(self.context_policy, "limit") else TokenAccount(
                limit=self.context_policy.limit, output_reserve=self.context_policy.output_reserve,
                margin_tokens=self.context_policy.margin_tokens, counter=self.token_counter,
                tokenizer=_site_value(self.site, "tokenizer"),
                tokenizer_identity=str(getattr(model_ref.tokenizer, "tokenizer_hash", "unknown")),
                receipts_path=self.output / "context" / f"after-training-r{round_index}.jsonl",
                model_hash=model_ref.model_hash, fallback=self.context_fallback),

            max_tokens=self.context_policy.output_reserve,
            model_family=_site_value(self.site, "model_family") or "qwen3_5")
        try:
            def validate_review(content):
                validate("after_training", content)
                if before.get("tasks") and after.get("tasks") and not content.get("measured"):
                    raise ValueError("After-training report must state measured common-task and output counts")
            reply = team.runtime.generate(
                "leval", work, validator=validate_review,
                timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)))
            report = {"schema": "framework-after-training-v1",
                      "review_identity": review_identity,
                      "synthetic": bool(self.test_profile),
                      "round": round_index, "content": reply.content,
                      "usage": (reply.usage.to_dict()
                                if hasattr(reply.usage, "to_dict") else reply.usage),
                      "call_id": reply.call_id}
            report["review_protocol"] = "dev_summary_v5"
            report["deterministic_comparison"] = comparison
            report["evidence_hash"] = digest(facts)
            report["report_hash"] = digest(report)
            write(review_path, report)
            self._record_after_training_history(report, trained, model_ref, round_index)
            return report
        except Exception:
            # An engineering proxy must not report a completed workflow when
            # its actual model review failed. Let the stage resume explicitly.
            raise

    def _record_after_training_history(self, report, trained, model_ref, round_index):
        self.stage_history.append(
            round=round_index, attempt=0, role="leval", stage="after_training",
            model=model_ref.model_hash,
            batch=(digest(trained.get("training_order")) if report.get("review_protocol") == "dev_summary_v5"
                   else trained.get("training_order")),
            event_key="after-training-" + report["review_identity"],
            facts={"report": report["content"], "report_hash": report["report_hash"],
                   "dev_before": trained.get("dev_before"),
                   "dev_after": trained.get("dev_after")},
            explanation={"situation": "outer training completed",
                         "action": "after_training review",
                         "result": "model report recorded",
                         "impact": "no acceptance decision",
                         "limitations": "synthetic values where marked",
                         "next_attention": "next round report"},
            evidence_refs=["after-training-r" + str(round_index)])

    def _accept(self, *, model_ref, trained, threshold, policy, round_index):
        self._after_training_review(trained=trained, round_index=round_index)
        decision = (
            self._site_acceptance(model_ref=model_ref, trained=trained,
                                  threshold=threshold, policy=policy,
                                  round_index=round_index)
            if callable(self._site_acceptance)
            else self._site_acceptance(model_ref=model_ref, trained=trained,
                                       threshold=threshold, policy=policy,
                                       round_index=round_index)
        )
        if decision.get("outcome") == "accept":
            self._sync_current(trained.get("model_ref"))
            accepted_report = trained.get("dev_report")
            if accepted_report is not None:
                if accepted_report.get("model_hash") != trained.get("model_hash"):
                    raise ValueError("Accepted development report belongs to another model")
                self.policy.last_report = accepted_report
        return decision

    def _tool_definitions(self):
        return {
            role: [{"name": name, "description": "Deterministic EXP002 evidence query: " + name,
                    "inputs": {"request": {"type": "string"}}} for name in names]
            for role, names in EvidenceToolbox.NAMES.items()
        }

    def _as_model_ref(self, value):
        if isinstance(value, ModelRef):
            return value
        if (isinstance(value, dict) and value.get("base_model_id")
                and value.get("schema_version")):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            return parse_model_ref(value)
        if isinstance(value, dict) and isinstance(value.get("model_ref"), dict):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            return parse_model_ref(value["model_ref"])
        if isinstance(value, dict) and value.get("identity"):
            parameterization = value.get("parameterization",
                                         self.model_ref.parameterization)
            adapter_hash = value.get("adapter_hash")
            if parameterization == "lora" and not adapter_hash:
                raise ValueError("New LoRA model reference has no adapter identity")
            return ModelRef(
                base_model_id=self.model_ref.base_model_id,
                revision=self.model_ref.revision,
                weights_hash=value.get("weights_hash") or value["identity"],
                tokenizer=self.model_ref.tokenizer,
                parameterization=parameterization,
                adapter_hash=adapter_hash,
            )
        raise ValueError("Server V3 received an unpinned model reference")

    def _length_summary(self, skills=()):
        import math
        rows = {"input": [], "answer": []}
        for record in self.records:
            rows["input"].append(record.stats.context_tokens)
            rows["answer"].append(record.stats.supervised_tokens)
        def stats(values):
            values = sorted(values)
            if not values:
                return {"count": 0}
            def q(p):
                pos = (len(values) - 1) * p
                lo, hi = int(math.floor(pos)), int(math.ceil(pos))
                return values[lo] if lo == hi else values[lo] + (values[hi] - values[lo]) * (pos - lo)
            buckets = {"0-512": 0, "513-1024": 0, "1025-2048": 0,
                       "2049-4096": 0, "4097-8192": 0, ">8192": 0}
            for value in values:
                key = ("0-512" if value <= 512 else "513-1024" if value <= 1024
                       else "1025-2048" if value <= 2048 else "2049-4096"
                       if value <= 4096 else "4097-8192" if value <= 8192 else ">8192")
                buckets[key] += 1
            return {"count": len(values), "min": values[0], "p25": q(.25),
                    "p50": q(.5), "p75": q(.75), "p90": q(.9), "p95": q(.95),
                    "p99": q(.99), "max": values[-1], "buckets": buckets,
                    "unit": "tokens", "truncated": False}
        return {"schema": "framework-length-distribution-v1",
                "skills": list(skills), "input": stats(rows["input"]),
                "answer": stats(rows["answer"]),
                "tokenizer_identity": getattr(self.model_ref.tokenizer, "tokenizer_hash", None),
                "synthetic_fixture": bool(self.test_profile)}

    @staticmethod
    def _operator_catalog():
        return {
            "SkillSelect": {"params": {
                "skills": {"type": "array[string]", "required": True},
                "match": {"enum": ["any", "all"], "default": "any"},
                "missing_policy": {"enum": ["error", "exclude", "include"], "default": "exclude"}},
                "example": {"skills": ["if.a"], "match": "any", "missing_policy": "exclude"}},
            "DedupSelect": {"params": {
                "mode": {"enum": ["exact", "annotated_group", "semantic"], "required": True},
                "representative_rule": {"enum": ["first", "lowest_id", "shortest"],
                                        "default": "first"},
                "threshold": {"type": "number|null"},
                "missing_policy": {"enum": ["error", "exclude", "include"]}},
                "constraints": ["threshold is required only for semantic mode; otherwise it must be null"],
                "example": {"mode": "exact", "representative_rule": "first"}},
            "SampleSelect": {"params": {
                "method": {"enum": ["uniform", "ranked", "stratified"],
                           "default": "uniform"},
                "size": {"type": "integer|null", "minimum": 1},
                "seed": {"type": "integer", "default": 0},
                "token_target": {"type": "integer|null"},
                "strata": {"type": "array[string]", "items_enum": ["source_id", "repository", "task_type", "skills"]},
                "missing_policy": {"enum": ["error", "exclude", "include"]}},
                "constraints": ["Exactly one of size or token_target is non-null",
                                "stratified requires nonempty strata; other methods require empty strata"],
                "example": {"method": "uniform", "size": 1, "seed": 42}},
            "TaskLimitSelect": {"params": {
                "max_per_task": {"type": "integer", "minimum": 1, "required": True},
                "minimum_size": {"type": "integer", "minimum": 0, "default": 0},
                "representative_rule": {"enum": ["first", "seeded"], "default": "first"}},
                "example": {"max_per_task": 1, "representative_rule": "first"}},
            "LengthSelect": {"params": {
                "context_token_range": {"type": "[integer|null,integer|null]"},
                "supervised_token_range": {"type": "[integer|null,integer|null]"},
                "assistant_turn_range": {"type": "[integer|null,integer|null]"},
                "tool_call_range": {"type": "[integer|null,integer|null]"}},
                "example": {"context_token_range": [0, 8192]}},
            **{op: {"requires_metric": metric, "params": {
                "scope": {"enum": ["assistant", "skill_evidence"], "default": "assistant"},
                "skill": {"type": "string|null"},
                "scale": {"enum": ["raw", "percentile"], "default": "raw"},
                "interval": {"type": "[number|null,number|null]|null"},
                "keep_fraction": {"type": "number|null", "exclusive_minimum": 0, "maximum": 1},
                "rank_direction": {"enum": ["ascending", "descending", None]},
                "reference_group": {"type": "string|null"},
                "missing_policy": {"enum": ["error", "exclude", "request"], "default": "error"}},
                "constraints": ["skill_evidence requires skill; assistant requires skill=null",
                                "percentile requires reference_group; raw requires reference_group=null",
                                "At least one interval, keep_fraction or rank_direction is required",
                                "Only use available version-bound metrics; never infer missing scores"],
                "example": {"scope": "assistant", "scale": "raw", "rank_direction": "ascending", "missing_policy": "error"}}
               for op, metric in (("NLLSelect", "nll"), ("EntropySelect", "entropy"))},
            "MixAllocate": {"allocation_unit": "supervised_tokens", "params": {
                "branch_token_shares": {"type": "object[branch_id,number]", "required": True},
                "overlap_rule": {"enum": ["fixed_priority", "seeded_priority"], "default": "fixed_priority"},
                "shortfall_policy": {"enum": ["report_infeasible"]},
                "seed": {"type": "integer", "default": 0}},
                "constraints": ["At least two positive shares whose sum is 1",
                                "These are token shares, not guaranteed record-count shares"],
                "example": {"branch_token_shares": {"skill_a": 0.5, "skill_b": 0.5}, "seed": 42}},
        }

    def _policy_runtime(self, model_ref, round_index, purpose):
        model_ref = self._as_model_ref(model_ref)
        client = self.role_client_factory(model_ref, {})
        if not self.test_profile and getattr(client, "synthetic", False):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server role client is a synthetic test double")
        account = TokenAccount(
            limit=self.context_policy.limit,
            output_reserve=self.context_policy.output_reserve,
            margin_tokens=self.context_policy.margin_tokens,
            counter=self.token_counter, tokenizer=_site_value(self.site, "tokenizer"),
            tokenizer_identity=str(getattr(model_ref.tokenizer, "tokenizer_hash", "unknown")),
            receipts_path=self.output / "context" / f"policy-r{round_index}.jsonl",
            model_hash=model_ref.model_hash,
            fallback=self.context_fallback,
        )
        from self_curate.analysis.evidence import EvidenceToolbox
        stage_flow = {"flow_id": "policy-stage", "header": {},
                      "batch_id": None, "nodes": [], "final_order": []}
        stage_view = SimpleNamespace(data_ids=())
        stage_batch = SimpleNamespace(batch_id=None, training_order=())
        scope = {"run": str(self.output), "round": round_index,
                 "stage": purpose, "model_hash": model_ref.model_hash}
        excluded = set()
        state_path = self.output / "v3-state.json"
        if state_path.is_file():
            excluded = set(read(state_path).get("exposed_ids") or ())
        available = [r for r in self.records if r.data_id not in excluded]
        metric_view = MetricView(tuple(available))
        skill_rows = metric_view.static_batch(
            list(metric_view.data_ids), ("skills",)).column("skills")
        pool_summary = {
            "remaining": len(available), "excluded_count": len(excluded),
            "skill_counts": {skill: sum(skill in (values or ())
                                       for values in skill_rows) for skill in self.skills},
            "skills": list(self.skills), "quota": self.bundle.get("quota")}
        stage_data = {
            "scope": scope, "skill_report": self.policy.last_report,
            "pool_summary": pool_summary,
            "length_distribution": self._length_summary(self.skills),
            "operator_catalog": self._operator_catalog(),
            "metric_coverage": {"record_count": len(available),
                "non_missing_cells": {name: sum(getattr(signal, name, None) is not None
                    for record in available for signal in record.signals)
                    for name in ("nll", "entropy")},
                "note": "Counts are signal cells, not unique samples. Missing signals are unavailable, not zero."}}
        self.policy.stage_input_refs = {
            kind: self.artifacts.register(kind=kind, value=value, scope=scope,
                                          roles=("lopt",))
            for kind, value in stage_data.items() if kind != "scope"}
        stage_tools = EvidenceToolbox(
            flow=stage_flow, view=stage_view, batch=stage_batch,
            artifacts=self.artifacts, stage_history=self.stage_history,
            stage_data=stage_data, problem_tracker=self.problem_tracker).tools_by_role()
        from self_curate.agents.stage_protocol import TOOLS
        allowed = set(TOOLS["round_policy"]) | set(TOOLS["initial_program"])
        stage_tools = {"lopt": [tool for tool in stage_tools["lopt"]
                                 if tool.name in allowed]}
        return build_team(
            model_ref, endpoint=_site_value(self.site, "endpoint"),
            model_id=_site_value(self.site, "model_id"),
            output=self.output / "roles" / f"{purpose}-r{round_index}",
            session_id=f"v3-{purpose}-r{round_index}", identity_check=_site_value(self.site, "identity_check"),
            tools_by_role=stage_tools, prompts_directory=self.prompts_dir,
            proxy_test=bool(_site_value(self.site, "proxy_test")),
            context_policy=self.context_policy, token_counter=self.token_counter,
            attempt_id=f"v3-r{round_index}",
            token_account=account, max_tokens=self.context_policy.output_reserve,
            model_family=_site_value(self.site, "model_family") or "qwen3_5",
        ).runtime

    def _context(self, *, round_index, model_ref, excluded_ids, quota):
        view = MetricView(tuple(r for r in self.records if r.data_id not in set(excluded_ids)))
        return ExecutionContext(
            view, QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), self.budget,
            self.current_model_ref, (), training_seed=int(self.config.get("seed", 42)), max_nodes=128,
        )

    def _inner_context(self, context, *, round_index, excluded_ids):
        template = self._context(round_index=round_index, model_ref=self.current_model_ref,
                                 excluded_ids=excluded_ids, quota=None)
        if callable(context):
            try:
                ctx = context(template)
            except Exception:
                raise
        elif isinstance(context, dict) and context.get("eligible_ids") is not None:
            allowed = set(context["eligible_ids"])
            ctx = replace(template, view=MetricView(
                tuple(r for r in self.records if r.data_id in allowed)))
        elif isinstance(context, ExecutionContext):
            ctx = context
        elif hasattr(context, "view") and hasattr(context, "model_ref"):
            ctx = context
        else:
            ctx = template
        if ctx.model_ref != self.current_model_ref:
            raise ValueError("Refresh context model differs from the current model")
        return ctx

    def inner_factory(self, *, program, context, round_index, attempt, excluded_ids, quota):
        def record_history(**kwargs):
            recorder = getattr(self.policy, "_record_history", None)
            if recorder is not None:
                recorder(**kwargs)

        ctx = self._inner_context(context, round_index=round_index,
                                  excluded_ids=excluded_ids)
        flow_root = self.output / "evidence" / f"round-{round_index:02d}" / f"attempt-{attempt:02d}"
        budget_path = flow_root / "tool-budget.json"
        if self.resume and budget_path.is_file():
            tool_budget = ToolBudget.load(
                budget_path, role="v3-attempt",
                max_total=int(self.bundle.get("max_tool_calls", 256)),
                max_node=int(self.bundle.get("max_tool_calls_per_node", 4)),
                max_session=int(self.bundle.get("max_tool_calls_per_session", 10)),
                synthetic=self.synthetic,
            )
        else:
            tool_budget = ToolBudget(
                "v3-attempt", max_total=int(self.bundle.get("max_tool_calls", 256)),
                max_node=int(self.bundle.get("max_tool_calls_per_node", 4)),
                max_session=int(self.bundle.get("max_tool_calls_per_session", 10)),
                path=budget_path, synthetic=self.synthetic,
            )
        tokenizer = _site_value(self.site, "tokenizer")

        def token_account(name):
            return TokenAccount(
                limit=self.context_policy.limit,
                output_reserve=self.context_policy.output_reserve,
                margin_tokens=self.context_policy.margin_tokens,
                counter=self.token_counter, tokenizer=tokenizer,
                tokenizer_identity=str(getattr(self.current_model_ref.tokenizer, "tokenizer_hash", "unknown")),
                receipts_path=flow_root / f"context-{name}.jsonl",
                model_hash=self.current_model_ref.model_hash,
                fallback=self.context_fallback,
            )

        live_calls_path = flow_root / "lexec-tool-calls.json"
        existing_lexec_calls = []
        if self.resume and live_calls_path.is_file():
            existing_lexec_calls = json.loads(live_calls_path.read_text(encoding="utf-8")).get("calls") or []

        def persist_lexec(observations):
            write(live_calls_path, {"calls": list(observations)})

        partial_execution = digest({"program": program.recipe_hash, "context": ctx.context_hash,
                                    "round": round_index, "attempt": attempt})
        live = LiveToolbox(budget=tool_budget, output=flow_root, max_result_chars=6000,
                           side_effect_service=_site_value(self.site, "recompute_service"))

        def partial_toolbox(traces):
            partial = build_partial_flow(
                traces=traces, view=ctx.view, run_id=f"v3-r{round_index}-a{attempt}",
                program_hash=program.recipe_hash, execution_hash=partial_execution,
                outer_round=round_index, inner_attempt=attempt,
                base_model=self.initial_hash, reference_model=self.current_model_ref.model_hash,
            )
            return live.bind(EvidenceToolbox(
                flow=partial, view=ctx.view, batch=_EmptyBatch(partial["batch_id"]),
                output=flow_root, max_calls_per_role=32, max_result_chars=6000,
                replay_calls=existing_lexec_calls,
                supplemental_service=_site_value(self.site, "recompute_service"),
            ))

        tools = live.tools_by_role()
        replay_root = flow_root / "role-replay"
        execution_inner = self.role_client_factory(self.current_model_ref, tools)
        if not self.test_profile and getattr(execution_inner, "synthetic", False):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server role client is a synthetic test double")
        execution_client = ReplayClient(execution_inner, replay_root / "execution")
        exec_account = token_account("exec")
        execution_team = build_team(
            self.current_model_ref, endpoint=_site_value(self.site, "endpoint"),
            model_id=_site_value(self.site, "model_id"),
            output=self.output / "roles" / f"exec-r{round_index}-a{attempt}",
            session_id=f"v3-r{round_index}-a{attempt}-exec",
            identity_check=_site_value(self.site, "identity_check"),
            tools_by_role=tools, prompts_directory=self.prompts_dir,
            proxy_test=bool(_site_value(self.site, "proxy_test")),
            context_policy=self.context_policy, token_counter=self.token_counter,
            attempt_id=f"v3-r{round_index}-a{attempt}",
            token_account=exec_account, tool_budget=tool_budget,
            max_tokens=self.context_policy.output_reserve,
            model_family=_site_value(self.site, "model_family") or "qwen3_5",
        )
        # build_team creates its own client; replace it with the replay-wrapped one.
        execution_team.runtime._client = execution_client
        execution_client.inner.tool_budget = tool_budget
        execution_client.inner.token_account = exec_account
        lexec_session = LexecSession(
            execution_team.runtime, toolbox=live, toolbox_factory=partial_toolbox,
            max_model_calls_per_node=int(self.bundle.get(
                "max_model_calls_per_node", 4)),
            max_tool_calls_per_node=int(self.bundle.get(
                "max_tool_calls_per_node", 4)),
            timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)),
            persist=persist_lexec,
            history_refs=[self.stage_history.ref(role="lexec", round=round_index)],
            quota=int(self.protocol.round_budgets[round_index - 1]),
            token_target=int(self.bundle.get("budget", {}).get("token_target") or 0),
        )
        prepared = prepare_selection(
            program, ctx, self.objective, backend=self.execution_backend,
            attempt_id=f"v3-r{round_index}-a{attempt}",
            invocation_id=f"v3-r{round_index}-a{attempt}-select",
            step_callback=lexec_session,
        )
        if prepared.status != "feasible" or prepared.workflow is None:
            raise RuntimeError(
                f"V3 server prepared selection is infeasible: {prepared.status} "
                f"{prepared.error} selection={getattr(prepared.selection, 'status', None)} "
                f"reason={getattr(prepared.selection, 'reason', None)} "
                f"traces={getattr(prepared.selection, 'traces', None)}")
        request = ValidationRequest(
            f"v3-r{round_index}-a{attempt}", self.current_model_ref, prepared.program,
            prepared.workflow.batch, self.objective, ctx.context_hash,
            "predicted_gain", ArtifactRef("site://exp002-v3/valuation", digest({"valuation": "site"})),
            self.execution_backend,
        )
        flow = build_flow(
            prepared, run_id=f"v3-r{round_index}-a{attempt}", branch="v3", outer_round=round_index,
            inner_attempt=attempt, base_model=self.initial_hash,
            reference_model=self.current_model_ref.model_hash,
            budget_policy=self.budget.to_dict(), quality_policy=self.quality.to_dict(),
        )
        publish_flow(flow_root / "flow", flow, resume=self.resume)
        existing_calls = []
        calls_path = flow_root / "tool-calls.json"
        if self.resume and calls_path.is_file():
            existing_calls = json.loads(calls_path.read_text(encoding="utf-8")).get("calls") or []
        toolbox = EvidenceToolbox(
            flow=flow, view=ctx.view, batch=prepared.workflow.batch,
            dev_report=None, before_report=self.policy.last_report,
            training_exposure=None, output=flow_root,
            dry_run_context=ctx, dry_run_objective=self.objective,
            replay_calls=existing_calls,
            supplemental_service=_site_value(self.site, "recompute_service"),
            artifacts=self.artifacts, stage_history=self.stage_history,
            stage_data={"scope": {"run": str(self.output), "round": round_index,
                                  "attempt": attempt}},
            problem_tracker=self.problem_tracker,
        )
        live.bind(toolbox)
        dev_validator = ServerValidator(
            self.dev_evaluator, skills=self.skills, objective=self.objective,
            round_index=round_index, attempt=attempt, output=flow_root,
            inner_mode=self.protocol.inner_mode, resume=self.resume,
            backend=self.execution_backend, test_profile=self.test_profile,
        )
        if self.protocol.inner_mode == "nice":
            cache_key = (self.current_model_ref.model_hash, round_index)
            if cache_key not in self._dev_cache:
                self._dev_cache[cache_key] = CachedDevValidator(dev_validator)
            validator = NiceValidationProvider(
                nice_evaluator=_site_value(self.site, "nice_evaluator"),
                dev_validator=self._dev_cache[cache_key], skills=self.skills,
                objective=self.objective, model_ref=self.current_model_ref,
                batch=prepared.workflow.batch, round_index=round_index,
                attempt=attempt, output=flow_root, test_profile=self.test_profile,
                main_skills=tuple(getattr(self.policy, "current_skills", ()) or ()),
            )
        else:
            validator = dev_validator
        search_inner = self.role_client_factory(self.current_model_ref, live.tools_by_role())
        if not self.test_profile and getattr(search_inner, "synthetic", False):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server role client is a synthetic test double")
        search_client = ReplayClient(search_inner, replay_root / "search")
        search_account = token_account("search")
        search_team = build_team(
            self.current_model_ref, endpoint=_site_value(self.site, "endpoint"),
            model_id=_site_value(self.site, "model_id"),
            output=self.output / "roles" / f"search-r{round_index}-a{attempt}",
            session_id=f"v3-r{round_index}-a{attempt}",
            identity_check=_site_value(self.site, "identity_check"),
            tools_by_role=live.tools_by_role(), prompts_directory=self.prompts_dir,
            proxy_test=bool(_site_value(self.site, "proxy_test")),
            context_policy=self.context_policy, token_counter=self.token_counter,
            attempt_id=f"v3-r{round_index}-a{attempt}",
            token_account=search_account, tool_budget=tool_budget,
            max_tokens=self.context_policy.output_reserve,
            model_family=_site_value(self.site, "model_family") or "qwen3_5",
        )
        search_team.runtime._client = search_client
        search_client.inner.tool_budget = tool_budget
        search_client.inner.token_account = search_account
        toolbox.runtime = search_team.runtime
        search = InnerSearch(search_team, prepared, request, self.edit_policy,
                             search_id=f"v3-r{round_index}-a{attempt}", use_model=False)
        search.step(validator)
        if not validator.calls:
            validator.evaluate(request)
        if validator.last_report is None:
            raise RuntimeError(f"Server development evaluation produced no report: {validator.last_error}")
        result = search.stop(reason="one server inner attempt complete")
        toolbox.devs = validator.last_report
        toolbox.training_exposure = validator.last_exposure
        toolbox.leval.after = validator.last_report
        toolbox.leval.training_exposure = validator.last_exposure
        # Publish the complete NICE machine result and text distribution before
        # Leval is called.  Leval must read these refs, not wait for post-hoc files.
        nice_published = {}
        if self.protocol.inner_mode == "nice":
            nice_report = getattr(validator, "last_nice", None)
            if nice_report is not None:
                from self_curate.analysis.evidence import nice_distribution
                distribution = nice_distribution(nice_report, skills=self.skills)
                scope = {"run": str(self.output), "round": round_index,
                         "attempt": attempt, "batch_id": prepared.workflow.batch.batch_id,
                         "model_hash": self.current_model_ref.model_hash}
                flow_ref = self.artifacts.register(
                    kind="flow", value=flow, scope=scope,
                    roles=("lexec", "leval", "lopt"))
                batch_ref = self.artifacts.register(
                    kind="batch", value=prepared.workflow.batch.to_dict(), scope=scope,
                    roles=("lexec", "leval", "lopt"))
                nice_ref = self.artifacts.register(
                    kind="nice_raw", value=nice_report, scope=scope,
                    roles=("leval", "lopt"))
                dist_ref = self.artifacts.register(
                    kind="nice_distribution", value=distribution, scope=scope,
                    roles=("leval", "lopt"))
                dev_ref = self.artifacts.register(
                    kind="ability_dev", value=validator.last_report, scope=scope,
                    roles=("leval", "lopt"))
                toolbox.stage_data.update({
                    "scope": scope, "nice": {**nice_report,
                                              "distribution": distribution},
                    "operator_catalog": self._operator_catalog(),
                    "round_best": self.round_best.get(round_index),
                    "training_exposure": validator.last_exposure,
                    "skill_report": self.policy.last_report,
                    "input_refs": {"nice_ref": nice_ref, "report_ref": dev_ref,
                                   "flow_ref": flow_ref, "batch_ref": batch_ref},
                })
                nice_published = {"flow": flow_ref, "batch": batch_ref,
                                  "nice": nice_ref, "distribution": dist_ref}
                write(flow_root / "nice-analysis.json", nice_report)
                write(flow_root / "nice-distribution.json", distribution)
        history_refs = [self.stage_history.ref(role="leval", round=round_index)]
        leval_tool_limit = int(self.bundle.get("leval_max_tool_calls", 10))
        if os.environ.get("SELF_CURATE_PROXY_LEVAL_TOOL_LIMIT"):
            if not (self.test_profile and self.bundle.get("external_proxy_test")
                    and os.environ.get("SELF_CURATE_RESUME_BUDGET_AUTHORIZATION")):
                raise ValueError("Leval operational extension requires authorized synthetic proxy test")
            extension = int(os.environ["SELF_CURATE_PROXY_LEVAL_TOOL_LIMIT"])
            if not leval_tool_limit <= extension <= 24:
                raise ValueError("Leval proxy operational extension outside bounded range")
            write(flow_root / "leval-operational-extension.json", {
                "old_limit": leval_tool_limit, "new_limit": extension,
                "authorization": os.environ["SELF_CURATE_RESUME_BUDGET_AUTHORIZATION"],
                "preserve_tool_ledger": True, "synthetic": True})
            leval_tool_limit = extension
        leval_session = LevalSession(
            search_team.runtime, live,
            max_steps=int(self.bundle.get("leval_max_steps", 10)),
            max_tool_calls=leval_tool_limit,
            timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)),
            history_refs=history_refs, state_path=flow_root / "leval-session.json")
        leval_report = leval_session.investigate()
        toolbox.stage_data["evidence_report"] = leval_report
        evidence_report_ref = None
        if self.artifacts is not None:
            evidence_report_ref = self.artifacts.register(
                kind="evidence_report", value=leval_report, scope=scope, roles=("lopt", "leval"))
            toolbox.stage_data["evidence_report_ref"] = evidence_report_ref
        if self.protocol.inner_mode == "nice" and nice_published:
            score = nice_report.get("batch_surrogate")
            previous = self.round_best.get(round_index)
            if score is not None and (previous is None
                                      or float(score) > float(previous.get("batch_surrogate", -1e9))):
                best = {"round": round_index, "attempt": attempt,
                        "program_hash": prepared.program.recipe_hash,
                        "batch_id": prepared.workflow.batch.batch_id,
                        "training_order": list(prepared.workflow.batch.training_order),
                        "objective": nice_report.get("aggregation"),
                        "batch_surrogate": score,
                        "distribution": distribution,
                        "nice_ref": nice_published["nice"],
                        "flow_ref": nice_published["flow"]}
                self.round_best[round_index] = best
                if self.artifacts is not None:
                    self.artifacts.register(kind="round_best", value=best,
                                            scope=scope, roles=("lopt", "leval"))
                toolbox.stage_data["round_best"] = best
        diagnostic = toolbox.lexec.diagnose()
        diagnostic["lexec_steps"] = lexec_session.steps
        diagnostic["lexec_decisions"] = lexec_session.decisions
        execution_team.runtime.set_task_state("lexec", {
            "round": round_index, "attempt": attempt, "flow_id": flow["flow_id"],
            "status": diagnostic["status"], "problems": diagnostic["problems"],
        })
        search_team.runtime.set_task_state("leval", {
            "round": round_index, "attempt": attempt, "checklist": [q["question"] for q in leval_report["questions"]],
            "unresolved": leval_report["unresolved"], "recommendations": leval_report["recommended_changes"],
        })
        search_team.runtime.set_task_state("lopt", {
            "parent_program": prepared.program.program_id, "parent_hash": prepared.program.recipe_hash,
            "evidence_report": leval_report["report_hash"], "proposed_program": None,
        })
        write(flow_root / "lexec-diagnostic.json", diagnostic)
        write(flow_root / "leval-report.json", leval_report)
        write(flow_root / "tool-calls.json", {"calls": lexec_session.observations + toolbox.calls})
        write(flow_root / "role-states.json", {
            "execution": {"lexec": execution_team.runtime.task_state("lexec")},
            "investigation": {r: search_team.runtime.task_state(r) for r in ("leval", "lopt")},
            "prompt_hashes": self.prompt_hashes,
        })
        record_history(
            round_index=round_index, attempt=attempt, role="lexec",
            stage="lexec_node_review", action="execute immutable program",
            result={"status": diagnostic["status"],
                    "problems": list(diagnostic.get("problems") or [])[:8],
                    "flow_id": flow["flow_id"]},
            impact="batch prepared" if prepared.status == "feasible" else "infeasible",
            limitations="Lexec does not score or train",
            next_attention="verify exclusion and counts",
            evidence_refs=[flow["flow_id"], str(flow_root / "lexec-diagnostic.json")])
        record_history(
            round_index=round_index, attempt=attempt, role="leval",
            stage="leval_evidence", action="investigate development evidence",
            result={"report_hash": leval_report["report_hash"],
                    "unresolved": list(leval_report.get("unresolved") or [])[:8],
                    "comparable": (bool(nice_report.get("comparable"))
                                   if (self.protocol.inner_mode == "nice"
                                       and "nice_report" in locals()) else None)},
            impact="evidence supplied to Lopt",
            limitations="NICE is a surrogate estimate, not measured SFT gain",
            next_attention="check per-skill coverage and zero reward",
            evidence_refs=[leval_report["report_hash"],
                           str(flow_root / "leval-report.json")])
        if self.policy.last_report is not None:
            sft_analysis = analyze_sft(
                flow=flow, before_report=self.policy.last_report,
                after_report=validator.last_report, training_exposure=validator.last_exposure,
            )
            write(flow_root / "sft-analysis.json", sft_analysis)
        if self.protocol.inner_mode == "nice":
            nice_report = getattr(validator, "last_nice", None)
            if nice_report is None:
                raise ValueError("NICE inner provider produced no batch receipt")
            sample_scores = nice_report.get("sample_scores") or {}
            influence = {sample_id: row.get("max") for sample_id, row in sample_scores.items()
                         if isinstance(row, dict) and row.get("max") is not None}
            analysis = analyze_nice(
                flow=flow, influence_scores=influence,
                task_directions=nice_report.get("task_ids") or (),
                excluded_ids=(), training_exposure=validator.last_exposure,
                batch_surrogate=nice_report.get("batch_surrogate"),
                influence_available=bool(influence) if nice_report.get("comparable") else False,
            )
            write(flow_root / "nice-influence-analysis.json", analysis)
        self.policy.report = leval_report
        self.policy.last_report = validator.last_report
        self.policy.last_flow = flow
        next_program = prepared.program
        revision_result = None
        if attempt >= self.protocol.max_inner_attempts:
            fixed = _FixedResult(result)
            fixed.flow_path = str(flow_root / "flow")
            fixed.flow_id = flow["flow_id"]
            fixed.lexec_path = str(flow_root / "lexec-diagnostic.json")
            fixed.leval_path = str(flow_root / "leval-report.json")
            fixed.next_program = prepared.program
            return fixed
        try:
            revision = LoptEvidenceRunner(
                search_team.runtime, parent_program=prepared.program, report=leval_report,
                flow=flow, skills=self.skills, edit_policy=self.edit_policy,
                max_attempts=self.edit_policy.max_model_attempts,
                timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)),
                artifact_refs={**toolbox.stage_data.get("input_refs", {}),
                               "report_ref": evidence_report_ref},
                history_refs=[self.stage_history.ref(role="lopt", round=round_index)],
                history_entries=(self.stage_history.read(
                    role="lopt", round=round_index)["rows"]),
            ).propose()
            next_program = revision["program"]
            revision_result = revision
        except Exception:
            if not self.test_profile or self.bundle.get("external_proxy_test"):
                raise
            next_program = prepared.program
        record_history(
            round_index=round_index, attempt=attempt, role="lopt",
            stage="inner_revision", action="inner_revision",
            result={"parent_hash": prepared.program.recipe_hash,
                    "next_hash": (next_program.recipe_hash
                                  if next_program is not None else None),
                    "no_change": (revision_result or {}).get("no_change")},
            impact="candidate program for the next attempt",
            limitations="revision is validated before execution",
            next_attention="do not exceed five attempts",
            evidence_refs=[leval_report["report_hash"]])
        fixed = _FixedResult(result)
        fixed.flow_path = str(flow_root / "flow")
        fixed.flow_id = flow["flow_id"]
        fixed.lexec_path = str(flow_root / "lexec-diagnostic.json")
        fixed.leval_path = str(flow_root / "leval-report.json")
        fixed.next_program = next_program
        return fixed

    def outer_train(self, *, model_ref, batch, round_index, attempt, program, **kwargs):
        trained = self.trainer(
            model_ref=model_ref, ids=tuple(batch.training_order), round_index=round_index,
            output=self.output, training_order=tuple(batch.training_order),
            batch_manifest=batch.to_dict(), resume=bool(kwargs.get("resume")),
        )
        if not self.test_profile and (trained.get("synthetic")
                                      or trained.get("model_ref", {}).get("synthetic")):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server training returned a synthetic checkpoint")
        if hasattr(self.store, "register") and trained["model_ref"].get("base_path"):
            self.store.register(trained["model_hash"], trained["model_ref"]["base_path"])
        result = {
            **trained,
            "model_before": model_ref,
            "training_complete": True,
            "evidence": {"round": round_index, "attempt": attempt, "program_hash": program.recipe_hash},
            "training_order": list(batch.training_order),
        }
        if self.test_profile:
            report = self.policy.last_report or {}
            value = (report.get("counts") or {}).get("passed", 0) / max(1, report.get("denominator") or 1)
            result.setdefault("dev_before", value)
            result.setdefault("dev_after", value)
        return result

    def _initial_development(self):
        if not self.bundle.get("run_initial_dev"):
            return
        from self_curate.analysis.evidence import build_dev_report
        state_path = self.output / "v3-state.json"
        if state_path.is_file() and read(state_path).get("rounds"):
            return
        report_path = self.output / "initial-dev-report.json"
        if report_path.is_file():
            saved = read(report_path)
            if saved.get("model_hash") != self.current_model_ref.model_hash:
                raise ValueError("Initial development report belongs to another model")
            self.policy.last_report = saved
            return
        request = SimpleNamespace(
            request_hash=digest({"initial_dev": self.current_model_ref.model_hash}),
            model_ref=self.current_model_ref,
        )
        value = (
            self.dev_evaluator.evaluate(
                request=request, model_ref=self.current_model_ref.to_dict(),
                round_index=0, attempt=0, inner_mode="ability",
                output=str(self.output / "initial-dev"), resume=self.resume)
            if hasattr(self.dev_evaluator, "evaluate") else
            self.dev_evaluator(
                request=request, model_ref=self.current_model_ref.to_dict(),
                round_index=0, attempt=0, inner_mode="ability",
                output=str(self.output / "initial-dev"), resume=self.resume)
        )
        if not isinstance(value, dict) or not isinstance(value.get("tasks"), list):
            raise ValueError("Initial ability evaluator returned no task rows")
        if value.get("synthetic") is not False and not self.test_profile:
            raise ValueError("Initial ability report must explicitly deny synthetic output")
        report = build_dev_report(
            model_hash=value.get("model_hash") or self.current_model_ref.model_hash,
            benchmark=value.get("benchmark") or "ability_dev",
            tasks=value["tasks"],
        )
        self.policy.last_report = report
        write(self.output / "initial-dev-report.json", report)

    def _check_run_profile(self):
        path = self.output / "run-profile.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != self.run_profile:
                raise ValueError("Run profile changed across resume")
        else:
            write(path, self.run_profile)

    def _validate_saved_evidence(self):
        state_path = self.output / "v3-state.json"
        if not state_path.exists():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for attempt in state.get("attempts", []):
            path = attempt.get("flow_path")
            if not path:
                continue
            flow = load_flow(path)
            if flow.get("flow_id") != attempt.get("flow_id"):
                raise ValueError("Saved attempt flow identity changed")
            if not attempt.get("leval_path") or not Path(attempt["leval_path"]).is_file():
                raise ValueError("Saved attempt evidence report is missing")
            report = json.loads(Path(attempt["leval_path"]).read_text(encoding="utf-8"))
            validate_report(report, flow_id=flow["flow_id"])
            if not attempt.get("lexec_path") or not Path(attempt["lexec_path"]).is_file():
                raise ValueError("Saved Lexec diagnostic is missing")

    def run(self):
        self._check_run_profile()
        if self.resume:
            self._validate_saved_evidence()
        runner = V3Runner(
            program=self.program, skill_catalog=self.skills,
            pool_ids=tuple(r.data_id for r in self.records), protocol=self.protocol,
            policy_provider=self.policy, refresh_service=self.refresh,
            inner_factory=self.inner_factory, outer_train=self.outer_train,
            acceptance=self.acceptance, output=self.output,
            initial_model_ref=self.initial_model_ref, initial_model_hash=self.initial_hash,
            resume=self.resume, model_sync=self._sync_current,
        )
        if self.resume:
            runner._load()
            state_path = self.output / "v3-state.json"
            if state_path.is_file():
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                self._sync_current(saved["current_model"])
            else:
                self._sync_current(runner.current)
        self._initial_development()
        if self.resume and runner.blocked is not None:
            import os
            authorization = os.environ.get("SELF_CURATE_RESUME_BUDGET_AUTHORIZATION")
            if authorization and runner.blocked.get("status") in (
                    "blocked_budget", "blocked_usage_unresolved"):
                from self_curate.baselines.autoselection.llm_budget import ApiBudget
                ledger = os.environ.get("SELF_CURATE_API_LEDGER")
                if not ledger:
                    raise ValueError("Budget resume requires the original ledger")
                budget = ApiBudget(
                    ledger, _site_value(self.site, "model_id"),
                    int(os.environ["SELF_CURATE_API_MAX_CALLS"]),
                    int(os.environ["SELF_CURATE_API_MAX_INPUT"]),
                    int(os.environ["SELF_CURATE_API_MAX_OUTPUT"]),
                    float(os.environ["SELF_CURATE_API_MAX_USD"]),
                    float(os.environ["SELF_CURATE_API_INPUT_PRICE"]),
                    float(os.environ["SELF_CURATE_API_OUTPUT_PRICE"]))
                budget.check(estimated_input_tokens=1, max_output_tokens=1)
                previous = dict(runner.blocked)
                write(self.output / ("budget-resume-" + digest({
                    "previous": previous, "authorization": authorization,
                    "spent": budget.spent()})[:16] + ".json"), {
                        "previous_block": previous, "authorization": authorization,
                        "ledger": ledger, "spent": budget.spent(),
                        "input_limit": budget.max_input_tokens,
                        "output_limit": budget.max_output_tokens,
                        "call_limit": budget.max_calls})
                runner.blocked = None
                runner._save()
        return runner.run()

    def _sync_current(self, value):
        if isinstance(value, ModelRef):
            self.current_model_ref = value
        elif (isinstance(value, dict) and value.get("base_model_id")
              and value.get("schema_version")):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            self.current_model_ref = parse_model_ref(value)
        elif (isinstance(value, dict)
              and isinstance(value.get("model_ref"), dict)
              and (value["model_ref"].get("weights_hash")
                   or value["model_ref"].get("identity"))):
            nested = value["model_ref"]
            nested_parameterization = nested.get("parameterization",
                                                 self.model_ref.parameterization)
            if nested_parameterization == "lora" and not nested.get("adapter_hash"):
                raise ValueError("New LoRA model reference has no adapter identity")
            self.current_model_ref = ModelRef(
                base_model_id=self.model_ref.base_model_id, revision=self.model_ref.revision,
                weights_hash=nested.get("weights_hash") or nested.get("identity"),
                tokenizer=self.model_ref.tokenizer,
                parameterization=nested_parameterization,
                adapter_hash=nested.get("adapter_hash"),
            )
        elif isinstance(value, dict) and value.get("identity"):
            parameterization = value.get("parameterization",
                                         self.model_ref.parameterization)
            adapter_hash = value.get("adapter_hash")
            if parameterization == "lora" and not adapter_hash:
                raise ValueError("New LoRA model reference has no adapter identity")
            self.current_model_ref = ModelRef(
                base_model_id=self.model_ref.base_model_id, revision=self.model_ref.revision,
                weights_hash=value.get("weights_hash") or value["identity"],
                tokenizer=self.model_ref.tokenizer,
                parameterization=parameterization,
                adapter_hash=adapter_hash,
            )
        path = value.get("base_path") if isinstance(value, dict) else None
        if path and hasattr(self.store, "paths") and hasattr(self.store, "register"):
            if self.current_model_ref.model_hash not in self.store.paths:
                self.store.register(self.current_model_ref.model_hash, path)


def preflight_server_v3_bundle(bundle_path, *, output):
    """Validate configuration/assets only; never execute or load weights."""
    bundle = read(bundle_path)
    required = ("bindings", "pool", "program", "config", "site_module", "skill_catalog",
                "round_budgets", "inner_mode", "epoch_policy", "dev_count",
                "improvement_threshold", "budget")
    missing = [name for name in required if bundle.get(name) in (None, "", [], {})]
    if bundle.get("execution") != "server":
        missing.append("execution=server")
    if not bundle.get("test_profile"):
        for flag in ("proxy_test", "fixture", "allow_fixture", "mock_assets", "tiny"):
            if bundle.get(flag):
                missing.append("test_profile_required:" + flag)
    else:
        if not any(bundle.get(flag) for flag in ("proxy_test", "fixture", "allow_fixture", "mock_assets", "tiny")):
            missing.append("test_profile:no_explicit_test_flag")
    import importlib.util
    module_fields = ("site_module", "dev_evaluator_module", "refresh_module",
                     "nice_evaluator_module", "acceptance_module",
                     "if_generator_module", "if_checker_module")
    for name in ("bindings", "pool", "program", "config", "site_module"):
        value = bundle.get(name)
        if not value or name == "config":
            continue
        text_value = str(value)
        if name in module_fields and not (
                text_value.endswith(".py") or "/" in text_value or "\\" in text_value):
            try:
                available = importlib.util.find_spec(text_value) is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                available = False
            if not available:
                missing.append(f"{name}:unimportable_module")
        elif not Path(value).exists():
            missing.append(f"{name}:missing_file")
    if bundle.get("tokenizer") and not bundle.get("test_profile"):
        if not (Path(bundle["tokenizer"]) / "tokenizer.json").is_file():
            missing.append("tokenizer:not_frozen_or_missing_tokenizer_json")
    if bundle.get("model_path") and not bundle.get("test_profile"):
        if not (Path(bundle["model_path"]) / "config.json").is_file():
            missing.append("model_path:missing_config_json")
    if bundle.get("pool"):
        pool = Path(bundle["pool"])
        if not (pool / "pool.jsonl").is_file():
            missing.append("pool:missing_pool.jsonl")
    if (str(bundle.get("site_module", "")).endswith("site_builder")
            or bundle.get("dev_evaluator_module")):
        try:
            from self_curate.experiments.ordinary.site_builder import missing as site_missing
            missing.extend(site_missing(bundle))
        except Exception as exc:
            missing.append("site_builder_missing_check_failed:" + type(exc).__name__)
    if bundle.get("inner_mode") == "nice":
        assets = bundle.get("scoring_assets") or {}
        receipt = assets.get("adam_receipt") or assets.get("receipt")
        if receipt and not Path(receipt).is_file():
            missing.append("scoring_assets.adam_receipt:missing_file")
        if not (assets.get("scoring_model_ref") and assets.get("adam_identity")
                and assets.get("coordinates")
                and (assets.get("adam_state") or receipt)):
            missing.append("ADAM_SOURCE_DECISION_REQUIRED")
            missing.append("missing_scoring_checkpoint_or_adam")
        if assets.get("scoring_model_ref") and not (
                assets["scoring_model_ref"].get("adam_model_identity")
                or assets["scoring_model_ref"].get("weights_hash")):
            missing.append("scoring_assets.scoring_model_ref:no_identity")
    bindings = None
    if bundle.get("bindings") and Path(bundle["bindings"]).is_file():
        bindings = read(bundle["bindings"])
        if not (bindings.get("models") or {}):
            missing.append("bindings.models")
        if not bundle.get("test_profile"):
            if not bindings.get("server_smoke_passed"):
                missing.append("bindings.server_smoke_passed")
            if not bindings.get("asset_seal_hash"):
                missing.append("bindings.asset_seal_hash")
            receipt = bindings.get("server_smoke_receipt")
            if not receipt or not Path(receipt).is_file():
                missing.append("bindings.server_smoke_receipt")
    report = {
        "schema": "exp002-v3-server-preflight-v1",
        "bundle": str(Path(bundle_path).resolve()),
        "execution": "server",
        "synthetic_test_profile": bool(bundle.get("test_profile")),
        "synthetic": bool(bundle.get("test_profile")),
        "missing": sorted(set(missing)),
        "status": ("blocked" if missing else
                   ("test_profile_ready" if bundle.get("test_profile") else "ready_for_site_run")),
        "note": "No tiny/local fallback; assets, role client, dev evaluator, trainer and acceptance come from the site module.",
    }
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "server-preflight.json", report)
    return report


def build_server_v3_bundle(bundle_path, *, output, resume=False):
    """Compatibility alias for preflight-only; use run_server_v3_bundle to execute."""
    report = preflight_server_v3_bundle(bundle_path, output=output)
    if report["missing"]:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Server V3 bundle is incomplete",
                            missing=report["missing"],
                            report=str(Path(output) / "server-preflight.json"))
    return str(Path(output) / "server-preflight.json")


def run_server_v3_bundle(bundle_path, *, output, resume=False):
    report = preflight_server_v3_bundle(bundle_path, output=output)
    if report["missing"]:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Server V3 bundle is incomplete",
                            missing=report["missing"],
                            report=str(Path(output) / "server-preflight.json"))
    bundle = read(bundle_path)
    module = _load_site_module(bundle["site_module"])
    builder = getattr(module, "build_site", None)
    if builder is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Site module has no build_site factory",
                            module=str(bundle["site_module"]))
    site = builder(bundle=bundle, output=Path(output))
    return ServerV3BundleRuntime(bundle, site, output, resume=resume).run()


def build_v3_bundle(bundle_path, *, output, resume=False):
    bundle = read(bundle_path)
    if bundle.get("execution") == "server":
        return run_server_v3_bundle(bundle_path, output=output, resume=resume)
    return V3BundleRuntime(bundle, output, resume=resume).run()


def development_comparison(before, after, facts):
    """Bound the default review by skill count, independent of pool and task counts."""
    left = before.get("skill_counts") or {}
    right = after.get("skill_counts") or {}
    flips = facts["task_flips"]
    return {
        "common_task_count": facts["common_task_count"],
        "before_counts": before.get("counts"), "after_counts": after.get("counts"),
        "skills": {k: {"before": left.get(k), "after": right.get(k)}
                   for k in sorted(set(left) | set(right))},
        "task_flips": {"total": len(flips),
                       "gained": sum(t["before_passed"] is False and t["after_passed"] is True for t in flips),
                       "lost": sum(t["before_passed"] is True and t["after_passed"] is False for t in flips)},
        "output_failure_count": len(facts["output_failures"]),
        "training_count": len(facts["training_order"]),
        "synthetic": facts["synthetic"],
    }
