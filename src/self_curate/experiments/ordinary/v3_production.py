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

import hashlib
import json
import os
import copy
from contextlib import nullcontext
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
    evolve_program_from_report, load_flow, publish_flow, validate_report, verify_flow,
)
from self_curate.contracts import (
    ArtifactRef,
    ComputeCost,
    ConstraintResult,
    ContractError, ErrorCode,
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
from self_curate.experiments.ordinary.framework_scoring_assets import ScoringAssetGateError
from self_curate.experiments.ordinary.observability import (
    RunObserver, current_observer, observing,
)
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


def _validated_outer_train_result(trained, *, batch, model_ref, round_index,
                                  attempt, program):
    """Bind a trainer result to the exact best batch before registering a model."""
    from self_curate.experiments.ordinary.training_consumption import (
        validate_training_consumption,
    )
    if not isinstance(trained, dict):
        raise ValueError("Outer trainer result must be an object")
    validate_training_consumption(trained, batch=batch)
    model_ref_value = trained.get("model_ref")
    model_hash = trained.get("model_hash")
    if not isinstance(model_ref_value, dict) or not isinstance(model_hash, str) or not model_hash:
        raise ValueError("Outer trainer result lacks model_ref/model_hash")
    from self_curate.experiments.ordinary.training_consumption import model_ref_identity
    reference_identity = model_ref_identity(model_ref_value)
    if reference_identity is None or str(reference_identity) != str(model_hash):
        raise ValueError("Outer trainer result model_hash differs from model_ref identity")
    cost_path = trained.get("cost_receipt")
    cost_hash = trained.get("cost_receipt_hash")
    if (not isinstance(cost_path, str) or not cost_path
            or not isinstance(cost_hash, str) or not cost_hash):
        raise ValueError("Outer trainer result lacks explicit cost receipt path/hash")
    cost_file = Path(cost_path)
    if not cost_file.is_file() or sha(cost_file) != cost_hash:
        raise ValueError("Outer trainer cost receipt is missing or changed")
    cost_body = read(cost_file)
    if not isinstance(cost_body, dict):
        raise ValueError("Outer trainer cost receipt must be an object")
    if "gpu_hours" in trained and trained.get("gpu_hours") != cost_body.get("gpu_hours"):
        raise ValueError("Outer trainer gpu_hours differs from cost receipt")
    if "cost_usd" in trained and trained.get("cost_usd") != cost_body.get("monetary_cost"):
        raise ValueError("Outer trainer cost_usd differs from cost receipt")
    if "training_cost" in model_ref_value and model_ref_value.get("training_cost") is not None:
        if digest(model_ref_value["training_cost"]) != digest(cost_body):
            raise ValueError("Outer trainer model_ref.training_cost differs from cost receipt")
    return {
        **trained,
        "model_before": model_ref,
        "training_complete": True,
        "evidence": {"round": round_index, "attempt": attempt,
                     "program_hash": program.recipe_hash},
    }


def _refresh_plan_paths(root):
    """Only bounded publication layouts; never scan per-sample scoring trees."""
    root = Path(root)
    return sorted(set(root.glob("*/*/plan.json"))
                  | set(root.glob("refresh/*/*/plan.json"))
                  | set(root.glob("shard-*/refresh/*/*/plan.json")))


def _restore_record_signal_registry(context):
    """Recover an empty registry from identity-bound frozen SignalRecords only."""
    if context.signals or context.model_ref is None:
        return context
    from self_curate.operators import SignalContext
    from self_curate.signals.metric_snapshot import metric_key, definition_hash
    snapshot = getattr(context.view, "snapshot", None)
    candidates = {}
    for data_id in context.view.data_ids:
        record = context.view.record(data_id)
        for signal in record.signals:
            if signal.model_ref != context.model_ref:
                continue
            binding = signal.binding
            if (binding.data_id != data_id or binding.content_hash != record.content_hash
                    or binding.tokenization_hash != context._proofs[data_id][2]):
                raise ValueError("Frozen signal binding differs from the restored record")
            if snapshot is not None:
                entries = snapshot.mapping.get(data_id, {})
                bound = [entries.get(metric_key(metric, signal.spec)) for metric in ("nll", "entropy")]
                if not any(entry is not None and entry.model_hash == context.model_ref.model_hash
                           and entry.spec_hash == signal.spec.spec_hash
                           and entry.definition_hash == definition_hash(signal.spec)
                           for entry in bound):
                    continue
            key = (signal.spec.scope, signal.spec.skill)
            candidates.setdefault(key, {})[signal.spec.spec_hash] = signal.spec
    if any(len(specs) != 1 for specs in candidates.values()):
        raise ValueError("Ambiguous frozen SignalSpecs; refusing to guess a signal registry")
    if not candidates:
        return context
    signals = tuple(SignalContext(next(iter(specs.values())))
                    for _, specs in sorted(candidates.items(), key=lambda item: str(item[0])))
    return replace(context, signals=signals)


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
            parameterization = model.get("parameterization") or \
                self.runtime.model_ref.parameterization
            adapter_hash = model.get("adapter_hash") if parameterization == "lora" else None
            if parameterization == "lora" and not adapter_hash:
                raise ValueError("Engineering acceptance LoRA model lacks adapter hash")
            ref = ModelRef(
                base_model_id=self.runtime.model_ref.base_model_id,
                revision=self.runtime.model_ref.revision,
                weights_hash=(model.get("weights_hash") or identity)
                if parameterization != "lora" else (
                    model.get("base_identity") or self.runtime.model_ref.weights_hash),
                tokenizer=self.runtime.model_ref.tokenizer,
                parameterization=parameterization,
                adapter_hash=adapter_hash,
            )
            self.runtime.current_model_ref = ref
            path = model.get("adapter") if parameterization == "lora" else model.get("base_path")
            if path and hasattr(self.runtime.store, "register"):
                self.runtime.store.register(ref.model_hash, path)
        return {
            "outcome": "accept",
            "evidence": {"acceptance_reason": "engineering_smoke_accept_completed",
                         "before": before, "after": after, "improved": improved,
                         "threshold_ignored": float(threshold),
                         "synthetic": False, "round": round_index},
            "reason": "engineering_smoke_accept_completed",
        }


class _TaskStateRecorder:
    def __init__(self):
        self._states = {}
    def set_task_state(self, role, value):
        self._states[str(role)] = value
    def task_state(self, role):
        return self._states.get(str(role))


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
            self.current_model_ref, self._signal_contexts(),
            training_seed=int(self.config.get("seed", 42)), max_nodes=128,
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

    def _signal_contexts(self):
        if getattr(self, "s0_spec", None) is None:
            return ()
        from self_curate.operators import SignalContext
        return (SignalContext(self.s0_spec),)

    def _fixed_context(self, context, *, round_index, excluded_ids):
        selection_ref = (self.model_ref if self.ablation_variant == "v0"
                         else self.current_model_ref)
        template = ExecutionContext(
            MetricView(self.records),
            QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), self.budget,
            selection_ref, self._signal_contexts(), training_seed=int(self.config.get("seed", 42)),
            max_nodes=128)
        if callable(context):
            ctx = context(template)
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
        if ctx.model_ref != selection_ref:
            raise ValueError("Fixed execution selection model differs from its protocol")
        return ctx

    def s0_refresh(self, *, round_index, excluded_ids):
        """Freeze M0/S0 for v0; the refresh service is deliberately not called."""
        excluded = set(excluded_ids)
        eligible = [r.data_id for r in self.records if r.data_id not in excluded]
        values = {}
        if self.shared:
            from self_curate.experiments.ordinary.ablation_shared import load_s0_values
            values = load_s0_values(self.shared)

        def focused_context(template):
            if self.metric_snapshot is None:
                return template
            return replace(template, view=self._snapshot_view_for(
                self.metric_snapshot, allow_model_mismatch=True))

        return SimpleNamespace(
            focused_context=focused_context,
            metrics_source="s0",
            metric_versions={r.data_id: {metric: "s0" for metric in
                                          ("nll", "entropy", "nll_percentile",
                                           "entropy_percentile")}
                             for r in self.records},
            s0_values_hash=digest(values) if values else None,
            s0_value_count=len(values),
            snapshot=self.metric_snapshot,
            refreshed=(), status="completed")

    def fixed_execution(self, *, program, context, round_index, attempt,
                        excluded_ids, quota, variant=None):
        """Deterministic fixed-program selection with no inner evaluation.

        This path never builds a role team, never calls the site role client,
        NICE provider, candidate validator or Leval, and never asks Lopt for a
        revision.  It only materializes the frozen program over the current
        (S0 for v0, refreshed for v1) metric view.
        """
        ctx = self._fixed_context(context, round_index=round_index,
                                  excluded_ids=excluded_ids)
        prepared = prepare_selection(
            program, ctx, self.objective, backend=self.execution_backend,
            attempt_id=f"fixed-r{round_index}", invocation_id=f"fixed-r{round_index}-select")
        if prepared.status != "feasible" or prepared.workflow is None:
            raise RuntimeError("fixed_execution selection is infeasible: "
                               + str(prepared.status) + " " + str(prepared.error))
        batch = prepared.workflow.batch
        if len(batch.training_order) != int(quota) or len(set(batch.training_order)) != int(quota):
            raise ValueError("fixed_execution batch does not contain the round quota")
        if set(batch.training_order) & set(excluded_ids):
            raise ValueError("fixed_execution batch reuses exposed IDs")
        receipt_dir = self.output / "fixed-execution" / f"round-{round_index}"
        fixed_flow = build_flow(prepared, run_id=f"fixed-r{round_index}", branch=variant or self.ablation_variant,
                                outer_round=round_index, inner_attempt=attempt)
        publish_flow(receipt_dir / "flow", fixed_flow, resume=self.resume)
        receipt = {
            "flow_id": fixed_flow["flow_id"],
            "schema": "exp002-fixed-execution-v1",
            "synthetic": bool(self.test_profile),
            "round": int(round_index),
            "variant": variant or self.ablation_variant,
            "selection_rule": "fixed_program",
            "program_hash": prepared.program.recipe_hash,
            "batch_id": batch.batch_id,
            "training_order": list(batch.training_order),
            "quota": int(quota),
            "metrics_source": ("s0" if self.ablation_variant == "v0"
                               else "refreshed"),
            "s0_hash": (self.shared or {}).get("s0", {}).get("s0_hash")
            if self.shared else None,
            "m0_hash": (self.shared or {}).get("m0", {}).get("fingerprint")
            if self.shared else None,
            "inner_evaluation_calls": 0,
            "nice_calls": 0,
            "leval_calls": 0,
            "revision_calls": 0,
        }
        write(receipt_dir / "selection.json", receipt)
        candidate = SimpleNamespace(
            score=None,
            request=SimpleNamespace(batch=batch, program=prepared.program),
            validation=SimpleNamespace(status="valid"))
        return SimpleNamespace(
            status="fixed_execution", best=candidate, next_program=None,
            flow_path=None, flow_id=None, lexec_path=None, leval_path=None,
            selection_receipt=str((receipt_dir / "selection.json").resolve()))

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
                node_cache=node_cache,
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
            trace_enabled=bool(self.bundle.get("trace_enabled", True)),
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
        fault_after_leval = os.environ.get("SELF_CURATE_FAULT_AFTER_LEVAL")
        if fault_after_leval and fault_after_leval in (
                str(round_index), f"{round_index}:{attempt}"):
            raise RuntimeError("injected interruption after Leval before Lopt")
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
        revision = LoptEvidenceRunner(
            team.runtime, parent_program=prepared.program, report=leval_report,
            flow=flow, skills=self.skills, edit_policy=self.edit_policy,
            max_attempts=self.edit_policy.max_model_attempts,
            trace_enabled=bool(self.bundle.get("trace_enabled", True)),
        ).propose()
        next_program = revision["program"]
        revision_result = revision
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
        fixed.revision_result = revision_result
        return fixed

    def outer_train(self, *, model_ref, batch, round_index, attempt, program, **kwargs):
        trained = self.trainer(
            model_ref=model_ref, ids=tuple(batch.training_order), round_index=round_index,
            output=self.output, training_order=tuple(batch.training_order),
            batch_manifest=batch.to_dict(), resume=bool(kwargs.get("resume")),
        )
        result = _validated_outer_train_result(
            trained, batch=batch, model_ref=model_ref, round_index=round_index,
            attempt=attempt, program=program)
        self.store.register(result["model_hash"], result["model_ref"].get("base_path"))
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

    def _saved_refresh_views(self):
        """Reconstruct persisted mixed refresh records per outer round.

        The search view is the initial record set plus every completed refresh
        output up to that outer round.  Refresh outputs are checksum-verified
        system artifacts; no metric is recomputed or inferred from the flow.
        """
        cached = getattr(self, "_saved_refresh_views_cache", None)
        if cached is not None:
            return cached
        root = self.output / "refresh"
        if not root.is_dir():
            return {}
        from self_curate.signals.io import read_records
        by_round = {}
        for plan_path in _refresh_plan_paths(root):
            result_dir = plan_path.parent
            checksums_path = result_dir / "checksums.json"
            if not checksums_path.is_file():
                continue
            plan = read(plan_path)
            request = plan.get("request") or {}
            if not request.get("outer_round"):
                continue
            round_index = int(request["outer_round"])
            result_path = result_dir / "result.json"
            if not result_path.is_file():
                raise ValueError("Saved refresh output has no result")
            if read(result_path).get("status") != "completed":
                raise ValueError("Saved refresh output is not completed")
            checksums = read(checksums_path)
            actual = {file.relative_to(result_dir).as_posix()
                      for file in result_dir.rglob("*")
                      if file.is_file() and file != result_dir / "checksums.json"}
            if set(checksums) != actual:
                raise ValueError("Saved refresh checksum table is incomplete")
            for name, expected in checksums.items():
                if hashlib.sha256((result_dir / name).read_bytes()).hexdigest() != expected:
                    raise ValueError("Saved refresh output checksum changed: " + name)
            records = tuple(read_records(result_dir / "records.jsonl"))
            # A retry after an interruption following refresh publication can
            # leave an older completed refresh output for the same round.  The
            # runtime always uses the most recently completed refresh when it
            # retries that round; keep the same deterministic choice here while
            # checksum-validating every published output for tamper detection.
            published_ns = result_path.stat().st_mtime_ns
            candidate = (published_ns, str(plan_path), records)
            previous = by_round.get(round_index)
            if previous is None or candidate[:2] >= previous[:2]:
                by_round[round_index] = candidate
        result = {round_index: [candidate[2]]
                  for round_index, candidate in by_round.items()}
        if result:
            self._saved_refresh_views_cache = result
        return result

    def _saved_refresh_view(self, round_index, refresh_rounds):
        from self_curate.data import MetricView
        cache = getattr(self, "_saved_refresh_view_cache", None)
        if cache is not None and round_index in cache:
            return cache[round_index]
        if not refresh_rounds:
            # Local fixture runtimes keep no on-disk refresh outputs.
            view = MetricView(tuple(self.records))
        else:
            by_id = {record.data_id: record for record in self.records}
            for outer in range(1, int(round_index) + 1):
                groups = refresh_rounds.get(outer) or ()
                if not groups:
                    # Shared-initialization branches consume the frozen shared S0
                    # snapshot in round 1 without invoking the refresh service.
                    if outer == 1 and self.bundle.get("shared_init"):
                        continue
                    raise ValueError(f"Saved refresh output is missing for round {outer}")
                for records in groups:
                    for record in records:
                        by_id[record.data_id] = record
            view = MetricView(tuple(by_id.values()))
        if cache is None:
            cache = {}
            self._saved_refresh_view_cache = cache
        cache[round_index] = view
        return view

    def _validate_saved_evidence(self):
        state_path = self.output / "v3-state.json"
        if not state_path.exists():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if self.bundle.get("ablation_variant") in ("v0", "v1"):
            return
        refresh_rounds = self._saved_refresh_views()
        refresh_views = {}
        for attempt in state.get("attempts", []):
            path = attempt.get("flow_path")
            if not path:
                continue
            flow = load_flow(path)
            self._index_selection(attempt["round"],attempt["attempt"],flow)
            if flow.get("flow_id") != attempt.get("flow_id"):
                raise ValueError("Saved attempt flow identity changed")
            if flow.get("trace_protocol") == "framework-bidirectional-trace-v2":
                from self_curate.contracts.selection import parse_batch_manifest
                from self_curate.analysis.sample_flow import verify_flow
                flow_batch = parse_batch_manifest(flow["final_batch"])
                round_index = int(attempt.get("round") or 1)
                if round_index not in refresh_views:
                    refresh_views[round_index] = self._saved_refresh_view(
                        round_index, refresh_rounds)
                verify_flow(flow, view=refresh_views[round_index], batch=flow_batch)
                candidate = attempt.get("candidate") or {}
                if digest(flow_batch.to_dict()) != digest((candidate.get("batch") or {})):
                    raise ValueError("Saved flow manifest differs from the attempt candidate manifest")
            if not attempt.get("leval_path") or not Path(attempt["leval_path"]).is_file():
                raise ValueError("Saved attempt evidence report is missing")
            report = json.loads(Path(attempt["leval_path"]).read_text(encoding="utf-8"))
            validate_report(report, flow_id=flow["flow_id"])
            if not attempt.get("lexec_path") or not Path(attempt["lexec_path"]).is_file():
                raise ValueError("Saved Lexec diagnostic is missing")

    def _artifact_report(self, model_hash):
        index = self.output / "after-training-artifacts" / "assets-index.json"
        if not index.is_file():
            return None
        value = read(index)
        best = None
        for item in (value.get("artifacts") or {}).values():
            if item.get("kind") != "ability_dev":
                continue
            scope = item.get("scope") or {}
            if scope.get("model_hash") != model_hash:
                continue
            path = Path(item["path"])
            if not path.is_file():
                continue
            report = read(path)
            if report.get("model_hash") != model_hash:
                continue
            _checked_dev_report(report, model_hash)
            if best is None or int(scope.get("round") or 0) > best[0]:
                best = (int(scope.get("round") or 0), report)
        return best[1] if best else None

    def _restore_policy_report(self):
        """On resume, restore the current model's before-dev report."""
        report = self._artifact_report(self.current_model_ref.model_hash)
        if report is not None:
            self.policy.last_report = report

    def _restored_snapshot_view(self, round_index):
        from self_curate.data import MetricView
        from self_curate.contracts.parsing import signal_spec
        from self_curate.operators import SignalContext
        refresh_rounds = self._saved_refresh_views()
        if refresh_rounds:
            view = self._saved_refresh_view(round_index, refresh_rounds)
            candidates = []
            for plan_path in _refresh_plan_paths(self.output / "refresh"):
                plan = read(plan_path)
                request = plan.get("request") or {}
                if int(request.get("outer_round") or 0) != int(round_index):
                    continue
                result_path = plan_path.parent / "result.json"
                if not result_path.is_file() or read(result_path).get("status") != "completed":
                    continue
                candidates.append((result_path.stat().st_mtime_ns, str(plan_path),
                                   list(request.get("specs") or ())))
            signals = None
            if candidates:
                specs = max(candidates, key=lambda item: item[:2])[2]
                signals = tuple(SignalContext(signal_spec(spec)) for spec in specs)
            return view, signals
        records = getattr(self.refresh, "records", None)
        return (MetricView(tuple(records)) if records else None), None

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
            variant=self.bundle.get("ablation_variant", "v3"),
            restored_refresh_view=self._restored_snapshot_view,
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
        # Keep the policy's current-model development report aligned when a
        # resumed evaluated_pending_commit advances the accepted model without
        # re-entering the acceptance callback.
        if hasattr(self, "_restore_policy_report") and hasattr(self, "policy"):
            self._restore_policy_report()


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


def _account_tokenizer(site):
    return _site_value(site, "request_tokenizer") or _site_value(site, "tokenizer")


def _account_template_kwargs(site):
    if _site_value(site, "request_tokenizer") is not None:
        return {}
    key = _site_value(site, "model_profile")
    if key:
        from self_curate.experiments.ordinary.model_profiles import MODEL_PROFILES
        if key in MODEL_PROFILES:
            return dict(MODEL_PROFILES[key]["request_chat_template_kwargs"])
    return {}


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
        observer = current_observer()
        stage_ctx = observer.stage("dev 逐题评测") if observer is not None else nullcontext()
        try:
            with stage_ctx:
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
        if self.inner_mode == "nice" and value.get("model_hash") not in (None, request.model_ref.model_hash):
            raise ValueError("NICE development evaluator returned another model")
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
            tasks=tasks, dev_inputs_hash=value.get("dev_inputs_hash"),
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


def _checked_dev_report(report, model_hash):
    from self_curate.analysis.evidence import _report_hash
    if (not report.get("tasks") or report.get("model_hash") != model_hash
            or report.get("report_hash") != _report_hash(report)):
        raise ValueError("Development report model, content or hash mismatch")
    return report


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


def _framework_count_budget(budget, quota, length):
    """Legacy generated bundles encode the sequence limit as the batch target."""
    if quota < 1 or length < 1:
        raise ValueError("Invalid framework quota or sequence limit")
    if budget.max_samples is not None and budget.max_samples < quota:
        raise ValueError("Framework sample cap is below round quota")
    if budget.token_target != length or budget.token_tolerance != 0.9:
        return replace(budget, max_samples=quota)
    return replace(budget, token_target=(length * quota) // 2 + 1,
                   token_tolerance=0.999999999, max_samples=quota)


def _check_nice_coverage(pool, order, skills):
    wanted = set(order)
    counts = dict.fromkeys(skills, 0)
    with (Path(pool) / "pool.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] not in wanted:
                continue
            wanted.remove(row["id"])
            overlap = counts.keys() & set(row.get("skills") or ())
            if not overlap:
                raise ValueError("Before NICE: selected row outside active skills")
            for skill in overlap:
                counts[skill] += 1
    print(f"[NICE] selected={len(order)} skill_counts={counts}", flush=True)
    if wanted or not counts or not all(counts.values()):
        raise ValueError(f"Before NICE: missing IDs={len(wanted)}, coverage={counts}")


def _published_budget_prefix(path, expected):
    """Verify the exact pre-Leval SHA without rolling back any charged calls."""
    data = read(path)
    rows, answers = data["records"], data["final_answers"]
    limits = data["limits"]
    initial_limits = {k: v for k, v in limits["sessions"].items()
                      if not k.startswith("leval:")}
    if initial_limits == limits["sessions"]:
        return False
    boundary = next((i for i, r in enumerate(rows)
                     if str(r.get("scope", "")).startswith("session:leval:")), len(rows))
    if any(r.get("role") not in ("leval", "lopt", "v3-attempt")
           for r in rows[boundary:]):
        return False
    def consumed(records):
        return sum(r["status"] in ("reserved", "running", "unknown", "completed", "failed")
                   and not r.get("replayed") for r in records)
    if consumed(rows) != data["consumed"]:
        return False
    prefix = dict(data, records=rows[:boundary], consumed=consumed(rows[:boundary]),
                  limits=dict(limits, sessions=initial_limits))
    for n in range(len(answers), -1, -1):
        prefix["final_answers"] = answers[:n]
        raw = json.dumps(prefix, ensure_ascii=False, sort_keys=True) + "\n"
        if hashlib.sha256(raw.encode()).hexdigest() == expected:
            return True
    return False


def _dual_retry_root(root, output, model_hash, program, quota):
    """Keep the rejected undersized operation immutable, including its costs."""
    op = read(root / "nice-operation.json")
    expected = os.environ.get("DUAL4090_RETRY_SHORT_OPERATION")
    retry = root.with_name(root.name + "-quota-retry")
    if not expected and retry.is_dir():
        expected = read(retry / "rejected-operation.json")["operation_hash"]
    actual = digest({k: v for k, v in op.items()
                     if k not in ("operation_hash", "status", "publication_hash")})
    batch = op["batch"]
    if (not expected or actual != expected or op["operation_hash"] != expected
            or op["status"] != "scoring_in_progress" or op.get("publication_hash")
            or (op["round"], op["attempt"]) != (1, 1)
            or op["model_hash"] != model_hash or op["program"] != program.to_dict()
            or batch["batch_id"] != op["batch_id"]
            or not 0 < len(batch["training_order"]) < quota
            or hashlib.sha256((root / "flow/flow.json").read_bytes()).hexdigest()
            != op["flow_sha256"]):
        raise ValueError("Cannot verify rejected undersized NICE operation")
    for path in (output / "nice/reports").glob("report-*.json"):
        report = read(path)
        if (report.get("batch_id") == op["batch_id"]
                and report.get("training_order") == batch["training_order"]
                and report.get("comparable") is False
                and report.get("reason") == "MISSING_SKILL_COVERAGE_OR_ALL_ZERO"
                and report.get("optimizer_step_called") is False
                and report.get("weights_updated") is False):
            receipt = {"operation_hash": expected, "rejected_batch_id": op["batch_id"],
                       "report": str(path), "report_hash": digest(report),
                       "usage": report.get("usage"), "required_rows": quota,
                       "actual_rows": len(batch["training_order"])}
            marker = retry / "rejected-operation.json"
            if retry.exists():
                if read(marker) != receipt:
                    raise ValueError("Rejected NICE evidence changed")
            else:
                retry.mkdir()
                write(marker, receipt)
            return retry
    raise ValueError("Missing matching non-comparable NICE report for short batch")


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
        self.last_error = None
        try:
            return self._evaluate(request)
        except Exception as exc:
            # InnerSearch records provider failures instead of propagating them.
            if self.last_error is None:
                self.last_error = {"stage": "nice_validation",
                                   "type": type(exc).__name__, "message": str(exc)}
            raise

    def _evaluate(self, request):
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
            observer = current_observer()
            nice_ctx = (observer.stage("NICE rollout/逐样本评分")
                        if observer is not None else nullcontext())
            with nice_ctx:
                report = self.nice_evaluator(**arguments)
        except Exception as exc:
            self.last_error = {"stage": "nice_evaluator", "type": type(exc).__name__,
                               "message": str(exc)}
            raise
        if report.get("batch_id") != self.batch.batch_id or list(
                report.get("training_order") or []) != list(self.batch.training_order):
            raise ValueError("NICE report does not bind the exact BatchManifest")
        if report.get("comparable") is False or (self.main_skills and report.get("comparable") is not True) or report.get("status") == "blocked":
            raise ValueError("NICE report is not comparable: " + str({
                key: report.get(key) for key in (
                    "reason", "missing_skills", "skill_denominators",
                    "valid_direction_count", "zero_reward_count")}))
        if report.get("optimizer_step_called") is not False or report.get("weights_updated") not in (None, False):
            raise ValueError("NICE scoring must leave the model and optimizer unchanged")
        if self.main_skills and report.get("aggregation") == "skill_conditioned_v1":
            if set(report.get("skill_scores") or {}) != set(self.main_skills):
                raise ValueError("NICE did not score exactly the round's frozen skills")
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


def _guided_stage_timeout(work, base_seconds):
    """Bound a multi-form role call by its maximum required serial decisions."""
    base = float(base_seconds)
    if work.get("interaction_protocol") != "guided-knowledge-forms-v1":
        return base
    stage = work.get("task_card_id") or work.get("task")
    if stage == "round_policy":
        decisions = 1 + len(work.get("skill_catalog") or ())
        reads = 3
    elif stage == "initial_program":
        skills = work.get("main_skills") or (work.get("round_policy") or {}).get("main_skills") or ()
        decisions = len(skills) + int(len(skills) > 1)
        reads = 1
    else:
        return base
    # Two optional catalog reads remain within the existing request-count cap.
    lookups = 2 if stage == "initial_program" else 0
    return max(base, min(900.0, 60.0 * (decisions + reads + lookups)))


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
                 quota=None, shared_first_round=False, trace_enabled=True,
                 guided_forms=None, domain=None):
        self.program = program
        self.base_program = program
        self.edit_policy = edit_policy
        self.skills = tuple(skills)
        self.runtime_factory = runtime_factory
        # Algorithm validation is not weakened for test_profile / synthetic
        # backends.  Asset/backend gates stay outside this policy layer.
        self.strict = True if str(protocol) == "skill_conditioned_v1" else bool(strict)
        self.algorithm_strict = str(protocol) == "skill_conditioned_v1"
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
        self.shared_first_round = bool(shared_first_round)
        self.trace_enabled = bool(trace_enabled)
        self._initial_saved = False
        self.epochs = int(epochs)
        self.state_dir = Path(state_dir) if state_dir else None
        self.protocol = protocol or "exp002-v3"
        if guided_forms is not None:
            from self_curate.agents.knowledge_forms import normalize_guided_forms_config
            guided_forms = normalize_guided_forms_config(guided_forms, source="policy guided_forms")
        self.guided_forms = guided_forms if isinstance(guided_forms, dict) and guided_forms.get("enabled") else None
        self.domain = (self.guided_forms or {}).get("domain") or domain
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

    @staticmethod
    def _sanitize_history_value(value):
        forbidden = {"training_order", "data_id", "data_ids", "sample_id", "sample_ids",
                     "path", "nodes", "selected", "branch", "routes", "lowest",
                     "low_by_selected_branch", "order", "flow_path", "lexec_path",
                     "leval_path", "source", "node_id", "route", "events",
                     "sample_turnover", "selected_delta"}
        if isinstance(value, dict):
            return {k: ServerPolicy._sanitize_history_value(v)
                    for k, v in value.items()
                    if k not in forbidden and "data_id" not in str(k)
                    and "sample_id" not in str(k)}
        if isinstance(value, list):
            return [ServerPolicy._sanitize_history_value(v) for v in value]
        return value

    def _history_for_round(self, round_index):
        from self_curate.experiments.ordinary.framework_skill_protocol import (
            structured_history,
        )
        entries = structured_history(self.history_entries,
                                     outer_round=int(round_index))
        if self.trace_enabled:
            return entries
        sanitized = []
        for entry in entries:
            item = self._sanitize_history_value(entry)
            item["evidence_refs"] = [digest(str(ref))[:16] for ref in
                                     entry.get("evidence_refs") or ()]
            sanitized.append(item)
        return sanitized

    def _prior_round_diagnostics(self, round_index):
        from self_curate.experiments.ordinary.exp002_agent_linkage import (
            history_and_failure_zones,
        )
        return history_and_failure_zones(
            self.history_entries, outer_round=int(round_index),
            trace_enabled=bool(self.trace_enabled))

    def _skill_selection_guidance(self, round_index, work):
        from self_curate.experiments.ordinary.exp002_agent_linkage import (
            round_skill_advisor,
        )
        dev = (work or {}).get("development_result") or {}
        per_skill = dev.get("per_skill") or {}
        scores = {}
        if isinstance(per_skill, dict):
            for skill in self.skills:
                value = per_skill.get(skill)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    scores[skill] = float(value)
                elif isinstance(value, dict):
                    for key in ("mean", "score", "value"):
                        if isinstance(value.get(key), (int, float)) and not isinstance(value.get(key), bool):
                            scores[skill] = float(value[key]); break
        pool = getattr(self, "current_pool_summary", None) or {}
        supply = pool.get("skill_counts") if isinstance(pool, dict) else {}
        prior = []
        for entry in self.history_entries:
            if int(entry.get("round", 0) or 0) < int(round_index):
                result = entry.get("result") or {}
                if isinstance(result, dict) and result.get("main_skills"):
                    prior.append({"main_skills": list(result.get("main_skills") or []),
                                  "outcome": "no_improvement" if "stop" in str(entry.get("action", "")).lower() else "observed"})
        return round_skill_advisor(
            self.skills, current_scores=scores, supply=supply or None,
            prior_interventions=prior, round_index=int(round_index),
            evidence_refs=[dev.get("result_id")] if dev.get("result_id") else ())

    def _record_history(self, *, round_index, attempt, action, result,
                        impact, limitations, next_attention, evidence_refs,
                        role="lopt", stage="history_record", facts=None):
        from self_curate.experiments.ordinary.framework_skill_protocol import (
            append_history_entry,
        )
        if not self.trace_enabled:
            result = self._sanitize_history_value(result)
            evidence_refs = [digest(str(ref))[:16] for ref in evidence_refs or ()]
            facts = self._sanitize_history_value(facts or {})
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

    def _guided_work_extra(self):
        if not self.guided_forms:
            return {}
        from self_curate.agents.knowledge_forms import (
            GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
        )
        return {
            "interaction_protocol": GUIDED_FORMS_PROTOCOL,
            "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
            "domain": self.domain,
            "reference_groups": copy.deepcopy(getattr(self, "reference_groups", None) or {}),
            "capabilities": copy.deepcopy(getattr(self, "form_capabilities", None) or {}),
            "round_budgets": list(self.round_budgets),
        }

    def _restore_policy_inputs(self, policy, model_ref, round_index):
        """Reopen the policy's original evidence before validating a saved decision."""
        from self_curate.agents.stage_artifacts import _sha
        store = getattr(self, "policy_artifact_store", None)
        if store is None:
            return
        expected = {"run": str(self.state_dir), "round": round_index,
                    "stage": "policy", "model_hash": model_ref.model_hash}
        keys = {"skill_report": "skill_report", "pool_summary": "pool_summary",
                "length_distribution": "length_distribution",
                "operator_catalog": "operator_catalog", "metric_coverage": "metric_coverage",
                "skill_distribution_binding": "snapshot_ref",
                "skill_distribution": "distribution_ref"}
        refs = {}
        for row in (policy.get("strategy_intent") or {}).get("intents", []):
            for aid in row.get("evidence_refs", []):
                if not isinstance(aid, str) or not aid.startswith("art-"):
                    continue
                entry = store.entry(aid, role="lopt")
                kind = entry["kind"]
                computed = "art-" + _sha({"kind": kind, "body": entry["sha256"],
                                           "scope": expected})[:24]
                if (entry["scope"] != expected or entry["artifact_id"] != aid
                        or computed != aid or kind not in keys or entry["roles"] != ["lopt"]
                        or entry["schema"] != "json-v1" or entry["final"] is not False
                        or Path(entry["path"]).resolve() != (store.root / kind / (aid + ".json")).resolve()):
                    raise ValueError(f"Saved policy evidence scope or identity mismatch: {aid}")
                key = keys[kind]
                if key in refs and refs[key]["artifact_id"] != aid:
                    raise ValueError(f"Conflicting saved policy evidence for {kind}")
                refs[key] = {k: entry[k] for k in ("artifact_id", "kind", "schema",
                                                   "sha256", "scope", "roles")}
        self.stage_input_refs = refs

    def _round_policy_work(self, *, model_ref, round_index):
        from self_curate.agents.stage_protocol import build_work
        feedback = "round-policy-" + digest(
            {"model": model_ref.model_hash, "round": round_index,
             "protocol": self.protocol})
        stage_work = build_work(
            stage="round_policy",
            scope={"run": str(self.state_dir), "round": round_index,
                   "stage": "round_policy", "model_hash": model_ref.model_hash,
                   "protocol": self.protocol},
            inputs=dict(getattr(self, "stage_input_refs", {})),
            history_refs=[],
            budget={"quota": self.quota, "rounds": list(self.round_budgets)},
            feedback_id=feedback)
        development_result = {
            "result_id": (self.last_report or {}).get("report_hash"),
            "model_hash": (self.last_report or {}).get("model_hash"),
            "overall": (self.last_report or {}).get("counts"),
            "per_skill": (self.last_report or {}).get("skill_counts"),
        }
        visible = {feedback}
        for value in stage_work["inputs"].values():
            if isinstance(value, dict):
                value = value.get("artifact_id") or value.get("id") or value.get("uri")
            if value:
                visible.add(str(value))
        if development_result["result_id"]:
            visible.add(str(development_result["result_id"]))
        artifacts = getattr(self, "artifacts", None)
        if artifacts is not None:
            for artifact_id, entry in (getattr(artifacts, "entries", {}) or {}).items():
                scope_value = entry.get("scope") or {}
                if (int(scope_value.get("round", 0) or 0) == int(round_index)
                        and scope_value.get("stage") in ("policy", "round_policy")):
                    visible.add(str(artifact_id))
        guidance = self._skill_selection_guidance(
            round_index, {"development_result": development_result})
        work = {
            **stage_work,
            "kind": "lopt_round_policy",
            "pool_summary": getattr(self, "current_pool_summary", None),
            "visible_evidence_ids": sorted(str(v) for v in visible if v),
            "task": "round_policy",
            "outer_round": int(round_index),
            "trace_enabled": self.trace_enabled,
            "mode": "V3",
            "prompt_version": "framework-skill-protocol-v2",
            "accepted_model_ref": {"model_hash": model_ref.model_hash},
            "development_result": development_result,
            "history": self._history_for_round(round_index),
            "system_state": {
                "quota": self.quota, "budgets": list(self.round_budgets),
                "epochs": self.epochs, "protocol": self.protocol,
            },
            "skill_catalog": list(self.skills),
            "metric_catalog": [self.validation_metric],
            "budget": {"selected_records": (self.round_budgets[round_index - 1]
                                            if self.round_budgets else None),
                       "per_round_selected_records": (
                list(self.round_budgets) if self.round_budgets else None),
                "epochs": self.epochs},
            "feedback_id": feedback,
            "constraints": {"final_benchmark": "unavailable",
                            "choose_main_skills_now": True, "freeze_after_policy": True,
                            "prior_round_history": "excluded"},
            "skill_selection_guidance": guidance,
            **self._prior_round_diagnostics(round_index),
            **self._guided_work_extra(),
        }
        return work

    def _initial_program_work(self, *, model_ref, round_index, policy):
        from self_curate.agents.stage_protocol import build_work
        from self_curate.search.skill_direction import branch_template
        template = branch_template(self.base_program, policy["main_skills"]) if self.strict else self.base_program.to_dict()
        feedback = "initial-program-r" + str(round_index) + "-" + digest(
            {"model": model_ref.model_hash, "round": round_index,
             "policy": digest(policy or {}), "protocol": self.protocol})
        policy_hash = (policy or {}).get("policy_hash") or digest(policy or {})
        main_skills = tuple((policy or {}).get("main_skills") or ())
        stage_work = build_work(
            stage="initial_program",
            scope={"run": str(self.state_dir), "round": round_index,
                   "stage": "initial_program", "model_hash": model_ref.model_hash,
                   "policy_hash": policy_hash},
            inputs=dict(getattr(self, "stage_input_refs", {})),
            history_refs=[self.stage_history.ref(role="lopt", round=round_index)
                          ] if self.stage_history else [],
            budget={"quota": self.quota, "epochs": self.epochs},
            feedback_id=feedback)
        development_result = {
            "result_id": (self.last_report or {}).get("report_hash"),
            "model_hash": (self.last_report or {}).get("model_hash"),
            "overall": (self.last_report or {}).get("counts"),
            "per_skill": (self.last_report or {}).get("skill_counts"),
        }
        visible = {feedback, policy_hash}
        for value in stage_work["inputs"].values():
            if isinstance(value, dict):
                value = value.get("artifact_id") or value.get("id") or value.get("uri")
            if value:
                visible.add(str(value))
        if development_result["result_id"]:
            visible.add(str(development_result["result_id"]))
        artifacts = getattr(self, "artifacts", None)
        if artifacts is not None:
            for artifact_id, entry in (getattr(artifacts, "entries", {}) or {}).items():
                scope_value = entry.get("scope") or {}
                if (int(scope_value.get("round", 0) or 0) == int(round_index)
                        and scope_value.get("stage") in ("policy", "round_policy")):
                    visible.add(str(artifact_id))
        return {
            **stage_work,
            "kind": "lopt_initial_program",
            "pool_summary": getattr(self, "current_pool_summary", None),
            "visible_evidence_ids": sorted(str(v) for v in visible if v),
            "task": "initial_program",
            "outer_round": int(round_index),
            "length_policy": "last_skip_if_infeasible_v1",
            **({"registered_signal_scopes": self.form_signal_scopes}
               if hasattr(self, "form_signal_scopes") else {}),
            "trace_enabled": self.trace_enabled,
            "mode": "V3",
            "prompt_version": "framework-skill-protocol-v2",
            "accepted_model_ref": {"model_hash": model_ref.model_hash},
            "base_program": template,
            "policy_hash": policy_hash,
            "main_skills": list(main_skills),
            "require_skill_branches": self.strict,
            **({"branch_contract": "One independent SkillSelect chain per main skill. Use only that skill in its starting selector. Multiple branches may use the same operator type but parameters belong to that branch. Put terminal MixAllocate with actual endpoint inputs and matching share keys; shares 0.01..0.99 sum to 1. Coordinator applies BudgetPack. Bind policy_hash exactly. Do not sample the full round quota separately in each branch."} if self.strict else {}),
            "round_policy": dict(policy or {}),
            "history": self._history_for_round(round_index),
            "development_result": development_result,
            "skill_catalog": list(self.skills),
            "metric_catalog": [self.validation_metric],
            "budget": {"selected_records": (self.round_budgets[round_index - 1]
                                            if self.round_budgets else None),
                       "per_round_selected_records": (
                list(self.round_budgets) if self.round_budgets else None),
                "epochs": self.epochs},
            "feedback_id": feedback,
            "constraints": {"final_benchmark": "unavailable",
                            "parent_id": None, "one_program_per_round": True},
            **self._guided_work_extra(),
        }

    def repair_feasibility(self, *, model_ref, round_index, attempt, program,
                           context, selection, output, execution_history=()):
        """Model revision of a rejected selection; never a scoring observation."""
        from self_curate.search.skill_direction import skill_branches
        output = Path(output)
        full_diagnostics = json.loads(selection.diagnostics_json)
        diagnostics = {k: v for k, v in full_diagnostics.items()
                       if k not in ("usage_exposure", "semantic_skill_exposure")}
        if "operator_effects" in diagnostics:
            effects = diagnostics["operator_effects"]
            diagnostics["operator_effects"] = effects[:8]
            diagnostics["omitted_effects"] = max(0,len(effects)-8)
        if not self.trace_enabled:
            diagnostics = {k: v for k, v in diagnostics.items()
                           if k not in ("branch_tokens", "actual_branch_shares",
                                        "branch_share_residuals", "branches", "length_policy")}
            diagnostics["violations"] = sorted(set(
                str(v).split(":", 1)[0] for v in diagnostics.get("violations", ())))
        feedback = {
            "schema": "selection-feasibility-feedback-v1",
            "program_hash": program.recipe_hash, "context_hash": context.context_hash,
            "model_hash": model_ref.model_hash, "round": round_index, "attempt": attempt,
            "reason": selection.reason, "diagnostics": diagnostics,
            "node_counts": [{"node": t.node_id, "operator": t.operator,
                             "input_count": sum(len(ids) for _, ids in t.inputs),
                             "output_count": len(t.output_ids)} for t in selection.traces]
                           if self.trace_enabled else [],
        }
        prior_programs = [x["rejected_nodes_hash"] for x in execution_history if x.get("rejected_nodes_hash")]
        if self.trace_enabled:
            if execution_history:
                feedback["prior_execution_issues"] = [
                    {k:v for k,v in x.items() if k != "rejected_nodes_hash"} for x in execution_history]
            feedback["length_bypassed"] = bool(selection.traces and
                (selection.traces[-1].details.get("length_policy") or {}).get("skipped"))
            feedback["rejected_combination"] = [
                [n["id"], n["op"], n.get("params", {})] for n in program.to_dict()["nodes"]
                if n["op"] not in ("QualityGate", "SkillSelect", "BudgetPack")]
            feedback["blocked_zero_output"] = [
                [t.node_id, t.operator, t.details.get("params", {})] for t in selection.traces
                if t.operator not in ("QualityGate", "SkillSelect", "MixAllocate", "BudgetPack")
                and any(ids for _, ids in t.inputs) and not t.output_ids]
        identity = digest(feedback)
        saved_path = output / "feasibility-revision.json"
        if saved_path.is_file():
            saved = read(saved_path)
            if (saved.get("identity") != identity
                    or saved.get("record_hash") != digest({k: v for k, v in saved.items()
                                                          if k != "record_hash"})):
                raise ValueError("Feasibility revision identity or content changed")
            next_program = parse_program(saved["program"])
            if next_program.recipe_hash != saved.get("program_hash"):
                raise ValueError("Feasibility revision program changed")
            content = validate_initial_program(saved["content"],
                                               policy_hash=digest(self.last_policy),
                                               skills=self.current_skills)
            if (content["program"].to_dict() != next_program.to_dict()
                    or saved["content"].get("cited_feedback_id") != "feasibility-" + identity
                    or next_program.seed != program.seed or next_program.parent_id is not None):
                raise ValueError("Feasibility revision differs from its accepted content or seed")
            skill_branches(next_program, self.current_skills)
            return next_program
        runtime = self.runtime_factory(model_ref, round_index, f"feasibility-a{attempt}")
        work = self._initial_program_work(model_ref=model_ref, round_index=round_index,
                                          policy=self.last_policy)
        work["feedback_id"] = "feasibility-" + identity
        work["scope"] = {**work["scope"], "attempt": attempt, "feasibility_hash": identity}
        work["base_program"] = program.to_dict()
        work["feasibility_feedback"] = feedback
        work["registered_signal_scopes"] = [
            {"scope": signal.spec.scope, "skill": signal.spec.skill} for signal in context.signals]
        work["constraints"] = {**work.get("constraints", {}),
                               "one_program_per_round": False, "feasibility_repair": True}
        work["visible_evidence_ids"] = list(work.get("visible_evidence_ids") or ()) + [work["feedback_id"]]
        policy_hash = work["policy_hash"]
        def validate(content):
            result = validate_initial_program(content, policy_hash=policy_hash,
                                              skills=self.current_skills)
            if content.get("cited_feedback_id") != work["feedback_id"]:
                raise ValueError("Feasibility revision cites another failure")
            proposed = result["program"]
            if proposed.seed != program.seed or proposed.parent_id is not None:
                raise ValueError("Feasibility revision changed seed or initial-program parent")
            skill_branches(proposed, self.current_skills)
            if (proposed.to_dict()["nodes"] == program.to_dict()["nodes"]
                    or digest(proposed.to_dict()["nodes"]) in prior_programs):
                raise ValueError("Rejected operator combination unchanged; revise active filters or allocation")
            return result
        reply = runtime.generate("lopt", work, validator=validate,
                                 timeout_seconds=_guided_stage_timeout(
                                     work, self.edit_policy.model_timeout_seconds))
        proposed = validate(reply.content)["program"]
        record = {"identity": identity, "feedback": feedback, "content": reply.content,
                  "program": proposed.to_dict(), "program_hash": proposed.recipe_hash}
        record["record_hash"] = digest(record)
        write(saved_path, record)
        return proposed

    def __call__(self, *, model_ref, round_index, history, skills):
        model_ref = self.model_ref_parser(model_ref)
        if self.protocol != "skill_conditioned_v1":
            return self._legacy_call(model_ref=model_ref, round_index=round_index,
                                     history=history, skills=skills)
        if round_index > 1 and getattr(self, "before_policy", None):
            self.before_policy(model_ref, round_index)
        key = str(int(round_index))
        saved = (self.round_state.get("rounds") or {}).get(key)
        if (int(round_index) > 1 and not (self.round_state.get("rounds") or {})
                and not self.shared_first_round):
            raise ValueError("New protocol cannot resume from legacy V3 state")
        saved_policy = (saved or {}).get("policy")
        if saved:
            if not isinstance(saved_policy, dict) or digest(saved_policy) != saved.get("policy_hash"):
                raise ValueError("Saved round policy hash mismatch")
            self._restore_policy_inputs(saved_policy, model_ref, round_index)
        work = self._round_policy_work(model_ref=model_ref,
                                       round_index=round_index)
        feedback_id = work["feedback_id"]

        def validate_policy(content):
            pool = work.get("pool_summary") or {}
            quota = (pool.get("quota") if pool.get("quota") is not None
                     else (work.get("budget") or {}).get("selected_records"))
            result = validate_round_policy(
                content, skill_ids=self.skills,
                visible_evidence_ids=work.get("visible_evidence_ids"),
                quota=quota, pool_counts=pool.get("skill_counts"))
            from self_curate.agents.lopt_tasks import validate_round_focus
            validate_round_focus(result['main_skills'], self.skills, round_index)
            counts = pool.get("skill_counts") or {}
            if any(counts.get(skill) == 0 for skill in result["main_skills"]):
                raise ValueError("Selected skill has no remaining candidates")
            if self.round_budgets and len(result["main_skills"]) > self.round_budgets[round_index - 1]:
                raise ValueError("More skill branches than available records in this round")
            rows = getattr(self, "remaining_skill_sets", None)
            if work.get("pool_summary") and rows is not None and self.round_budgets:
                from self_curate.agents.lopt_tasks import validate_skill_union_coverage
                validate_skill_union_coverage(
                    result["main_skills"], rows, self.round_budgets[round_index - 1])
            if result["cited_feedback_id"] != feedback_id:
                raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                    "Round policy cites another feedback record")
            return result

        if saved:
            # A saved policy predates this process's live pool summary.
            work["pool_summary"] = None
            saved_policy = validate_policy(saved_policy)
            if (saved.get("round") != round_index or saved.get("policy_feedback_id") != feedback_id
                    or saved.get("main_skills") != saved_policy["main_skills"]
                    or saved.get("policy_hash") != digest(saved_policy)):
                raise ValueError("Saved policy differs from the bound round or skill set")
            if saved.get("initial_program"):
                from self_curate.search.skill_direction import branch_summary, skill_branches
                main_skills = tuple(saved_policy["main_skills"])
                policy_hash = digest(saved_policy)
                program = parse_program(saved["initial_program"])
                feedback = self._initial_program_work(model_ref=model_ref, round_index=round_index,
                                                      policy=saved_policy)["feedback_id"]
                content = validate_initial_program(saved["initial_content"],
                                                   policy_hash=policy_hash, skills=main_skills)
                if (program.recipe_hash != saved.get("initial_program_hash")
                        or program.to_dict() != content["program"].to_dict()
                        or feedback != saved.get("initial_feedback_id")
                        or content["cited_feedback_id"] != feedback):
                    raise ValueError("Saved initial program differs from its policy or model")
                skill_branches(program, main_skills)
                summary = branch_summary(program, main_skills)
                if saved.get("branch_summary") is not None and saved["branch_summary"] != summary:
                    raise ValueError("Saved branch_summary differs from the parsed program")
                self.program, self.last_policy = program, saved_policy
                self.current_skills = main_skills
                return {"program": program, "focus": self.current_skills,
                        "final_benchmark_visible": False, "restored": True,
                        "round_policy": saved_policy, "branch_summary": summary}
        runtime = self.runtime_factory(model_ref, round_index, "policy")
        # The factory registers the current round's evidence. Never send the
        # previous round's artifact refs or remaining pool to Lopt.
        work = self._round_policy_work(model_ref=model_ref, round_index=round_index)
        if round_index > 1 and not saved and getattr(self, "remaining_skill_sets", None) is not None:
            from collections import Counter
            histogram = Counter(tuple(sorted(row)) for row in self.remaining_skill_sets)
            work["remaining_skill_histogram"] = [[list(keys), n] for keys,n in sorted(histogram.items())]

        if saved_policy:
            policy = saved_policy
        else:
            if round_index > 1 and getattr(self, "parent_dev", None):
                previous = self.parent_dev(model_ref, round_index, self.last_report)
                if previous:
                    work["previous_development_result"] = previous
            try:
                reply = runtime.generate("lopt", work,
                                         timeout_seconds=_guided_stage_timeout(work, self.edit_policy.model_timeout_seconds),
                                         validator=validate_policy)
                policy = validate_policy(reply.content)
            except Exception:
                if self.strict:
                    raise
                policy = {"task": "round_policy", "main_skills": list(self.skills),
                          "policy": "strict fallback", "rationale": "strict disabled",
                          "cited_feedback_id": feedback_id}
                from self_curate.agents.lopt_tasks import validate_round_focus
                validate_round_focus(policy['main_skills'], self.skills, round_index)
        previous_policy = self.last_policy
        self.last_policy = policy
        main_skills = tuple(policy["main_skills"])
        policy_hash = digest(policy)
        # Persist the policy before generating its program: a crash cannot
        # repeat the policy call or silently pick a second direction.
        entry = (self.round_state["rounds"].setdefault(
            key, {"round": int(round_index)}))
        from self_curate.experiments.ordinary.exp002_agent_linkage import (
            build_round_skill_receipt,
        )
        skill_receipt = build_round_skill_receipt(
            skills=list(self.skills), round_index=int(round_index),
            final_main_skills=list(main_skills),
            current_scores={},
            supply=((getattr(self, "current_pool_summary", None) or {}).get("skill_counts")
                    if isinstance(getattr(self, "current_pool_summary", None), dict) else None),
            prior_interventions=[{"main_skills": list((previous_policy or {}).get("main_skills") or []),
                                  "outcome": "observed"}]
            if previous_policy and int(round_index) > 1 else [],
            evidence_refs=[feedback_id, (work.get("development_result") or {}).get("result_id")])
        entry.update({"policy": policy, "main_skills": list(main_skills),
                      "policy_feedback_id": feedback_id, "policy_hash": policy_hash,
                      "skill_selection_receipt": skill_receipt})
        self._save_round_state()
        if ((self.state_dir / "FAULT_INITIAL_PROGRAM").exists()
                and int(round_index) == 2):
            raise RuntimeError("injected failure after round policy persistence")
        initial_work = self._initial_program_work(
            model_ref=model_ref, round_index=round_index, policy=policy)
        initial_feedback = initial_work["feedback_id"]

        def validate_initial(content):
            result = validate_initial_program(content, policy_hash=policy_hash,
                                              skills=main_skills)
            if content.get("cited_feedback_id") != initial_feedback:
                raise ContractError(ErrorCode.ARTIFACT_MISMATCH,
                                    "Initial program cites another feedback record")
            program = result["program"]
            if program.parent_id is not None:
                raise ValueError("Round initial program must have parent_id=null")
            for node in program.nodes:
                if node.op == "SkillSelect" and not set(node.params["skills"]) <= set(self.skills):
                    raise ValueError("Initial program refers to unknown skills")
            return result

        try:
            reply = runtime.generate(
                "lopt", initial_work,
                timeout_seconds=_guided_stage_timeout(initial_work, self.edit_policy.model_timeout_seconds),
                validator=validate_initial)
            normalized_initial = validate_initial(reply.content)
            program = normalized_initial["program"]
            initial_content = reply.content
        except Exception:
            if self.strict:
                raise
            program = self.base_program
            initial_content = {"task": "initial_program",
                               "program": program.to_dict(),
                               "rationale": "strict fallback",
                               "hypothesis": "strict disabled",
                               "policy_hash": policy_hash,
                               "cited_feedback_id": initial_feedback}
        from self_curate.search.skill_direction import branch_summary, skill_branches
        skill_branches(program, main_skills)
        branch_summary_value = branch_summary(program, main_skills)
        self.program = program
        self.initial_generated = True
        entry.update({"initial_program": program.to_dict(),
                      "initial_program_hash": program.recipe_hash,
                      "initial_feedback_id": initial_feedback,
                      "initial_content": initial_content,
                      "branch_summary": branch_summary_value})
        self._save_round_state()
        self._save_initial()
        self._record_history(
            round_index=round_index, attempt=0, action="round_policy+initial_program",
            result={"main_skills": list(main_skills),
                    "program_hash": program.recipe_hash,
                    "branch_summary_hash": digest(branch_summary_value),
                    "round_policy_calls": 1, "initial_program_calls": 1},
            impact="initializes the round; no inner attempt consumed yet",
            limitations="policy/program are model products, validated by code",
            next_attention="inner revision must start from this program",
            evidence_refs=[feedback_id, initial_feedback])
        self.current_skills = main_skills
        return {"program": program, "focus": main_skills,
                "evidence_program": initial_content,
                "round_policy": policy,
                "branch_summary": branch_summary_value,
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
                validate_initial_program(content, require_policy_hash=False)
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
            "trace_enabled": self.trace_enabled,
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
            result = validate_round_policy(content, skill_ids=self.skills,
                                           require_strategy_intent=False)
            counts = (work.get("pool_summary") or {}).get("skill_counts") or {}
            if any(counts.get(skill) == 0 for skill in result["main_skills"]):
                raise ValueError("Selected skill has no remaining candidates")
            if self.round_budgets and len(result["main_skills"]) > self.round_budgets[round_index - 1]:
                raise ValueError("More skill branches than available records in this round")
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


def project_after_training_facts(facts, *, trace_enabled):
    """Whitelist after-training facts; no-trace keeps aggregates, not traces."""
    if trace_enabled:
        return facts
    projected = {key: value for key, value in facts.items()
                 if key not in ("training_order", "task_flips", "output_failures",
                                "selection_trace", "cost_receipt")}
    projected["training_order_hash"] = digest(facts.get("training_order") or [])
    projected["task_flip_count"] = len(facts.get("task_flips") or [])
    projected["output_failure_count"] = len(facts.get("output_failures") or [])
    projected["trace_projection"] = "no_trace_aggregate_only"
    return projected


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
        from self_curate.experiments.ordinary.resume_perf import RecoveryIoCache
        self._recovery_cache = RecoveryIoCache()
        self._loaded_flow_cache = {}
        self._loaded_records_cache = {}
        self._heartbeat = None
        self.test_profile = bundle.get("test_profile") is True
        self.synthetic = self.test_profile
        self._dev_cache = {}
        self.round_best = {}
        self._diagnoses = {}
        self._turnover_index = {}
        self._failed_selections = {}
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
        self._full_metric_view_cache = None
        self._snapshot_view_cache = {}
        from .framework_prepare import parse_framework_program
        self.program = parse_framework_program(
            read(bundle["program"]) if isinstance(bundle["program"], str) else bundle["program"])
        self.ablation_variant = bundle.get("ablation_variant")
        self.ablation_profile = bundle.get("ablation_profile")
        self.plan_hash = bundle.get("plan_hash")
        self.branch_key = bundle.get("plan_entry_key")
        self.shared = None
        self.metric_snapshot = None
        self.s0_spec = None
        if bundle.get("shared_init"):
            from self_curate.experiments.ordinary.ablation_shared import (
                validate_bundle_shared,
            )
            self.shared = validate_bundle_shared(bundle)
            from self_curate.experiments.ordinary.ablation_shared import (
                load_s0_snapshot,
            )
            self.metric_snapshot = load_s0_snapshot(self.shared)
            from self_curate.experiments.ordinary.ablation_shared import (
                load_s0_spec,
            )
            self.s0_spec = load_s0_spec(self.shared)
            if self.program.recipe_hash != self.shared["p0"]["program_hash"]:
                raise ValueError("Bundle program differs from the shared P0 program")
            if (self.ablation_variant in ("v0", "v1")
                    and self.shared["model"] != bundle.get("config", {}).get("model")):
                raise ValueError("Shared package model differs from the bundle config")
        self.skills = tuple(bundle["skill_catalog"])
        self.config = read(bundle["config"]) if isinstance(bundle["config"], str) else dict(bundle["config"])
        from self_curate.agents.knowledge_forms import (
            GuidedFormsConfigError, KnowledgeFormsError, normalize_guided_forms_config,
            resolve_domain, GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
        )
        raw_guided = bundle.get("guided_forms")
        if raw_guided is None and isinstance(self.config, dict):
            raw_guided = self.config.get("guided_forms")
        if raw_guided is not None:
            try:
                self.guided_forms = normalize_guided_forms_config(
                    raw_guided, source="bundle guided_forms")
            except GuidedFormsConfigError:
                raise
        else:
            self.guided_forms = None
        declared_protocol = bundle.get("interaction_protocol") or self.config.get("interaction_protocol")
        if declared_protocol == GUIDED_FORMS_PROTOCOL and not self.guided_forms:
            raise GuidedFormsConfigError(
                "Bundle declares the new guided protocol without an enabled guided_forms block")
        if self.guided_forms and self.guided_forms.get("enabled"):
            declared_version = bundle.get("knowledge_forms_version",
                                          self.config.get("knowledge_forms_version", KNOWLEDGE_FORMS_VERSION))
            if declared_version != KNOWLEDGE_FORMS_VERSION:
                raise GuidedFormsConfigError("Bundle knowledge_forms_version differs")
            config_domains = self.config.get("domains") or []
            cfg_domain = config_domains[0] if isinstance(config_domains, list) and len(config_domains) == 1 else None
            try:
                canonical = resolve_domain(
                    config_domain=cfg_domain, pool_domain=self.config.get("domain"),
                    bundle_domain=bundle.get("domain"))
            except KnowledgeFormsError as exc:
                raise GuidedFormsConfigError(str(exc)) from exc
            if self.guided_forms.get("domain") not in (None, canonical):
                raise GuidedFormsConfigError("guided_forms domain differs from frozen bundle/config domain")
            self.guided_forms["domain"] = canonical
            self.domain = canonical
        else:
            self.guided_forms = None
            try:
                config_domains = self.config.get("domains") or []
                cfg_domain = config_domains[0] if isinstance(config_domains, list) and len(config_domains) == 1 else None
                self.domain = resolve_domain(config_domain=cfg_domain, bundle_domain=bundle.get("domain"))
            except Exception:
                self.domain = bundle.get("domain")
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
        if not self.test_profile and not _site_value(site, "initial_model_ref"):
            self.initial_model_ref["base_identity"] = self.initial["identity"]
            if self.model_ref.parameterization == "lora":
                self.initial_model_ref.update(adapter=bundle["initial_adapter"],
                                              adapter_hash=self.model_ref.adapter_hash,
                                              parameterization="lora")
        self.trainer = _site_value(site, "trainer")
        self.dev_evaluator = _site_value(site, "dev_evaluator")
        self.refresh = _site_value(site, "refresh")
        self._site_acceptance = _site_value(site, "acceptance")
        self.acceptance = self._accept
        self.role_client_factory = _site_value(site, "role_client_factory")
        self._adapter_records = []
        self.scoring_calibration = bundle.get("scoring_calibration")
        site_calibration = _site_value(site, "scoring_calibration")
        if self.scoring_calibration is None:
            self.scoring_calibration = site_calibration
        self.scoring_calibration_runner = _site_value(site, "scoring_calibration_runner")
        self._scoring_asset_gates = {}
        if hasattr(self._site_acceptance, "runtime"):
            self._site_acceptance.runtime = self
        self.prompts_dir = _site_value(site, "prompts") or Path(__file__).resolve().parents[4] / "configs" / "ordinary" / "prompts"
        self.prompts = load_prompts(self.prompts_dir)
        self.prompt_hashes = {role: prompt.prompt_hash for role, prompt in self.prompts.items()}
        self.run_profile["prompt_hashes"] = self.prompt_hashes
        if self.guided_forms:
            self.run_profile["guided_forms"] = copy.deepcopy(self.guided_forms)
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
            strict=True,
            model_ref_parser=self._as_model_ref,
            round_budgets=tuple(int(v) for v in bundle["round_budgets"]),
            epochs=int(bundle.get("epoch_policy", {}).get("epochs", 1)),
            state_dir=self.output,
            protocol=bundle.get("protocol") or "exp002-v3",
            quota=bundle.get("quota") or {},
            shared_first_round=bool(bundle.get("shared_init")),
            trace_enabled=bool(bundle.get("trace_enabled", True)),
            validation_metric=("nice_batch" if bundle["inner_mode"] == "nice" else "selection_dev"),
            guided_forms=self.guided_forms, domain=self.domain,
        )
        self.policy.policy_artifact_store = self.artifacts
        self.policy.parent_dev = self._parent_dev_summary
        if (self.bundle.get("profile") == "framework_lora_dual4090"
                and self.protocol.inner_mode == "nice" and not self.test_profile):
            self.policy.before_policy = self._check_round_scoring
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
        model_before_value = trained.get("model_before")
        if model_before_value:
            before_ref = self._as_model_ref(model_before_value)
            if before.get("model_hash") != before_ref.model_hash:
                recovered = self._artifact_report(before_ref.model_hash)
                if recovered is not None:
                    before = recovered
                    self.policy.last_report = before
        after = trained.get("dev_report")
        if (not after) and self.test_profile and before:
            after = dict(before)
            after["model_hash"] = model_ref.model_hash
            after["benchmark"] = "synthetic_after_dev"
            after["report_hash"] = digest({k: v for k, v in after.items()
                                           if k != "report_hash"})
            trained["dev_report"] = after
        after = after or {}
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
        comparison = development_comparison(before, after, facts)
        facts = project_after_training_facts(
            facts, trace_enabled=bool(self.bundle.get("trace_enabled", True)))
        from self_curate.agents.stage_artifacts import ArtifactStore, described_tools
        review_store = ArtifactStore(self.output / "after-training-artifacts")
        review_scope = {"round": round_index, "stage": "after_training", "model_hash": model_ref.model_hash}
        bound_refs = {
            "before_ref": review_store.register(kind="ability_dev", value=before, scope=review_scope, roles=("leval",)),
            "after_ref": review_store.register(kind="ability_dev", value=after, scope=review_scope, roles=("leval",)),
            "training_ref": review_store.register(kind="training_exposure", value=(
                {"training_order": facts["training_order"],
                 "cost_receipt_hash": facts["cost_receipt_hash"]}
                if self.bundle.get("trace_enabled", True) else
                {"training_order_hash": facts.get("training_order_hash"),
                 "cost_receipt_hash": facts["cost_receipt_hash"]}),
                scope=review_scope, roles=("leval",)),
        }
        trace_toolbox = None
        stage_path = self.output / f"round-{round_index}" / "v3-stage.json"
        state_path = self.output / "v3-state.json"
        if stage_path.is_file() and state_path.is_file() and hasattr(self, "records"):
            pinned = read(stage_path).get("identity") or {}
            for attempt_record in read(state_path).get("attempts", []):
                if attempt_record.get("round") != round_index or not attempt_record.get("flow_path"):
                    continue
                recorded_batch = ((attempt_record.get("candidate") or {}).get("batch") or {})
                if (pinned.get("batch_id") is not None
                        and recorded_batch.get("batch_id") != pinned.get("batch_id")):
                    continue
                candidate_flow = load_flow(attempt_record["flow_path"])
                if (candidate_flow["batch_id"] == pinned.get("batch_id")
                        and attempt_record.get("program_hash") == pinned.get("program_hash")
                        and candidate_flow["flow_id"] == attempt_record.get("flow_id")
                        and self.bundle.get("trace_enabled", True)
                        and candidate_flow["final_order"] == facts.get("training_order")):
                    from self_curate.contracts import parse_batch_manifest
                    trace_toolbox = EvidenceToolbox(
                        flow=candidate_flow, view=self._metric_view(),
                        batch=parse_batch_manifest(candidate_flow["final_batch"]),
                        artifacts=review_store, stage_data={"scope": review_scope},
                        trace_enabled=bool(self.bundle.get("trace_enabled", True)))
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
            if (trace_toolbox is None
                    and self.bundle.get("trace_enabled", True)
                    and self.bundle.get("ablation_variant") not in ("v0", "v1")):
                raise ValueError("After-training trace cannot resolve the pinned historical best manifest")
        write(self.output / f"after-training-r{round_index}-evidence.json", facts)
        evidence_ref = review_store.register(kind="after_training_evidence", value=facts,
                                            scope=review_scope, roles=("leval",))
        # Audit evidence above retains manifests, per-task reports and sample paths.
        # The reviewer needs paired dev outcomes, not a second training manifest.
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
                rows = facts.get("task_flips", [])
            elif name == "output_failures":
                rows = [{k: row[k] for k in ("task_id", "status", "format_error",
                        "empty", "truncated", "checker_error") if k in row}
                        for row in facts.get("output_failures", [])]
            elif name == "training_exposure":
                if "training_order" not in facts:
                    return {"status": "unavailable",
                            "reason": "no-trace keeps only the training order hash"}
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
        trace_enabled = bool(self.bundle.get("trace_enabled", True))
        if not trace_enabled:
            tool_names = ("skill_report",)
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
        work["trace_enabled"] = trace_enabled
        if self._form_guided_enabled():
            from self_curate.agents.knowledge_forms import (
                GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION,
            )
            work.update({"interaction_protocol": GUIDED_FORMS_PROTOCOL,
                         "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
                         "domain": self.domain})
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
                tokenizer=_account_tokenizer(self.site),
                chat_template_kwargs=_account_template_kwargs(self.site),
                tokenizer_identity=str(getattr(model_ref.tokenizer, "tokenizer_hash", "unknown")),
                receipts_path=self.output / "context" / f"after-training-r{round_index}.jsonl",
                model_hash=model_ref.model_hash, fallback=self.context_fallback),

            max_tokens=self.context_policy.output_reserve,
            model_family=_site_value(self.site, "model_family"),
            model_profile=_site_value(self.site, "model_profile"),
            guided_forms=self._guided_forms_argument())
        try:
            def validate_review(content):
                # Model measured counts must copy the program-derived comparison;
                # the report below always stores code-derived comparison as
                # authoritative and raw_review separately as model opinion.
                validate("after_training", content, work=work)
            reply = team.runtime.generate(
                "leval", work, validator=validate_review,
                timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)))
            # Preserve the model's raw answer for audit. Only code-derived measurements enter history.
            reviewed = dict(reply.content, measured=comparison)
            report = {"schema": "framework-after-training-v1",
                      "review_identity": review_identity,
                      "synthetic": bool(self.test_profile),
                      "round": round_index, "content": reviewed, "raw_review": reply.content,
                      "usage": (reply.usage.to_dict()
                                if hasattr(reply.usage, "to_dict") else reply.usage),
                      "call_id": reply.call_id}
            report["review_protocol"] = "dev_summary_v5"
            report["measured_contract"] = "deterministic-comparison-measured-v1"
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
            batch=(digest(trained.get("training_order"))
                   if (report.get("review_protocol") == "dev_summary_v5"
                       or not self.bundle.get("trace_enabled", True))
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

    def _evaluate_trained_dev(self, trained, round_index):
        """Evaluate the checkpoint after the training stage is durably saved."""
        ref = self._as_model_ref(trained["model_ref"])
        parent = self._as_model_ref(trained["model_before"])
        # On resume the trainer may not have run in this process.
        store = getattr(self, "store", None)
        checkpoint = trained["model_ref"]
        if ref.parameterization == "full" and hasattr(store, "register") and checkpoint.get("base_path"):
            store.register(ref.model_hash, checkpoint["base_path"])
        elif ref.parameterization == "lora" and hasattr(store, "register_reference") and checkpoint.get("adapter"):
            store.register_reference(checkpoint)
        before = _checked_dev_report(self.policy.last_report or {}, parent.model_hash)
        inputs_hash = digest(self.dev_evaluator.tasks) if before.get("benchmark") == "if_selection_dev" else None
        if before.get("dev_inputs_hash") is not None and before["dev_inputs_hash"] != inputs_hash:
            raise ValueError("Development inputs changed before post-training evaluation")
        folder = self.output / f"round-{round_index}" / "post-training-dev"
        receipt = folder / "evaluation.json"
        identity = digest({"round": round_index, "model": ref.model_hash,
                           "before": before["report_hash"], "dev_inputs_hash": inputs_hash, "bundle": self.run_profile["bundle_hash"],
                           "order": trained["training_order"]})
        if receipt.is_file():
            saved = read(receipt)
            if saved.get("identity") != identity or saved.get("sha") != digest(
                    {k: v for k, v in saved.items() if k != "sha"}):
                raise ValueError("Post-training dev receipt changed or belongs to another model")
            after = saved["report"]
        elif trained.get("dev_report"):
            after = trained["dev_report"]
        else:
            folder.mkdir(parents=True, exist_ok=True)
            request = SimpleNamespace(request_hash=identity, model_ref=ref)
            evaluate = getattr(self.dev_evaluator, "evaluate", self.dev_evaluator)
            value = evaluate(request=request, model_ref=ref.to_dict(), round_index=round_index,
                             attempt=0, inner_mode="ability", output=str(folder), resume=self.resume)
            synthetic_ok = (value.get("synthetic") is True if self.test_profile
                            else value.get("synthetic") is False)
            if (not synthetic_ok or value.get("model_hash") != ref.model_hash
                    or not value.get("tasks") or not value.get("usage")):
                raise ValueError("Post-training development result is missing, synthetic-mislabeled or belongs to another model")
            after = build_dev_report(model_hash=ref.model_hash,
                                     benchmark=value.get("benchmark") or before["benchmark"],
                                     tasks=value["tasks"], dev_inputs_hash=value.get("dev_inputs_hash"))
            usage = value["usage"]
            saved = {"identity": identity, "report": after,
                     "usage": usage.to_dict() if hasattr(usage, "to_dict") else usage}
        _checked_dev_report(after, ref.model_hash)
        if inputs_hash and after.get("dev_inputs_hash") != inputs_hash:
            raise ValueError("Post-training development input content changed")
        def task_set(report):
            return {row["task_id"]: sorted(row["skills"]) for row in report["tasks"]}
        if before["benchmark"] != after["benchmark"] or task_set(before) != task_set(after):
            raise ValueError("Development tasks or skill assignments changed after training")
        if not receipt.exists() and not trained.get("dev_report"):
            write(receipt, {**saved, "sha": digest(saved)})
        trained.update(dev_report=after,
                       dev_before=before["counts"]["passed"] / before["denominator"],
                       dev_after=after["counts"]["passed"] / after["denominator"])

    def _accept(self, *, model_ref, trained, threshold, policy, round_index):
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            self._evaluate_trained_dev(trained, round_index)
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
            self._register_accepted_model_assets(trained, self.current_model_ref)
            accepted_report = trained.get("dev_report")
            if accepted_report is not None:
                if accepted_report.get("model_hash") != self.current_model_ref.model_hash:
                    raise ValueError("Accepted development report belongs to another model")
                self.policy.last_report = accepted_report
            # Prepare/publish the accepted model's scoring asset for the next
            # round only when another round exists. Missing assets are a clear
            # fail-closed gate before the next NICE, never a fake substitute.
            if (self.protocol.inner_mode == "nice"
                    and self.current_model_ref.parameterization == "lora"
                    and int(round_index) < int(self.protocol.rounds)):
                try:
                    gate = self._ensure_scoring_asset_for_ref(
                        self.current_model_ref, round_index=int(round_index) + 1,
                        trained=trained)
                    self._scoring_asset_gates[int(round_index) + 1] = {
                        "status": "verified", **{
                            k: v for k, v in gate.items()
                            if k in ("source", "prepared", "reused", "asset_path",
                                     "model_hash", "adapter_hash")}}
                except ScoringAssetGateError as exc:
                    self._scoring_asset_gates[int(round_index) + 1] = {
                        "status": "blocked", "error": str(exc),
                        "details": exc.details}
                self._write_scoring_asset_gate(int(round_index) + 1)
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

    def _length_summary(self, skills=(), *, records=None):
        import math
        rows = {"input": [], "answer": []}
        for record in (self.records if records is None else records):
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

    def _form_guided_enabled(self):
        return bool(getattr(self, "guided_forms", None) and self.guided_forms.get("enabled"))

    def _guided_forms_argument(self):
        return copy.deepcopy(self.guided_forms) if self._form_guided_enabled() else None

    def _form_capabilities(self, records, *, view=None):
        task_ok = False
        records = tuple(records)
        try:
            ids = tuple(record.data_id for record in records)
            view = view if view is not None else MetricView(records)
            task_ok = bool(ids) and all(
                view.task_relations.task_key(data_id) is not None
                for data_id in ids)
        except Exception:
            task_ok = False
        return {"task_identity_available": bool(task_ok),
                "semantic_similarity": False}

    def _build_skill_distribution_bundle(self, records, *, model_ref, round_index,
                                         scope, roles=("lopt",)):
        from self_curate.agents.skill_distribution import build_skill_distribution_summary
        model_hash = (model_ref.model_hash if hasattr(model_ref, "model_hash")
                      else str(model_ref))
        specs = [self.s0_spec] if getattr(self, "s0_spec", None) is not None else None
        # Reuse the currently visible bound snapshot (shared S0 or the last
        # published refresh snapshot) without scoring, refreshing or reading
        # future rounds.  Exposed rows may still exist in the frozen snapshot;
        # aggregate only the current legal records while keeping snapshot hash.
        snapshot = getattr(self, "metric_snapshot", None)
        summary = build_skill_distribution_summary(
            tuple(records), current_model_hash=model_hash, round_index=round_index,
            skill_catalog=self.skills, snapshot=snapshot,
            allow_snapshot_superset=snapshot is not None, signal_specs=specs)
        binding = {
            "schema": "skill-distribution-binding-v1",
            "snapshot_hash": summary["snapshot_hash"],
            "pool_hash": summary["pool_hash"],
            "model_hash": summary["current_model_hash"],
            "round": summary["round"],
            "skill_catalog": list(self.skills),
            "freshness": summary.get("freshness"),
            "snapshot_binding": "reused_in_memory_metric_snapshot",
            "snapshot_scope": (
                "historical_pre_refresh" if summary.get("freshness") == "historical_only"
                else "mixed" if summary.get("freshness") == "mixed"
                else "fresh" if summary.get("freshness") == "fresh"
                else "missing"),
        }
        snap_ref = self.artifacts.register(
            kind="skill_distribution_binding", value=binding, scope=scope, roles=roles)
        summary["snapshot_ref"] = snap_ref["artifact_id"]
        summary["binding"] = binding
        summary_ref = self.artifacts.register(
            kind="skill_distribution", value=summary, scope=scope, roles=roles)
        summary_copy = {**summary, "_artifact_id": summary_ref["artifact_id"],
                        "summary_ref": summary_ref["artifact_id"]}
        return summary_copy, snap_ref, summary_ref

    def _attach_form_stage_data(self, toolbox, *, records, model_ref, round_index,
                                scope, roles=("lopt",)):
        if not self._form_guided_enabled():
            return {}
        if "skill_distribution" in toolbox.stage_data:
            return toolbox.stage_data.get("input_refs") or {}
        records = tuple(records)
        summary, snap_ref, summary_ref = self._build_skill_distribution_bundle(
            records, model_ref=model_ref, round_index=round_index, scope=scope, roles=roles)
        toolbox.stage_data.update({
            "scope": scope,
            "domain": self.domain,
            "capabilities": self._form_capabilities(records, view=self._metric_view()),
            "reference_groups": {},
            "skill_distribution": summary,
        })
        refs = dict(toolbox.stage_data.get("input_refs") or {})
        refs.update({"snapshot_ref": snap_ref, "distribution_ref": summary_ref})
        toolbox.stage_data["input_refs"] = refs
        return refs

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
            counter=self.token_counter, tokenizer=_account_tokenizer(self.site),
            chat_template_kwargs=_account_template_kwargs(self.site),
            tokenizer_identity=str(getattr(model_ref.tokenizer, "tokenizer_hash", "unknown")),
            receipts_path=self.output / "context" / f"policy-r{round_index}.jsonl",
            model_hash=model_ref.model_hash,
            fallback=self.context_fallback,
        )
        from self_curate.analysis.evidence import EvidenceToolbox, dry_run_program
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
        full_view = self._metric_view()
        available_ids = [r.data_id for r in available]
        skill_rows = full_view.static_batch(
            available_ids, ("skills",)).column("skills")
        pool_summary = {
            "remaining": len(available), "excluded_count": len(excluded),
            "count_note": "Multi-label rows overlap. Do not sum skill counts. Counts precede quality filtering.",
            "skill_counts": {skill: sum(skill in (values or ())
                                       for values in skill_rows) for skill in self.skills},
            "skills": list(self.skills), "quota": self.protocol.round_budgets[round_index - 1]}
        self.policy.current_pool_summary = pool_summary
        self.policy.remaining_skill_sets = tuple(frozenset(values or ()) for values in skill_rows)
        capabilities = self._form_capabilities(available, view=full_view)
        self.policy.form_capabilities = capabilities
        self.policy.reference_groups = {}
        stage_data = {
            "scope": scope, "skill_report": self.policy.last_report,
            "pool_summary": pool_summary,
            "length_distribution": self._length_summary(self.skills, records=available),
            "operator_catalog": self._operator_catalog(),
            "metric_coverage": {"record_count": len(available),
                "non_missing_cells": {name: sum(getattr(signal, name, None) is not None
                    for record in available for signal in record.signals)
                    for name in ("nll", "entropy")},
                "note": "Counts are signal cells, not unique samples. Missing signals are unavailable, not zero."}}
        pre_refs = {}
        if self._form_guided_enabled():
            summary, snap_ref, dist_ref = self._build_skill_distribution_bundle(
                available, model_ref=model_ref, round_index=round_index, scope=scope,
                roles=("lopt",))
            stage_data.update({"skill_distribution": summary, "domain": self.domain,
                               "capabilities": capabilities, "reference_groups": {}})
            pre_refs = {"snapshot_ref": snap_ref, "distribution_ref": dist_ref}
        artifact_kinds = ("skill_report", "pool_summary", "length_distribution",
                          "operator_catalog", "metric_coverage")
        refs = {
            kind: self.artifacts.register(kind=kind, value=stage_data[kind], scope=scope,
                                          roles=("lopt",))
            for kind in artifact_kinds
        }
        refs.update(pre_refs)
        self.policy.stage_input_refs = refs
        if self._signal_contexts():
            self.policy.form_signal_scopes = [
                {"scope": signal.spec.scope, "skill": signal.spec.skill}
                for signal in self._signal_contexts()]
        stage_tools = EvidenceToolbox(
            flow=stage_flow, view=stage_view, batch=stage_batch,
            artifacts=self.artifacts, stage_history=self.stage_history,
            stage_data=stage_data, problem_tracker=self.problem_tracker,
            trace_enabled=bool(self.bundle.get("trace_enabled", True))).tools_by_role()
        from self_curate.agents.stage_protocol import TOOLS
        allowed = set(TOOLS["round_policy"]) | set(TOOLS["initial_program"])
        if self._form_guided_enabled():
            allowed.add("skill_distribution_summary")
        stage_tools = {"lopt": [tool for tool in stage_tools["lopt"]
                                 if tool.name in allowed]}
        form_preview = None
        if self._form_guided_enabled():
            preview_calls = [0]
            trace_enabled = bool(self.bundle.get("trace_enabled", True))
            def form_preview(program_value):
                if not trace_enabled:
                    return {"available": False, "reason": "TRACE_DISABLED_BY_VARIANT"}
                if preview_calls[0] >= 3:
                    return {"available": False, "reason": "DRY_RUN_BUDGET_EXHAUSTED"}
                preview_calls[0] += 1
                try:
                    program_obj = (parse_program(program_value) if isinstance(program_value, dict)
                                   else program_value)
                    quota = int(self.protocol.round_budgets[round_index - 1])
                    ctx = self._context(round_index=round_index, model_ref=model_ref,
                                        excluded_ids=excluded, quota=quota)
                    value = dry_run_program(
                        program=program_obj, context=ctx, objective=self.objective,
                        backend="mock",
                        execution_id=f"policy-preview-r{round_index}-{program_obj.recipe_hash[:12]}",
                        budget=ctx.budget.to_dict())
                    return value
                except Exception as exc:
                    return {"available": False, "reason": type(exc).__name__,
                            "message": str(exc)[:300]}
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
            model_family=_site_value(self.site, "model_family"),
            model_profile=_site_value(self.site, "model_profile"),
            guided_forms=self._guided_forms_argument(),
            form_preview=form_preview,
        ).runtime

    def _round_budget(self, round_index):
        if (self.bundle.get("protocol") != "skill_conditioned_v1"
                and self.bundle.get("profile") != "framework_lora_dual4090"):
            return self.budget
        training = self.config.get("training") or {}
        length = (self.bundle.get("lora") or {}).get("max_length") or training.get("max_length")
        if not length:
            raise ValueError("Framework training max_length is missing")
        budget = _framework_count_budget(
            self.budget, int(self.protocol.round_budgets[round_index - 1]), int(length))
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            budget = replace(budget, algorithm="quota-token-fair-v1")
        return budget

    def _check_round_batch(self, batch, quota, excluded_ids):
        order = batch.training_order
        if len(order) != quota or len(set(order)) != quota:
            raise ValueError(f"Before evaluation: expected {quota} unique rows, got "
                             f"{len(order)} rows, {len(set(order))} unique")
        if set(order).intersection(excluded_ids):
            raise ValueError("Before evaluation: batch contains exposed samples")
        if self.protocol.inner_mode == "nice":
            _check_nice_coverage(self.bundle["pool"], order, self.policy.current_skills or ())

    def _metric_view(self):
        view = self._full_metric_view_cache
        if view is None:
            view = MetricView(tuple(self.records))
            self._full_metric_view_cache = view
        return view

    def _snapshot_view_for(self, snapshot, *, allow_model_mismatch):
        key = (snapshot.snapshot_hash, bool(allow_model_mismatch))
        cached = self._snapshot_view_cache.get(key)
        if cached is None or cached[0] is not snapshot:
            from self_curate.experiments.ordinary.v1_factory import SnapshotView
            view = SnapshotView(self._metric_view(), snapshot,
                                allow_model_mismatch=allow_model_mismatch)
            self._snapshot_view_cache[key] = (snapshot, view)
            return view
        return cached[1]

    def _context(self, *, round_index, model_ref, excluded_ids, quota):
        # The bidirectional trace must cover the complete entry pool; exposure
        # is enforced by QualityGate with an explicit SYSTEM_EXCLUSION event.
        view = self._metric_view()
        budget = self._round_budget(round_index)
        return ExecutionContext(
            view, QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), budget,
            self.current_model_ref, self._signal_contexts(),
            training_seed=int(self.config.get("seed", 42)), max_nodes=128,
            length_policy=("last_skip_if_infeasible_v1"
                           if self.bundle.get("protocol") == "skill_conditioned_v1" else "strict"),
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

    def _signal_contexts(self):
        if getattr(self, "s0_spec", None) is None:
            return ()
        from self_curate.operators import SignalContext
        return (SignalContext(self.s0_spec),)

    def _fixed_context(self, context, *, round_index, excluded_ids):
        selection_ref = (self.model_ref if self.ablation_variant == "v0"
                         else self.current_model_ref)
        template = ExecutionContext(
            self._metric_view(),
            QualityPolicy(excluded_ids=tuple(sorted(excluded_ids))), self._round_budget(round_index),
            selection_ref, self._signal_contexts(), training_seed=int(self.config.get("seed", 42)),
            max_nodes=128)
        if callable(context):
            ctx = context(template)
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
        if ctx.model_ref != selection_ref:
            raise ValueError("Fixed execution selection model differs from its protocol")
        return ctx

    def s0_refresh(self, *, round_index, excluded_ids):
        """Freeze M0/S0 for v0; the refresh service is deliberately not called."""
        excluded = set(excluded_ids)
        eligible = [r.data_id for r in self.records if r.data_id not in excluded]
        values = {}
        if self.shared:
            from self_curate.experiments.ordinary.ablation_shared import load_s0_values
            values = load_s0_values(self.shared)

        def focused_context(template):
            if self.metric_snapshot is None:
                return template
            from self_curate.experiments.ordinary.v1_factory import SnapshotView
            return replace(template, view=SnapshotView(
                MetricView(self.records), self.metric_snapshot,
                allow_model_mismatch=True))

        return SimpleNamespace(
            focused_context=focused_context,
            metrics_source="s0",
            metric_versions={r.data_id: {metric: "s0" for metric in
                                          ("nll", "entropy", "nll_percentile",
                                           "entropy_percentile")}
                             for r in self.records},
            s0_values_hash=digest(values) if values else None,
            s0_value_count=len(values),
            snapshot=self.metric_snapshot,
            refreshed=(), status="completed")

    def fixed_execution(self, *, program, context, round_index, attempt,
                        excluded_ids, quota, variant=None):
        """Deterministic fixed-program selection with no inner evaluation.

        This path never builds a role team, never calls the site role client,
        NICE provider, candidate validator or Leval, and never asks Lopt for a
        revision.  It only materializes the frozen program over the current
        (S0 for v0, refreshed for v1) metric view.
        """
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            from self_curate.search.skill_direction import skill_branches
            focus = ((self.shared or {}).get("p0") or {}).get("focus")
            if not focus:
                raise ValueError("Fixed branch requires the shared P0 skill policy")
            skill_branches(program, focus)
        ctx = self._fixed_context(context, round_index=round_index,
                                  excluded_ids=excluded_ids)
        prepared = prepare_selection(
            program, ctx, self.objective, backend=self.execution_backend,
            attempt_id=f"fixed-r{round_index}", invocation_id=f"fixed-r{round_index}-select")
        if prepared.status != "feasible" or prepared.workflow is None:
            raise RuntimeError("fixed_execution selection is infeasible: "
                               + str(prepared.status) + " " + str(prepared.error))
        batch = prepared.workflow.batch
        if len(batch.training_order) != int(quota) or len(set(batch.training_order)) != int(quota):
            raise ValueError("fixed_execution batch does not contain the round quota")
        if set(batch.training_order) & set(excluded_ids):
            raise ValueError("fixed_execution batch reuses exposed IDs")
        receipt_dir = self.output / "fixed-execution" / f"round-{round_index}"
        fixed_flow = build_flow(prepared, run_id=f"fixed-r{round_index}", branch=variant or self.ablation_variant,
                                outer_round=round_index, inner_attempt=attempt)
        publish_flow(receipt_dir / "flow", fixed_flow, resume=self.resume)
        receipt = {
            "flow_id": fixed_flow["flow_id"],
            "schema": "exp002-fixed-execution-v1",
            "synthetic": bool(self.test_profile),
            "round": int(round_index),
            "variant": variant or self.ablation_variant,
            "selection_rule": "fixed_program",
            "program_hash": prepared.program.recipe_hash,
            "batch_id": batch.batch_id,
            "training_order": list(batch.training_order),
            "quota": int(quota),
            "metrics_source": ("s0" if self.ablation_variant == "v0"
                               else "refreshed"),
            "s0_hash": (self.shared or {}).get("s0", {}).get("s0_hash")
            if self.shared else None,
            "m0_hash": (self.shared or {}).get("m0", {}).get("fingerprint")
            if self.shared else None,
            "inner_evaluation_calls": 0,
            "nice_calls": 0,
            "leval_calls": 0,
            "revision_calls": 0,
        }
        write(receipt_dir / "selection.json", receipt)
        candidate = SimpleNamespace(
            score=None,
            request=SimpleNamespace(batch=batch, program=prepared.program),
            validation=SimpleNamespace(status="valid"))
        return SimpleNamespace(
            status="fixed_execution", best=candidate, next_program=None,
            flow_path=None, flow_id=None, lexec_path=None, leval_path=None,
            selection_receipt=str((receipt_dir / "selection.json").resolve()))

    def _fault_trigger(self, name, round_index, attempt):
        value = os.environ.get(name)
        if not value:
            return False
        return value == str(round_index) or value == f"{round_index}:{attempt}"

    def _nice_operation_path(self, flow_root):
        return Path(flow_root) / "nice-operation.json"

    def _nice_publication_path(self, flow_root):
        return Path(flow_root) / "nice-publication.json"

    def _file_sha(self, path):
        if hasattr(self, "_recovery_cache"):
            return self._recovery_cache.sha256(path)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def _nice_evidence_files(self, flow_root, *, role_roots=()):
        files = {}
        excluded = {"nice-operation.json", "nice-publication.json"}
        flow_root = Path(flow_root)
        for path in sorted(flow_root.rglob("*")):
            if path.is_file() and path.name not in excluded:
                files[str(path.resolve())] = self._file_sha(path)
        for root in role_roots:
            root = Path(root)
            if root.is_dir():
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        files[str(path.resolve())] = self._file_sha(path)
        return files

    def _expected_nice_task_sources(self, expected_skills):
        """Resolve the frozen dev source IDs each skill's NICE targets must bind."""
        path = self.bundle.get("if_dev_rows")
        rows = []
        if path and Path(path).is_file() and Path(path).stat().st_size:
            rows = [json.loads(line) for line in
                    Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        elif self.test_profile:
            selection_path = self.output / "dev-selection.json"
            if selection_path.is_file():
                saved = read(selection_path)
                skill_ids = saved.get("skill_ids") or {}
                if all(isinstance(skill_ids.get(skill), list) for skill in expected_skills):
                    return {skill: list(skill_ids[skill]) for skill in expected_skills}
        if not rows:
            return None
        ids = [row.get("id") for row in rows]
        if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("Frozen NICE development rows need unique nonempty IDs")
        seed = int((self.config.get("training") or {}).get(
            "seed", self.config.get("seed", 42)))
        per_skill = int(self.bundle.get("dev_per_skill") or 20)
        result = {}
        for skill in expected_skills:
            candidates = [row for row in rows
                          if skill in (row.get("skills") or ())]
            candidates.sort(key=lambda row: digest({
                "seed": seed, "skill": skill, "id": row["id"],
                "content": row.get("content_hash") or digest(row.get("messages") or row)}))
            if len(candidates) < per_skill:
                raise ValueError("Frozen NICE dev source lacks enough tasks for " + str(skill))
            result[skill] = [row["id"] for row in candidates[:per_skill]]
        return result

    def _validate_nice_report(self, nice_report, batch):
        if not isinstance(nice_report, dict):
            raise ValueError("NICE publication report is not an object")
        if nice_report.get("batch_id") != batch.batch_id:
            raise ValueError("NICE report does not bind the published batch")
        if list(nice_report.get("training_order") or []) != list(batch.training_order):
            raise ValueError("NICE report training order differs from batch")
        if nice_report.get("optimizer_step_called") is not False or nice_report.get("weights_updated") not in (False, None):
            raise ValueError("Persisted NICE report is not read-only")
        if nice_report.get("comparable") is not True:
            raise ValueError("Persisted NICE report is not a comparable result")
        sample_ids = nice_report.get("sample_ids")
        if sample_ids is not None and list(sample_ids) != list(batch.training_order):
            raise ValueError("NICE report sample IDs differ from published batch order")
        sample_scores = nice_report.get("sample_scores")
        if not isinstance(sample_scores, dict) or set(sample_scores) != set(batch.training_order):
            raise ValueError("NICE report sample scores do not match the exact batch")
        import math
        def valid_score(value):
            return type(value) in (int, float) and math.isfinite(value)
        for sample_id, row in sample_scores.items():
            if not isinstance(row, dict) or not valid_score(row.get("max")):
                raise ValueError("NICE sample score is missing/invalid: " + str(sample_id))
        score = nice_report.get("batch_surrogate")
        if not valid_score(score):
            raise ValueError("NICE report lacks a finite batch surrogate")
        task_ids = nice_report.get("task_ids")
        actual = nice_report.get("actual_total_rollouts")
        rollouts = nice_report.get("rollouts_per_task")
        if task_ids is not None and actual is not None and rollouts is not None:
            if (not task_ids or len(task_ids) != len(set(task_ids)) or type(rollouts) is not int
                    or rollouts <= 0 or type(actual) is not int or actual != rollouts * len(task_ids)):
                raise ValueError("NICE report rollout/task counts are inconsistent")
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            expected = set(self.policy.current_skills or ())
            if (not expected or nice_report.get("aggregation") != "skill_conditioned_v1"
                    or set(nice_report.get("skill_scores") or {}) != expected
                    or not task_ids or actual is None or rollouts is None
                    or rollouts != self.bundle.get("nice_rollouts", rollouts)):
                raise ValueError("Expected the configured skill-conditioned NICE protocol")
            mapping = nice_report.get("skill_to_task") or {}
            flat = [task for tasks in mapping.values() for task in tasks]
            expected_per_skill = self.bundle.get("dev_per_skill")
            if expected_per_skill and any(len(tasks) != int(expected_per_skill) for tasks in mapping.values()):
                raise ValueError("NICE task count differs from the configured per-skill count")
            if (set(mapping) != expected or len(flat) != len(task_ids) or set(flat) != set(task_ids)
                    or set(nice_report.get("memberships") or {}) != set(batch.training_order)):
                raise ValueError("NICE task or sample coverage differs from the frozen experiment")
            task_sources = nice_report.get("task_sources")
            if (not isinstance(task_sources, dict) or set(task_sources) != set(task_ids)
                    or not all(isinstance(value, str) and value.strip()
                               for value in task_sources.values())):
                raise ValueError("NICE report lacks complete frozen source_data_id bindings")
            expected_sources = self._expected_nice_task_sources(expected)
            if expected_sources is not None:
                for skill in expected:
                    actual_sources = [task_sources[task_id] for task_id in mapping[skill]]
                    if (len(actual_sources) != len(set(actual_sources))
                            or actual_sources != expected_sources[skill]):
                        raise ValueError(
                            "NICE task sources differ from the frozen development selection: "
                            + str(skill))
            for row in sample_scores.values():
                scores = row.get("task_scores") or {}
                if (set(scores) != set(task_ids) or not all(map(valid_score, scores.values()))
                        or max(scores.values()) != row["max"]):
                    raise ValueError("Incomplete or inconsistent NICE sample score matrix")
            from self_curate.analysis.evidence import skill_rows
            for skill in expected:
                if not skill_rows(nice_report, skill):
                    raise ValueError("NICE missing comparable skill directions")
            if not math.isclose(math.fsum(nice_report["skill_scores"].values()) / len(expected),
                                score, abs_tol=1e-12):
                raise ValueError("NICE macro differs from the reported batch score")
        return True

    def _parent_dev_summary(self, ref, round_index, current):
        """Match the accepted adapter to its actual parent, skipping rejected candidates."""
        if not current or current.get("model_hash") != ref.model_hash:
            return None
        for trained in reversed(self._saved_trained_receipts()):
            if not trained.get("model_before") or not trained.get("model_ref"):
                continue
            if self._as_model_ref(trained["model_ref"]).model_hash != ref.model_hash:
                continue
            parent = self._as_model_ref(trained["model_before"]).model_hash
            initial = self.output / "initial-dev-report.json"
            before = (read(initial) if parent == self.initial_hash and initial.is_file()
                      else self._artifact_report(parent))
            if not before or parent == ref.model_hash:
                return None
            _checked_dev_report(before, parent)
            _checked_dev_report(current, ref.model_hash)
            def keys(report):
                return sorted((t["task_id"], tuple(sorted(t.get("skills") or ())), t.get("skill"))
                              for t in report["tasks"])
            if (before.get("benchmark") != current.get("benchmark")
                    or before.get("dev_inputs_hash") != current.get("dev_inputs_hash")
                    or keys(before) != keys(current)):
                return None
            return {"model_hash": parent, "result_id": before["report_hash"],
                    "per_skill": before.get("skill_counts") or {}}
        return None

    def _pinned_preflight_context(self, ctx, program, op, flow, round_index, attempt):
        from self_curate.contracts.selection import parse_batch_manifest
        header = flow["header"]
        expected = dict(run_id=f"v3-r{round_index}-a{attempt}", branch="v3",
                        outer_round=round_index, inner_attempt=attempt,
                        reference_model=self.current_model_ref.model_hash,
                        base_model=self.initial_hash, program_id=program.program_id)
        if (flow["flow_id"] != op["flow_id"] or flow["batch_id"] != op["batch_id"]
                or any(header.get(k) != v for k, v in expected.items())
                or digest(program.to_dict()) != digest(op["program"])):
            raise ValueError("NICE original flow scope, program or batch changed")
        batch = parse_batch_manifest(op["batch"])
        if ctx.context_hash != op["context_hash"]:
            scopes = header.get("registered_signal_scopes") or []
            by_key = {(s.spec.scope, s.spec.skill): s for s in ctx.signals}
            keys = [(s["scope"], s["skill"]) for s in scopes]
            if len(keys) == len(ctx.signals) == len(by_key) and set(keys) == set(by_key):
                ctx = replace(ctx, signals=tuple(by_key[k] for k in keys))
        if ctx.context_hash != op["context_hash"]:
            raise ValueError("NICE original selection context changed; "
                             f"snapshot_match={ctx.snapshot_hash == batch.snapshot_hash} "
                             f"policy_match={ctx.policy_hash == batch.policy_hash} "
                             f"model_match={ctx.model_ref.model_hash == batch.model_hash}")
        verify_flow(flow, view=ctx.view, batch=batch)
        return ctx

    def _legacy_preflight_stop(self, path, round_index, attempt):
        """Only the old missing-Adam gate could leave this pre-dispatch journal."""
        ref = self.current_model_ref
        proof = self.output / "scoring-assets" / f"breakpoint-{ref.model_hash}.json"
        workers = self.output / "dual4090" / "workers"
        if (self.bundle.get("profile") != "framework_lora_dual4090"
                or self.protocol.inner_mode != "nice" or round_index < 2
                or not proof.is_file() or not workers.is_dir()
                or proof.stat().st_mtime_ns <= path.stat().st_mtime_ns):
            return None
        op, stop = read(path), read(proof)
        if (stop.get("schema") != "framework-scoring-asset-manual-breakpoint-v1"
                or stop.get("status") != "blocked_missing_scoring_asset"
                or stop.get("round") != round_index or stop.get("model_hash") != ref.model_hash
                or stop.get("adapter_hash") != ref.adapter_hash
                or (stop.get("gate") or {}).get("breakpoint_path") != str(proof.resolve())
                or op.get("status") != "scoring_in_progress" or "publication_hash" in op
                or op.get("schema") != "v3-nice-operation-v1"
                or op.get("round") != round_index or op.get("attempt") != attempt
                or op.get("model_hash") != ref.model_hash or "preflight_recovery" in op
                or op.get("flow_path") != str((path.parent / "flow").resolve())
                or op.get("operation_hash") != digest({k:v for k,v in op.items()
                                                       if k not in ("status","operation_hash")})
                or op.get("flow_sha256") != self._file_sha(path.parent / "flow" / "flow.json")
                or any(p.name != path.name for p in path.parent.glob("nice-*.json"))
                or any(p.stat().st_mtime_ns >= path.stat().st_mtime_ns
                       for p in workers.glob("nice*"))):
            return None
        return {"operation": op, "breakpoint": stop}

    def _write_nice_operation(self, *, flow_root, round_index, attempt, flow, prepared, ctx,
                              preflight_stop=None):
        from self_curate.training.recovery import atomic_json
        body = {
            "schema": "v3-nice-operation-v1",
            "round": int(round_index), "attempt": int(attempt),
            "flow_id": flow["flow_id"], "flow_path": str((Path(flow_root) / "flow").resolve()),
            "flow_sha256": self._file_sha(Path(flow_root) / "flow" / "flow.json"),
            "batch_id": prepared.workflow.batch.batch_id,
            "batch": prepared.workflow.batch.to_dict(),
            "program": prepared.program.to_dict(),
            "model_hash": self.current_model_ref.model_hash,
            "context_hash": ctx.context_hash,
            "status": "scoring_in_progress",
        }
        path = self._nice_operation_path(flow_root)
        if preflight_stop is not None:
            old = preflight_stop["operation"]
            if (self._legacy_preflight_stop(path, round_index, attempt) != preflight_stop
                    or json.loads(json.dumps(body)) != {k:v for k,v in old.items()
                                                        if k != "operation_hash"}):
                raise ValueError("NICE preflight recovery identity changed; refusing dispatch")
            archive = self.output / "scoring-assets" / ("preflight-" + old["operation_hash"] + ".json")
            if archive.exists() and read(archive) != preflight_stop:
                raise ValueError("NICE preflight archive changed")
            if not archive.exists():
                atomic_json(archive, preflight_stop)
            body["preflight_recovery"] = digest(preflight_stop)
            print(f"[NICE] verified pre-dispatch Adam stop r{round_index} a{attempt}; original batch retained", flush=True)
        elif path.exists():
            raise ValueError("Unexpected existing NICE operation; refusing overwrite")
        body["operation_hash"] = digest({k: v for k, v in body.items()
                                         if k not in ("operation_hash", "status",
                                                      "publication_hash")})
        atomic_json(self._nice_operation_path(flow_root), body)
        return body

    def _write_nice_publication(self, *, flow_root, round_index, attempt, flow, prepared,
                                ctx, validator, nice_report, distribution, nice_published,
                                dev_ref, scope, toolbox, lexec_session, operation):
        from self_curate.training.recovery import atomic_json
        flow_root = Path(flow_root)
        nice_path = flow_root / "nice-analysis.json"
        dist_path = flow_root / "nice-distribution.json"
        if not nice_path.is_file() or not dist_path.is_file():
            raise ValueError("NICE publication files are missing before checkpoint")
        self._validate_nice_report(nice_report, prepared.workflow.batch)
        body = {
            "schema": "v3-nice-publication-v1",
            "round": int(round_index), "attempt": int(attempt),
            "flow_root": str(flow_root.resolve()),
            "flow_path": str((flow_root / "flow").resolve()),
            "flow_id": flow["flow_id"],
            "flow_sha256": self._file_sha(flow_root / "flow" / "flow.json"),
            "nice_analysis_sha256": self._file_sha(nice_path),
            "nice_distribution_sha256": self._file_sha(dist_path),
            "model_hash": self.current_model_ref.model_hash,
            "context_hash": ctx.context_hash,
            "context_identity": {
                "context_hash": ctx.context_hash,
                "snapshot_hash": ctx.snapshot_hash,
                "policy_hash": ctx.policy_hash,
                "model_hash": self.current_model_ref.model_hash,
                "model_ref": (ctx.model_ref.to_dict() if ctx.model_ref is not None else None),
                "quality_gate": ctx.quality.to_dict(),
                "budget_pack": ctx.budget.to_dict(),
                "training_seed": ctx.training_seed,
                "training_order": ctx.training_order,
                "max_nodes": ctx.max_nodes,
                "signal_contexts_hash": digest([item.to_dict() for item in ctx.signals]),
            },
            "batch": prepared.workflow.batch.to_dict(),
            "program": prepared.program.to_dict(),
            "nice_report": nice_report,
            "distribution": distribution,
            "nice_published": nice_published,
            "dev_ref": dev_ref,
            "scope": scope,
            "dev_report": validator.last_report,
            "last_exposure": validator.last_exposure,
            "policy_last_report": self.policy.last_report,
            "round_best_before": self.round_best.get(round_index),
            "lexec_steps": list(lexec_session.steps),
            "lexec_decisions": list(lexec_session.decisions),
            "lexec_observations": list(lexec_session.observations),
            "evidence_files": self._nice_evidence_files(
                flow_root,
                role_roots=(self.output / "roles" / f"search-r{round_index}-a{attempt}",
                            self.output / "roles" / f"exec-r{round_index}-a{attempt}")),
            "operation_hash": operation["operation_hash"],
        }
        body["publication_hash"] = digest(body)
        atomic_json(self._nice_publication_path(flow_root), body)
        # Mark the operation as published; still hash-bound to the same intent.
        operation = dict(operation)
        operation["status"] = "published"
        operation["publication_hash"] = body["publication_hash"]
        atomic_json(self._nice_operation_path(flow_root), operation)
        return body

    def _recover_inner_after_nice(self, *, flow_root, checkpoint_path, operation_path,
                                  ctx, round_index, attempt, excluded_ids, quota):
        publication = json.loads(Path(checkpoint_path).read_text(encoding="utf-8"))
        if not Path(operation_path).is_file():
            raise ValueError("NICE publication exists without its pre-scoring operation journal")
        operation = json.loads(Path(operation_path).read_text(encoding="utf-8"))
        if publication.get("schema") != "v3-nice-publication-v1" or operation.get("schema") != "v3-nice-operation-v1":
            raise ValueError("Unsupported NICE publication/operation schema")
        pub_body = {k: v for k, v in publication.items() if k != "publication_hash"}
        if publication.get("publication_hash") != digest(pub_body):
            raise ValueError("NICE publication checkpoint hash changed")
        op_body = {k: v for k, v in operation.items()
                   if k not in ("operation_hash", "status", "publication_hash")}
        if operation.get("operation_hash") != digest(op_body):
            raise ValueError("NICE operation journal hash changed")
        if publication.get("operation_hash") != operation.get("operation_hash"):
            raise ValueError("NICE publication does not bind its operation journal")
        if operation.get("status") != "published" or operation.get("publication_hash") != publication.get("publication_hash"):
            raise ValueError("NICE scoring operation is not confirmed published")
        if publication.get("round") != round_index or publication.get("attempt") != attempt:
            raise ValueError("NICE publication belongs to another attempt")
        context_identity = publication.get("context_identity")
        if not isinstance(context_identity, dict):
            raise ValueError("NICE publication lacks context identity")
        if context_identity.get("context_hash") != publication.get("context_hash"):
            raise ValueError("NICE publication context hash disagrees with its identity")
        if (publication.get("model_hash") != self.current_model_ref.model_hash
                or ctx.model_ref is None
                or ctx.model_ref.model_hash != self.current_model_ref.model_hash
                or context_identity.get("model_hash") != self.current_model_ref.model_hash
                or context_identity.get("model_ref") != json.loads(json.dumps(
                    ctx.model_ref.to_dict(), sort_keys=True, ensure_ascii=False))):
            raise ValueError("NICE publication model/context changed on recovery")
        def json_value(value):
            return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False))

        current_context = {
            "policy_hash": ctx.policy_hash,
            "quality_gate": json_value(ctx.quality.to_dict()),
            "budget_pack": json_value(ctx.budget.to_dict()),
            "training_seed": ctx.training_seed,
            "training_order": ctx.training_order,
            "max_nodes": ctx.max_nodes,
            "signal_contexts_hash": digest([item.to_dict() for item in ctx.signals]),
        }
        diffs = sorted(key for key, value in current_context.items()
                       if context_identity.get(key) != value)
        if diffs:
            raise ValueError("NICE publication policy/context fields changed on recovery: "
                             + ",".join(diffs))
        flow_root = Path(flow_root)
        if Path(publication.get("flow_root", "")) != flow_root.resolve():
            raise ValueError("NICE publication flow root changed")
        flow_dir = flow_root / "flow"
        flow_file = flow_dir / "flow.json"
        if not flow_file.is_file() or self._file_sha(flow_file) != publication.get("flow_sha256"):
            raise ValueError("NICE publication flow file changed or missing")
        flow = load_flow(flow_dir)
        if flow.get("flow_id") != publication.get("flow_id"):
            raise ValueError("NICE publication flow identity changed")
        from self_curate.contracts.selection import parse_batch_manifest
        batch = parse_batch_manifest(publication["batch"])
        verify_flow(flow, view=ctx.view, batch=batch)
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            self._check_round_batch(batch, quota, excluded_ids)
        if flow.get("batch_id") != batch.batch_id or list(flow.get("final_order") or []) != list(batch.training_order):
            raise ValueError("NICE publication batch differs from persisted flow")
        program = parse_program(publication["program"])
        if flow.get("header", {}).get("program_id") != program.program_id:
            raise ValueError("NICE publication program differs from persisted flow")
        if (context_identity.get("snapshot_hash") != batch.snapshot_hash
                or context_identity.get("policy_hash") != batch.policy_hash
                or batch.model_hash != self.current_model_ref.model_hash):
            raise ValueError("NICE publication context identity disagrees with published batch")
        if publication.get("batch") != operation.get("batch") or publication.get("program") != operation.get("program"):
            raise ValueError("NICE operation and publication batch/program differ")
        if publication.get("model_hash") != operation.get("model_hash") or publication.get("flow_id") != operation.get("flow_id"):
            raise ValueError("NICE operation and publication model/flow differ")
        nice_path = flow_root / "nice-analysis.json"
        dist_path = flow_root / "nice-distribution.json"
        if (not nice_path.is_file() or self._file_sha(nice_path) != publication.get("nice_analysis_sha256")
                or not dist_path.is_file() or self._file_sha(dist_path) != publication.get("nice_distribution_sha256")):
            raise ValueError("NICE publication evidence files changed or incomplete")
        nice_report = read(nice_path)
        distribution = read(dist_path)
        if nice_report != publication.get("nice_report") or distribution != publication.get("distribution"):
            raise ValueError("NICE publication content differs from evidence files")
        self._validate_nice_report(nice_report, batch)
        scoring_model = ((nice_report.get("scoring_model_ref") or {})
                         .get("adam_model_identity"))
        if scoring_model is not None and scoring_model != self.current_model_ref.model_hash:
            raise ValueError("NICE published scoring model differs from current model")
        evidence_files = publication.get("evidence_files")
        if not isinstance(evidence_files, dict) or not evidence_files:
            raise ValueError("NICE publication lacks hashed role/evidence files")
        for path_text, expected_sha in evidence_files.items():
            path = Path(path_text)
            if not path.is_file() or self._file_sha(path) != expected_sha:
                if (path == flow_root.resolve() / "tool-budget.json" and path.is_file()
                        and _published_budget_prefix(path, expected_sha)):
                    continue
                raise ValueError("NICE publication evidence changed or missing: " + str(path))
        print(f"[resume] verified NICE round={round_index} attempt={attempt} "
              f"batch={batch.batch_id}; skipping Lexec, rollout and gradients", flush=True)
        if nice_report.get("aggregation") == "skill_conditioned_v1":
            # Legacy publications used global maxima for the explanatory skill
            # breakdown. Keep their bytes intact and project the saved matrix.
            from self_curate.analysis.evidence import nice_distribution
            distribution = dict(distribution, per_skill=nice_distribution(
                nice_report, skills=self.skills)["per_skill"])
        self.policy.last_report = publication.get("policy_last_report")
        if publication.get("round_best_before") is not None:
            self.round_best[round_index] = publication["round_best_before"]
        # Reconstruct the post-publication objects without rerunning rollout/scoring.
        budget_path = flow_root / "tool-budget.json"
        if self.resume and budget_path.is_file():
            tool_budget = ToolBudget.load(
                budget_path, role="v3-attempt",
                max_total=int(self.bundle.get("max_tool_calls", 256)),
                max_node=int(self.bundle.get("max_tool_calls_per_node", 4)),
                max_session=int(self.bundle.get("max_tool_calls_per_session", 10)),
                synthetic=self.synthetic)
        else:
            tool_budget = ToolBudget(
                "v3-attempt", max_total=int(self.bundle.get("max_tool_calls", 256)),
                max_node=int(self.bundle.get("max_tool_calls_per_node", 4)),
                max_session=int(self.bundle.get("max_tool_calls_per_session", 10)),
                path=budget_path, synthetic=self.synthetic)
        tokenizer = _account_tokenizer(self.site)
        template_kwargs = _account_template_kwargs(self.site)

        def token_account(name):
            return TokenAccount(
                limit=self.context_policy.limit,
                output_reserve=self.context_policy.output_reserve,
                margin_tokens=self.context_policy.margin_tokens,
                counter=self.token_counter, tokenizer=tokenizer,
                chat_template_kwargs=template_kwargs,
                tokenizer_identity=str(getattr(self.current_model_ref.tokenizer, "tokenizer_hash", "unknown")),
                receipts_path=flow_root / f"context-{name}.jsonl",
                model_hash=self.current_model_ref.model_hash,
                fallback=self.context_fallback)

        live = LiveToolbox(budget=tool_budget, output=flow_root, max_result_chars=6000,
                           side_effect_service=_site_value(self.site, "recompute_service"))
        toolbox = EvidenceToolbox(
            flow=flow, view=ctx.view, batch=batch, dev_report=None,
            before_report=publication.get("policy_last_report"),
            training_exposure=None, output=flow_root,
            dry_run_context=ctx, dry_run_objective=self.objective,
            replay_calls=[], supplemental_service=_site_value(self.site, "recompute_service"),
            trace_enabled=bool(self.bundle.get("trace_enabled", True)),
            artifacts=self.artifacts, stage_history=self.stage_history,
            stage_data={"scope": publication["scope"]},
            problem_tracker=self.problem_tracker)
        live.bind(toolbox)
        published = dict(publication.get("nice_published") or {})
        input_refs = {key: value for key, value in {
            "nice_ref": published.get("nice"), "report_ref": publication.get("dev_ref"),
            "flow_ref": published.get("flow"), "batch_ref": published.get("batch")}.items()
            if value is not None}
        toolbox.stage_data.update({
            "scope": publication["scope"],
            "nice": {**nice_report, "distribution": distribution},
            "operator_catalog": self._operator_catalog(),
            "round_best": publication.get("round_best_before"),
            "training_exposure": publication.get("last_exposure"),
            "skill_report": publication.get("policy_last_report"),
            "input_refs": input_refs,
        })
        search_inner = self.role_client_factory(self.current_model_ref, live.tools_by_role())
        if not self.test_profile and getattr(search_inner, "synthetic", False):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server role client is a synthetic test double")
        replay_root = flow_root / "role-replay"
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
            model_family=_site_value(self.site, "model_family"),
            model_profile=_site_value(self.site, "model_profile"),
            guided_forms=self._guided_forms_argument())
        search_team.runtime._client = search_client
        search_client.inner.tool_budget = tool_budget
        search_client.inner.token_account = search_account
        if self._form_guided_enabled() and not self.test_profile:
            search_team.runtime.require_guided_wire_budget()
        toolbox.runtime = search_team.runtime
        execution_team = SimpleNamespace(runtime=_TaskStateRecorder())
        lexec_session = SimpleNamespace(
            steps=list(publication.get("lexec_steps") or []),
            decisions=list(publication.get("lexec_decisions") or []),
            observations=list(publication.get("lexec_observations") or []))
        validator = SimpleNamespace(
            last_report=publication.get("dev_report"),
            last_exposure=publication.get("last_exposure"),
            last_nice=nice_report, calls=[object()], last_error=None)
        prepared = SimpleNamespace(
            program=program, workflow=SimpleNamespace(batch=batch), status="feasible")
        score = nice_report.get("batch_surrogate")
        candidate = SimpleNamespace(
            score=None if score is None else float(score),
            request=SimpleNamespace(program=program, batch=batch),
            validation=SimpleNamespace(status="valid"))
        result = SimpleNamespace(status="validated", best=candidate)
        self._attach_form_stage_data(
            toolbox,
            records=[r for r in self.records if r.data_id not in excluded_ids],
            model_ref=self.current_model_ref, round_index=round_index,
            scope=publication["scope"], roles=("lopt",))
        return self._after_nice(
            round_index=round_index, attempt=attempt, flow_root=flow_root,
            flow=flow, prepared=prepared, validator=validator,
            nice_report=nice_report, distribution=distribution,
            nice_published=published, scope=publication["scope"], toolbox=toolbox,
            search_team=search_team, execution_team=execution_team,
            lexec_session=lexec_session, result=result, live=live)

    def _index_selection(self, round_index, attempt, flow):
        from self_curate.analysis.revision_feedback import selection_signatures
        self._turnover_index[(round_index,attempt)] = selection_signatures(flow["nodes"])

    def _prior_selections(self, round_index, attempt):
        prior = {}
        for row in self._attempt_records():
            i = row["attempt"]
            if row["round"] != round_index or i >= attempt:
                continue
            if row.get("valid") and row.get("candidate"):
                prior[i] = dict(order=row["candidate"]["batch"]["training_order"], program=row["program"],
                                nodes=self._turnover_index[(round_index,i)])
            elif row.get("feasibility_receipt"):
                receipt = row["feasibility_receipt"]
                rejected = self._failed_selections.get((round_index,i,receipt["sha256"]),{})
                if rejected.get("_complete_selection"):
                    prior[i] = rejected["_complete_selection"]
        return prior

    def _execution_history(self, round_index, attempt):
        if attempt <= 1 or not self.bundle.get("trace_enabled", True):
            return []
        from self_curate.analysis.revision_feedback import execution_issue
        issues = []
        for row in self._attempt_records():
            i = row["attempt"]
            if row["round"] != round_index or i >= attempt:
                continue
            receipt = row.get("feasibility_receipt")
            if receipt:
                key = (round_index,i,receipt["sha256"])
                if key not in self._failed_selections:
                    path = Path(receipt["path"])
                    if sha(path) != receipt["sha256"]:
                        raise ValueError("Execution history receipt changed")
                    rejected = read(path)
                    if (rejected["program"] != row["program"] or row.get("valid")
                            or rejected["selection_status"] != "infeasible"):
                        raise ValueError("Execution history rejected program mismatch")
                    self._failed_selections[key] = execution_issue(rejected,i)
                    self._failed_selections[key]["rejected_nodes_hash"] = digest(row["program"]["nodes"])
                    if rejected.get("complete_selection"):
                        self._failed_selections[key]["_complete_selection"] = rejected["complete_selection"]
                issues.append({k:v for k,v in self._failed_selections[key].items() if not k.startswith("_")})
            prior = self._diagnoses.get((round_index,i))
            if prior and prior["bypassed"]:
                issues.append(dict(attempt=i,reason="LENGTH_BYPASSED",affected=[
                    [n["id"],n["op"],n["params"]] for n in row["program"]["nodes"]
                    if n["id"] in prior["bypassed"]]))
        return sorted(issues,key=lambda x:x["attempt"])

    def inner_factory(self, *, program, context, round_index, attempt, excluded_ids, quota):
        if self.bundle.get("protocol") == "skill_conditioned_v1":
            from self_curate.search.skill_direction import skill_branches
            skill_branches(program, self.policy.current_skills)
        def record_history(**kwargs):
            recorder = getattr(self.policy, "_record_history", None)
            if recorder is not None:
                recorder(**kwargs)

        ctx = self._inner_context(context, round_index=round_index,
                                  excluded_ids=excluded_ids)
        flow_root = self.output / "evidence" / f"round-{round_index:02d}" / f"attempt-{attempt:02d}"
        checkpoint_path = self._nice_publication_path(flow_root)
        operation_path = self._nice_operation_path(flow_root)
        dual = self.bundle.get("profile") == "framework_lora_dual4090"
        resume_batch = os.environ.get("DUAL4090_RESUME_LEVAL_BATCH") if dual else None
        if (dual and self.resume and (round_index, attempt) == (1, 1)
                and operation_path.is_file() and not checkpoint_path.exists()
                and (os.environ.get("DUAL4090_RETRY_SHORT_OPERATION")
                     or flow_root.with_name(flow_root.name + "-quota-retry").is_dir())):
            flow_root = _dual_retry_root(flow_root, self.output,
                                         self.current_model_ref.model_hash, program, quota)
            checkpoint_path = self._nice_publication_path(flow_root)
            operation_path = self._nice_operation_path(flow_root)
        if resume_batch and (round_index, attempt) == (1, 1):
            if (not dual or not self.resume or self.protocol.inner_mode != "nice"
                    or not checkpoint_path.is_file()
                    or read(operation_path).get("batch_id") != resume_batch):
                raise ValueError("Leval-only resume requires the requested published NICE batch")
        if self.protocol.inner_mode == "nice" and self.resume and checkpoint_path.is_file():
            return self._recover_inner_after_nice(
                flow_root=flow_root, checkpoint_path=checkpoint_path,
                operation_path=operation_path, ctx=ctx, round_index=round_index,
                attempt=attempt, excluded_ids=excluded_ids, quota=quota)
        preflight_stop = None
        pinned_flow = None
        if self.resume and operation_path.is_file() and not checkpoint_path.is_file():
            preflight_stop = self._legacy_preflight_stop(operation_path, round_index, attempt)
            if not preflight_stop:
                raise ValueError(
                    "NICE scoring operation is incomplete or uncertain; refusing silent recomputation: "
                    + str(operation_path))
        # A legacy/record-only refresh view may preserve values while losing its
        # SignalContext tuple. Recover typed specs before new selection only;
        # never change the context of an already published NICE operation above.
        recovered_context = _restore_record_signal_registry(ctx)
        if recovered_context is not ctx:
            print(f"[selection-context] restored {len(recovered_context.signals)} "
                  "SignalSpecs from frozen records; no scoring", flush=True)
            ctx = recovered_context
        if preflight_stop:
            op = preflight_stop["operation"]
            pinned_flow = load_flow(flow_root / "flow")
            ctx = self._pinned_preflight_context(ctx, program, op, pinned_flow, round_index, attempt)
            print("[NICE] verified saved flow and context; checking exact batch replay", flush=True)
        for node in program.nodes:
            if node.op in ("NLLSelect", "EntropySelect"):
                ctx.signal_context(node.params["scope"], node.params["skill"],
                                   node.params["reference_group"])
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
        tokenizer = _account_tokenizer(self.site)
        template_kwargs = _account_template_kwargs(self.site)

        def token_account(name):
            return TokenAccount(
                limit=self.context_policy.limit,
                output_reserve=self.context_policy.output_reserve,
                margin_tokens=self.context_policy.margin_tokens,
                counter=self.token_counter, tokenizer=tokenizer,
                chat_template_kwargs=template_kwargs,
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
        node_cache = {}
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
                trace_enabled=bool(self.bundle.get("trace_enabled", True)),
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
            model_family=_site_value(self.site, "model_family"),
            model_profile=_site_value(self.site, "model_profile"),
            guided_forms=self._guided_forms_argument(),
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
            token_target=ctx.budget.token_target,
            trace_enabled=bool(self.bundle.get("trace_enabled", True)),
        )
        lexec_session.execution_history = self._execution_history(round_index, attempt)
        prepared = prepare_selection(
            program, ctx, self.objective, backend=self.execution_backend,
            attempt_id=f"v3-r{round_index}-a{attempt}",
            invocation_id=f"v3-r{round_index}-a{attempt}-select",
            step_callback=lexec_session,
        )
        if prepared.selection is not None and prepared.selection.traces:
            length_audit = json.loads(prepared.selection.traces[-1].details_json).get("length_policy")
            if length_audit and length_audit.get("skipped"):
                print("[selection] length filter skipped; "
                      f"feasible={length_audit.get('restored_feasibility', False)} "
                      f"length_pass={length_audit['length_pass_count']} "
                      f"candidates={length_audit['input_count']}", flush=True)
        if prepared.status != "feasible" or prepared.workflow is None:
            from uuid import uuid4
            failure_path = flow_root / ("selection-failure-" + uuid4().hex[:12] + ".json")
            error = prepared.error
            write(failure_path, {"status": prepared.status, "error": error,
                                 "program": program.to_dict(), "context_hash": ctx.context_hash,
                                 "selection_status": getattr(prepared.selection, "status", None),
                                 "selection_reason": getattr(prepared.selection, "reason", None),
                                 "cost_ledger": prepared.ledger.to_dict(),
                                 "selection": (prepared.selection.to_dict()
                                               if prepared.selection is not None else None)})
            if (prepared.selection is not None and prepared.selection.status == "infeasible"
                    and self.bundle.get("protocol") == "skill_conditioned_v1"):
                # An infeasible attempt consumes the existing inner-attempt budget.
                # It has no candidate, NICE score, gradient, or training exposure.
                fixed = _FixedResult(SimpleNamespace(status="infeasible", best=None))
                fixed.lexec_path = str(failure_path)
                fixed.feasibility_receipt = {"path": str(failure_path), "sha256": sha(failure_path)}
                if attempt < self.protocol.max_inner_attempts:
                    fixed.next_program = self.policy.repair_feasibility(
                        model_ref=self.current_model_ref, round_index=round_index,
                        attempt=attempt, program=program, context=ctx,
                        selection=prepared.selection, output=flow_root,
                        execution_history=lexec_session.execution_history)
                return fixed
            # The full error includes every completed trace and thousands of IDs.
            # Keep those in the receipt rather than interpolating them in exceptions.
            messages = []
            current = error
            for _ in range(6):
                if not isinstance(current, dict):
                    break
                if current.get("message"):
                    messages.append(str(current["message"])[:350])
                details = current.get("details")
                current = (details.get("error") if isinstance(details, dict) else None)
            summary = " -> ".join(messages) or str(prepared.status)
            raise RuntimeError("V3 selection failed: " + summary
                               + "; full_error=" + str(failure_path))
        if (dual or self.bundle.get("protocol") == "skill_conditioned_v1"):
            self._check_round_batch(prepared.workflow.batch, quota, excluded_ids)
        if (attempt > 1 and self.bundle.get("protocol") == "skill_conditioned_v1"
                and pinned_flow is None and self.ablation_variant not in ("v0", "v1")):
            from self_curate.analysis.revision_feedback import selection_signatures
            diagnostics = lexec_session.review_turnover(
                prepared.workflow.batch.training_order, prepared.selection.traces, program.to_dict(),
                self._prior_selections(round_index,attempt))
            if diagnostics is not None:
                reason = diagnostics["violations"][0]
                path = flow_root / "turnover-rejection.json"
                print(f"[Lexec] {reason} {diagnostics['turnover']}", flush=True)
                record = {"selection_status": "infeasible", "selection_reason": reason,
                          "program": program.to_dict(), "context_hash": ctx.context_hash,
                          "complete_selection": {"order":list(prepared.workflow.batch.training_order),
                              "program":program.to_dict(), "nodes":selection_signatures(prepared.selection.traces)},
                          "training_order_hash": digest(list(prepared.workflow.batch.training_order)),
                          "diagnostics": diagnostics, "cost_ledger": prepared.ledger.to_dict()}
                if path.exists():
                    if read(path) != record:
                        raise ValueError("Duplicate-order receipt changed")
                else:
                    write(path, record)
                fixed = _FixedResult(SimpleNamespace(status="infeasible", best=None))
                fixed.lexec_path = str(path)
                fixed.feasibility_receipt = {"path": str(path), "sha256": sha(path)}
                if attempt < self.protocol.max_inner_attempts:
                    fixed.next_program = self.policy.repair_feasibility(
                        model_ref=self.current_model_ref, round_index=round_index,
                        attempt=attempt, program=program, context=ctx,
                        selection=SimpleNamespace(reason=reason, diagnostics_json=json.dumps(diagnostics),
                                                  traces=prepared.selection.traces), output=flow_root,
                        execution_history=lexec_session.execution_history)
                return fixed
        request = ValidationRequest(
            f"v3-r{round_index}-a{attempt}", self.current_model_ref, prepared.program,
            prepared.workflow.batch, self.objective, ctx.context_hash,
            "predicted_gain", ArtifactRef("site://exp002-v3/valuation", digest({"valuation": "site"})),
            self.execution_backend,
        )
        if pinned_flow is not None:
            flow = pinned_flow
            if (prepared.workflow.batch.batch_id != preflight_stop["operation"]["batch_id"]
                    or digest(prepared.workflow.batch.to_dict()) != digest(flow["final_batch"])):
                raise ValueError("NICE preflight replay changed the pinned batch or training order")
            for trace, node in zip(prepared.selection.traces, flow["nodes"], strict=True):
                if (trace.node_id != node["node_id"] or trace.operator != node["operator"]
                        or [name for name, _ in trace.inputs] != node["parents"]
                        or list(trace.output_ids) != node["output_ids"]
                        or digest(trace.details.get("params") or {}) != node["params_hash"]):
                    raise ValueError(f"NICE replay differs at node {trace.node_id}")
        else:
            flow = build_flow(
                prepared, run_id=f"v3-r{round_index}-a{attempt}", branch="v3", outer_round=round_index,
                inner_attempt=attempt, base_model=self.initial_hash,
                reference_model=self.current_model_ref.model_hash,
                budget_policy=ctx.budget.to_dict(), quality_policy=self.quality.to_dict(),
                node_cache=node_cache,
            )
            verify_flow(flow, view=ctx.view, batch=prepared.workflow.batch)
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
            trace_enabled=bool(self.bundle.get("trace_enabled", True)),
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
                cached = CachedDevValidator(dev_validator)
                previous = self.policy.last_report
                if (not self.test_profile and self.bundle.get("dev_evaluator_module") == "builtin_if"
                        and previous and previous.get("benchmark") == "if_selection_dev"
                        and previous.get("model_hash") == self.current_model_ref.model_hash):
                    report = _checked_dev_report(previous, self.current_model_ref.model_hash)
                    tasks = getattr(self.dev_evaluator, "tasks", ())
                    if (tasks and report.get("dev_inputs_hash") == digest(tasks)
                            and [t["id"] for t in tasks] == [t["task_id"] for t in report["tasks"]]):
                        dev_validator.last_report = report
                        cached.result = SimpleNamespace(
                            usage=ResourceUsage(cache_hits=len(tasks)),
                            backend=dev_validator.backend)
                        print(f"[dev] verified accepted-model report, reusing {len(tasks)} tasks", flush=True)
                if cached.result is None and self.resume:
                    # A new process resuming the same round must reuse the exact
                    # frozen ability report already registered for this accepted
                    # model/round instead of re-running development evaluation
                    # for the remaining inner attempts.
                    saved = self._saved_inner_dev_report(
                        self.current_model_ref.model_hash, round_index)
                    if saved is not None:
                        dev_validator.last_report = saved
                        cached.result = SimpleNamespace(
                            usage=ResourceUsage(cache_hits=len(saved.get("tasks") or [])),
                            backend=dev_validator.backend)
                        print(f"[dev] verified saved inner-round report, reusing "
                              f"{len(saved.get('tasks') or [])} tasks", flush=True)
                self._dev_cache[cache_key] = cached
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
            model_family=_site_value(self.site, "model_family"),
            model_profile=_site_value(self.site, "model_profile"),
            guided_forms=self._guided_forms_argument(),
        )
        search_team.runtime._client = search_client
        search_client.inner.tool_budget = tool_budget
        search_client.inner.token_account = search_account
        if self._form_guided_enabled() and not self.test_profile:
            search_team.runtime.require_guided_wire_budget()
        toolbox.runtime = search_team.runtime
        operation = None
        if (self.protocol.inner_mode == "nice"
                and self.current_model_ref.parameterization == "lora"
                and not checkpoint_path.is_file()):
            # Fail closed before any inner rollout/training when the accepted
            # model has no verified readonly scoring Adam asset for NICE.
            gate = self._ensure_scoring_asset_for_ref(
                self.current_model_ref, round_index=int(round_index))
            self._scoring_asset_gates[int(round_index)] = {
                "status": "verified", **{
                    k: v for k, v in gate.items()
                    if k in ("source", "prepared", "reused", "asset_path",
                             "model_hash", "adapter_hash")}}
            self._write_scoring_asset_gate(int(round_index))
        search = InnerSearch(search_team, prepared, request, self.edit_policy,
                             search_id=f"v3-r{round_index}-a{attempt}", use_model=False)
        if self.protocol.inner_mode == "nice":
            operation = self._write_nice_operation(
                flow_root=flow_root, round_index=round_index, attempt=attempt,
                flow=flow, prepared=prepared, ctx=ctx, preflight_stop=preflight_stop)
        search.step(validator)
        if not validator.calls:
            validator.evaluate(request)
        if isinstance(validator, NiceValidationProvider) and validator.last_error is not None:
            raise RuntimeError(f"NICE validation failed at round {round_index}, "
                               f"attempt {attempt}: {validator.last_error}")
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
        nice_report = None
        distribution = None
        dev_ref = None
        scope = {"run": str(self.output), "round": round_index,
                 "attempt": attempt, "batch_id": prepared.workflow.batch.batch_id,
                 "model_hash": self.current_model_ref.model_hash}
        if self.protocol.inner_mode == "nice":
            nice_report = getattr(validator, "last_nice", None)
            if nice_report is not None:
                from self_curate.analysis.evidence import nice_distribution
                distribution = nice_distribution(nice_report, skills=self.skills)
                scope = {"run": str(self.output), "round": round_index,
                         "attempt": attempt, "batch_id": prepared.workflow.batch.batch_id,
                         "model_hash": self.current_model_ref.model_hash}
                flow_ref = (self.artifacts.register(
                    kind="flow", value=flow, scope=scope,
                    roles=("lexec", "leval", "lopt"))
                    if self.bundle.get("trace_enabled", True) else None)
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
                    "input_refs": {key: value for key, value in {
                        "nice_ref": nice_ref, "report_ref": dev_ref,
                        "flow_ref": flow_ref, "batch_ref": batch_ref}.items()
                        if value is not None},
                })
                nice_published = {"flow": flow_ref, "batch": batch_ref,
                                  "nice": nice_ref, "distribution": dist_ref}
                write(flow_root / "nice-analysis.json", nice_report)
                write(flow_root / "nice-distribution.json", distribution)
                self._write_nice_publication(
                    flow_root=flow_root, round_index=round_index, attempt=attempt,
                    flow=flow, prepared=prepared, ctx=ctx, validator=validator,
                    nice_report=nice_report, distribution=distribution,
                    nice_published=nice_published, dev_ref=dev_ref, scope=scope,
                    toolbox=toolbox, lexec_session=lexec_session, operation=operation)
                if self._fault_trigger("SELF_CURATE_FAULT_NICE_AFTER_PUBLISH", round_index, attempt):
                    raise RuntimeError("injected interruption after NICE publication before Leval/Lopt")
        self._attach_form_stage_data(
            toolbox,
            records=[r for r in self.records if r.data_id not in excluded_ids],
            model_ref=self.current_model_ref, round_index=round_index,
            scope=scope, roles=("lopt",))
        return self._after_nice(
            round_index=round_index, attempt=attempt, flow_root=flow_root,
            flow=flow, prepared=prepared, validator=validator,
            nice_report=nice_report, distribution=distribution,
            nice_published=nice_published, scope=scope, toolbox=toolbox,
            search_team=search_team, execution_team=execution_team,
            lexec_session=lexec_session, result=result, live=live,
        )

    @staticmethod
    def _bounded_lopt_revision(runner):
        from self_curate.analysis.lopt_evidence import LoptRevisionBlocked
        try:
            return runner.propose()
        except LoptRevisionBlocked as exc:
            # Only explicit model-correction exhaustion ends search safely.
            # Resource, identity, evidence and audit failures still propagate.
            if exc.reason == "Lopt bounded correction exhausted; refusing to reset its budget through an outer retry":
                return None
            raise

    def _after_nice(self, *, round_index, attempt, flow_root, flow, prepared,
                    validator, nice_report, distribution, nice_published,
                    scope, toolbox, search_team, execution_team,
                    lexec_session, result, live):
        def record_history(**kwargs):
            recorder = getattr(self.policy, "_record_history", None)
            if recorder is not None:
                recorder(**kwargs)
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
        restart_leval = (self.bundle.get("profile") == "framework_lora_dual4090"
                         and self.resume and (round_index, attempt) == (1, 1)
                         and os.environ.get("DUAL4090_RESUME_LEVAL_BATCH")
                         == prepared.workflow.batch.batch_id)
        if restart_leval:
            from shutil import copyfile
            live.refresh_feedback_reads = True
            for name in ("leval-session.json", "leval-report.json", "tool-calls.json",
                         "role-states.json", "tool-budget.json"):
                original = flow_root / name
                backup = flow_root / ("before-skill-feedback-" + name)
                if original.is_file() and not backup.exists():
                    copyfile(original, backup)
        session_file = "leval-skill-session.json" if restart_leval else "leval-session.json"
        leval_session = LevalSession(
            search_team.runtime, live,
            max_steps=int(self.bundle.get("leval_max_steps", 10)),
            max_tool_calls=leval_tool_limit,
            timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)),
            history_refs=history_refs, state_path=flow_root / session_file,
            allow_trace=bool(self.bundle.get("trace_enabled", True)),
            legacy_text_observations=(
                self.bundle.get("wire_protocol") == "legacy_text_observations_v1"
                or self.bundle.get("protocol") != "skill_conditioned_v1"))
        leval_session.inner_mode = self.protocol.inner_mode
        leval_session.ablation_variant = self.bundle.get("ablation_variant")
        observer = current_observer()
        leval_ctx = (observer.stage("Leval 证据审查")
                     if observer is not None else nullcontext())
        measured = None
        revision_memory = []
        with leval_ctx:
            feedback, audit = {}, None
            if nice_report and nice_report.get("comparable") is True:
                from self_curate.analysis.evidence import skill_feedback
                feedback, audit = skill_feedback(
                    nice_report, flow, trace=leval_session.allow_trace,
                    decisions=lexec_session.decisions, include_internal_audit=True)
                if self.bundle.get("protocol") == "skill_conditioned_v1":
                    toolbox.stage_data.update({
                        "findings": list(feedback.get("findings") or []),
                        "finding_catalog_required": True,
                        "scope_hash": feedback.get("scope_hash")})
                    if audit:
                        write(flow_root / "leval-skill-paths.json", audit)
                if feedback and self.bundle.get("protocol") == "skill_conditioned_v1":
                    from self_curate.analysis.revision_feedback import measurement, compare, branch_map
                    measured = measurement(nice_report, feedback, self.current_model_ref.model_hash,
                                           round_index, attempt, prepared.program, leval_session.allow_trace)
                    branches = branch_map(prepared.program, measured["skills"])
                    if leval_session.allow_trace:
                        from collections import Counter
                        counts = Counter(m["branch"] for m in flow["final_batch"]["members"])
                        measured["order"] = list(flow["final_order"])
                        measured["selected"] = {s: counts[end] for s, (end, _, _) in branches.items()}
                    if attempt > 1:
                        prior = [record for record in self._attempt_records()
                                 if record["round"] == round_index and record["attempt"] == attempt - 1]
                        if len(prior) != 1:
                            raise ValueError("Expected exactly one previous attempt in this round")
                        link = prior[0].get("revision_link")
                        if link and (link["measurement"]["program"] != prior[0]["program_hash"]
                                     or link["measurement"]["batch"] != prior[0]["candidate"]["batch_id"]):
                            raise ValueError("Previous revision differs from the committed attempt")
                        if link:
                            anchor = Path(prior[0]["leval_path"])
                            if read(anchor.with_name("revision-link.json")) != link:
                                raise ValueError("Revision record differs from the saved link")
                            from self_curate.analysis.evidence import validate_report
                            previous_report = read(anchor)
                            validate_report(previous_report, flow_id=prior[0]["flow_id"])
                            if previous_report["report_hash"] != link["report_hash"]:
                                raise ValueError("Revision cites a different Leval report")
                        comparison = compare(link, measured, nice_report, prepared.program, leval_session.allow_trace)
                        feedback["revision_comparison"] = comparison
                        if comparison.get("status") == "observed":
                            print(f"[Leval] attempt {attempt-1}->{attempt} NICE delta={comparison['macro_delta']:+.6f} "
                                  f"changed={list(comparison['changed_branches'])} "
                                  f"turnover={comparison.get('sample_turnover', 'unavailable')}", flush=True)
                    from self_curate.analysis.revision_feedback import revision_history
                    revision_memory = revision_history(
                        self._attempt_records(), round_index=round_index, current=measured,
                        trace=leval_session.allow_trace, current_program=prepared.program)
                    if leval_session.allow_trace:
                        from self_curate.analysis.revision_feedback import attach_diagnoses
                        from self_curate.analysis.evidence import route_concentrations
                        attach_diagnoses(revision_memory, self._attempt_records(), self._diagnoses,
                                         route_concentrations(feedback,flow), round_index)
                        for entry in revision_memory:
                            entry["execution_issues"] = [
                                {k:v for k,v in x.items() if k != "rejected_nodes_hash"}
                                for x in self._execution_history(round_index,attempt)
                                if x["attempt"] == entry["previous_attempt"]]
                    leval_session.revision_memory = revision_memory
                leval_session.skill_feedback = feedback
            elif self.bundle.get("protocol") == "skill_conditioned_v1":
                toolbox.stage_data.update({"findings": [], "finding_catalog_required": True})
            leval_report = leval_session.investigate()
            if self.protocol.inner_mode == "nice" and leval_report.get("insufficient_evidence"):
                from self_curate.analysis.evidence import score_only_report
                self._validate_nice_report(nice_report, prepared.workflow.batch)
                leval_report = score_only_report(leval_report, nice_report)
                # Preserve deterministic evidence even when the role cannot cite a path.
                print("[Leval] feedback_only: verified NICE batch score; evidence incomplete", flush=True)
            if feedback:
                from self_curate.analysis.evidence import (
                    _report_hash, validate_report, validate_skill_feedback,
                )
                if audit:
                    write(flow_root / "leval-skill-paths.json", audit)
                validate_skill_feedback(feedback, flow=flow, nice=nice_report)
                leval_report = dict(leval_report, skill_feedback=feedback,
                                    scope_hash=feedback["scope_hash"])
                leval_report["report_hash"] = _report_hash(leval_report)
                validate_report(leval_report, flow_id=flow["flow_id"])
                for row in feedback["skills_low_to_high"]:
                    print(f"[Leval] {row['skill']} NICE={row['mean']:.6f} "
                          f"n={row['n']} {row['vs_macro']} macro "
                          f"low25={row.get('low_mean')} routes={row.get('top_routes', [])}", flush=True)
        self._index_selection(round_index,attempt,flow)
        if measured and leval_session.allow_trace:
            from self_curate.analysis.revision_feedback import diagnostic_snapshot
            self._diagnoses[(round_index,attempt)] = diagnostic_snapshot(leval_report, flow)
        toolbox.stage_data["evidence_report"] = leval_report
        evidence_report_ref = None
        if self.artifacts is not None:
            evidence_report_ref = self.artifacts.register(
                kind="evidence_report", value=leval_report, scope=scope, roles=("lopt", "leval"))
            toolbox.stage_data["evidence_report_ref"] = evidence_report_ref
        if self.protocol.inner_mode == "nice" and nice_published:
            score = nice_report.get("batch_surrogate")
            previous = self.round_best.get(round_index)
            if score is not None and (previous is None or
                    (float(score), tuple(prepared.workflow.batch.training_order)) >
                    (float(previous["batch_surrogate"]), tuple(previous["training_order"]))):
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
                if self.artifacts is not None and self.bundle.get("trace_enabled", True):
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
        fault_after_leval = os.environ.get("SELF_CURATE_FAULT_AFTER_LEVAL")
        if fault_after_leval and fault_after_leval in (
                str(round_index), f"{round_index}:{attempt}"):
            raise RuntimeError("injected interruption after Leval before Lopt")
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
        lopt_ctx = (observer.stage("Lopt 内层修订")
                    if observer is not None else nullcontext())
        with lopt_ctx:
            revision = self._bounded_lopt_revision(LoptEvidenceRunner(
                search_team.runtime, parent_program=prepared.program, report=leval_report,
                flow=flow, skills=self.skills, edit_policy=self.edit_policy,
                round_index=round_index, inner_attempt=attempt,
                main_skills=getattr(self.policy, "current_skills", ()) or (),
                require_skill_branches=self.bundle.get("protocol") == "skill_conditioned_v1",
                quota=self.protocol.round_budgets[round_index - 1],
                validation_metric="nice_batch" if self.protocol.inner_mode == "nice" else "selection_dev",
                max_attempts=self.edit_policy.max_model_attempts,
                timeout_seconds=float(self.bundle.get("role_timeout_seconds", 30)),
                artifact_refs={**toolbox.stage_data.get("input_refs", {}),
                               "report_ref": evidence_report_ref},
                trace_enabled=bool(self.bundle.get("trace_enabled", True)),
                history_refs=[self.stage_history.ref(role="lopt", round=round_index)],
                history_entries=(self.stage_history.read(
                    role="lopt", round=round_index)["rows"]),
                guided_forms=self._guided_forms_argument(), domain=self.domain,
                capabilities=getattr(self.policy, "form_capabilities", {}) or {},
                reference_groups={}, scope_run=str(self.output),
                round_best=self.round_best.get(round_index),
                revision_history=revision_memory,
            ))
        if revision is None:
            fixed = _FixedResult(result)
            fixed.flow_path = str(flow_root / "flow")
            fixed.flow_id = flow["flow_id"]
            fixed.lexec_path = str(flow_root / "lexec-diagnostic.json")
            fixed.leval_path = str(flow_root / "leval-report.json")
            fixed.next_program = None
            fixed.search_stop = {"reason": "lopt_model_correction_exhausted",
                                 "parent_hash": prepared.program.recipe_hash,
                                 "report_hash": leval_report["report_hash"],
                                 "round": round_index, "attempt": attempt}
            write(flow_root / "revision-search-stop.json", fixed.search_stop)
            fixed.search_stop_receipt = {
                "path": str(flow_root / "revision-search-stop.json"),
                "sha256": sha(flow_root / "revision-search-stop.json")}
            return fixed
        next_program = revision["program"]
        revision_result = revision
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
        fixed.revision_result = revision_result
        if measured:
            from self_curate.analysis.revision_feedback import changed_branches
            link = dict(measurement=measured, next=next_program.recipe_hash,
                        next_id=next_program.program_id, report_hash=leval_report["report_hash"],
                        changes=changed_branches(prepared.program, next_program, measured["skills"]),
                        hypothesis=revision["hypothesis"], expected_flow_change=revision["expected_flow_change"],
                        change_summary=revision.get("change_summary"),
                        change_intent=revision.get("change_intent"),
                        changed_branches=revision.get("changed_branches"),
                        no_change=bool(revision.get("no_change")),
                        citations=revision["citations"]["observation_ids"])
            fixed.revision_link = dict(link, hash=digest(link))
            write(flow_root / "revision-link.json", fixed.revision_link)
        return fixed

    def outer_train(self, *, model_ref, batch, round_index, attempt, program, **kwargs):
        trained = self.trainer(
            model_ref=model_ref, ids=tuple(batch.training_order), round_index=round_index,
            output=self.output, training_order=tuple(batch.training_order),
            batch_manifest=batch.to_dict(), resume=bool(kwargs.get("resume")),
        )
        result = _validated_outer_train_result(
            trained, batch=batch, model_ref=model_ref, round_index=round_index,
            attempt=attempt, program=program)
        if not self.test_profile and (result.get("synthetic")
                                      or result.get("model_ref", {}).get("synthetic")):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Formal server training returned a synthetic checkpoint")
        if not self.test_profile:
            ref = self._as_model_ref(result["model_ref"])
            if ref.model_hash != result["model_hash"]:
                raise ValueError("Trainer model_hash differs from parsed ModelRef")
            if ref.model_hash == self.current_model_ref.model_hash:
                raise ValueError("Trainer returned the unchanged parent ModelRef")
        registered_path = (result["model_ref"].get("adapter")
                           or result["model_ref"].get("base_path"))
        if hasattr(self.store, "register") and registered_path:
            self.store.register(result["model_hash"], registered_path)
            artifact_key = (result['model_ref'].get('adapter_hash')
                            if result['model_ref'].get('adapter')
                            else result['model_ref'].get('weights_hash'))
            if artifact_key:
                self.store.register(artifact_key, registered_path)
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
        import os
        source = os.environ.get("SELF_CURATE_REUSE_INITIAL_DEV")
        if source and not report_path.exists() and not self.test_profile:
            saved = _checked_dev_report(read(Path(source)), self.current_model_ref.model_hash)
            tasks = list(self.dev_evaluator.tasks)
            if (tasks and saved.get("dev_inputs_hash") == digest(tasks)
                    and [t["task_id"] for t in saved["tasks"]] == [t["id"] for t in tasks]):
                write(report_path, saved)
                print("[dev] verified M0 report reused", flush=True)
            else:
                print("[dev] M0 task identity unavailable or changed, evaluating", flush=True)
        if report_path.is_file():
            saved = read(report_path)
            _checked_dev_report(saved, self.current_model_ref.model_hash)
            if saved.get("dev_inputs_hash") and saved["dev_inputs_hash"] != digest(self.dev_evaluator.tasks):
                raise ValueError("Initial development input content changed")
            self.policy.last_report = saved
            return
        request = SimpleNamespace(
            request_hash=digest({"initial_dev": self.current_model_ref.model_hash}),
            model_ref=self.current_model_ref,
        )
        observer = current_observer()
        initial_ctx = (observer.stage("Initial dev 逐题评测")
                       if observer is not None else nullcontext())
        with initial_ctx:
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
        if not isinstance(value, dict) or not isinstance(value.get("tasks"), list) or not value["tasks"]:
            raise ValueError("Initial ability evaluator returned no task rows")
        if value.get("model_hash") not in (None, self.current_model_ref.model_hash):
            raise ValueError("Initial development report belongs to another model")
        if value.get("synthetic") is not False and not self.test_profile:
            raise ValueError("Initial ability report must explicitly deny synthetic output")
        report = build_dev_report(
            model_hash=value.get("model_hash") or self.current_model_ref.model_hash,
            benchmark=value.get("benchmark") or "ability_dev",
            tasks=value["tasks"], dev_inputs_hash=value.get("dev_inputs_hash"),
        )
        _checked_dev_report(report, self.current_model_ref.model_hash)
        self.policy.last_report = report
        write(self.output / "initial-dev-report.json", report)

    def _read_json_cached(self, path):
        return self._recovery_cache.read_json(path)

    def _sha256_cached(self, path):
        return self._recovery_cache.sha256(path)

    def _flow_cached(self, path):
        flow_file = Path(path) / "flow.json" if Path(path).is_dir() else Path(path)
        key = (str(flow_file.resolve()), self._sha256_cached(flow_file))
        cached = self._loaded_flow_cache.get(key)
        if cached is None:
            cached = load_flow(path)
            self._loaded_flow_cache[key] = cached
        return cached

    def _progress(self, **kwargs):
        heartbeat = getattr(self, "_heartbeat", None)
        if heartbeat is not None:
            heartbeat.update(**kwargs)

    def _check_run_profile(self):
        path = self.output / "run-profile.json"
        if path.is_file():
            saved = self._read_json_cached(path)
            if saved != self.run_profile:
                raise ValueError("Run profile changed across resume")
        else:
            write(path, self.run_profile)

    def _saved_refresh_views(self):
        """Reconstruct persisted mixed refresh records per outer round."""
        cached = getattr(self, "_saved_refresh_views_cache", None)
        if cached is not None:
            return cached
        root = self.output / "refresh"
        if not root.is_dir():
            return {}
        from self_curate.signals.io import read_records
        by_round = {}
        for plan_path in _refresh_plan_paths(root):
            result_dir = plan_path.parent
            checksums_path = result_dir / "checksums.json"
            if not checksums_path.is_file():
                continue
            plan = self._read_json_cached(plan_path)
            request = plan.get("request") or {}
            if not request.get("outer_round"):
                continue
            round_index = int(request["outer_round"])
            result_path = result_dir / "result.json"
            if not result_path.is_file():
                raise ValueError("Saved refresh output has no result")
            if self._read_json_cached(result_path).get("status") != "completed":
                raise ValueError("Saved refresh output is not completed")
            checksums = self._read_json_cached(checksums_path)
            from .resume_perf import verify_refresh_files
            mode = os.environ.get("SELF_CURATE_RECOVERY_AUDIT", "full")
            self._progress(detail="refresh publication: " + str(result_dir))
            audit = verify_refresh_files(result_dir, checksums,
                                         sha256=self._sha256_cached, mode=mode)
            print("[resume] refresh reuse " + json.dumps(audit, sort_keys=True), flush=True)
            self._progress(detail="refresh verified=" + str(audit['verified_files'])
                           + " archive_deferred=" + str(audit['deferred_archive_files']))
            records_path = result_dir / "records.jsonl"
            records_key = (str(records_path.resolve()), self._sha256_cached(records_path))
            records = self._loaded_records_cache.get(records_key)
            if records is None:
                records = tuple(read_records(records_path))
                self._loaded_records_cache[records_key] = records
            # A retry after an interruption following refresh publication can
            # leave an older completed refresh output for the same round.  The
            # runtime always uses the most recently completed refresh when it
            # retries that round; keep the same deterministic choice here while
            # checksum-validating every published output for tamper detection.
            published_ns = result_path.stat().st_mtime_ns
            candidate = (published_ns, str(plan_path), records, request)
            relative = plan_path.relative_to(root)
            lane = relative.parts[0] if relative.parts[0].startswith("shard-") else "unsharded"
            key = (round_index, lane)
            previous = by_round.get(key)
            if previous is None or candidate[:2] >= previous[:2]:
                by_round[key] = candidate
        from self_curate.contracts.parsing import signal_spec
        from self_curate.operators import SignalContext
        result, bound_requests, contexts = {}, {}, {}
        for (round_index, lane), candidate in sorted(by_round.items()):
            request = candidate[3]
            bound = {k: request.get(k) for k in
                     ("model_ref", "specs", "computation_hash", "focus", "history_hash",
                      "branch_id", "backend", "known_skills")}
            if round_index in bound_requests and bound_requests[round_index] != bound:
                raise ValueError("Saved refresh shards have inconsistent signal identities")
            bound_requests[round_index] = bound
            result.setdefault(round_index, []).append(candidate[2])
            contexts[round_index] = tuple(SignalContext(signal_spec(spec))
                                           for spec in request.get("specs") or ())
        self._saved_refresh_signal_contexts = contexts
        if result:
            self._saved_refresh_views_cache = result
        return result

    def _saved_refresh_view(self, round_index, refresh_rounds, *, pinned=None):
        from self_curate.data import MetricView
        cache = getattr(self, "_saved_refresh_view_cache", None)
        if cache is not None and round_index in cache:
            return cache[round_index]
        by_id = {record.data_id: record for record in self.records}
        if round_index > 1 and pinned is None:
            root = self.output / "evidence" / f"round-{round_index:02d}"
            for path in sorted(root.glob("attempt-*/nice-operation.json")):
                op = self._read_json_cached(path)
                if (op.get("round") != round_index
                        or op.get("operation_hash") != digest({k:v for k,v in op.items()
                            if k not in ("operation_hash", "status", "publication_hash")})
                        or op.get("flow_sha256") != self._sha256_cached(path.parent / "flow" / "flow.json")):
                    raise ValueError("Saved refresh flow binding changed")
                pinned = self._flow_cached(path.parent / "flow")
                if pinned["flow_id"] != op["flow_id"]:
                    raise ValueError("Saved refresh flow ID differs from NICE journal")
                break
        # Refresh shards omit previously exposed records. A cold launch can
        # have carried the initial version rather than the previous shard's
        # version for those rows. Only accept the exact historical record.
        frozen = {}
        if pinned and round_index > 1:
            gate = pinned["nodes"][0]
            excluded = {x["data_id"] for x in gate["exclusions"] if x["reason"] == "SYSTEM_EXCLUSION"}
            frozen = {x["data_id"]: x["record_hash"] for x in gate["input_records"]
                      if x["data_id"] in excluded}
        matched = {key: by_id[key] for key, value in frozen.items()
                   if key in by_id and digest(by_id[key].to_dict()) == value}
        for outer in range(1, int(round_index) + 1):
            groups = refresh_rounds.get(outer) or ()
            if not groups:
                # Shared-initialization branches consume the frozen shared S0
                # snapshot in round 1 without invoking the refresh service.
                if outer == 1 and self.bundle.get("shared_init"):
                    continue
                raise ValueError(f"Saved refresh output is missing for round {outer}")
            for records in groups:
                for record in records:
                    by_id[record.data_id] = record
                    if record.data_id in frozen:
                        if outer == round_index:
                            raise ValueError("Current refresh unexpectedly contains an excluded row")
                        if digest(record.to_dict()) == frozen[record.data_id]:
                            matched[record.data_id] = record
        if matched.keys() != frozen.keys():
            raise ValueError(f"Missing exact historical excluded records: {len(frozen)-len(matched)}")
        changed = sum(by_id[k] is not v for k,v in matched.items())
        if changed:
            print(f"[refresh] restored {changed} excluded record versions from original flow", flush=True)
        by_id.update(matched)
        view = MetricView(tuple(by_id.values()))
        if cache is None:
            cache = {}
            self._saved_refresh_view_cache = cache
        cache[round_index] = view
        return view

    def _validate_saved_evidence(self):
        state_path = self.output / "v3-state.json"
        if not state_path.exists():
            return
        state = self._read_json_cached(state_path)
        if self.bundle.get("ablation_variant") in ("v0", "v1"):
            return
        from self_curate.analysis.evidence import (
            _report_hash, evidence_scope, skill_feedback, validate_report,
            validate_skill_feedback,
        )
        refresh_rounds = self._saved_refresh_views()
        refresh_views = {}
        attempts = state.get("attempts", [])
        self._progress(done=0, total=len(attempts), detail="validate_saved_evidence")
        for index, attempt in enumerate(attempts):
            path = attempt.get("flow_path")
            if not path:
                continue
            flow = self._flow_cached(path)
            if flow.get("flow_id") != attempt.get("flow_id"):
                raise ValueError("Saved attempt flow identity changed")
            if flow.get("trace_protocol") == "framework-bidirectional-trace-v2":
                from self_curate.contracts.selection import parse_batch_manifest
                from self_curate.analysis.sample_flow import verify_flow
                flow_batch = parse_batch_manifest(flow["final_batch"])
                round_index = int(attempt.get("round") or 1)
                if round_index not in refresh_views:
                    refresh_views[round_index] = self._saved_refresh_view(
                        round_index, refresh_rounds, pinned=flow)
                verify_flow(flow, view=refresh_views[round_index], batch=flow_batch)
                candidate = attempt.get("candidate") or {}
                if candidate.get("batch") is not None and digest(
                        flow_batch.to_dict()) != digest(candidate.get("batch") or {}):
                    raise ValueError("Saved flow manifest differs from the attempt candidate manifest")
            if not attempt.get("leval_path") or not Path(attempt["leval_path"]).is_file():
                raise ValueError("Saved attempt evidence report is missing")
            report = self._read_json_cached(attempt["leval_path"])
            validate_report(report, flow_id=flow["flow_id"])
            if report.get("report_hash") != _report_hash(report):
                raise ValueError("Saved Leval report hash differs from its content")
            if not attempt.get("lexec_path") or not Path(attempt["lexec_path"]).is_file():
                raise ValueError("Saved Lexec diagnostic is missing")
            lexec_doc = self._read_json_cached(attempt["lexec_path"])
            decisions = list(lexec_doc.get("lexec_decisions") or ())
            flow_root = Path(path).resolve().parent
            nice_path = flow_root / "nice-analysis.json"
            feedback = report.get("skill_feedback")
            if nice_path.is_file():
                nice = self._read_json_cached(nice_path)
                trace = bool(self.bundle.get("trace_enabled", True))
                expected_feedback, expected_audit = skill_feedback(
                    nice, flow, trace=trace, decisions=decisions,
                    include_internal_audit=True)
                expected_scope = digest(evidence_scope(flow, nice))
                if report.get("scope_hash") not in (None, expected_scope):
                    raise ValueError("Saved Leval report scope differs from the executed flow/NICE")
                if feedback is not None:
                    validate_skill_feedback(feedback, flow=flow, nice=nice,
                                            expected_scope_hash=expected_scope)
                    saved_core = {k: v for k, v in feedback.items()
                                  if k != "revision_comparison"}
                    if saved_core != expected_feedback:
                        raise ValueError("Saved Leval skill feedback differs from deterministic recomputation")
                if feedback and trace and attempt.get("revision_link"):
                    from self_curate.analysis.revision_feedback import diagnostic_snapshot
                    self._diagnoses[(attempt["round"],attempt["attempt"])] = diagnostic_snapshot(report,flow)
                if expected_audit:
                    audit_path = flow_root / "leval-skill-paths.json"
                    if not audit_path.is_file():
                        raise ValueError("Saved internal Leval provenance audit is missing")
                    saved_audit = self._read_json_cached(audit_path)
                    if digest(saved_audit) != digest(expected_audit):
                        raise ValueError("Saved internal Leval provenance audit differs from deterministic recomputation")
                session_name = ("leval-skill-session.json"
                                if (self.bundle.get("profile") == "framework_lora_dual4090"
                                    and (attempt.get("round"), attempt.get("attempt")) == (1, 1)
                                    and (flow_root / "leval-skill-session.json").is_file())
                                else "leval-session.json")
                session_path = flow_root / session_name
                if not session_path.is_file():
                    raise ValueError("Saved Leval session checkpoint is missing")
                saved_session = self._read_json_cached(session_path)
                if saved_session.get("sha256") != digest(
                        {k: v for k, v in saved_session.items() if k != "sha256"}):
                    raise ValueError("Saved Leval session checkpoint hash changed")
                if (saved_session.get("completed_report") is not None
                        and saved_session["completed_report"].get("report_hash")
                        != report.get("report_hash") and not feedback):
                    raise ValueError("Saved Leval session report differs from leval-report.json")
            self._progress(done=index + 1, total=len(attempts),
                           detail="validate_saved_evidence")

    def _saved_inner_dev_report(self, model_hash, round_index):
        """Load a checksum-verified ability_dev artifact for this model/round."""
        tasks = getattr(self.dev_evaluator, "tasks", None)
        task_ids = [t.get("id") for t in tasks] if tasks else None
        expected_inputs = digest(list(tasks)) if tasks else None
        entries = getattr(self.artifacts, "entries", {}) or {}
        for artifact_id, entry in sorted(entries.items()):
            if entry.get("kind") != "ability_dev":
                continue
            scope = entry.get("scope") or {}
            if scope.get("model_hash") != model_hash:
                continue
            if int(scope.get("round") or 0) != int(round_index):
                continue
            try:
                report = self.artifacts.load(artifact_id)
                report = _checked_dev_report(report, model_hash)
            except Exception:
                continue
            if tasks:
                if (report.get("dev_inputs_hash") not in (None, expected_inputs)
                        or [t.get("task_id") for t in report.get("tasks") or []] != task_ids):
                    continue
            return report
        return None

    def _artifact_report(self, model_hash):
        index = self.output / "after-training-artifacts" / "assets-index.json"
        if not index.is_file():
            return None
        value = read(index)
        best = None
        for item in (value.get("artifacts") or {}).values():
            if item.get("kind") != "ability_dev":
                continue
            scope = item.get("scope") or {}
            if scope.get("model_hash") != model_hash:
                continue
            path = Path(item["path"])
            if not path.is_file():
                continue
            report = read(path)
            if report.get("model_hash") != model_hash:
                continue
            _checked_dev_report(report, model_hash)
            if best is None or int(scope.get("round") or 0) > best[0]:
                best = (int(scope.get("round") or 0), report)
        return best[1] if best else None

    def _restore_policy_report(self):
        report = self._artifact_report(self.current_model_ref.model_hash)
        if report is not None:
            self.policy.last_report = report

    def _restored_snapshot_view(self, round_index):
        from self_curate.data import MetricView
        from self_curate.contracts.parsing import signal_spec
        from self_curate.operators import SignalContext
        refresh_rounds = self._saved_refresh_views()
        if refresh_rounds:
            view = self._saved_refresh_view(round_index, refresh_rounds)
            signals = getattr(self, "_saved_refresh_signal_contexts", {}).get(int(round_index))
            if signals is None and int(round_index) == 1 and self.bundle.get("shared_init"):
                signals = self._signal_contexts()
            if not signals:
                raise ValueError("Saved refresh has no bound SignalSpec for the restored round")
            return view, signals
        records = getattr(self.refresh, "records", None)
        return (MetricView(tuple(records)) if records else None), None

    def _observability_startup(self, observer):
        config = self.config
        metadata = config.get("model_metadata") or {}
        repo = metadata.get("hf") or self.model_ref.base_model_id or config.get("model")
        revision = metadata.get("revision") or self.model_ref.revision
        model_text = (f"{repo}@{revision or '未绑定'} "
                      f"{self.model_ref.parameterization} "
                      f"hash={self.model_ref.model_hash[:12]}")
        profile = (config.get("profile") or self.bundle.get("profile")
                   or self.run_profile.get("profile")
                   or self.bundle.get("parameterization"))
        resources = config.get("resources") or {}
        hardware = config.get("hardware") or {}
        uuids = list(hardware.get("gpu_uuids") or self.bundle.get("gpu_uuids") or ())
        gpu_count = len(uuids) or resources.get("gpus") or "?"
        hardware_summary = _site_value(self.site, "hardware_summary")
        if hardware_summary:
            gpu_text = str(hardware_summary)
        else:
            gpu_name = ",".join(str(v) for v in uuids) if uuids else "未绑定"
            if hardware.get("role_gpu_uuid") or hardware.get("compute_gpu_uuid"):
                gpu_name = (f"role={hardware.get('role_gpu_uuid')} "
                            f"compute={hardware.get('compute_gpu_uuid')}")
            memory_gb = resources.get("gpu_memory_gb")
            gpu_text = f"{gpu_count}×{gpu_name}" + (f" ({memory_gb}GB)" if memory_gb else "")
        quotas = list(self.bundle.get("round_budgets") or self.protocol.round_budgets)
        total_quota = sum(int(v) for v in quotas)
        skills = tuple(self.skills)
        dev_per_skill = int(self.bundle.get("dev_per_skill")
                            or config.get("dev_per_skill")
                            or self.bundle.get("dev_count") or 0)
        if skills and dev_per_skill:
            dev_text = f"每技能{dev_per_skill}题/共{dev_per_skill * len(skills)}题"
        else:
            dev_text = f"{dev_per_skill or self.bundle.get('dev_count', 0)}题"
        rollouts = int(self.bundle.get("nice_rollouts")
                       or config.get("nice_rollouts") or 0)
        observer.startup(
            model=model_text, profile=profile, gpu=gpu_text,
            data_count=len(self.records), total_quota=total_quota,
            round_quotas=quotas, dev=dev_text,
            nice_rollouts=f"{rollouts} (M={rollouts})", output=self.output)

    def run(self):
        if current_observer() is not None:
            return self._run_impl()
        try:
            observer = RunObserver(self.output)
        except Exception:
            return self._run_impl()
        with observing(observer):
            try:
                try:
                    self._observability_startup(observer)
                except Exception:
                    pass
                result = self._run_impl()
                try:
                    observer.finish(ok=True)
                except Exception:
                    pass
                return result
            except BaseException as exc:
                try:
                    observer.finish(ok=False,
                                    message=f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
                raise
            finally:
                try:
                    observer.close()
                except Exception:
                    pass

    def _scoring_asset_supply_precheck(self):
        """Validate the frozen supply mode before any round/NICE/training starts."""
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            validate_scoring_calibration_bundle,
        )
        binding = validate_scoring_calibration_bundle(
            self.bundle, tokenizer_identity=self.model_ref.tokenizer, check_plan=True)
        if (binding is None and isinstance(self.scoring_calibration, dict)
                and self.scoring_calibration.get("enabled") is True):
            raise ValueError(
                "Runtime scoring_calibration was injected outside the frozen bundle")
        runner = _site_value(self.site, "scoring_calibration_runner")
        if binding is None:
            body = {
                "schema": "framework-scoring-asset-supply-precheck-v1",
                "enabled": False,
                "mode": "disabled_default",
                "calibration_enabled": False,
                "external_import_supported": True,
                "requires_future_model_hash": False,
                "future_assets": "manual_import_required_after_non_final_accept",
                "last_round": "no_next_calibration",
            }
        else:
            if binding.get("mode") == "unattended" and not callable(runner):
                raise ScoringAssetGateError(
                    "Unattended scoring calibration requires the executing site's managed "
                    "calibration worker runner; no parent/in-process calibration is allowed",
                    model_hash=self.current_model_ref.model_hash,
                    adapter_hash=self.current_model_ref.adapter_hash,
                    remedies=["use the formal framework_lora_dual4090/framework_lora_lab24 "
                              "profile site or switch scoring_calibration.mode to manual"])
            body = {
                "schema": "framework-scoring-asset-supply-precheck-v1",
                "enabled": True,
                "mode": binding["mode"],
                "calibration_enabled": binding["mode"] == "unattended",
                "external_import_supported": True,
                "requires_future_model_hash": False,
                "future_assets": ("generated_on_demand_at_each_non_final_accept"
                                  if binding["mode"] == "unattended"
                                  else "manual_import_at_breakpoint"),
                "last_round": "no_next_calibration",
                "binding_identity": digest(binding),
                "plan_identity": binding["plan_identity"],
                "config_sha256": binding["config_sha256"],
                "pool_sha256": binding["pool_sha256"],
                "lengths_identity": binding["lengths_identity"],
                "benchmark_excluded_ids_sha256": binding["benchmark_excluded_ids_sha256"],
                "tokenizer_identity": binding["tokenizer_identity"],
                "template_hash": binding["template_hash"],
                "cost_policy": binding["cost_policy"],
                "runner_kind": ("managed_site_worker"
                                if binding["mode"] == "unattended" and callable(runner)
                                else "manual_import_only"),
                "runner_name": (getattr(runner, "__qualname__", type(runner).__name__)
                                if binding["mode"] == "unattended" and callable(runner)
                                else None),
            }
        path = self.output / "scoring-assets" / "supply-precheck.json"
        body["identity"] = digest({k: v for k, v in body.items() if k != "identity"})
        if path.is_file():
            existing = (self._read_json_cached(path) if hasattr(self, "_read_json_cached")
                        else read(path))
            if existing != body:
                raise ValueError("Scoring asset supply precheck changed across resume/config")
        else:
            write(path, body)
        return body

    def _run_impl(self):
        from self_curate.experiments.ordinary.resume_perf import StageHeartbeat
        heartbeat = StageHeartbeat(self.output)
        self._heartbeat = heartbeat
        try:
            with heartbeat.stage("startup_profile", cache=self._recovery_cache):
                self._check_run_profile()
            if self.resume:
                with heartbeat.stage("saved_evidence", cache=self._recovery_cache):
                    self._validate_saved_evidence()
            with heartbeat.stage("scoring_precheck", cache=self._recovery_cache):
                self._scoring_asset_supply_precheck()
            runner = V3Runner(
                program=self.program, skill_catalog=self.skills,
                pool_ids=tuple(r.data_id for r in self.records), protocol=self.protocol,
                policy_provider=self.policy, refresh_service=self.refresh,
                inner_factory=self.inner_factory, outer_train=self.outer_train,
                acceptance=self.acceptance, output=self.output,
                initial_model_ref=self.initial_model_ref, initial_model_hash=self.initial_hash,
                resume=self.resume, model_sync=self._sync_current,
                variant=self.bundle.get("ablation_variant", "v3"),
                fixed_factory=self.fixed_execution,
                s0_refresh=self.s0_refresh,
                shared_init=self.shared,
                ablation_profile=self.ablation_profile,
                plan_hash=self.plan_hash,
                branch_key=self.branch_key,
                restored_refresh_view=self._restored_snapshot_view,
                snapshot_sync=self._sync_metric_snapshot,
            )
            if self.resume:
                runner._io_cache = self._recovery_cache
                with heartbeat.stage("runner_load", cache=self._recovery_cache):
                    runner._load()
                with heartbeat.stage("accepted_asset_recovery", cache=self._recovery_cache):
                    state_path = self.output / "v3-state.json"
                    if state_path.is_file():
                        saved = self._read_json_cached(state_path)
                        self._sync_current(saved["current_model"])
                    else:
                        self._sync_current(runner.current)
                    self._recover_accepted_model_assets()
        except BaseException as exc:
            heartbeat.close(error=exc)
            self._heartbeat = None
            raise
        else:
            heartbeat.close()
            self._heartbeat = None
        self._attempt_records = lambda: runner.attempts
        requested = (os.environ.get("DUAL4090_RESUME_LEVAL_BATCH")
                     if self.bundle.get("profile") == "framework_lora_dual4090" else None)
        if requested and not runner.rounds and not runner.attempts:
            policy = (self.policy.round_state.get("rounds") or {}).get("1") or {}
            if (not self.resume or not policy.get("initial_program")
                    or not (self.output / "initial-dev-report.json").is_file()
                    or not os.environ.get("DUAL4090_RETRY_SHORT_OPERATION")):
                raise ValueError("Leval-only recovery needs saved dev, policy, program and refresh reuse")
            root = self.output / "evidence" / "round-01" / "attempt-01-quota-retry"
            op = read(root / "nice-operation.json")
            if (not (root / "nice-publication.json").is_file()
                    or op.get("status") != "published" or op.get("batch_id") != requested):
                raise ValueError("Missing requested NICE publication; refusing to score again")
            print("[resume] saved dev and policy found; verifying refresh shards on CPU "
                  "before Leval", flush=True)
        dev_heartbeat = StageHeartbeat(self.output)
        self._heartbeat = dev_heartbeat
        try:
            with dev_heartbeat.stage("initial_dev_policy_reuse", cache=self._recovery_cache):
                self._initial_development()
                if self.resume:
                    self._restore_policy_report()
        except BaseException as exc:
            dev_heartbeat.close(error=exc)
            self._heartbeat = None
            raise
        else:
            dev_heartbeat.close()
            self._heartbeat = None
        if self.resume and runner.blocked is not None:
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

    def _sync_metric_snapshot(self, snapshot):
        """Keep the runtime's visible snapshot equal to the runner's bound snapshot."""
        from self_curate.signals.metric_snapshot import MetricSnapshot
        if not isinstance(snapshot, MetricSnapshot):
            raise ValueError("Runner snapshot sync requires a MetricSnapshot")
        self.metric_snapshot = snapshot

    def _adapter_record_for(self, trained, ref):
        from self_curate.training.artifacts import checkpoint_fingerprint
        nested = (trained.get("model_ref")
                  if isinstance(trained, dict) and isinstance(trained.get("model_ref"), dict)
                  else {})
        adapter = None
        if isinstance(trained, dict):
            adapter = (trained.get("adapter") or nested.get("adapter")
                       or (trained.get("base_path") if trained.get("parameterization") == "lora"
                           else None))
        if ref.parameterization != "lora":
            base_path = None
            if isinstance(trained, dict):
                base_path = trained.get("base_path") or nested.get("base_path")
            return {
                "identity": ref.model_hash, "model_hash": ref.model_hash,
                "base_identity": ref.weights_hash,
                "base_path": base_path,
                "adapter": None, "adapter_hash": None,
                "adapter_fingerprint": None,
                "parameterization": ref.parameterization,
                "model_ref": ref.to_dict(),
            }
        candidates = []
        if adapter:
            candidates.append(Path(adapter))
        candidates.extend(sorted((self.output.glob("round-*/adapter")), reverse=True))
        for path in candidates:
            if path.is_dir():
                fp = checkpoint_fingerprint(path)[0]
                if fp == ref.adapter_hash:
                    adapter = str(path.resolve())
                    break
        if not adapter or not Path(adapter).is_dir():
            raise ValueError("Accepted LoRA model has no verified local adapter path: "
                             + ref.model_hash)
        fp = checkpoint_fingerprint(Path(adapter))[0]
        if fp != ref.adapter_hash:
            raise ValueError("Accepted adapter bytes differ from ModelRef adapter_hash")
        base_path = None
        if isinstance(trained, dict):
            base_path = (trained.get("base_path") or nested.get("base_path")
                         or getattr(self.store, "base_path", None))
        if not base_path:
            base_path = getattr(self.store, "base_path", None) or self.initial.get("base_path")
        return {
            "identity": ref.model_hash, "model_hash": ref.model_hash,
            "base_identity": ref.weights_hash,
            "base_path": str(base_path) if base_path else None,
            "adapter": str(Path(adapter).resolve()),
            "adapter_hash": ref.adapter_hash,
            "adapter_fingerprint": fp,
            "parameterization": "lora", "model_ref": ref.to_dict(),
        }

    def _register_accepted_model_assets(self, trained=None, ref=None):
        ref = ref or self.current_model_ref
        try:
            record = self._adapter_record_for(trained, ref)
        except ValueError:
            return None
        # store registration (paths keyed by identities for resume/new process)
        if ref.parameterization == "lora":
            if hasattr(self.store, "register_reference"):
                self.store.register_reference(record)
            if hasattr(self.store, "register"):
                self.store.register(ref.adapter_hash, record["adapter"])
                self.store.register(ref.model_hash, record["adapter"])
        else:
            if hasattr(self.store, "register") and record.get("base_path"):
                self.store.register(ref.model_hash, record["base_path"])
                self.store.register(ref.weights_hash, record["base_path"])
        # site manager / evaluator adapter records
        manager = (_site_value(self.site, "resource_manager")
                   or _site_value(self.site, "dual4090_manager")
                   or _site_value(self.site, "lab24_manager"))
        if manager is not None and ref.parameterization == "lora" and callable(
                getattr(manager, "register_accepted_record", None)):
            try:
                manager.register_accepted_record(record)
            except Exception:
                pass
        elif manager is not None and callable(getattr(manager, "register_model", None)):
            payload = {**record, "model_hash": ref.model_hash,
                       "model_ref": {**(record.get("model_ref") or ref.to_dict())}}
            if ref.parameterization == "lora":
                payload["adapter_hash"] = ref.adapter_hash
            try:
                manager.register_model(payload)
            except Exception:
                pass
        if ref.parameterization == "lora":
            key = ref.adapter_hash or ref.model_hash
            if not any((item.get("adapter_hash") or item.get("identity")) == key
                       for item in self._adapter_records):
                self._adapter_records.append(record)
            nice_evaluator = _site_value(self.site, "nice_evaluator")
            targets = [nice_evaluator, getattr(nice_evaluator, "_inner", None)
                       if nice_evaluator is not None else None]
            for evaluator in targets:
                if evaluator is None:
                    continue
                if callable(getattr(evaluator, "register_adapter_record", None)):
                    try:
                        evaluator.register_adapter_record(record)
                    except Exception:
                        pass
                elif hasattr(evaluator, "adapter_records"):
                    existing = list(evaluator.adapter_records or ())
                    if not any((item.get("adapter_hash") or item.get("identity")) == key
                               for item in existing if isinstance(item, dict)):
                        existing.append(record)
                    evaluator.adapter_records = existing
        return record

    def _saved_trained_receipts(self):
        receipts = []
        for stage_path in sorted(self.output.glob("round-*/v3-stage.json")):
            try:
                stage = (self._read_json_cached(stage_path)
                         if hasattr(self, "_recovery_cache") else read(stage_path))
            except Exception:
                continue
            trained = stage.get("trained")
            if isinstance(trained, dict):
                receipts.append(trained)
        return receipts

    def _recover_accepted_model_assets(self):
        for trained in self._saved_trained_receipts():
            try:
                ref = self._as_model_ref(trained.get("model_ref"))
            except Exception:
                continue
            if ref.model_hash == self.current_model_ref.model_hash:
                self._register_accepted_model_assets(trained, ref)
                self._recovered_trained = trained
                return trained
        return None

    def _write_scoring_asset_gate(self, round_index):
        gate = self._scoring_asset_gates.get(int(round_index))
        if gate is None:
            return
        path = self.output / "scoring-assets" / f"round-{int(round_index):02d}-gate.json"
        body = {"round": int(round_index),
                "model_hash": self.current_model_ref.model_hash,
                "adapter_hash": self.current_model_ref.adapter_hash,
                **gate}
        if path.is_file():
            try:
                if read(path) == body:
                    return
            except Exception:
                pass
        write(path, body)

    def _scoring_resume_command(self):
        import subprocess
        bundle_path = getattr(self, "bundle_path", None)
        if bundle_path:
            bundle = Path(bundle_path).resolve()
            root = bundle.parents[2] if len(bundle.parents) >= 3 else bundle.parent
            plan = root / "plan.json"
            if plan.is_file():
                args = ["python", "-m", "self_curate.experiments.ordinary.exp003_six_run",
                        "run", "--plan", str(plan), "--bundle-root", str(root), "--resume"]
            else:
                args = ["python", "-m", "self_curate.experiments.ordinary.exp003_six_run",
                        "run", "--plan", "<job_root>/plan.json",
                        "--bundle-root", str(root), "--resume"]
        else:
            args = ["python", "-m", "self_curate.experiments.ordinary.exp003_six_run",
                    "run", "--plan", "<job_root>/plan.json",
                    "--bundle-root", "<bundle_root>", "--resume"]
        return subprocess.list2cmdline(args)

    def _augment_scoring_gate_error(self, exc, *, ref, round_index, trained=None):
        import subprocess
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            publication_root,
        )
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            adapter_path_for_ref,
        )
        adapter = None
        try:
            adapter = adapter_path_for_ref(
                ref, trained=trained, records=self._adapter_records, store=self.store)
        except Exception:
            adapter = None
        scoring_dir = self.output / "scoring-assets"
        scoring_dir.mkdir(parents=True, exist_ok=True)
        ref_path = scoring_dir / f"manual-import-{ref.model_hash}-ref.json"
        if ref_path.is_file():
            try:
                if read(ref_path) != ref.to_dict():
                    raise ValueError("Existing manual expected-ref file differs")
            except Exception:
                raise ValueError("Existing manual expected-ref file differs")
        else:
            write(ref_path, ref.to_dict())
        try:
            root = exc.details.get("by_model_root") or publication_root(self.bundle)
        except Exception:
            root = None
        bundle_path = getattr(self, "bundle_path", None) or "<bundle.json>"
        import_args = [
            "python", "-m", "self_curate.experiments.ordinary.framework_scoring_assets",
            "import", "--asset", "<verified-scoring-asset.json>",
            "--expected-ref", str(ref_path),
            "--adapter", str(adapter) if adapter else "<verified-accepted-adapter>",
            "--bundle", str(bundle_path),
            "--scoring-root", str(root) if root else "<by-model-root>",
            "--expected-initial-model-hash", self.initial_hash,
        ]
        import_command = subprocess.list2cmdline(import_args)
        resume_command = self._scoring_resume_command()
        profile = self.bundle.get("profile")
        launcher = None
        if profile == "framework_lora_dual4090":
            launcher = "scripts/ordinary/framework_lora_dual4090.sh resume"
        elif profile == "framework_lora_lab24":
            launcher = "scripts/ordinary/framework_lora_lab24.sh resume"
        supply = self.scoring_calibration if isinstance(self.scoring_calibration, dict) else {}
        breakpoint = {
            "schema": "framework-scoring-asset-manual-breakpoint-v1",
            "status": "blocked_missing_scoring_asset",
            "round": int(round_index),
            "model_hash": ref.model_hash,
            "adapter_hash": ref.adapter_hash,
            "expected_ref_path": str(ref_path.resolve()),
            "adapter_path": str(adapter) if adapter else None,
            "publication_root": str(root) if root else None,
            "supply_mode": supply.get("mode", "disabled_default"),
            "config_sha256": supply.get("config_sha256"),
            "plan_identity": supply.get("plan_identity"),
            "cost_policy": supply.get("cost_policy"),
            "import_command": import_command,
            "resume_command": resume_command,
            "profile_launcher_resume": launcher,
            "requirements": [
                "asset must verify against the exact accepted ModelRef/adapter bytes",
                "publish one immutable by-model entry and cost receipt",
                "never reuse A0 or invent zero moments",
                "import matches this exact binding; resume validates the same run state",
            ],
            "gate": exc.details,
        }
        breakpoint_path = scoring_dir / f"breakpoint-{ref.model_hash}.json"
        exc.details.update({
            "breakpoint_path": str(breakpoint_path.resolve()),
            "expected_ref_path": str(ref_path.resolve()),
            "adapter_path": str(adapter) if adapter else None,
            "import_command": import_command,
            "resume_command": resume_command,
            "profile_launcher_resume": launcher,
            "breakpoint_round": int(round_index),
        })
        breakpoint["gate"] = exc.details
        write(breakpoint_path, breakpoint)
        return exc

    def _check_round_scoring(self, ref, round_index):
        if ref.parameterization != "lora":
            return
        gate = self._ensure_scoring_asset_for_ref(ref, round_index=round_index)
        self._scoring_asset_gates[int(round_index)] = {
            "status": "verified", **{k: gate[k] for k in
            ("source", "prepared", "reused", "asset_path", "model_hash", "adapter_hash") if k in gate}}
        self._write_scoring_asset_gate(int(round_index))

    def _ensure_scoring_asset_for_ref(self, ref, *, round_index, trained=None):
        if ref.parameterization != "lora":
            return {"source": "not_lora", "prepared": False,
                    "model_hash": ref.model_hash, "adapter_hash": ref.adapter_hash}
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            ensure_scoring_asset_for_accepted,
        )
        if trained is None:
            for candidate in self._saved_trained_receipts():
                try:
                    candidate_ref = self._as_model_ref(candidate.get("model_ref"))
                except Exception:
                    continue
                if candidate_ref.model_hash == ref.model_hash:
                    trained = candidate
                    break
        runner = _site_value(self.site, "scoring_calibration_runner")
        device = "cpu" if self.test_profile else "cuda:0"
        try:
            result = ensure_scoring_asset_for_accepted(
                self.bundle, ref, trained=trained, records=self._adapter_records,
                store=self.store, calibration_context=self.bundle.get("scoring_calibration"),
                round_index=int(round_index), is_last_round=False,
                device=device, test_profile=self.test_profile,
                allow_cpu_test=self.test_profile,
                calibration_runner=runner, resume_run=self.output)
        except ScoringAssetGateError as exc:
            self._augment_scoring_gate_error(
                exc, ref=ref, round_index=round_index, trained=trained)
            raise
        # Keep site evaluator adapter records aligned for any wrapper that
        # bypasses runtime registration.
        self._register_accepted_model_assets(trained, ref)
        return result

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
        # Keep the policy's current-model development report aligned when a
        # resumed evaluated_pending_commit advances the accepted model without
        # re-entering the acceptance callback.
        if hasattr(self, "_restore_policy_report") and hasattr(self, "policy"):
            self._restore_policy_report()


def preflight_server_v3_bundle(bundle_path, *, output, require_smoke=True):
    """Validate configuration/assets only; never execute or load weights.

    Framework profiles use their own framework smoke receipt in bindings and
    never the ordinary server smoke receipt.  ``require_smoke=False`` is the
    explicit provisional phase used by the bootstrap before probes have
    produced that receipt; pending smoke fields are reported separately and
    never satisfy formal preflight or ServerBackend.
    """
    bundle = read(bundle_path)
    profile = bundle.get("profile")
    framework_profiles = ("framework_lora_smoke", "framework_lora_lab24",
                          "framework_lora_dual4090")
    is_framework = profile in framework_profiles
    required = ("bindings", "pool", "program", "config", "site_module", "skill_catalog",
                "round_budgets", "inner_mode", "epoch_policy", "dev_count",
                "improvement_threshold", "budget")
    missing = [name for name in required if bundle.get(name) in (None, "", [], {})]
    pending = []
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
    cfg_for_guided = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
    cfg_guides = (isinstance(cfg_for_guided.get("guided_forms"), dict)
                  and cfg_for_guided["guided_forms"].get("enabled") is True)
    if bundle.get("guided_forms") is None and cfg_guides:
        missing.append("guided_forms:bundle_missing_guided_forms")
    if bundle.get("interaction_protocol") == "guided-knowledge-forms-v1" and bundle.get(
            "guided_forms") is None:
        missing.append("guided_forms:missing_block")
    if bundle.get("guided_forms") is not None or bundle.get("interaction_protocol") == "guided-knowledge-forms-v1":
        try:
            from self_curate.agents.knowledge_forms import (
                normalize_guided_forms_config, GUIDED_FORMS_PROTOCOL,
                KNOWLEDGE_FORMS_VERSION, resolve_domain, knowledge_forms_metadata,
            )
            raw_guided = bundle.get("guided_forms")
            block = (normalize_guided_forms_config(raw_guided, source="bundle guided_forms")
                     if raw_guided is not None else None)
            if not block or not block.get("enabled"):
                missing.append("guided_forms:not_enabled")
            else:
                if block.get("protocol") != GUIDED_FORMS_PROTOCOL:
                    missing.append("guided_forms:protocol")
                if block.get("knowledge_forms_version") != KNOWLEDGE_FORMS_VERSION:
                    missing.append("guided_forms:version")
                if bundle.get("interaction_protocol") not in (None, GUIDED_FORMS_PROTOCOL):
                    missing.append("guided_forms:bundle_protocol_mismatch")
                cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
                domains = cfg.get("domains") or []
                canonical = resolve_domain(
                    config_domain=(domains[0] if isinstance(domains, list) and len(domains) == 1 else None),
                    bundle_domain=bundle.get("domain"))
                if block.get("domain") not in (None, canonical):
                    missing.append("guided_forms:domain_mismatch")
        except Exception as exc:
            missing.append("guided_forms:invalid:" + str(exc)[:120])
    if bundle.get("inner_mode") == "nice":
        nice_module = bundle.get("nice_evaluator_module")
        if not nice_module:
            missing.append("nice_evaluator_module:required")
        elif bundle.get("parameterization") == "full":
            if str(nice_module).endswith(("framework_nice_evaluator",
                                          "framework_nice_evaluator.py")):
                missing.append("nice_evaluator_module:lora_only_for_full_profile")
            else:
                try:
                    from self_curate.experiments.ordinary.framework_full_contract import (
                        validate_full_nice_module,
                    )
                    # Import only when the module is local/importable; this is
                    # a contract check, never a model load.
                    validate_full_nice_module(str(nice_module))
                except Exception as exc:
                    missing.append("nice_evaluator_module:full_contract:" + str(exc)[:140])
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
        if not bundle.get("test_profile") and assets.get("schema") == "framework-scoring-adam-asset-v1":
            try:
                from self_curate.experiments.ordinary.framework_adapters import (
                    validate_scoring_asset,
                )
                validate_scoring_asset(assets)
            except Exception as exc:
                missing.append("scoring_assets.invalid:" + str(exc)[:120])
    bindings = None
    if bundle.get("bindings") and Path(bundle["bindings"]).is_file():
        bindings = read(bundle["bindings"])
        if not (bindings.get("models") or {}):
            missing.append("bindings.models")
        if not bundle.get("test_profile"):
            if not bindings.get("asset_seal_hash"):
                missing.append("bindings.asset_seal_hash")
            if is_framework:
                smoke_ready = False
                smoke_errors = []
                if not bindings.get("framework_model_identity"):
                    smoke_errors.append("bindings.framework_model_identity")
                if not bindings.get("framework_smoke_passed"):
                    smoke_errors.append("bindings.framework_smoke_passed")
                receipt = bindings.get("framework_smoke_receipt")
                receipt_hash = bindings.get("framework_smoke_sha256")
                if not receipt or not Path(receipt).is_file():
                    smoke_errors.append("bindings.framework_smoke_receipt")
                elif not receipt_hash:
                    smoke_errors.append("bindings.framework_smoke_sha256")
                else:
                    from self_curate.experiments.ordinary.common import sha as _sha
                    if _sha(receipt) != receipt_hash:
                        smoke_errors.append("bindings.framework_smoke_receipt:checksum")
                    else:
                        proof = read(receipt)
                        if proof.get("passed") is not True:
                            smoke_errors.append("framework_smoke_receipt:not_passed")
                        if proof.get("profile") != profile:
                            smoke_errors.append("framework_smoke_receipt:profile")
                        if int(proof.get("world_size", 0) or 0) != 1:
                            smoke_errors.append("framework_smoke_receipt:world_size")
                        if proof.get("parameterization") != "lora":
                            smoke_errors.append("framework_smoke_receipt:parameterization")
                        if proof.get("model_identity") not in (
                                None, bindings.get("framework_model_identity")):
                            smoke_errors.append("framework_smoke_receipt:model_identity")
                        if proof.get("asset_seal_hash") != bindings.get("asset_seal_hash"):
                            smoke_errors.append("framework_smoke_receipt:asset_seal_hash")
                smoke_ready = not smoke_errors
                if require_smoke:
                    missing.extend(sorted(set(smoke_errors)))
                elif not smoke_ready:
                    pending.extend(sorted(set(smoke_errors)))
            else:
                if not bindings.get("server_smoke_passed"):
                    missing.append("bindings.server_smoke_passed")
                receipt = bindings.get("server_smoke_receipt")
                if not receipt or not Path(receipt).is_file():
                    missing.append("bindings.server_smoke_receipt")
    else:
        pending.append("bindings")
    report = {
        "schema": "exp002-v3-server-preflight-v1",
        "bundle": str(Path(bundle_path).resolve()),
        "execution": "server",
        "profile": profile,
        "require_smoke": bool(require_smoke),
        "synthetic_test_profile": bool(bundle.get("test_profile")),
        "synthetic": bool(bundle.get("test_profile")),
        "missing": sorted(set(missing)),
        "pending_before_formal": sorted(set(pending)),
        "status": ("blocked" if missing else
                   ("provisional_ready" if pending else
                    ("test_profile_ready" if bundle.get("test_profile")
                     else "ready_for_site_run"))),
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
    if bundle.get("profile") == "framework_lora_dual4090":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["NVIDIA_VISIBLE_DEVICES"] = ""
    module = _load_site_module(bundle["site_module"])
    builder = getattr(module, "build_site", None)
    if builder is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Site module has no build_site factory",
                            module=str(bundle["site_module"]))
    site = builder(bundle=bundle, output=Path(output))
    try:
        runtime = ServerV3BundleRuntime(bundle, site, output, resume=resume)
        runtime.bundle_path = str(Path(bundle_path).resolve())
        return runtime.run()
    finally:
        manager = site.get("resource_manager") or site.get("dual4090_manager")
        if manager is not None and hasattr(manager, "close"):
            primary = _sys.exc_info()[1]
            try:
                manager.close()
            except Exception as cleanup:
                if primary is None:
                    raise
                primary.add_note(f"GPU cleanup also failed: {cleanup}")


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
