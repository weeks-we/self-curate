"""Project-owned production adapters for the framework smoke profile.

The execution site supplies assets, endpoints and hardware; this module owns the
business wiring: IF development tasks -> checker, focused refresh, and the
framework-NICE report -> inner ValidationProvider contract.  No site-specific
Python factory is required for these paths.
"""
from __future__ import annotations

from pathlib import Path

from self_curate.contracts import ArtifactRef, digest
from self_curate.contracts.types import require
from self_curate.experiments.ordinary.framework_nice import (
    FrameworkNICEConfig, evaluate_actual_batch,
)
from self_curate.signals.refresh import FocusedRefreshService
from self_curate.signals.refresh_contracts import SkillFocus


def canonical_model_hash(value):
    """Resolve a canonical ModelRef dict/object to its derived composite hash."""
    from self_curate.contracts.parsing import model_ref as parse_model_ref
    if hasattr(value, "model_hash"):
        return value.model_hash
    if not isinstance(value, dict):
        raise ValueError("Model reference must be a canonical ModelRef dict")
    return parse_model_ref(value).model_hash


def if_development_tasks(rows):
    """Expose native IF rows with complete history and explicit constraints."""
    tasks = []
    for row in rows:
        history = list(row.get("history") or ())
        instruction = row.get("instruction") or row.get("prompt")
        reference = row.get("output") or row.get("response")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("IF development task has no instruction")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("IF development task has no reference answer")
        for item in history:
            require(isinstance(item, dict) and item.get("role") in
                    ("system", "user", "assistant") and isinstance(item.get("content"), str),
                    "IF history must contain text role messages")
        tasks.append({
            "id": row.get("id") or digest({"instruction": instruction, "history": history}),
            "messages": history + [{"role": "user", "content": instruction}],
            "reference": reference,
            "constraints": list(row.get("constraints") or row.get("skills")
                                or row.get("raw_labels") or ()),
            "source": dict(row.get("source") or {}),
            "content_hash": digest(row),
        })
    require(tasks and len({t["id"] for t in tasks}) == len(tasks),
            "IF development tasks need unique IDs")
    return tuple(tasks)


def score_if_development(tasks, answers, checker):
    """Rule/native checker output -> task rows with a real denominator."""
    require(callable(checker), "IF development needs a real checker callable")
    require(len(tasks) == len(answers), "IF answers/tasks length differs")
    rows = []
    for task, answer in zip(tasks, answers):
        value = checker(task, answer)
        require(isinstance(value, dict) and isinstance(value.get("passed"), bool),
                "IF checker must return {passed: bool, ...}")
        rows.append({
            "task_id": task["id"],
            "skills": list(task.get("constraints") or ()),
            "passed": value["passed"],
            "status": value.get("status") or ("passed" if value["passed"] else "wrong"),
            "output_tokens": value.get("output_tokens"),
            "max_tokens": value.get("max_tokens"),
            "truncated": bool(value.get("truncated", False)),
            "empty": bool(value.get("empty", False)),
            "format_error": bool(value.get("format_error", False)),
            "score": value.get("score"),
        })
    return tuple(rows)


class IFDevEvaluator:
    """Project-owned IF ability evaluator; generator/checker are asset leaves."""

    def __init__(self, *, tasks, generator, checker, output, usage=None):
        require(callable(generator) and callable(checker),
                "IF dev evaluator needs generator and checker callables")
        self.tasks = if_development_tasks(tasks)
        self.generator = generator
        self.checker = checker
        self.output = Path(output)
        self.usage = usage
        self.last_report = None
        self.last_exposure = None
        self.last_rows = None
        self.synthetic = False
        self.backend = "real"

    def evaluate(self, *, request, model_ref, round_index, attempt, inner_mode, output, resume):
        import time
        from self_curate.experiments.ordinary.common import write as write_json
        self.output.mkdir(parents=True, exist_ok=True)
        write_json(Path(output) / "dev-receipt.json",
                   {"schema": "tiny-dev-receipt-v1", "synthetic": True,
                    "started_ns": time.time_ns(),
                    "tasks": len(self.tasks), "round": round_index,
                    "attempt": attempt})
        generated = self.generator(model_ref, self.tasks, output=Path(output),
                                   resume=resume)
        if (not isinstance(generated, dict)
                or not isinstance(generated.get("answers"), list)
                or not generated.get("usage")):
            raise ValueError("IF generator must return answers and current usage")
        answers = generated["answers"]
        rows = score_if_development(self.tasks, answers, self.checker)
        from self_curate.analysis.evidence import build_dev_report
        report = build_dev_report(model_hash=canonical_model_hash(model_ref),
                                  benchmark="if_selection_dev", tasks=list(rows))
        self.last_rows = rows
        self.last_report = report
        value = sum(row["passed"] for row in rows) / max(1, len(rows))
        return {
            "tasks": list(rows), "value": value, "benchmark": "if_selection_dev",
            "model_hash": report["model_hash"], "synthetic": self.synthetic,
            "usage": generated["usage"],
            "training_exposure": self.last_exposure,
            "artifact": {"uri": "file://" + str(Path(output).resolve()),
                         "sha256": digest(rows)},
        }


def build_if_dev_adapter(*, rows, generator, checker, output, usage):
    return IFDevEvaluator(tasks=rows, generator=generator, checker=checker,
                          output=output, usage=usage)


class RefreshAdapter:
    """Per-round current-model scorer and evolving record view."""

    def __init__(self, *, service=None, service_factory=None, records, skills,
                 history, branch_id, backend="real", feedback_id="v3-round-policy"):
        require(service_factory is not None or isinstance(service, FocusedRefreshService),
                "Use the existing FocusedRefreshService")
        require(history is not None, "Refresh adapter needs the run exposure history")
        self.service = service
        self.service_factory = service_factory
        self.records = tuple(records)
        self.skills = tuple(skills)
        self.history = history
        self.branch_id = branch_id
        self.backend = backend
        self.feedback_id = feedback_id
        self.last_refreshed = ()

    def __call__(self, *, model_ref, round_index, focus, excluded_ids):
        from self_curate.contracts.parsing import model_ref as parse_model_ref
        if isinstance(model_ref, dict) and isinstance(model_ref.get("model_ref"), dict):
            model_ref = model_ref["model_ref"]
        if not hasattr(model_ref, "model_hash"):
            model_ref = parse_model_ref(model_ref)
        service = (self.service_factory(model_ref) if self.service_factory
                   else self.service)
        require(isinstance(service, FocusedRefreshService),
                "Refresh factory returned a non-FocusedRefreshService")
        excluded = set(excluded_ids)
        eligible = tuple(r for r in self.records if r.data_id not in excluded)
        if round_index > 1:
            selected = tuple(focus or self.skills)
            feedback_hash = digest({
                "feedback": self.feedback_id, "round": round_index,
                "skills": selected, "model": model_ref.model_hash})
            focus_value = SkillFocus(
                outer_round=round_index, model_ref=model_ref, skills=selected,
                feedback=ArtifactRef("site://exp002-v3/round-policy/" + feedback_hash,
                                     feedback_hash),
                rationale="V3 round policy supplied by accepted-model development report",
            )
        else:
            focus_value = None
        result = service.run_round(eligible, outer_round=round_index,
                                   history=self.history, focus=focus_value)
        if result.status != "completed":
            raise ValueError("Focused refresh did not complete: " + str(result.status))
        refreshed = {r.data_id for r in result.records}
        merged = {r.data_id: r for r in self.records}
        merged.update({r.data_id: r for r in result.records})
        self.records = tuple(merged[r.data_id] for r in self.records)
        self.last_refreshed = tuple(sorted(refreshed))
        return result


def build_refresh_adapter(*, service=None, service_factory=None, records, skills,
                          history, branch_id, backend="real",
                          feedback_id="v3-round-policy"):
    return RefreshAdapter(service=service, service_factory=service_factory,
                          records=records, skills=skills, history=history,
                          branch_id=branch_id, backend=backend,
                          feedback_id=feedback_id)


def nice_skill_scores(report, skill_by_sample):
    """Legacy explanatory means for overall-max reports only.

    The skill-conditioned protocol computes its main value inside
    ``evaluate_actual_batch``; this helper remains for historical callers and
    must never be used to replace a missing skill with zero.
    """
    scores = report.get("sample_scores") or {}
    values = {}
    counts = {}
    for sample_id, row in scores.items():
        maximum = row.get("max") if isinstance(row, dict) else None
        if maximum is None:
            continue
        for skill in skill_by_sample.get(sample_id, ()):
            values.setdefault(skill, []).append(float(maximum))
    result = {}
    for skill, items in sorted(values.items()):
        result[skill] = sum(items) / len(items)
        counts[skill] = len(items)
    return result, counts


def framework_nice_report(*, batch_id, training_order, samples, targets, asset,
                          config, skill_by_sample):
    """Production report used by NiceValidationProvider; no fake scores."""
    report = evaluate_actual_batch(
        batch_id=batch_id, training_order=training_order, samples=samples,
        targets=targets, asset=asset, config=config,
        skill_by_sample=skill_by_sample,
    )
    if config.aggregation == "skill_conditioned_v1":
        return {**report, "skill_source": "skill_conditioned_v1"}
    scores, counts = nice_skill_scores(report, skill_by_sample)
    return {**report, "skill_scores": scores, "skill_counts": counts,
            "skill_source": "sample_max_by_skill_mean_v1"}


def export_scoring_asset(*, receipt, model_identity, adapter_hash, output,
                         parameter_order=None):
    """Validate a named-Adam receipt and publish the bundle asset manifest."""
    from self_curate.experiments.ordinary.framework_nice import load_readonly_adam
    from self_curate.experiments.ordinary.common import sha, write
    state, coordinates = load_readonly_adam(receipt, model_identity)
    order = tuple(parameter_order or sorted(state))
    if len(set(order)) != len(order) or set(order) != set(state):
        raise ValueError("Scoring parameter_order must be a complete permutation")
    steps = {int(value["step"]) for value in state.values()}
    if len(steps) != 1:
        raise ValueError("Scoring named Adam states need one common step")
    receipt_path = Path(output).with_name(Path(output).stem + "-receipt.json")
    write(receipt_path, receipt)
    value = {
        "schema": "framework-scoring-adam-asset-v1",
        "scoring_model_ref": {
            "adam_model_identity": model_identity,
            "adapter_hash": adapter_hash,
        },
        "adam_receipt": str(receipt_path.resolve()),
        "adam_receipt_sha256": sha(receipt_path),
        "adam_state_path": str(Path(receipt["path"]).resolve()),
        "adam_state_sha256": sha(receipt["path"]),
        "adam_identity": receipt["identity"],
        "receipt_identity": receipt["identity"],
        "coordinates": coordinates,
        "parameter_order": list(order),
        "step": int(next(iter(steps))),
    }
    value["asset_identity"] = digest({k: v for k, v in value.items()
                                      if k != "asset_identity"})
    write(output, value)
    return value


def load_scoring_asset(path, *, expected_model_ref=None,
                       expected_adapter_hash=None):
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.experiments.ordinary.framework_nice import load_readonly_adam
    value = read(path)
    if value.get("schema") != "framework-scoring-adam-asset-v1":
        raise ValueError("Unsupported scoring asset manifest")
    if value.get("asset_identity") != digest({k: v for k, v in value.items()
                                               if k != "asset_identity"}):
        raise ValueError("Scoring asset manifest changed")
    receipt_path = Path(value["adam_receipt"])
    if not receipt_path.is_file() or sha(receipt_path) != value["adam_receipt_sha256"]:
        raise ValueError("Scoring receipt JSON changed")
    receipt = read(receipt_path)
    if receipt.get("identity") != value["receipt_identity"]:
        raise ValueError("Scoring receipt identity changed")
    if sha(value["adam_state_path"]) != value["adam_state_sha256"]:
        raise ValueError("Scoring named state changed")
    identity = value["scoring_model_ref"]["adam_model_identity"]
    state, coordinates = load_readonly_adam(receipt, identity,
                                            parameters=None)
    if coordinates != value["coordinates"]:
        raise ValueError("Scoring coordinates changed")
    if tuple(value["parameter_order"]) != tuple(sorted(state)):
        raise ValueError("Scoring parameter_order differs from named state")
    if {int(item["step"]) for item in state.values()} != {int(value["step"])}:
        raise ValueError("Scoring step differs from named state")
    if expected_adapter_hash is not None:
        if value["scoring_model_ref"].get("adapter_hash") != expected_adapter_hash:
            raise ValueError("Scoring Adam belongs to another adapter")
    if expected_model_ref is not None:
        expected = (expected_model_ref.model_hash
                    if hasattr(expected_model_ref, "model_hash")
                    else canonical_model_hash(expected_model_ref))
        # Receipt identity is the explicit scoring model identity; the caller
        # must bind it to the current composite ModelRef in the bundle.
        if value["scoring_model_ref"].get("adam_model_identity") != expected:
            raise ValueError("Scoring Adam belongs to another model reference")
    return value


def scoring_framework_asset(value):
    from self_curate.experiments.ordinary.framework_nice import FrameworkNICEAsset
    from self_curate.experiments.ordinary.common import read
    state = value["scoring_model_ref"]
    return FrameworkNICEAsset(
        scoring_model_ref={"adam_model_identity": state["adam_model_identity"]},
        adam_model_identity=state["adam_model_identity"],
        adam_state={"pending": True},
        adam_identity=value["receipt_identity"],
        coordinates=value["coordinates"], step=int(value["step"]),
        receipt=read(value["adam_receipt"]),
        parameter_order=tuple(value["parameter_order"]),
    )


class NICEProductionProvider:
    """Project-owned NICE provider over an already selected BatchManifest.

    rollouts/gradient callables are the model-service leaves; this class owns
    identity checks, fixed-M reuse, the exact batch order, skill-conditioned
    aggregation and report assembly.
    """

    def __init__(self, *, reference_identity, tasks, asset, rollout_gradients,
                 sample_gradients, skill_by_sample, config=None, usage=None,
                 reward_identity=None, checker_identity=None):
        require(callable(rollout_gradients) and callable(sample_gradients),
                "NICE needs rollout and sample-gradient callables")
        self.reference_identity = str(reference_identity)
        self.tasks = tuple(tasks)
        self.asset = asset
        self.rollout_gradients = rollout_gradients
        self.sample_gradients = sample_gradients
        self.skill_by_sample = dict(skill_by_sample)
        self.config = config or FrameworkNICEConfig(
            aggregation="overall_max_v1", batch_reduction="mean_of_sample_max")
        require(len(self.tasks) == self.config.tasks,
                "NICE task list length differs from the configured 20-per-skill count")
        self.usage = usage
        self.reward_identity = reward_identity
        self.checker_identity = checker_identity
        self._targets = None
        self.hits = 0

    def cache_identity(self):
        """Complete identity: model, M, task list, skills, Adam, reward/checker."""
        return digest({
            "reference": self.reference_identity,
            "config": self.config.identity(),
            "tasks": [{"id": task.task_id, "skill": task.skill}
                      for task in self.tasks],
            "adam_identity": self.asset.adam_identity,
            "coordinates": self.asset.coordinates,
            "reward": self.reward_identity,
            "checker": self.checker_identity,
            "rollout_fn": getattr(self.rollout_gradients, "__qualname__", None),
            "sample_fn": getattr(self.sample_gradients, "__qualname__", None),
        })

    def targets(self):
        if self._targets is None:
            self._targets = self.rollout_gradients(self.tasks)
            require(len(self._targets) == self.config.tasks,
                    "NICE rollout provider returned wrong task count")
            require([target.task_id for target in self._targets]
                    == [task.task_id for task in self.tasks],
                    "NICE rollout provider changed the fixed task order")
        return self._targets

    def __call__(self, *, request, batch, model_ref):
        identity = canonical_model_hash(model_ref)
        if identity != self.reference_identity:
            raise ValueError("NICE reference model changed during a round")
        order = list(batch.training_order)
        if order != list(request.batch.training_order):
            raise ValueError("NICE request batch differs from provider batch")
        samples = self.sample_gradients(order)
        require([s.sample_id for s in samples] == order,
                "NICE sample gradients changed BatchManifest order")
        report = framework_nice_report(
            batch_id=batch.batch_id, training_order=order, samples=samples,
            targets=self.targets(), asset=self.asset, config=self.config,
            skill_by_sample=self.skill_by_sample)
        report = {**report, "cache_identity": self.cache_identity(),
                  "rollout_count": self.config.rollouts_per_task,
                  "task_skill_map": {task.task_id: task.skill for task in self.tasks}}
        if self.usage is not None:
            report = {**report, "usage": self.usage}
        return report


def lora_profile(*, rank=8, alpha=16, dropout=0.0, target_modules=None):
    """Engineering-only LoRA profile; not a research parameter change."""
    return FrameworkNICEConfig(), {
        "schema": "ordinary-framework-lora-profile-v1",
        "rank": int(rank), "alpha": int(alpha), "dropout": float(dropout),
        "target_modules": list(target_modules or (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj")),
        "engineering_only": True,
    }
