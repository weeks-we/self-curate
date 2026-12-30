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
    TASKS_PER_SKILL, FrameworkNICEConfig, evaluate_actual_batch,
    evaluate_projected_batch,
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
        if (not instruction or not reference) and row.get("messages"):
            messages = row["messages"]
            require(len(messages) >= 2 and messages[-2]["role"] == "user"
                    and messages[-1]["role"] == "assistant",
                    "IF development trajectory must end in user and assistant turns")
            history = list(messages[:-2])
            instruction, reference = messages[-2]["content"], messages[-1]["content"]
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
            "native_constraints": list((row.get("metadata") or {}).get("constraints") or ()),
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
    from self_curate.experiments.ordinary.observability import progress as _progress
    progress_task = _progress("dev 逐题评分", len(tasks), unit="题")
    rows = []
    try:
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
                "checker_error": bool(value.get("checker_error", False)),
                "score": value.get("score"),
            })
            progress_task.advance()
    except BaseException:
        progress_task.finish("failed")
        raise
    progress_task.finish("completed")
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
        self.endpoint = None
        self.model_id = None

    def evaluate(self, *, request, model_ref, round_index, attempt, inner_mode, output, resume):
        import inspect
        import time
        from self_curate.experiments.ordinary.common import write as write_json
        self.output.mkdir(parents=True, exist_ok=True)
        started_ns = time.time_ns()
        generator_kwargs = {"output": Path(output), "resume": resume}
        if self.endpoint is not None or self.model_id is not None:
            try:
                signature = inspect.signature(self.generator)
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD
                                     for p in signature.parameters.values())
                if self.endpoint is not None and (
                        accepts_kwargs or "endpoint" in signature.parameters):
                    generator_kwargs["endpoint"] = self.endpoint
                if self.model_id is not None and (
                        accepts_kwargs or "model_id" in signature.parameters):
                    generator_kwargs["model_id"] = self.model_id
            except (TypeError, ValueError):
                pass
        generated = self.generator(model_ref, self.tasks, **generator_kwargs)
        if (not isinstance(generated, dict)
                or not isinstance(generated.get("answers"), list)
                or not generated.get("usage")):
            raise ValueError("IF generator must return answers and current usage")
        answers = generated["answers"]
        rows = score_if_development(self.tasks, answers, self.checker)
        from self_curate.analysis.evidence import build_dev_report
        report = build_dev_report(model_hash=canonical_model_hash(model_ref),
                                  benchmark="if_selection_dev", tasks=list(rows), dev_inputs_hash=digest(self.tasks))
        write_json(Path(output) / "dev-receipt.json",
                   {"schema": "framework-if-dev-receipt-v2", "synthetic": self.synthetic,
                    "started_ns": started_ns, "completed_ns": time.time_ns(),
                    "tasks": len(self.tasks), "round": round_index, "attempt": attempt,
                    "model_hash": report["model_hash"], "report_hash": report["report_hash"],
                    "usage": generated["usage"].to_dict() if hasattr(generated["usage"], "to_dict")
                    else generated["usage"]})
        self.last_rows = rows
        self.last_report = report
        value = sum(row["passed"] for row in rows) / max(1, len(rows))
        return {
            "tasks": list(rows), "value": value, "benchmark": "if_selection_dev",
            "dev_inputs_hash": report["dev_inputs_hash"],
            "model_hash": report["model_hash"], "synthetic": self.synthetic,
            "usage": generated["usage"],
            "training_exposure": self.last_exposure,
            "artifact": {"uri": "file://" + str(Path(output).resolve()),
                         "sha256": digest(rows)},
        }


def build_if_dev_adapter(*, rows, generator, checker, output, usage):
    return IFDevEvaluator(tasks=rows, generator=generator, checker=checker,
                          output=output, usage=usage)


METRICS = ("nll", "entropy", "nll_percentile", "entropy_percentile")


def metric_provenance(records, *, current_model=None):
    """Map data_id -> metric -> producing model hash (never a scalar label)."""
    result = {}
    for record in records:
        row = {}
        for signal in record.signals:
            if current_model is not None and signal.model_ref != current_model:
                continue
            model_hash = signal.model_ref.model_hash
            for metric in METRICS:
                if getattr(signal, metric, None) is not None:
                    row[metric] = model_hash
        if row:
            result[record.data_id] = row
    return result


def metric_version_projection(records, refreshed_ids, previous=None, *, current_model=None):
    """Per-sample, per-metric provenance; unrefreshed samples keep old versions."""
    refreshed = set(refreshed_ids)
    current = metric_provenance(records, current_model=current_model)
    previous = dict(previous or {})
    result = {}
    for record in records:
        if record.data_id in refreshed and current.get(record.data_id):
            result[record.data_id] = {**previous.get(record.data_id, {}), **current[record.data_id]}
        elif record.data_id in previous:
            result[record.data_id] = dict(previous[record.data_id])
        else:
            result[record.data_id] = {metric: "s0" for metric in METRICS}
    return result


class _RefreshView:
    """Expose refresh context plus explicit per-sample metric versions."""

    def __init__(self, result, *, metric_versions, metrics_source,
                 refreshed=(), records=None):
        self.result = result
        self.metric_versions = dict(metric_versions)
        self.metrics_source = metrics_source
        self.refreshed = tuple(sorted(refreshed))
        self._records = tuple(records or ())
        self.snapshot = None
        self.allow_model_mismatch = False

    def focused_context(self, template):
        if self.snapshot is None:
            return self.result.focused_context(template)
        from dataclasses import replace
        cache = getattr(self, "_focused_snapshot_cache", None)
        if (cache is not None and cache[0] is self.snapshot
                and cache[1] is self._records
                and cache[2] == self.allow_model_mismatch):
            return replace(template, view=cache[3], signals=cache[4])
        context = self.result.focused_context(template)
        from self_curate.data import MetricView
        from self_curate.experiments.ordinary.v1_factory import SnapshotView
        snapshot_view = SnapshotView(
            MetricView(self._records), self.snapshot,
            allow_model_mismatch=self.allow_model_mismatch)
        self._focused_snapshot_cache = (
            self.snapshot, self._records, self.allow_model_mismatch,
            snapshot_view, context.signals)
        return replace(context, view=snapshot_view)

    @property
    def status(self):
        return self.result.status

    @property
    def records(self):
        return self._records or self.result.records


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
        if getattr(self, "skip_refresh", False):
            from types import SimpleNamespace
            excluded = set(excluded_ids)
            result = SimpleNamespace(
                focused_context={"eligible_ids": [r.data_id for r in self.records
                                                 if r.data_id not in excluded]},
                status="completed", records=())
            return _RefreshView(result, metrics_source="s0",
                                metric_versions={
                                    r.data_id: {metric: "s0" for metric in METRICS}
                                    for r in self.records},
                                refreshed=())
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
        result = None
        require_saved = getattr(self, "reuse_first_refresh", False) and round_index == 1
        if require_saved or getattr(self, "reuse_matching_refresh", False):
            from self_curate.signals.refresh import load_refresh_result
            plan = service.plan(eligible, outer_round=round_index, history=self.history,
                                focus=focus_value)
            for saved in sorted(service.output.glob("refresh-*/checksums.json"),
                                key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True):
                plan_path = saved.parent / "plan.json"
                import json
                if digest(json.loads(plan_path.read_text(encoding="utf-8"))) != plan.plan_hash:
                    continue
                result = load_refresh_result(
                    saved.parent, expected_model=model_ref,
                    expected_computation_hash=service.scorer.computation_hash,
                    expected_plan_hash=plan.plan_hash,
                    expected_history_hash=self.history.history_hash)
                print(f"[refresh] verified reuse {len(result.records)} rows: {saved.parent}", flush=True)
                break
            if require_saved and result is None:
                raise ValueError(f"No matching saved first refresh at {service.output}; "
                                 "check shard count and source identity before recomputing")
        if result is None:
            result = service.run_round(eligible, outer_round=round_index,
                                       history=self.history, focus=focus_value)
        if result.status != "completed":
            raise ValueError("Focused refresh did not complete: " + str(result.status))
        refreshed = {r.data_id for r in result.records}
        merged = {r.data_id: r for r in self.records}
        merged.update({r.data_id: r for r in result.records})
        self.records = tuple(merged[r.data_id] for r in self.records)
        self.last_refreshed = tuple(sorted(refreshed))
        versions = metric_version_projection(
            self.records, refreshed, previous=getattr(self, "_last_versions", None),
            current_model=model_ref)
        self._last_versions = versions
        return _RefreshView(result, metrics_source="refreshed",
                            metric_versions=versions, refreshed=refreshed,
                            records=self.records)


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
                          config, skill_by_sample, projected=False,
                          projected_samples=None, projected_targets=None,
                          target_nonzero=None):
    """Production report used by NiceValidationProvider; no fake scores."""
    if projected:
        report = evaluate_projected_batch(
            batch_id=batch_id, training_order=training_order, samples=samples,
            targets=targets, asset=asset, config=config,
            skill_by_sample=skill_by_sample,
            projected_samples=projected_samples,
            projected_targets=projected_targets,
            target_nonzero=target_nonzero,
        )
    else:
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


def validate_scoring_asset(value, *, expected_model_ref=None,
                           expected_adapter_hash=None):
    """Validate an in-memory or freshly loaded scoring Adam manifest."""
    from self_curate.experiments.ordinary.common import read, sha
    from self_curate.experiments.ordinary.framework_nice import load_readonly_adam
    if not isinstance(value, dict):
        raise ValueError("Scoring asset manifest must be an object")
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
    if str(Path(value["adam_state_path"]).resolve()) != str(Path(receipt["path"]).resolve()):
        raise ValueError("Scoring manifest state path differs from its receipt")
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


def load_scoring_asset(path, *, expected_model_ref=None,
                       expected_adapter_hash=None):
    from self_curate.experiments.ordinary.common import read
    return validate_scoring_asset(
        read(path), expected_model_ref=expected_model_ref,
        expected_adapter_hash=expected_adapter_hash)


def scoring_framework_asset(value):
    from self_curate.experiments.ordinary.framework_nice import FrameworkNICEAsset
    from self_curate.experiments.ordinary.common import read
    state = dict(value["scoring_model_ref"])
    return FrameworkNICEAsset(
        scoring_model_ref=state,
        adam_model_identity=state["adam_model_identity"],
        adam_state={"pending": True},
        adam_identity=value["receipt_identity"],
        coordinates=value["coordinates"], step=int(value["step"]),
        receipt=read(value["adam_receipt"]),
        parameter_order=tuple(value["parameter_order"]),
    )


def _accepts_progress(function):
    import inspect
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return False
    return ("progress" in signature.parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()))


def _call_with_progress(function, argument, task):
    if task is not None and _accepts_progress(function):
        def safe_progress(n=1):
            try:
                task.advance(n)
            except Exception as exc:
                try:
                    from self_curate.experiments.ordinary.observability import (
                        diagnose_output_failure,
                    )
                    diagnose_output_failure(getattr(task, "observer", None),
                                            "progress-callback", exc)
                except Exception:
                    pass
        return function(argument, progress=safe_progress)
    return function(argument)


class NICEProductionProvider:
    """Project-owned NICE provider over an already selected BatchManifest.

    rollouts/gradient callables are the model-service leaves; this class owns
    identity checks, fixed-M reuse, the exact batch order, skill-conditioned
    aggregation and report assembly.
    """

    def __init__(self, *, reference_identity, tasks, asset, rollout_gradients,
                 sample_gradients, skill_by_sample, config=None, usage=None,
                 reward_identity=None, checker_identity=None, projected=False):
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
        task_ids = [getattr(task, "task_id", None) for task in self.tasks]
        require(all(isinstance(value, str) and value.strip() for value in task_ids)
                and len(set(task_ids)) == len(task_ids),
                "NICE tasks need unique nonempty task_ids")
        task_skills = [getattr(task, "skill", None) for task in self.tasks]
        require(all(isinstance(value, str) and value.strip() for value in task_skills),
                "Every NICE task needs an explicit target skill")
        if self.config.aggregation == "skill_conditioned_v1":
            from collections import Counter
            counts = Counter(task_skills)
            require(set(counts) == set(self.config.main_skills)
                    and all(value == TASKS_PER_SKILL for value in counts.values()),
                    "NICE tasks must supply exactly 20 directions per frozen skill")
        source_values = [getattr(task, "source_data_id", None) for task in self.tasks]
        if any(value is not None for value in source_values) or self.config.aggregation == "skill_conditioned_v1":
            require(all(isinstance(value, str) and value.strip() for value in source_values),
                    "NICE tasks must provide complete source_data_id bindings when declared")
            source_map = {task.task_id: task.source_data_id for task in self.tasks}
            if self.config.aggregation == "skill_conditioned_v1":
                require(all(len({task.source_data_id for task in self.tasks
                                 if task.skill == skill}) == TASKS_PER_SKILL
                            for skill in self.config.main_skills),
                        "NICE skill tasks must bind 20 distinct frozen dev source IDs")
        else:
            source_map = None
        self.task_sources = source_map
        self.task_skill_map = {task.task_id: task.skill for task in self.tasks}
        self.usage = usage
        self.reward_identity = reward_identity
        self.checker_identity = checker_identity
        self.projected = bool(projected)
        self._targets = None
        self.hits = 0

    def cache_identity(self):
        """Complete identity: model, M, task list, skills, Adam, reward/checker."""
        body = {
            "reference": self.reference_identity,
            "config": self.config.identity(),
            "tasks": [{"id": task.task_id, "skill": task.skill,
                       **({"source_data_id": task.source_data_id}
                          if getattr(task, "source_data_id", None) is not None else {})}
                      for task in self.tasks],
            "adam_identity": self.asset.adam_identity,
            "coordinates": self.asset.coordinates,
            "reward": self.reward_identity,
            "checker": self.checker_identity,
            "rollout_fn": getattr(self.rollout_gradients, "__qualname__", None),
            "sample_fn": getattr(self.sample_gradients, "__qualname__", None),
        }
        if self.task_sources is not None:
            body["task_sources"] = dict(self.task_sources)
        return digest(body)

    def targets(self):
        if self._targets is None:
            from self_curate.experiments.ordinary.observability import progress as _progress
            total = len(self.tasks) * int(self.config.rollouts_per_task)
            rollout_task = _progress("NICE rollout", total, unit="次")
            try:
                values = _call_with_progress(
                    self.rollout_gradients, self.tasks, rollout_task)
                require(len(values) == self.config.tasks,
                        "NICE rollout provider returned wrong task count")
                require([target.task_id for target in values]
                        == [task.task_id for task in self.tasks],
                        "NICE rollout provider changed the fixed task order")
                rollout_task.advance_to(total)
                rollout_task.finish("completed")
                self._targets = values
            except BaseException:
                rollout_task.finish("failed")
                raise
        return self._targets

    def __call__(self, *, request, batch, model_ref):
        identity = canonical_model_hash(model_ref)
        if identity != self.reference_identity:
            raise ValueError("NICE reference model changed during a round")
        order = list(batch.training_order)
        if order != list(request.batch.training_order):
            raise ValueError("NICE request batch differs from provider batch")
        from self_curate.experiments.ordinary.observability import progress as _progress
        sample_task = _progress("NICE 样本梯度", len(order), unit="样本")
        try:
            samples = _call_with_progress(
                self.sample_gradients, order, sample_task)
            require([s.sample_id for s in samples] == order,
                    "NICE sample gradients changed BatchManifest order")
            sample_task.advance_to(len(order))
            sample_task.finish("completed")
        except BaseException:
            sample_task.finish("failed")
            raise
        if self.projected:
            projected_samples = [sample.supervised_token_gradients[0]
                                 for sample in samples]
            targets = self.targets()
            projected_targets = []
            target_nonzero = []
            for target in targets:
                vectors = list(target.generated_token_gradients or ())
                rewards = list(getattr(target, "rollout_rewards", None) or ())
                require(len(vectors) == self.config.rollouts_per_task
                        and len(rewards) == self.config.rollouts_per_task,
                        "Projected NICE target needs exact M rewards/vectors")
                import numpy as np
                total = np.zeros(self.config.projection_dimension, dtype=np.float64)
                for reward, vector in zip(rewards, vectors):
                    value = np.asarray(vector, dtype=np.float64)
                    require(value.ndim == 1 and len(value) == self.config.projection_dimension
                            and np.isfinite(value).all(),
                            "Projected target vector shape mismatch")
                    if float(reward) != 0.0:
                        total += float(reward) * value
                projected_targets.append(total / self.config.rollouts_per_task)
                target_nonzero.append(any(float(reward) != 0.0 for reward in rewards))
            report = framework_nice_report(
                batch_id=batch.batch_id, training_order=order, samples=samples,
                targets=targets, asset=self.asset, config=self.config,
                skill_by_sample=self.skill_by_sample, projected=True,
                projected_samples=projected_samples,
                projected_targets=projected_targets,
                target_nonzero=target_nonzero)
        else:
            report = framework_nice_report(
                batch_id=batch.batch_id, training_order=order, samples=samples,
                targets=self.targets(), asset=self.asset, config=self.config,
                skill_by_sample=self.skill_by_sample)
        report = {**report, "cache_identity": self.cache_identity(),
                  "rollout_count": self.config.rollouts_per_task,
                  "task_skill_map": dict(self.task_skill_map)}
        if self.task_sources is not None:
            report["task_sources"] = dict(self.task_sources)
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
