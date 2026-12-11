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
            "constraints": list(row.get("constraints") or row.get("raw_labels") or ()),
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
        if not self.usage:
            raise ValueError("IF dev evaluator needs a real usage receipt")
        answers = self.generator(model_ref, self.tasks, output=Path(output),
                                 resume=resume)
        rows = score_if_development(self.tasks, answers, self.checker)
        from self_curate.analysis.evidence import build_dev_report
        report = build_dev_report(model_hash=model_ref.get("model_hash") or
                                  model_ref.get("identity") or "unknown",
                                  benchmark="if_selection_dev", tasks=list(rows))
        self.last_rows = rows
        self.last_report = report
        value = sum(row["passed"] for row in rows) / max(1, len(rows))
        return {
            "tasks": list(rows), "value": value, "benchmark": "if_selection_dev",
            "model_hash": report["model_hash"], "synthetic": False,
            "usage": self.usage or {},
            "training_exposure": self.last_exposure,
            "artifact": {"uri": "file://" + str(Path(output).resolve()),
                         "sha256": digest(rows)},
        }


def build_if_dev_adapter(*, rows, generator, checker, output, usage):
    return IFDevEvaluator(tasks=rows, generator=generator, checker=checker,
                          output=output, usage=usage)


def build_refresh_adapter(*, service, records, skills, history, branch_id,
                          backend="real", feedback_id="v3-round-policy"):
    """Turn the existing FocusedRefreshService into the V3 callable contract."""
    require(isinstance(service, FocusedRefreshService),
            "Use the existing FocusedRefreshService")
    require(history is not None, "Refresh adapter needs the run exposure history")
    records = tuple(records)
    skills = tuple(skills)

    def refresh(*, model_ref, round_index, focus, excluded_ids):
        excluded = set(excluded_ids)
        eligible = tuple(r for r in records if r.data_id not in excluded)
        if round_index > 1:
            selected = tuple(focus or skills)
            focus_value = SkillFocus(
                outer_round=round_index, model_ref=model_ref,
                skills=selected,
                feedback=ArtifactRef(
                    "site://exp002-v3/round-policy/" + digest(
                        {"round": round_index, "model": model_ref.model_hash,
                         "skills": selected}),
                    digest({"feedback": feedback_id, "round": round_index,
                            "skills": selected, "model": model_ref.model_hash})),
                rationale="V3 round policy supplied by accepted-model development report",
            )
        else:
            focus_value = None
        result = service.run_round(eligible, outer_round=round_index,
                                   history=history, focus=focus_value)
        if result.status != "completed":
            raise ValueError("Focused refresh did not complete: " + str(result.status))
        return result

    return refresh


def nice_skill_scores(report, skill_by_sample):
    """Explanatory per-skill means of the same sample-max values.

    The main rank remains ``batch_surrogate``.  Skills with no covered sample
    are explicitly missing, never copied from the overall value.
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
    )
    scores, counts = nice_skill_scores(report, skill_by_sample)
    report = {**report, "skill_scores": scores, "skill_counts": counts,
              "skill_source": "sample_max_by_skill_mean_v1"}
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
