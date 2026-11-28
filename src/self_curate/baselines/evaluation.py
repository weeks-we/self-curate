"""Evaluation protocol around the project's existing checkers.

This module does **not** implement a code sandbox, a math judge or an IF checker.
It binds a baseline selection to the official checkers that already exist in the
repository, and it refuses when no checker is injected.  What it does own is the
common protocol: one prediction per selected record, per-item status, timeouts,
coverage counts and an honest aggregate that separates "unsupported" from
"failed" and "wrong".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .common import digest, summarize_numbers, write_json
from .errors import BaselineError, Codes

# Existing entry points that a caller can inject.  Kept as import strings so the
# registry can report availability without importing torch/docker.
KNOWN_CHECKERS = {
    "coding": [
        ("self_curate.experiments.ordinary.taco_grade", "check"),
        ("self_curate.experiments.ordinary.grade", "code"),
    ],
    "math": [
        ("self_curate.experiments.ordinary.grade", "math_grade"),
    ],
    "if": [
        ("self_curate.experiments.ordinary.grade", "if_grade"),
    ],
}

METRICS = ("graded", "passed", "wrong", "failed", "unsupported", "timeout")


def availability():
    """Report which existing checker modules/functions can be imported."""
    import importlib.util

    report = {}
    for domain, candidates in KNOWN_CHECKERS.items():
        rows = []
        for module_name, attribute in candidates:
            try:
                spec = importlib.util.find_spec(module_name)
            except (ImportError, ValueError, AttributeError):
                spec = None
            status = "module_missing"
            if spec is not None:
                status = "module_present_function_unverified"
                try:
                    module = __import__(module_name, fromlist=[attribute])
                    status = "callable" if callable(getattr(module, attribute, None)) else "attribute_missing"
                except Exception as exc:  # noqa: BLE001 - report, do not crash a status call
                    status = f"import_error:{type(exc).__name__}"
            rows.append({"module": module_name, "attribute": attribute, "status": status})
        report[domain] = rows
    return report


@dataclass
class Outcome:
    sample_id: str
    status: str  # passed | wrong | failed | unsupported | timeout
    reward: float | None = None
    reason: str | None = None
    detail: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "sample_id": self.sample_id,
            "status": self.status,
            "reward": self.reward,
            "reason": self.reason,
            "detail": self.detail,
        }


def evaluate(
    *,
    domain,
    records,
    predict,
    grader,
    benchmark,
    output_dir,
    max_items=None,
    unsupported_ids=(),
    write_per_item=True,
):
    """Run one prediction + one official check per record.

    ``predict(record) -> str`` generates the answer; ``grader(record, prediction)
    -> dict`` is the *official* checker.  A checker result must contain
    ``status`` in {passed, wrong, failed, unsupported, timeout}; a boolean
    ``passed`` is also accepted and mapped to passed/wrong.
    """
    if not callable(predict):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "No prediction backend; refusing to grade nothing")
    if not callable(grader):
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "No official checker injected; use availability() to pick one and inject it",
            domain=domain,
            benchmark=benchmark,
        )
    records = list(records)
    if max_items is not None:
        records = records[: int(max_items)]
    unsupported = set(unsupported_ids)
    outcomes = []
    for record in records:
        sample_id = record.get("sample_id") or record.get("id")
        if sample_id in unsupported:
            outcomes.append(Outcome(sample_id, "unsupported", reason="declared_unsupported"))
            continue
        try:
            prediction = predict(record)
        except Exception as exc:  # noqa: BLE001 - one bad generation must not abort the set
            outcomes.append(Outcome(sample_id, "failed", reason=f"predict:{type(exc).__name__}", detail={"error": str(exc)[:300]}))
            continue
        try:
            result = grader(record, prediction)
        except TimeoutError:
            outcomes.append(Outcome(sample_id, "timeout", reason="grader_timeout"))
            continue
        except Exception as exc:  # noqa: BLE001
            outcomes.append(Outcome(sample_id, "failed", reason=f"grader:{type(exc).__name__}", detail={"error": str(exc)[:300]}))
            continue
        if isinstance(result, bool):
            result = {"status": "passed" if result else "wrong"}
        status = result.get("status")
        if status not in ("passed", "wrong", "failed", "unsupported", "timeout"):
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Checker returned an unknown status",
                sample_id=sample_id,
                status=status,
            )
        outcomes.append(
            Outcome(
                sample_id,
                status,
                reward=float(result.get("reward", 1.0 if status == "passed" else 0.0)),
                reason=result.get("reason"),
                detail={k: v for k, v in result.items() if k not in ("status", "reward", "reason")},
            )
        )
    counts = {name: sum(1 for o in outcomes if o.status == name) for name in METRICS}
    eligible = len(outcomes) - counts["unsupported"]
    metrics = {
        "schema": "baseline-eval-metrics-v1",
        "domain": domain,
        "benchmark": benchmark,
        "items": len(outcomes),
        "counts": counts,
        "pass_rate_over_eligible": (counts["passed"] / eligible) if eligible else None,
        "reward_mean": (sum(o.reward or 0.0 for o in outcomes) / len(outcomes)) if outcomes else None,
        "reward_summary": summarize_numbers([o.reward for o in outcomes if o.reward is not None]),
        "note": "pass rate excludes unsupported items and reports them separately",
    }
    output = Path(output_dir)
    if write_per_item:
        from .common import write_jsonl

        write_jsonl(output / "evaluation_items.jsonl", [o.to_dict() for o in outcomes])
    metrics["items_hash"] = digest([o.to_dict() for o in outcomes])
    write_json(output / "evaluation_metrics.json", metrics)
    return metrics
