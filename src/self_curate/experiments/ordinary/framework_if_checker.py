"""Project-owned IF checker entry for the framework short-test profiles.

Development rows come from the frozen 180-task prompt-rule split in
:mod:`if_dev180`; those rules are deterministic surface checks bound to the
task ID and prompt hash.  They are explicitly *not* the final benchmark
grader.  Prepared official benchmark rows can be checked locally only when the
pinned grader root is explicitly supplied through the environment; formal
benchmark runs still execute ``grade.py`` inside the CPU-only grader
container with the bindings' grader image.
"""
from __future__ import annotations

import os
from pathlib import Path

from .if_dev180 import check as _check_dev180

CHECKER_IDENTITY = "framework-if-dev180-rules-v1"


def check(task, answer):
    """Return ``{"passed": bool, ...}`` for one frozen IF task and answer."""
    if not isinstance(task, dict):
        raise ValueError("IF checker task must be an object")
    if not isinstance(answer, str):
        raise ValueError("IF checker answer must be text")

    benchmark = task.get("benchmark")
    if benchmark == "ifscale":
        root = os.environ.get("FRAMEWORK_IFSCALE_ROOT")
        if not root or not Path(root).is_dir():
            raise RuntimeError(
                "Official IFScale local checker needs FRAMEWORK_IFSCALE_ROOT; "
                "formal benchmarks use the pinned grader container")
        from .ifscale import grade
        value = grade(task, answer, root)
        return {"passed": bool(value["correct"]), "official": True,
                "checker": "ifscale_local_single_attempt_v1", **value}
    if benchmark in ("ifbench", "multi_if"):
        root = (os.environ.get("FRAMEWORK_" + benchmark.upper() + "_GRADER_ROOT")
                or os.environ.get("FRAMEWORK_IF_GRADER_ROOT"))
        if not root or not Path(root).is_dir():
            raise RuntimeError(
                "Official " + benchmark + " local checker needs its pinned "
                "grader root; formal benchmarks use the pinned grader container")
        from .grade import if_grade
        value = if_grade(benchmark, task, [answer], root)
        return {"passed": bool(value["correct"]), "official": True,
                "checker": "official_" + benchmark, **value}

    value = _check_dev180(task, answer)
    if not isinstance(value, dict) or not isinstance(value.get("passed"), bool):
        raise ValueError("IF dev checker must return a boolean passed field")
    return {**value, "checker": CHECKER_IDENTITY,
            "scope": "frozen_dev180_prompt_rules_v1", "official": False}
