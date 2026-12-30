"""Problem-level loop breaker for repeated role/tool investigations."""
from __future__ import annotations

import json
from pathlib import Path

from self_curate.contracts import digest


class ProblemTracker:
    def __init__(self, path, *, max_per_problem=3, max_per_stage=8):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_per_problem = int(max_per_problem)
        self.max_per_stage = int(max_per_stage)
        self.data = {"schema": "framework-problem-tracker-v1",
                     "problems": {}, "stages": {}}
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self):
        from self_curate.training.recovery import atomic_json
        atomic_json(self.path, self.data)

    @staticmethod
    def key(*, role, stage, tool, request):
        return digest({"role": role, "stage": stage, "tool": tool,
                       "request": request or {}})

    def before(self, *, role, stage, tool, request):
        key = self.key(role=role, stage=stage, tool=tool, request=request)
        problem = self.data["problems"].get(key)
        if problem and isinstance(problem.get("result"), dict) and problem["result"].get("status") == "ok":
            return {"status": "replayed", "result": problem["result"],
                    "replayed": True, "problem_id": key}
        if problem and problem.get("exhausted"):
            return {"status": "exhausted", "reason": problem.get("reason"), "problem_id": key}
        cursor = (request or {}).get("cursor")
        if cursor and tool in ("skill_distribution_summary", "operator_catalog", "metric_coverage"):
            base = {k: v for k, v in request.items() if k != "cursor"}
            for prior in self.data["problems"].values():
                result = prior.get("result") or {}
                old = {k: v for k, v in (prior.get("request") or {}).items() if k != "cursor"}
                if (prior.get("role") == role and prior.get("stage") == stage
                        and prior.get("tool") == tool and old == base
                        and isinstance(result, dict) and result.get("status") == "ok"
                        and result.get("has_more") is True and result.get("next_cursor") == cursor):
                    return {"status": "new", "problem_id": key,
                            "continuation_of": self.key(role=role, stage=stage, tool=tool, request=base)}
            return {"status": "exhausted", "reason": "unbound_pagination_cursor", "problem_id": key}
        stage_key = f"{role}:{stage}"
        stage_state = self.data["stages"].setdefault(stage_key, {"calls": 0})
        if stage_state["calls"] >= self.max_per_stage:
            return {"status": "blocked_budget", "reason": "stage_logical_budget",
                    "stage": stage_key}
        stage_state["calls"] += 1
        self._save()
        problem = self.data["problems"].get(key)
        if problem and problem.get("result") is not None:
            status = (problem["result"].get("status")
                      if isinstance(problem["result"], dict) else None)
            if status in ("ok", "completed", "feasible"):
                return {"status": "replayed", "result": problem["result"],
                        "replayed": True, "problem_id": key}
        if problem and problem.get("exhausted"):
            return {"status": "exhausted", "reason": problem.get("reason"),
                    "problem_id": key}
        return {"status": "new", "problem_id": key}

    def record(self, *, role, stage, tool, request, result):
        key = self.key(role=role, stage=stage, tool=tool, request=request)
        problem = self.data["problems"].setdefault(
            key, {"role": role, "stage": stage, "tool": tool,
                  "request": request, "attempts": 0, "result": None,
                  "exhausted": False})
        problem["attempts"] += 1
        problem["result"] = result
        status = result.get("status") if isinstance(result, dict) else None
        if status in ("unavailable", "not_applicable", "error"):
            if problem["attempts"] >= 2:
                problem["exhausted"] = True
                problem["reason"] = "no_new_information_after_2"
        elif problem["attempts"] >= self.max_per_problem:
            problem["exhausted"] = True
            problem["reason"] = "problem_logical_budget"
        self._save()
        return problem
