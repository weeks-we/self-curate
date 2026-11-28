"""Thin adapter over the locked upstream AutoSelection ``MCTSSearchLoop``.

The upstream source is vendored under the ignored ``runs/vendor`` directory and
imported from there; it is not added to the public ``PYTHONPATH``.  This module
supplies the three project-specific boundaries:

* recipe executor over our fixed pool + record writer;
* evaluator over our candidate-SFT/dev broker (or a recorded test double);
* the LLM agents (upstream classes for real runs; deterministic agents for local
  behavior tests).

The upstream search loop, LHS warmup, GP/UCB ranking and restart code are used
directly, not reimplemented.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from ..common import digest, sha256_file, write_json, write_jsonl
from ..errors import BaselineError, Codes
from ..reuse import selection_identity
from ..selection_artifact import publish_selection_artifact
from . import upstream_lock


def vendor_src():
    env = os.environ.get("SELF_CURATE_AUTOSELECTION_VENDOR")
    if env:
        path = Path(env)
    else:
        root = next(
            (parent for parent in Path(__file__).resolve().parents if (parent / "runs" / "vendor").is_dir()),
            None,
        )
        if root is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "runs/vendor is missing")
        matches = sorted((root / "runs" / "vendor").glob("autoselection-*/AutoSelection-*/src"))
        if not matches:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Locked AutoSelection source is not vendored under runs/vendor",
            )
        path = matches[-1]
    if not (path / "recipe_sandbox").is_dir():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Vendored AutoSelection source is incomplete", path=str(path))
    upstream_lock.verify(path.parent)
    return path


def load_upstream():
    path = str(vendor_src())
    if path not in sys.path:
        sys.path.insert(0, path)
    from recipe_sandbox.evaluation.evaluator_base import EvalResult
    from recipe_sandbox.feedback.state_vector import DataStateComputer
    from recipe_sandbox.pipeline.task_config import RecipeConfig, RecipeStepConfig
    from recipe_sandbox.schema.enums import Role
    from recipe_sandbox.schema.types import CanonicalSample, Message, SampleMetadata, Target
    from recipe_sandbox.search.mcts_search import MCTSSearchLoop
    from recipe_sandbox.surrogate.lhs_sampler import generate_lhs_seeds

    return {
        "EvalResult": EvalResult,
        "DataStateComputer": DataStateComputer,
        "CanonicalSample": CanonicalSample,
        "Message": Message,
        "SampleMetadata": SampleMetadata,
        "Target": Target,
        "Role": Role,
        "RecipeConfig": RecipeConfig,
        "RecipeStepConfig": RecipeStepConfig,
        "MCTSSearchLoop": MCTSSearchLoop,
        "generate_lhs_seeds": generate_lhs_seeds,
    }


def _canonical_samples(records, features=None):
    upstream = load_upstream()
    CanonicalSample = upstream["CanonicalSample"]
    Message = upstream["Message"]
    Target = upstream["Target"]
    SampleMetadata = upstream["SampleMetadata"]
    Role = upstream["Role"]
    samples = []
    for row in records:
        messages = []
        for message in row.get("messages") or []:
            role = Role.ASSISTANT if message.get("role") == "assistant" else Role.USER
            messages.append(Message(role=role, content=message.get("content") or ""))
        extra = dict(row.get("features") or {})
        for name, mapping in (features or {}).items():
            if row["id"] in mapping:
                extra[name] = mapping[row["id"]]
        samples.append(
            CanonicalSample(
                sample_id=row["id"],
                source_name=row.get("source_name") or "fixed_pool",
                messages=messages,
                target=Target(text=(row.get("messages") or [{}])[-1].get("content") or ""),
                metadata=SampleMetadata(extra=extra),
            )
        )
    return samples


class FixedPoolExecutor:
    """Upstream executor interface over a fixed list of records.

    Uses the upstream operator registry and ``DataStateComputer`` so recipes run
    the official operator implementations and produce the official state vector.
    """

    def __init__(self, *, records, output, features=None, d_sae=None, quota=None):
        upstream = load_upstream()
        from recipe_sandbox.pipeline.recipe_executor import build_default_operator_registry

        self._upstream = upstream
        self.records = list(records)
        self.quota = int(quota) if quota is not None else None
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.samples = _canonical_samples(self.records, features)
        self.registry = build_default_operator_registry()
        self._index = {row["id"]: row for row in self.records}
        cache = None
        d_sae = int(d_sae or 16)
        try:
            from recipe_sandbox.scoring.sparse_features import SparseFeatureCache

            cache = SparseFeatureCache.from_samples(self.samples, d_sae=d_sae)
        except Exception:
            cache = None
        self.state_computer = upstream["DataStateComputer"](
            self.samples,
            sparse_cache=cache,
            d_sae=d_sae,
        )

    def input_source_names(self, stage, split):
        return ["fixed_pool"]

    def run(self, recipe):
        samples = list(self.samples)
        traces = []
        feature_ops = {
            "ifd_filter": "ifd",
            "varentropy_filter": "varentropy",
            "ngram_entropy": "ngram_entropy",
            "action_object_branching": "action_object",
            "quality_filter": "quality",
            "mona_filter": "mona_scores",
            "sparse_mona_filter": "mona_scores",
        }
        for step in recipe.steps or ():
            if not getattr(step, "enabled", True):
                continue
            operator_name = step.resolved_operator_name
            required = feature_ops.get(operator_name)
            if required and not any(sample.metadata.extra.get(required) is not None for sample in samples):
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Recipe operator needs a declared feature; no zeros/defaults are substituted",
                    operator=operator_name,
                    feature=required,
                )
            operator = self.registry.create(operator_name, **dict(step.params or {}))
            samples = operator.apply(samples, task_context=recipe.task_context or {})
            trace = operator.get_trace()
            trace["state_after"] = self.state_computer.compute(samples).to_dict()
            traces.append(trace)
            if not samples:
                break
        if self.quota is not None:
            samples = samples[: self.quota]
        target = self.output / f"{recipe.recipe_name}.jsonl"
        write_jsonl(target, [self._index[sample.sample_id] for sample in samples])
        final_state = self.state_computer.compute(samples).to_dict()
        return SimpleNamespace(
            initial_state=self.state_computer.compute(self.samples).to_dict(),
            final_state=final_state,
            step_traces=traces,
            output_samples=len(samples),
            output_path=str(target.resolve()),
        )


class BrokerBackedEvaluator:
    """Upstream evaluator interface over our candidate-SFT/dev broker."""

    def __init__(self, *, broker, EvalResult):
        self.broker = broker
        self.EvalResult = EvalResult

    def evaluate(self, dataset_path, recipe_name, *, state_vector=None, task_names=None):
        ids = []
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.append(json.loads(line)["id"])
        started = time.perf_counter()
        metrics = self.broker.evaluate(
            recipe_name=recipe_name,
            ids=ids,
            state=state_vector or {},
            selection_hash=digest(ids),
        )
        elapsed_hours = (time.perf_counter() - started) / 3600.0
        return self.EvalResult(
            dev_score=float(metrics["score"]),
            train_cost_gpu_hours=float(metrics.get("train_cost_gpu_hours", elapsed_hours)),
            eval_cost_gpu_hours=float(metrics.get("eval_cost_gpu_hours", 0.0)),
            task_scores=dict(metrics.get("task_scores") or {}),
            extra={"recipe": recipe_name, "synthetic": bool(metrics.get("synthetic", False)), **dict(metrics.get("extra") or {})},
        )


class DeterministicAction:
    """Recorded/local action agent; real runs must pass upstream ActionLLM."""

    def __init__(self, RecipeConfig, RecipeStepConfig):
        self.RecipeConfig = RecipeConfig
        self.RecipeStepConfig = RecipeStepConfig
        self._iteration = 0
        self.calls = 0

    def propose_candidate_pool(self, *, current_recipe, n_candidates=5, pool_size=0, **_):
        self.calls += 1
        recipes = []
        for index in range(1, max(1, n_candidates)):
            total = max(1, int(pool_size * (0.9 - 0.1 * index)))
            recipes.append(
                self.RecipeConfig(
                    enabled=True,
                    recipe_name=f"local_edit_{self.calls}_{index}",
                    input_split="train",
                    input_stage="canonical",
                    steps=[
                        self.RecipeStepConfig(
                            operator="truncate_samples",
                            params={"total_samples": total},
                            enabled=True,
                            name="truncate",
                        )
                    ],
                )
            )
        return recipes

    def propose_restart_steps(self, *args, **kwargs):
        return []


class DeterministicFeedback:
    def __init__(self):
        self._iteration = 0

    def summarize_patterns(self, history):
        return ""


class DeterministicSelection:
    def __init__(self):
        self._iteration = 0

    def select_candidate(self, *, candidates, ucb_scores, **kwargs):
        best = max(range(len(candidates)), key=lambda index: ucb_scores[index])
        return SimpleNamespace(ranking=[best], rationale="deterministic ucb argmax", confidence=1.0)


class UpstreamMCTSRunner:
    def __init__(
        self,
        *,
        records,
        pool_ids,
        output,
        evaluator,
        features=None,
        action_generator=None,
        feedback_llm=None,
        selection_llm=None,
        max_evaluations=15,
        n_lhs_seeds=3,
        stagnation_patience=4,
        k_exploration=1.5,
        seed=42,
        quota=None,
        resume=False,
    ):
        self.upstream = load_upstream()
        self.records = list(records)
        self.pool_ids = tuple(pool_ids)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        RecipeConfig = self.upstream["RecipeConfig"]
        RecipeStepConfig = self.upstream["RecipeStepConfig"]
        self.executor = FixedPoolExecutor(records=self.records, output=self.output / "materialized", features=features, quota=quota)
        self.evaluator = evaluator
        self.action = action_generator or DeterministicAction(RecipeConfig, RecipeStepConfig)
        self.feedback = feedback_llm or DeterministicFeedback()
        self.selection = selection_llm or DeterministicSelection()
        self.max_evaluations = int(max_evaluations)
        self.n_lhs_seeds = int(n_lhs_seeds)
        self.stagnation_patience = int(stagnation_patience)
        self.k_exploration = float(k_exploration)
        self.seed = int(seed)
        self.resume = bool(resume)

    def run(self):
        manager = SimpleNamespace()
        engine = self.upstream["MCTSSearchLoop"](
            manager=manager,
            recipe_executor=self.executor,
            action_generator=self.action,
            evaluator=self.evaluator,
            catalog_path="",
            max_evaluations=self.max_evaluations,
            search_log_path=str(self.output / "search_log.jsonl"),
            k_exploration=self.k_exploration,
            n_lhs_seeds=self.n_lhs_seeds,
            pool_size=len(self.records),
            feedback_llm=self.feedback,
            selection_llm=self.selection,
            stagnation_patience=self.stagnation_patience,
        )
        if self.resume and (self.output / "search_log.jsonl").exists():
            engine.resume_from_log(str(self.output / "search_log.jsonl"))
        best = engine.search()
        materialized = self.executor.run(best.recipe)
        ids = []
        for line in Path(materialized.output_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.append(json.loads(line)["id"])
        identity = selection_identity(
            pool_sha256=digest(list(self.pool_ids)),
            selected_ids=ids,
            quota=len(ids),
            method="autoselection_k",
            algorithm="upstream_mcts_search",
            scorer={"engine": "MCTSSearchLoop", "lhs": self.n_lhs_seeds, "k_exploration": self.k_exploration},
            tokenizer_hashes=(),
            template_hash=None,
            extra={"recipe": best.recipe.recipe_name},
        )
        published = publish_selection_artifact(
            self.output / "selection",
            ids=ids,
            identity=identity,
            method="autoselection_k",
            metadata={"recipe": best.recipe.recipe_name, "synthetic": bool(getattr(best.eval_result, "extra", {}).get("synthetic", False)) if best.eval_result else False},
        )
        write_json(
            self.output / "search-summary.json",
            {
                "schema": "autoselection-upstream-v1",
                "evaluated": engine.completed_evaluations,
                "max_evaluations": engine.max_evaluations,
                "best_recipe": best.recipe.recipe_name,
                "score": best.score,
                "utility": best.utility,
                "history": len(engine.history),
                "selection": published,
            },
        )
        return {"best": best, "ids": ids, "identity": identity, "selection": published, "engine": engine}
