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

import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from ..common import digest, read_json, sha256_file, write_json, write_jsonl
from ..errors import BaselineError, Codes
from ..reuse import selection_identity, tokenization_identity_from_rows
from ..selection_artifact import publish_selection_artifact
from . import upstream_lock
from .features import FEATURE_PATHS, to_extra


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


def _recipe_identity(recipe):
    steps = []
    for step in recipe.steps or ():
        steps.append({
            "operator": getattr(step, "resolved_operator_name", None) or step.operator,
            "params": dict(step.params or {}),
            "enabled": bool(getattr(step, "enabled", True)),
        })
    return digest({"recipe_name": recipe.recipe_name, "steps": steps})


def _content_checksum(row):
    return digest(row)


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
        if features:
            extra.update(to_extra(features, row["id"]))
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
    """Upstream executor with immutable, evaluated materialization receipts."""

    # operator -> the exact upstream metadata path it reads.
    FEATURE_PATHS_BY_OPERATOR = {
        "ifd_filter": FEATURE_PATHS["ifd"],
        "varentropy_filter": FEATURE_PATHS["varentropy"],
        "ngram_entropy": FEATURE_PATHS["ngram_entropy"],
        "action_object_branching": FEATURE_PATHS["action_object"],
        "quality_filter": FEATURE_PATHS["quality"],
        "mona_filter": FEATURE_PATHS["mona_scores"],
        "sparse_mona_filter": FEATURE_PATHS["mona_scores"],
    }

    def __init__(self, *, records, output, features=None, d_sae=None, quota=None, pool_fingerprint=None):
        upstream = load_upstream()
        from recipe_sandbox.pipeline.recipe_executor import build_default_operator_registry

        self._upstream = upstream
        self.records = list(records)
        self.quota = int(quota) if quota is not None else None
        self.pool_ids = tuple(row["id"] for row in self.records)
        self.pool_fingerprint = pool_fingerprint or digest(list(self.pool_ids))
        self.feature_manifest = features
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.samples = _canonical_samples(self.records, features)
        self.registry = build_default_operator_registry()
        self._index = {row["id"]: row for row in self.records}
        self._materialization_seq = 0
        self.evaluation_closed = False
        for manifest_path in sorted(self.output.glob("materialization-*.manifest.json")):
            try:
                self._materialization_seq = max(
                    self._materialization_seq,
                    int(manifest_path.name.split("-")[1]),
                )
            except (IndexError, ValueError):
                continue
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

    @staticmethod
    def _path_value(sample, path):
        value = sample
        for part in path.split("."):
            if value is None:
                return None
            if isinstance(value, dict):
                value = value.get(part)
            else:
                value = getattr(value, part, None)
        return value

    def _require_features(self, samples, operator_name):
        paths = [self.FEATURE_PATHS_BY_OPERATOR[operator_name]] if operator_name in self.FEATURE_PATHS_BY_OPERATOR else []
        if operator_name in ("mona_filter", "sparse_mona_filter"):
            paths = [FEATURE_PATHS["mona_scores"], FEATURE_PATHS["mona_score"], FEATURE_PATHS["similarities"]]
        if not paths:
            return
        missing = [sample.sample_id for sample in samples
                   if all(self._path_value(sample, path) is None for path in paths)]
        if missing:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Recipe operator input is missing a required feature; no row may be silently dropped",
                operator=operator_name,
                feature="/".join(paths),
                missing=len(missing),
                examples=missing[:5],
            )

    def _materialization_manifest_path(self, data_path):
        return Path(data_path).with_suffix(".manifest.json")

    def resolve(self, data_path, *, recipe=None):
        """Validate one materialized candidate and return its exact receipt."""
        data_path = Path(data_path)
        if not data_path.is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Evaluated candidate artifact is missing", path=str(data_path))
        manifest_path = self._materialization_manifest_path(data_path)
        if not manifest_path.is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Evaluated candidate manifest is missing", path=str(manifest_path))
        manifest = read_json(manifest_path)
        if manifest.get("schema") != "autoselection-materialization-v1":
            raise BaselineError(Codes.INTEGRITY, "Unsupported candidate materialization schema", path=str(manifest_path))
        if sha256_file(data_path) != manifest.get("file_sha256"):
            raise BaselineError(Codes.INTEGRITY, "Evaluated candidate file was modified", path=str(data_path))
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [row.get("id") for row in rows]
        if ids != list(manifest.get("ids") or []):
            raise BaselineError(Codes.INTEGRITY, "Evaluated candidate ID order changed", path=str(data_path))
        if len(ids) != len(set(ids)):
            raise BaselineError(Codes.INTEGRITY, "Evaluated candidate has duplicate IDs", path=str(data_path))
        if any(sample_id not in self._index for sample_id in ids):
            raise BaselineError(Codes.INTEGRITY, "Evaluated candidate contains an ID outside the frozen pool", path=str(data_path))
        if self.quota is not None and len(ids) != self.quota:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Evaluated candidate is not exact-K", expected=self.quota, actual=len(ids))
        for sample_id, row in zip(ids, rows):
            if _content_checksum(self._index[sample_id]) != manifest["content_checksums"].get(sample_id):
                raise BaselineError(Codes.INTEGRITY, "Evaluated candidate content checksum changed", sample_id=sample_id)
            if _content_checksum(row) != manifest["content_checksums"].get(sample_id):
                raise BaselineError(Codes.INTEGRITY, "Evaluated candidate row content changed", sample_id=sample_id)
        if manifest.get("pool_fingerprint") != self.pool_fingerprint:
            raise BaselineError(Codes.STALE_CACHE, "Evaluated candidate belongs to another frozen pool", path=str(data_path))
        if recipe is not None and manifest.get("recipe_identity") != _recipe_identity(recipe):
            raise BaselineError(Codes.STALE_CACHE, "Evaluated candidate recipe identity changed", path=str(data_path))
        return {**manifest, "path": str(data_path.resolve()), "manifest_path": str(manifest_path.resolve())}

    def run(self, recipe):
        if self.evaluation_closed:
            raise BaselineError(
                Codes.INTEGRITY,
                "Candidate evaluation is closed; finalization must reuse the evaluated materialization",
                recipe=recipe.recipe_name,
            )
        samples = [copy.deepcopy(sample) for sample in self.samples]
        traces = []
        for step in recipe.steps or ():
            if not getattr(step, "enabled", True):
                continue
            operator_name = step.resolved_operator_name
            self._require_features(samples, operator_name)
            operator = self.registry.create(operator_name, **dict(step.params or {}))
            samples = operator.apply(samples, task_context=recipe.task_context or {})
            trace = operator.get_trace()
            trace["state_after"] = self.state_computer.compute(samples).to_dict()
            traces.append(trace)
            if not samples:
                break
        initial_state = self.state_computer.compute(self.samples).to_dict()
        if self.quota is not None:
            samples = samples[: self.quota]
        if self.quota is not None and len(samples) != self.quota:
            return SimpleNamespace(
                initial_state=initial_state,
                final_state=self.state_computer.compute(samples).to_dict(),
                step_traces=traces,
                output_samples=0,
                output_path="",
                materialization=None,
                rejection={
                    "reason": "EXACT_K_REQUIRED",
                    "operator_recipe": recipe.recipe_name,
                    "expected": self.quota,
                    "actual": len(samples),
                },
            )
        ids = [sample.sample_id for sample in samples]
        if len(ids) != len(set(ids)) or any(sample_id not in self._index for sample_id in ids):
            raise BaselineError(Codes.INTEGRITY, "Materialized candidate IDs are duplicate or outside the pool")
        checksums = {sample_id: _content_checksum(self._index[sample_id]) for sample_id in ids}
        recipe_identity = _recipe_identity(recipe)
        self._materialization_seq += 1
        sequence = self._materialization_seq
        materialization_id = digest({
            "sequence": sequence,
            "recipe_identity": recipe_identity,
            "pool_fingerprint": self.pool_fingerprint,
            "ids": ids,
            "content_checksums": checksums,
        })
        target = self.output / f"materialization-{sequence:04d}-{materialization_id[:16]}.jsonl"
        write_jsonl(target, [self._index[sample_id] for sample_id in ids])
        manifest = {
            "schema": "autoselection-materialization-v1",
            "materialization_id": materialization_id,
            "sequence": sequence,
            "recipe_name": recipe.recipe_name,
            "recipe_identity": recipe_identity,
            "pool_fingerprint": self.pool_fingerprint,
            "pool_ids_sha256": digest(list(self.pool_ids)),
            "ids": ids,
            "ids_sha256": digest(ids),
            "content_checksums": checksums,
            "content_checksums_sha256": digest(checksums),
            "file_sha256": sha256_file(target),
            "selection_hash": digest({"ids": ids, "content_checksums": checksums,
                                      "recipe_identity": recipe_identity,
                                      "pool_fingerprint": self.pool_fingerprint}),
            "quota": self.quota if self.quota is not None else len(ids),
            "created_unix": int(time.time()),
        }
        write_json(self._materialization_manifest_path(target), manifest)
        return SimpleNamespace(
            initial_state=initial_state,
            final_state=self.state_computer.compute(samples).to_dict(),
            step_traces=traces,
            output_samples=len(samples),
            output_path=str(target.resolve()),
            materialization={**manifest, "path": str(target.resolve())},
        )


class BrokerBackedEvaluator:
    """Upstream evaluator interface over the candidate-SFT/dev broker.

    ``executor`` resolves the exact on-disk materialization that the broker is
    about to train/evaluate.  The resolved receipt is returned in ``extra`` so the
    search log, candidate job, and final selection all bind the same ordered IDs.
    """

    def __init__(self, *, broker, EvalResult, executor=None, quota=None):
        self.broker = broker
        self.EvalResult = EvalResult
        self.executor = executor
        self.quota = int(quota) if quota is not None else None

    def evaluate(self, dataset_path, recipe_name, *, state_vector=None, task_names=None):
        artifact = None
        ids = []
        if dataset_path:
            rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
            ids = [row.get("id") for row in rows]
        if self.executor is not None:
            artifact = self.executor.resolve(dataset_path)
            ids = list(artifact["ids"])
        if not ids or len(ids) != len(set(ids)):
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Candidate evaluation needs unique ordered IDs")
        if self.quota is not None and len(ids) != self.quota:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Candidate evaluation is not exact-K", expected=self.quota, actual=len(ids))
        selection_hash = artifact["selection_hash"] if artifact else digest(ids)
        started = time.perf_counter()
        kwargs = {
            "recipe_name": recipe_name,
            "ids": ids,
            "state": state_vector or {},
            "selection_hash": selection_hash,
        }
        # Test doubles may have the older four-argument signature; production
        # BrokerEvaluator accepts and records the artifact.
        import inspect

        if "artifact" in inspect.signature(self.broker.evaluate).parameters:
            kwargs["artifact"] = artifact
        metrics = self.broker.evaluate(**kwargs)
        elapsed_hours = (time.perf_counter() - started) / 3600.0
        extra = {
            "recipe": recipe_name,
            "synthetic": bool(metrics.get("synthetic", False)),
            **dict(metrics.get("extra") or {}),
        }
        if artifact is not None:
            extra["materialization"] = artifact
        return self.EvalResult(
            dev_score=float(metrics["score"]),
            train_cost_gpu_hours=float(metrics.get("train_cost_gpu_hours", elapsed_hours)),
            eval_cost_gpu_hours=float(metrics.get("eval_cost_gpu_hours", 0.0)),
            task_scores=dict(metrics.get("task_scores") or {}),
            extra=extra,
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
        pool_fingerprint=None,
        resume=False,
        model=None,
        domain=None,
        profile="transferred_core",
        config_hash=None,
        upstream_commit=None,
    ):
        self.upstream = load_upstream()
        self.records = list(records)
        self.pool_ids = tuple(pool_ids)
        self.pool_fingerprint = pool_fingerprint or digest(list(self.pool_ids))
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        RecipeConfig = self.upstream["RecipeConfig"]
        RecipeStepConfig = self.upstream["RecipeStepConfig"]
        self.executor = FixedPoolExecutor(records=self.records, output=self.output / "materialized",
                                          features=features, quota=quota,
                                          pool_fingerprint=self.pool_fingerprint)
        self.evaluator = evaluator
        if hasattr(self.evaluator, "executor") and self.evaluator.executor is None:
            self.evaluator.executor = self.executor
            if hasattr(self.evaluator, "quota"):
                self.evaluator.quota = self.executor.quota
        self.action = action_generator or DeterministicAction(RecipeConfig, RecipeStepConfig)
        self.feedback = feedback_llm or DeterministicFeedback()
        self.selection = selection_llm or DeterministicSelection()
        self.max_evaluations = int(max_evaluations)
        self.n_lhs_seeds = int(n_lhs_seeds)
        self.stagnation_patience = int(stagnation_patience)
        self.k_exploration = float(k_exploration)
        self.seed = int(seed)
        self.resume = bool(resume)
        self.model = model or "target_model"
        self.domain = domain or (records[0].get("domain") if records else None)
        self.profile = profile or "transferred_core"
        self.config_hash = config_hash
        self.upstream_commit = upstream_commit
        self.run_dir = self.output

    def _best_artifact(self, best):
        extra = getattr(getattr(best, "eval_result", None), "extra", None) or {}
        artifact = extra.get("materialization")
        if not artifact:
            log_path = self.output / "search_log.jsonl"
            if log_path.is_file():
                records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                matches = []
                for record in records:
                    if record.get("recipe_name") != best.recipe.recipe_name:
                        continue
                    candidate = (record.get("eval_extra") or {}).get("materialization")
                    if candidate:
                        matches.append((int(record.get("evaluation_index") or 0), candidate))
                if matches:
                    # Prefer the evaluation index restored by the upstream log;
                    # otherwise use the last persisted evaluation of that recipe.
                    wanted = int(getattr(best, "evaluation_index", 0) or 0)
                    exact = [row for row in matches if row[0] == wanted]
                    artifact = (exact or matches)[-1][1]
        if not artifact:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Best AutoSelection candidate has no persisted evaluated materialization; refusing to re-run the recipe",
                recipe=best.recipe.recipe_name,
            )
        path = artifact.get("path")
        if not path:
            raise BaselineError(Codes.INTEGRITY, "Persisted candidate materialization has no path")
        return self.executor.resolve(path, recipe=best.recipe)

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
        stop_path = self.output / "search-stop.json"
        prior_stop = read_json(stop_path) if stop_path.is_file() else None
        search_stop = prior_stop
        if self.resume and prior_stop is not None:
            # A saved local-policy stop is terminal for this output directory;
            # never spend hidden retry budget on resume.  Use the verified
            # persisted evaluations and publish their historical best.
            history = list(getattr(engine, "history", []) or [])
            if not history:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Saved AutoSelection search stop has no persisted evaluated candidate",
                    stop=prior_stop,
                )
            best = max(history, key=lambda c: (getattr(c, "score", 0.0),
                                               getattr(c.recipe, "recipe_name", "")))
        else:
            try:
                best = engine.search()
            except Exception as exc:
                from .llm_budget import PolicyResponseError

                if not isinstance(exc, PolicyResponseError):
                    raise
                history = list(getattr(engine, "history", []) or [])
                search_stop = {
                    "schema": "autoselection-search-stop-v1",
                    "reason": "local_policy_failure",
                    "stage": "upstream_search",
                    "code": getattr(exc, "code", type(exc).__name__),
                    "detail": str(exc)[:1000],
                    "evaluated": int(getattr(engine, "completed_evaluations", 0)),
                    "max_evaluations": self.max_evaluations,
                    "history_entries": len(history),
                    "best_recipe": (max(history, key=lambda c: getattr(c, "score", 0.0)).recipe.recipe_name
                                    if history else None),
                    "not_retried_automatically": True,
                    "saved_unix": int(time.time()),
                }
                write_json(stop_path, search_stop)
                write_json(self.output / "search-state.json", {
                    "schema": "autoselection-upstream-state-v1",
                    "max_evaluations": self.max_evaluations,
                    "n_lhs_seeds": self.n_lhs_seeds,
                    "stagnation_patience": self.stagnation_patience,
                    "seed": self.seed,
                    "evaluated": int(getattr(engine, "completed_evaluations", 0)),
                    "history_entries": len(history),
                    "search_stop": search_stop,
                })
                if not history:
                    raise BaselineError(
                        Codes.BLOCKED_RESOURCE,
                        "AutoSelection local policy failed before any evaluated historical best existed",
                        stop=search_stop,
                    ) from exc
                best = max(history, key=lambda c: getattr(c, "score", 0.0))
        self.executor.evaluation_closed = True
        # The evaluated artifact is the authority.  Never re-run the recipe: its
        # random operators may produce a different subset.
        artifact = self._best_artifact(best)
        ids = list(artifact["ids"])
        if self.executor.quota is not None and len(ids) != self.executor.quota:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Evaluated best candidate did not produce the exact-K ordered batch",
                expected=self.executor.quota,
                actual=len(ids),
            )
        if len(set(ids)) != len(ids):
            raise BaselineError(Codes.INTEGRITY, "Evaluated best candidate contains duplicate IDs")
        agent_models = {}
        for name, agent in (("action", self.action), ("feedback", self.feedback), ("selection", self.selection)):
            client = getattr(agent, "client", None)
            model = getattr(client, "model", None)
            if model:
                agent_models[name] = model
        tokenizer_hashes, template_hash = tokenization_identity_from_rows(self.records)
        feature_manifest = self.executor.feature_manifest if isinstance(self.executor.feature_manifest, dict) else {}
        features_identity = feature_manifest.get("features_id") if isinstance(feature_manifest.get("features_id"), str) else None
        identity = selection_identity(
            pool_sha256=self.pool_fingerprint,
            selected_ids=ids,
            quota=len(ids),
            method="autoselection_k",
            algorithm="upstream_mcts_search",
            scorer={"engine": "MCTSSearchLoop", "lhs": self.n_lhs_seeds, "k_exploration": self.k_exploration,
                    "agent_models": agent_models},
            tokenizer_hashes=tokenizer_hashes,
            template_hash=template_hash,
            extra={
                "recipe": best.recipe.recipe_name,
                "recipe_identity": artifact["recipe_identity"],
                "materialization_id": artifact["materialization_id"],
                "materialization_path": artifact["path"],
                "materialization_sha256": artifact["file_sha256"],
                "evaluated_ids_sha256": artifact["ids_sha256"],
                "materialization_selection_hash": artifact["selection_hash"],
                "evaluation_index": getattr(best, "evaluation_index", None),
                "max_evaluations": self.max_evaluations,
                "n_lhs_seeds": self.n_lhs_seeds,
                "stagnation_patience": self.stagnation_patience,
                "seed": self.seed,
                "features_identity": features_identity,
                "features_sha256": features_identity or digest(feature_manifest),
            },
        )
        synthetic = bool(getattr(best.eval_result, "extra", {}).get("synthetic", False)) if best.eval_result else False
        published = publish_selection_artifact(
            self.output / "selection",
            ids=ids,
            identity=identity,
            method="autoselection_k",
            metadata={"recipe": best.recipe.recipe_name,
                      "synthetic": synthetic,
                      "search_stop": search_stop,
                      "materialization_id": artifact["materialization_id"],
                      "materialization_path": artifact["path"],
                      "materialization_sha256": artifact["file_sha256"],
                      "evaluated_ids_sha256": artifact["ids_sha256"]},
        )
        commit = self.upstream_commit
        if not commit:
            try:
                commit = read_json(upstream_lock.LOCK).get("commit")
            except Exception:
                commit = None
        noted = list(getattr(engine, "history", []) or [])
        log_path = self.output / "search_log.jsonl"
        scores_hash = digest({
            "search_hash": digest({
                "best": artifact["selection_hash"],
                "history": [[getattr(c.recipe, "recipe_name", None), getattr(c, "score", None),
                             getattr(c, "evaluation_index", None)] for c in noted],
            }),
            "search_log_sha256": sha256_file(log_path) if log_path.is_file() else None,
            "materialization_sha256": artifact["file_sha256"],
        })
        write_jsonl(self.output / "selected_ids.jsonl",
                    [{"sample_id": sample_id} for sample_id in ids])
        receipt = {
            "schema": "baseline-selection-v1",
            "method": "autoselection_k",
            "status": "completed",
            "profile": self.profile,
            "domain": self.domain,
            "model": self.model,
            "seed": self.seed,
            "quota": len(ids),
            "pool_hash": self.pool_fingerprint,
            "pool_rows": len(self.records),
            "scores_hash": scores_hash,
            "selection_mode": "static_searched",
            "upstream_commit": commit,
            "config_hash": self.config_hash,
            "ids": ids,
            "selected_unique_ids": len(ids),
            "counts": {"candidate_unique_ids": len(self.records),
                       "selected_unique_ids": len(ids)},
            "costs": {"search_cost": float(getattr(engine, "cumulative_cost", 0.0) or 0.0),
                      "basis": "search_engine_tracked_hours; candidate SFT/dev receipts and API ledger separate"},
            "deviations": [
                "autoselection.exact_k_terminal_cap",
                "autoselection.materialization_order_preserved",
                "autoselection.upstream_mcts_loop",
            ] + (["autoselection.local_policy_stop_preserved_historical_best"]
                 if search_stop else []),
            "artifacts": {
                "synthetic": synthetic,
                "materialization": {
                    "materialization_id": artifact["materialization_id"],
                    "path": artifact["path"],
                    "manifest_path": artifact["manifest_path"],
                    "file_sha256": artifact["file_sha256"],
                    "ids_sha256": artifact["ids_sha256"],
                    "selection_hash": artifact["selection_hash"],
                    "recipe_identity": artifact["recipe_identity"],
                },
                "search_log": str(log_path.resolve()) if log_path.is_file() else None,
                "search_stop": str(stop_path.resolve()) if stop_path.is_file() else None,
            },
            "synthetic": synthetic,
        }
        receipt["receipt_hash"] = digest(receipt)
        write_json(self.output / "selection_receipt.json", receipt)
        write_json(self.output / "identity.json", identity)
        write_json(self.output / "search-state.json", {
            "schema": "autoselection-upstream-state-v1",
            "max_evaluations": self.max_evaluations,
            "n_lhs_seeds": self.n_lhs_seeds,
            "stagnation_patience": self.stagnation_patience,
            "seed": self.seed,
            "evaluated": int(getattr(engine, "completed_evaluations", 0)),
            "history_entries": len(getattr(engine, "history", []) or []),
            "best_recipe": best.recipe.recipe_name,
            "search_stop": search_stop,
            "selection_identity_hash": identity["identity_hash"],
            "receipt_hash": receipt["receipt_hash"],
        })
        write_json(
            self.output / "search-summary.json",
            {
                "schema": "autoselection-upstream-v1",
                "status": "completed_with_search_stop" if search_stop else "completed",
                "evaluated": engine.completed_evaluations,
                "max_evaluations": engine.max_evaluations,
                "best_recipe": best.recipe.recipe_name,
                "score": best.score,
                "utility": best.utility,
                "history": len(engine.history),
                "search_stop": search_stop,
                "materialization": {
                    "id": artifact["materialization_id"],
                    "path": artifact["path"],
                    "manifest_path": artifact["manifest_path"],
                    "file_sha256": artifact["file_sha256"],
                    "ids_sha256": artifact["ids_sha256"],
                    "selection_hash": artifact["selection_hash"],
                    "recipe_identity": artifact["recipe_identity"],
                },
                "selection": published,
                "receipt": str((self.output / "selection_receipt.json").resolve()),
                "reused_evaluated_artifact": True,
            },
        )
        return {"best": best, "ids": ids, "identity": identity, "selection": published,
                "engine": engine, "search_stop": search_stop}
