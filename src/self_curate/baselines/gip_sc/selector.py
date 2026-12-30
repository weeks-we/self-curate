"""GIP+SC static selector over a verified, target-model-independent vector cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from .binding import derive_synthetic_from_manifest, strict_synthetic
from .greedy import (ALGORITHM, DEFAULT_CHUNK_ROWS, NUMERIC_POLICY, TIE_BREAK,
                     greedy_residual, initial_residual, initial_scores)
from .vectors import (ShardVectorReader, digest, expected_identity_from_config,
                      load_vector_manifest)

IMPLEMENTATION = "self_curate.baselines.gip_sc.selector:GIPSCSelector"


def _first_difference(left, right, path=""):
    if type(left) is not type(right):
        return path or "root"
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}.{key}" if path else key
            other = _first_difference(left[key], right[key], f"{path}.{key}" if path else key)
            if other is not None:
                return other
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return path or "root"
        for index, (a, b) in enumerate(zip(left, right)):
            other = _first_difference(a, b, f"{path}[{index}]")
            if other is not None:
                return other
        return None
    return None if left == right else (path or "root")


def verify_vector_manifest_for_pool(pool, method_config, vector_manifest, *, formal=False):
    manifest, root = load_vector_manifest(vector_manifest)
    expected = expected_identity_from_config(pool, method_config)
    synthetic = derive_synthetic_from_manifest(manifest, formal=formal,
                                               context="selection vector manifest")
    expected_synthetic = strict_synthetic(expected.get("synthetic"),
                                          field="expected vector identity synthetic")
    config_enc = (method_config.get("encoder") if isinstance(method_config, dict) else None) or {}
    if "synthetic" not in config_enc:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "GIP+SC encoder config lacks explicit synthetic marker")
    config_synthetic = strict_synthetic(config_enc.get("synthetic"),
                                        field="methods.gip_sc.encoder.synthetic")
    if synthetic != expected_synthetic or synthetic != config_synthetic:
        raise BaselineError(Codes.STALE_CACHE, "Vector manifest synthetic identity differs from config",
                            manifest=synthetic, expected=expected_synthetic,
                            config=config_synthetic)
    if manifest.get("vector_identity") != expected:
        diff = _first_difference(manifest.get("vector_identity"), expected)
        raise BaselineError(Codes.STALE_CACHE, "Vector manifest identity differs from actual pool/config expectation",
                            first_difference=diff, expected_hash=digest(expected),
                            actual_hash=manifest.get("vector_identity_hash"))
    if list(manifest.get("ids") or []) != list(pool.ids):
        raise BaselineError(Codes.STALE_CACHE, "Vector manifest ordered IDs differ from actual pool")
    reader = ShardVectorReader(manifest, root)
    reader.validate_all_finite()
    return manifest, root, expected, reader


class GIPSCSelector:
    method = "gip_sc"
    selection_mode = "static"

    def __init__(self, *, vector_manifest, method_config=None, formal=False,
                 chunk_rows=DEFAULT_CHUNK_ROWS):
        self.vector_manifest = str(Path(vector_manifest))
        self.method_config = dict(method_config or {})
        self.formal = bool(formal)
        self.chunk_rows = int(chunk_rows)
        self.last_steps = []
        self._state = None

    def _params(self):
        cfg = self.method_config
        algorithm = str(cfg.get("algorithm") or ALGORITHM)
        if algorithm != ALGORITHM:
            raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC algorithm", algorithm=algorithm)
        lambda_value = cfg.get("lambda", 1.0)
        if isinstance(lambda_value, bool) or not isinstance(lambda_value, (int, float)):
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC lambda must be numeric")
        lambda_value = float(lambda_value)
        if not (0.0 <= lambda_value <= 1.0):
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC lambda must lie in [0,1]", value=lambda_value)
        tie_break = str(cfg.get("tie_break") or TIE_BREAK)
        if tie_break != TIE_BREAK:
            raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC tie-break rule", tie_break=tie_break)
        numeric = str(cfg.get("numeric_policy") or NUMERIC_POLICY)
        if numeric != NUMERIC_POLICY:
            raise BaselineError(Codes.INVALID_CONFIG, "Unsupported GIP+SC numeric policy", numeric_policy=numeric)
        return algorithm, lambda_value, tie_break, numeric

    def prepare(self, ctx):
        # Vector identity is verified against the actual PoolView in score().
        return None

    def score(self, pool, ctx):
        self._params()
        manifest, root, expected, reader = verify_vector_manifest_for_pool(
            pool, self.method_config, self.vector_manifest, formal=self.formal)
        residual = initial_residual(reader, chunk_rows=self.chunk_rows)
        values = initial_scores(reader, residual, chunk_rows=self.chunk_rows)
        table = ScoreTable(
            self.method,
            provenance={
                "initial_sc_formula": "g_i = x_i dot sum_j x_j (includes self; row-sum Gram score)",
                "initial_scores_are_not_final_ranking": True,
                "vector_manifest": str((Path(root) / 'manifest.json').resolve()),
                "vector_manifest_hash": manifest.get("manifest_hash"),
                "vector_identity_hash": manifest.get("vector_identity_hash"),
                "numeric_policy": NUMERIC_POLICY,
                "vector_dtype": "float32",
                "compute_dtype": "float64",
                "reference_model_independent": True,
            },
        )
        for sample_id, value in zip(reader.ids, values):
            table.set(sample_id, float(value), valid=True,
                      provenance={"initial_sc": float(value)})
        self._state = {
            "manifest": manifest, "root": root, "expected": expected,
            "reader": reader, "residual": residual, "initial": values,
        }
        return table

    def select(self, scores, pool, ctx):
        scores.require_all(pool.ids)
        algorithm, lambda_value, tie_break, numeric = self._params()
        if self._state is None:
            self.score(pool, ctx)
        state = self._state
        manifest, root, reader = state["manifest"], state["root"], state["reader"]
        if list(reader.ids) != list(pool.ids):
            raise BaselineError(Codes.STALE_CACHE, "Vector manifest IDs changed after scoring")
        quota = ctx.quota
        if isinstance(quota, bool) or not isinstance(quota, int) or quota < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "GIP+SC K/quota must be a positive integer", quota=quota)
        if quota > len(pool):
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "GIP+SC K exceeds the frozen pool",
                                requested=quota, eligible=len(pool))
        result = greedy_residual(
            reader, k=quota, lambda_=lambda_value, chunk_rows=self.chunk_rows,
            collect_steps=True, initial=state["initial"], residual=state["residual"],
        )
        # Initial score values reported by ScoreTable must be exactly the values
        # used to define initial SC, though final order comes only from greedy.
        max_score_diff = max(
            (abs(scores.score(sample_id) - float(result.initial_scores[index]))
             for index, sample_id in enumerate(reader.ids)), default=0.0)
        if max_score_diff > 1e-9:
            raise BaselineError(Codes.INTEGRITY, "ScoreTable initial SC differs from vector computation",
                                max_abs_error=max_score_diff)
        steps = [dict(step) for step in result.steps]
        self.last_steps = steps
        order_hash = digest(list(result.ids))
        selected_set_hash = digest(sorted(result.ids))
        artifacts = {
            "gip_sc": {
                "algorithm": algorithm,
                "lambda": lambda_value,
                "k": quota,
                "tie_break": tie_break,
                "numeric_policy": numeric,
                "vector_manifest": str((Path(root) / "manifest.json").resolve()),
                "vector_manifest_hash": manifest.get("manifest_hash"),
                "vector_identity_hash": manifest.get("vector_identity_hash"),
                "ordered_ids_sha256": order_hash,
                "selected_set_sha256": selected_set_hash,
                "initial_sc_formula": "X @ (X.T @ ones(N))",
                "steps_file": "gip-sc-steps.jsonl",
                "steps_count": len(steps),
                "steps_sha256": digest(steps),
                "final_residual_norm2": result.residual_norm2,
                "numeric_precision_note": "float32 vectors, sequential float64 residual, global chunk scan",
                "cache_reuse_scope": "target-model-independent same domain/canonical pool/input view/encoder/algorithm/K",
                "steps_preview": steps[:2] + (steps[-1:] if len(steps) > 2 else []),
            }
        }
        counts = Counts(
            candidate_unique_ids=len(pool),
            selected_unique_ids=len(result.ids),
            scored_tokens=int((manifest.get("metrics") or {}).get(
                "effective_token_lengths", {}).get("sum") or 0),
        )
        deviations = (
            "gip_sc_input_adaptation:" + str(manifest.get("input_view")),
            "gip_sc_math_answer_excluded_by_default" if manifest.get("input_view") == "paper_v1" else "gip_sc_math_answer_included",
            "gip_sc_selection_order_is_greedy_not_initial_sc_ranking",
            "gip_sc_shared_across_target_models_no_target_tokenizer_in_vector_identity",
        )
        return StaticSelection(
            scores, result.ids, counts=counts, deviations=deviations, artifacts=artifacts,
        )
