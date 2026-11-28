"""Deterministic execution of recipe steps over a frozen pool.

Every step takes and returns an *ordered* list of pool IDs.  Filters keep the
incoming order (so the pipeline trace is replayable); the quota adapter is the
only place that reorders, and it is applied once, before evaluation, so the
ranker sees the true training set.

State features are returned as a named dict plus a fixed-order numeric vector.
They are not claimed to be the upstream 18-D vector; the mapping is recorded in
``docs/baselines/deviations.md``.
"""

from __future__ import annotations

import hashlib
import math

from ..errors import BaselineError, Codes
from .recipe import OPERATOR_CATALOG, Recipe, defaults

STATE_ORDER = (
    "output_ratio",
    "input_rows",
    "output_rows",
    "mean_skill_count",
    "skill_entropy",
    "mean_answer_chars",
    "mean_ifd",
    "mean_varentropy",
    "unique_text_ratio",
)


def _normalized_text(text):
    return " ".join(text.split()).casefold()


def _shingles(text, n):
    tokens = _normalized_text(text).split()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _minhash_signature(shingles, num_perm, salt=0):
    signature = []
    for index in range(num_perm):
        best = None
        for shingle in shingles:
            value = int.from_bytes(
                hashlib.sha256(f"{salt}:{index}:{shingle}".encode("utf-8")).digest()[:8], "big"
            )
            best = value if best is None else min(best, value)
        signature.append(best if best is not None else 0)
    return tuple(signature)


def _jaccard(a: set, b: set):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _filter_by_feature(ids, scores, params, operator):
    merged = {**defaults(operator), **params}
    fraction = merged.get("fraction", 0.5)
    top_k = merged.get("top_k")
    threshold = merged.get("threshold")
    descending = merged.get("descending", True)
    keep_missing = merged.get("keep_missing_scores", False)

    scored = [i for i in ids if scores.get(i) is not None]
    missing = [i for i in ids if scores.get(i) is None]
    ordered = sorted(scored, key=lambda i: ((-scores[i] if descending else scores[i]), i))
    chosen = []
    for sample_id in ordered:
        value = scores[sample_id]
        if top_k is not None and len(chosen) >= top_k:
            break
        if threshold is not None:
            if descending and value < threshold:
                continue
            if not descending and value > threshold:
                continue
        chosen.append(sample_id)
    if top_k is None and threshold is None:
        keep = max(1, int(math.floor(fraction * len(ordered)))) if ordered else 0
        chosen = ordered[:keep]
    if keep_missing:
        chosen = chosen + missing
    trace = {
        "operator": operator,
        "input": len(ids),
        "scored": len(scored),
        "missing_scores": len(missing),
        "threshold": threshold,
        "top_k": top_k,
        "fraction": fraction,
        "descending": descending,
        "output": len(chosen),
    }
    return chosen, trace


def _dedup(ids, pool, params):
    merged = {**defaults("semantic_dedup"), **params}
    strategy = merged["strategy"]
    if strategy == "embedding_cosine":
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "embedding_cosine dedup needs per-sample embeddings; none are configured",
        )
    kept, signatures, seen_hashes = [], [], set()
    removed = 0
    for sample_id in ids:
        text = pool.answer(sample_id)
        if strategy == "exact":
            key = hashlib.sha256(_normalized_text(text).encode("utf-8")).hexdigest()
            if key in seen_hashes:
                removed += 1
                continue
            seen_hashes.add(key)
            kept.append(sample_id)
            continue
        shingles = _shingles(text, merged["ngram_size"])
        signature = _minhash_signature(shingles, merged["num_perm"])
        duplicate = False
        for previous in signatures:
            estimate = sum(1 for a, b in zip(previous, signature) if a == b) / len(signature)
            if estimate >= merged["jaccard_threshold"]:
                duplicate = True
                break
        if duplicate:
            removed += 1
            continue
        signatures.append(signature)
        kept.append(sample_id)
    return kept, {
        "operator": "semantic_dedup",
        "strategy": strategy,
        "jaccard_threshold": merged["jaccard_threshold"] if strategy == "minhash" else None,
        "input": len(ids),
        "output": len(kept),
        "removed": removed,
    }


def _state(ids, pool, *, input_rows, features):
    skills = {}
    answer_chars = []
    for sample_id in ids:
        example = pool.example(sample_id)
        answer_chars.append(example.answer_chars)
        for skill in example.skills:
            skills[skill] = skills.get(skill, 0) + 1
    total = sum(skills.values())
    entropy = 0.0
    if total:
        for count in skills.values():
            p = count / total
            entropy -= p * math.log(p, 2)

    def mean_of(name):
        values = [features.get(name, {}).get(i) for i in ids]
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else 0.0

    texts = {hashlib.sha256(_normalized_text(pool.answer(i)).encode("utf-8")).hexdigest() for i in ids}
    named = {
        "output_ratio": (len(ids) / input_rows) if input_rows else 0.0,
        "input_rows": input_rows,
        "output_rows": len(ids),
        "mean_skill_count": (sum(len(pool.example(i).skills) for i in ids) / len(ids)) if ids else 0.0,
        "skill_entropy": entropy,
        "mean_answer_chars": (sum(answer_chars) / len(answer_chars)) if answer_chars else 0.0,
        "mean_ifd": mean_of("ifd"),
        "mean_varentropy": mean_of("varentropy"),
        "unique_text_ratio": (len(texts) / len(ids)) if ids else 0.0,
    }
    return named, [float(named[key]) for key in STATE_ORDER]


def execute(recipe: Recipe, pool, features, *, union_lookup=None):
    """Run a validated recipe.  Returns ids/trace/features/costs."""
    ids = list(pool.ids)
    input_rows = len(ids)
    traces = []
    for step in recipe.steps:
        if not step.enabled:
            continue
        operator = step.operator
        spec = OPERATOR_CATALOG["operators"].get(operator)
        if spec is None or spec.get("blocked"):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Recipe step cannot execute without its assets",
                operator=operator,
            )
        if operator == "truncate_samples":
            merged = {**defaults(operator), **step.params}
            total = int(merged["total_samples"])
            before = len(ids)
            ids = ids[: total]
            traces.append({"operator": operator, "input": before, "output": len(ids), "total_samples": total})
        elif operator in ("ifd_filter", "varentropy_filter", "ngram_entropy", "action_object_branching", "mona_filter"):
            feature_name = spec["feature"]
            scores = features.get(feature_name)
            if scores is None:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Feature has not been prepared for this operator",
                    operator=operator,
                    feature=feature_name,
                )
            ids, trace = _filter_by_feature(ids, scores, step.params, operator)
            traces.append(trace)
        elif operator == "semantic_dedup":
            ids, trace = _dedup(ids, pool, step.params)
            traces.append(trace)
        elif operator == "union":
            source = step.params.get("source_recipe")
            if not union_lookup or source not in union_lookup:
                raise BaselineError(
                    Codes.INVALID_RECIPE,
                    "union source recipe is not available in this run",
                    source_recipe=source,
                )
            extra = [i for i in union_lookup[source] if i in pool]
            before = len(ids)
            seen = set(ids)
            ids = ids + [i for i in extra if i not in seen]
            traces.append({"operator": operator, "source_recipe": source, "input": before, "output": len(ids)})
        else:  # pragma: no cover - validated earlier
            raise BaselineError(Codes.INVALID_RECIPE, "Unhandled operator", operator=operator)
    named, vector = _state(ids, pool, input_rows=input_rows, features=features)
    return {
        "ids": ids,
        "trace": traces,
        "state": named,
        "state_vector": vector,
        "recipe_hash": recipe.hash(),
    }
