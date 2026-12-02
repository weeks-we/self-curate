"""Precomputed AutoSelection features over a frozen pool.

The upstream catalog uses MONA/SAE, IFD, varentropy, n-gram entropy and
action-object structure.  This module produces every feature that is computable
without an SAE; MONA/semdedup stay blocked.  Features are written as an
ID-keyed JSON file consumed by `autoselection_k`.
"""

from __future__ import annotations

import ast
import math
from collections import Counter

import json
from pathlib import Path

from ..common import digest, read_json, write_json
from ..errors import BaselineError, Codes

FEATURE_SCHEMA = "autoselection-features-v2"
FEATURE_SPECS = {
    "ifd": {
        "kind": "score", "operator": "ifd_filter", "path": "metadata.extra.ifd.score",
        "model_dependent": True, "algorithm": "superfiltering_ifd_v1",
    },
    "varentropy": {
        "kind": "score", "operator": "varentropy_filter", "path": "metadata.extra.varentropy.score",
        "model_dependent": True, "algorithm": "varentropy_v1",
    },
    "ngram_entropy": {
        "kind": "score", "operator": "ngram_entropy", "path": "metadata.extra.ngram_entropy.score",
        "model_dependent": False, "algorithm": "ngram_entropy_v1",
    },
    "action_object": {
        "kind": "score", "operator": "action_object_branching",
        "path": "metadata.extra.action_object.score", "model_dependent": False,
        "algorithm": "ast_branching_proxy_v1", "migration_approximation": True,
    },
    "quality": {
        "kind": "score", "operator": "quality_filter", "path": "metadata.extra.quality.score",
        "model_dependent": False, "algorithm": "declared_quality_score_v1",
    },
    "mona_scores": {
        "kind": "per_task_scores", "operator": "mona_filter",
        "path": "metadata.extra.mona_scores", "model_dependent": True,
        "algorithm": "mona_similarity_v1",
    },
    "mona_score": {
        "kind": "score", "operator": "mona_filter", "path": "metadata.extra.mona_score",
        "model_dependent": True, "algorithm": "mona_similarity_legacy_v1",
    },
    "sae_topk": {
        "kind": "sparse_vector", "operator": "sae_feature",
        "path": "metadata.extra.sae_topk", "model_dependent": True,
        "algorithm": "sae_topk_v1",
    },
    "similarities": {
        "kind": "per_task_scores", "operator": "mona_filter",
        "path": "metadata.extra.similarities", "model_dependent": True,
        "algorithm": "mona_similarity_v1",
    },
}
FEATURE_PATHS = {name: spec["path"] for name, spec in FEATURE_SPECS.items()}


def ngram_entropy(text, n=3):
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    total = sum(counts.values())
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def ast_branching(answer):
    """Structural complexity proxy for Python answers.

    Upstream's action-object branching is built from an execution graph; this is
    an explicit AST proxy: normalised node count plus call/branch variety.  It is
    recorded as a deviation and never called the original feature.
    """
    try:
        tree = ast.parse(answer)
    except (SyntaxError, ValueError):
        return None
    nodes = list(ast.walk(tree))
    if not nodes:
        return None
    calls = sum(1 for node in nodes if isinstance(node, ast.Call))
    branches = sum(
        1
        for node in nodes
        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.Match))
    )
    unique_names = len({node.id for node in nodes if isinstance(node, ast.Name)})
    return float(calls + branches + unique_nodes(nodes) ** 0.5 + unique_names / max(1, len(nodes)))


def unique_nodes(nodes):
    return len({type(node).__name__ for node in nodes})


def _score_map(values, pool, *, name):
    if values is None:
        return None
    if not isinstance(values, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Feature values must be an ID-keyed object", feature=name)
    unknown = sorted(set(values) - set(pool.ids))
    if unknown:
        raise BaselineError(Codes.INVALID_CONFIG, "Feature contains IDs outside the frozen pool", feature=name, ids=unknown[:5])
    result = {}
    for sample_id, value in values.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BaselineError(Codes.INVALID_SCORE, "Feature value is not numeric", feature=name, sample_id=sample_id)
        if not math.isfinite(float(value)):
            raise BaselineError(Codes.INVALID_SCORE, "Feature value is not finite", feature=name, sample_id=sample_id)
        result[sample_id] = float(value)
    return result


def _per_task_map(values, pool, *, name):
    if values is None:
        return None
    if not isinstance(values, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Per-task feature must be an ID-keyed object", feature=name)
    unknown = sorted(set(values) - set(pool.ids))
    if unknown:
        raise BaselineError(Codes.INVALID_CONFIG, "Per-task feature contains IDs outside the frozen pool", feature=name, ids=unknown[:5])
    result = {}
    for sample_id, tasks in values.items():
        if not isinstance(tasks, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "MONA feature must map task -> score", feature=name, sample_id=sample_id)
        row = {}
        for task, value in tasks.items():
            if value is None:
                continue
            if not isinstance(task, str) or not task or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise BaselineError(Codes.INVALID_SCORE, "MONA task/score is invalid", feature=name, sample_id=sample_id, task=task)
            row[task] = float(value)
        if row:
            result[sample_id] = row
    return result


def _sparse_map(values, pool):
    if values is None:
        return None
    if not isinstance(values, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE feature must be an ID-keyed object")
    unknown = sorted(set(values) - set(pool.ids))
    if unknown:
        raise BaselineError(Codes.INVALID_CONFIG, "SAE feature contains IDs outside the frozen pool", ids=unknown[:5])
    result = {}
    for sample_id, row in values.items():
        if not isinstance(row, dict) or not isinstance(row.get("indices"), list) or not isinstance(row.get("values"), list):
            raise BaselineError(Codes.INVALID_CONFIG, "SAE feature needs indices/values lists", sample_id=sample_id)
        if len(row["indices"]) != len(row["values"]) or not row["indices"]:
            raise BaselineError(Codes.INVALID_SCORE, "SAE feature index/value length mismatch", sample_id=sample_id)
        indices, scores = [], []
        for index, value in zip(row["indices"], row["values"]):
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise BaselineError(Codes.INVALID_SCORE, "SAE index must be a nonnegative integer", sample_id=sample_id)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise BaselineError(Codes.INVALID_SCORE, "SAE value must be finite numeric", sample_id=sample_id)
            indices.append(index)
            scores.append(float(value))
        result[sample_id] = {"indices": indices, "values": scores}
    return result


def _identity(value, *, default, model_dependent, name):
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Feature identity must be an object", feature=name)
    result = {**default, **value}
    result.setdefault("model_dependent", bool(model_dependent))
    if name in ("ngram_entropy", "action_object"):
        result.setdefault("model_independent", True)
    return result


def _block(name, values, *, identity, default_algorithm, model_dependent):
    spec = FEATURE_SPECS[name]
    return {
        "kind": spec["kind"],
        "operator": spec["operator"],
        "path": spec["path"],
        "model_dependent": bool(model_dependent),
        "algorithm": (identity or {}).get("algorithm", default_algorithm),
        "identity": _identity(identity, default={"algorithm": default_algorithm},
                              model_dependent=model_dependent, name=name),
        "values": values,
    }


def build_features(
    pool,
    *,
    ifd_scores=None,
    varentropy_scores=None,
    quality_scores=None,
    mona_scores=None,
    mona_score=None,
    sae_topk=None,
    similarities=None,
    output=None,
    ngram_size=3,
    producer=None,
    ifd_identity=None,
    varentropy_identity=None,
    quality_identity=None,
    mona_identity=None,
    mona_score_identity=None,
    sae_identity=None,
    similarities_identity=None,
):
    """Assemble the versioned AutoSelection feature manifest.

    Values stay in their native structures: scalar scores, per-task MONA score
    dictionaries, and SAE sparse vectors are not flattened into one shape.
    Missing values are omitted; the consumer rejects partial required inputs.
    """
    features = {}
    specs = {
        "ifd": (_score_map(ifd_scores, pool, name="ifd"), ifd_identity),
        "varentropy": (_score_map(varentropy_scores, pool, name="varentropy"), varentropy_identity),
        "quality": (_score_map(quality_scores, pool, name="quality"), quality_identity),
        "mona_scores": (_per_task_map(mona_scores, pool, name="mona_scores"), mona_identity),
        "mona_score": (_score_map(mona_score, pool, name="mona_score"), mona_score_identity),
        "sae_topk": (_sparse_map(sae_topk, pool), sae_identity),
        "similarities": (_per_task_map(similarities, pool, name="similarities"), similarities_identity),
    }
    for name, (values, identity) in specs.items():
        if values is not None:
            features[name] = _block(name, values, identity=identity,
                                    default_algorithm=FEATURE_SPECS[name]["algorithm"],
                                    model_dependent=FEATURE_SPECS[name]["model_dependent"])
    features["ngram_entropy"] = _block(
        "ngram_entropy",
        {sample_id: ngram_entropy(pool.answer(sample_id), ngram_size) for sample_id in pool.ids},
        identity={"algorithm": "ngram_entropy_v1", "n": int(ngram_size)},
        default_algorithm="ngram_entropy_v1", model_dependent=False,
    )
    branching = {}
    for sample_id in pool.ids:
        value = ast_branching(pool.answer(sample_id))
        if value is not None:
            branching[sample_id] = value
    if branching:
        features["action_object"] = _block(
            "action_object", branching,
            identity={"algorithm": "ast_branching_proxy_v1", "migration_approximation": True,
                      "definition": "AST node/call/branch proxy; not the upstream action-object execution graph"},
            default_algorithm="ast_branching_proxy_v1", model_dependent=False,
        )
    manifest = {
        "schema": FEATURE_SCHEMA,
        "pool": {"fingerprint": pool.fingerprint(), "ids": list(pool.ids), "count": len(pool)},
        "features": features,
        "counts": {name: len(block["values"]) for name, block in features.items()},
        "value_checksums": {name: digest(block["values"]) for name, block in features.items()},
        "producers": {
            "ifd": producer.get("ifd") if producer else None,
            "varentropy": producer.get("varentropy") if producer else None,
            "ngram_entropy": {"n": ngram_size, "definition": "shannon entropy of answer n-grams"},
            "action_object": {"definition": "AST proxy; migration approximation", "changes_algorithm": True},
        },
    }
    manifest["features_id"] = digest({k: v for k, v in manifest.items() if k != "features_id"})
    if output:
        write_json(output, manifest)
    return manifest


def load_manifest(source, pool, *, formal=False, expected_model=None, expected_tokenizer=None,
                  expected_template=None):
    payload = read_json(source) if isinstance(source, (str, Path)) else source
    if not isinstance(payload, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Feature manifest must be an object")
    if payload.get("schema") != FEATURE_SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG, "Formal AutoSelection needs a v2 feature manifest", schema=payload.get("schema"))
    body = {k: v for k, v in payload.items() if k != "features_id"}
    if payload.get("features_id") != digest(body):
        raise BaselineError(Codes.INTEGRITY, "Feature manifest identity hash mismatch")
    pool_block = payload.get("pool") or {}
    if pool_block.get("fingerprint") != pool.fingerprint() or list(pool_block.get("ids") or []) != list(pool.ids):
        raise BaselineError(Codes.STALE_CACHE, "Feature manifest belongs to a different pool or ID order")
    features = payload.get("features")
    if not isinstance(features, dict) or not features:
        raise BaselineError(Codes.INVALID_CONFIG, "Feature manifest has no features")
    for name, block in features.items():
        if name not in FEATURE_SPECS:
            raise BaselineError(Codes.INVALID_CONFIG, "Unsupported AutoSelection feature", feature=name)
        if not isinstance(block, dict) or block.get("path") != FEATURE_SPECS[name]["path"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Feature path differs from the locked upstream operator", feature=name)
        if block.get("kind") != FEATURE_SPECS[name]["kind"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Feature kind differs", feature=name)
        values = block.get("values")
        if not isinstance(values, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "Feature values are missing", feature=name)
        unknown = sorted(set(values) - set(pool.ids))
        if unknown:
            raise BaselineError(Codes.INVALID_CONFIG, "Feature contains unknown IDs", feature=name, ids=unknown[:5])
        if block.get("kind") == "score":
            for sample_id, value in values.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise BaselineError(Codes.INVALID_SCORE, "Feature score is not finite numeric", feature=name, sample_id=sample_id)
        elif block.get("kind") == "per_task_scores":
            for sample_id, row in values.items():
                if not isinstance(row, dict) or not row:
                    raise BaselineError(Codes.INVALID_SCORE, "MONA feature must be a nonempty task->score object", feature=name, sample_id=sample_id)
                for task, value in row.items():
                    if not isinstance(task, str) or not task or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        raise BaselineError(Codes.INVALID_SCORE, "MONA task/score is invalid", feature=name, sample_id=sample_id)
        elif block.get("kind") == "sparse_vector":
            for sample_id, row in values.items():
                if not isinstance(row, dict) or len(row.get("indices") or []) != len(row.get("values") or []) or not row.get("indices"):
                    raise BaselineError(Codes.INVALID_SCORE, "SAE sparse vector is invalid", feature=name, sample_id=sample_id)
        checksum = (payload.get("value_checksums") or {}).get(name)
        if checksum != digest(values):
            raise BaselineError(Codes.INTEGRITY, "Feature value checksum mismatch", feature=name)
        identity = block.get("identity")
        if not isinstance(identity, dict):
            raise BaselineError(Codes.INVALID_CONFIG, "Feature identity is missing", feature=name)
        if identity.get("algorithm") != FEATURE_SPECS[name]["algorithm"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Feature algorithm identity differs from the supported implementation",
                                feature=name, expected=FEATURE_SPECS[name]["algorithm"], actual=identity.get("algorithm"))
        model_dependent = bool(block.get("model_dependent") or FEATURE_SPECS[name]["model_dependent"])
        if formal and model_dependent:
            missing = [key for key in ("model_hash", "tokenizer_hash", "template_hash", "algorithm")
                       if identity.get(key) in (None, "")]
            if missing:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Model-dependent feature identity is incomplete", feature=name, missing=missing)
            for key, expected in (("model_hash", expected_model), ("tokenizer_hash", expected_tokenizer),
                                  ("template_hash", expected_template)):
                if expected is not None and identity.get(key) != expected:
                    raise BaselineError(Codes.STALE_CACHE, "Feature identity differs from the system model/tokenizer", feature=name, field=key)
        if formal and not model_dependent and identity.get("model_hash") not in (None, ""):
            raise BaselineError(Codes.INVALID_CONFIG, "Model-independent feature claims a model identity", feature=name)
    return payload


def step_operator_requires(features, operator):
    return any(block.get("operator") == operator for block in features.values())


def to_extra(manifest, sample_id):
    """Translate the manifest's native structures into upstream metadata.extra."""
    if manifest.get("schema") == FEATURE_SCHEMA:
        features = manifest.get("features") or {}
    else:
        # Legacy/test-only flat or nested maps.
        features = {name: {"kind": "score", "values": values, "path": FEATURE_PATHS.get(name),
                           "operator": FEATURE_SPECS.get(name, {}).get("operator")}
                    for name, values in (manifest or {}).items() if not name.startswith("_")}
    extra = {}
    for name, block in features.items():
        values = block.get("values") if isinstance(block, dict) and "values" in block else block
        if not isinstance(values, dict) or sample_id not in values:
            continue
        value = values[sample_id]
        if name == "mona_scores" or name == "similarities":
            extra[name] = dict(value) if isinstance(value, dict) else value
        elif name == "sae_topk":
            extra[name] = dict(value) if isinstance(value, dict) else value
        elif name == "action_object_branching":
            extra["action_object"] = value if isinstance(value, dict) else {"score": float(value)}
        elif isinstance(value, dict):
            extra[name] = dict(value)
        else:
            extra[name] = {"score": float(value)}
    return extra
