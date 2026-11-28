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

from ..common import digest, write_json
from ..errors import BaselineError, Codes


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


def build_features(pool, *, ifd_scores=None, varentropy_scores=None, output=None, ngram_size=3, producer=None):
    """Assemble the feature dict; missing modalities are omitted, not zero-filled."""
    features = {}
    if ifd_scores is not None:
        features["ifd"] = {sample_id: float(value) for sample_id, value in ifd_scores.items() if value is not None}
    if varentropy_scores is not None:
        features["varentropy"] = {
            sample_id: float(value) for sample_id, value in varentropy_scores.items() if value is not None
        }
    features["ngram_entropy"] = {
        sample_id: ngram_entropy(pool.answer(sample_id), ngram_size) for sample_id in pool.ids
    }
    branching = {}
    for sample_id in pool.ids:
        value = ast_branching(pool.answer(sample_id))
        if value is not None:
            branching[sample_id] = value
    if branching:
        features["action_object_branching"] = branching
    manifest = {
        "schema": "baseline-features-v1",
        "features": features,
        "counts": {name: len(values) for name, values in features.items()},
        "producers": {
            "ifd": producer.get("ifd") if producer else None,
            "varentropy": producer.get("varentropy") if producer else None,
            "ngram_entropy": {"n": ngram_size, "definition": "shannon entropy of answer n-grams"},
            "action_object_branching": {
                "definition": "AST node/call/branch proxy; not the upstream MONA action-object graph",
                "changes_algorithm": True,
            },
        },
        "pool_fingerprint": pool.fingerprint(),
    }
    manifest["features_id"] = digest({name: sorted(values) for name, values in features.items()})
    if output:
        write_json(output, manifest)
    return manifest


def load(path):
    from ..common import read_json

    payload = read_json(path)
    if payload.get("schema") != "baseline-features-v1":
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported feature file", path=str(path))
    if not payload.get("features"):
        raise BaselineError(Codes.INVALID_CONFIG, "Feature file is empty", path=str(path))
    return payload["features"], payload
