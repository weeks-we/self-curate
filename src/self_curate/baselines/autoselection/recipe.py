"""Recipe model and a vendored subset of the upstream ``operator_catalog.yaml``.

Only operators whose inputs this project can actually compute are enabled.  The
SAE-based operators keep their upstream names and parameter ranges but are
marked ``blocked``: a recipe that uses them is rejected with
``BLOCKED_RESOURCE`` instead of being executed with zero-filled features.

Catalog block fields are ``type``, ``default``, ``range``/``choices``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..common import digest
from ..errors import BaselineError, Codes

OPERATOR_CATALOG = {
    "version": "v4-subset",
    "operators": {
        "truncate_samples": {
            "family": "dataset_size_control",
            "params": {
                "total_samples": {"type": "int", "default": 10000, "range": [500, 100000]},
            },
        },
        "ifd_filter": {
            "family": "precomputed_feature_filters",
            "params": {
                "fraction": {"type": "float", "default": 0.5, "range": [0.05, 1.0]},
                "descending": {"type": "bool", "default": True},
            },
            "feature": "ifd",
        },
        "ngram_entropy": {
            "family": "precomputed_feature_filters",
            "params": {
                "fraction": {"type": "float", "default": 0.5, "range": [0.05, 1.0]},
            },
            "feature": "ngram_entropy",
        },
        "action_object_branching": {
            "family": "precomputed_feature_filters",
            "params": {
                "fraction": {"type": "float", "default": 0.5, "range": [0.05, 1.0]},
            },
            "feature": "action_object_branching",
        },
        "varentropy_filter": {
            "family": "precomputed_feature_filters",
            "params": {
                "fraction": {"type": "float", "default": 0.5, "range": [0.05, 1.0]},
                "top_k": {"type": "int", "default": None, "range": [100, 100000]},
                "threshold": {"type": "float", "default": None, "range": [0.0, 1.0]},
                "descending": {"type": "bool", "default": True},
                "keep_missing_scores": {"type": "bool", "default": False},
            },
            "feature": "varentropy",
        },
        "semantic_dedup": {
            "family": "deduplication",
            "params": {
                "strategy": {
                    "type": "str",
                    "default": "minhash",
                    "choices": ["exact", "minhash", "embedding_cosine"],
                    "executable": ["exact", "minhash"],
                },
                "jaccard_threshold": {"type": "float", "default": 0.8, "range": [0.5, 0.99]},
                "ngram_size": {"type": "int", "default": 5, "range": [3, 10]},
                "num_perm": {"type": "int", "default": 128, "range": [32, 256]},
                "threshold": {"type": "float", "default": 0.98, "range": [0.8, 1.0]},
                "embedding_path": {"type": "str", "default": "metadata.extra.embedding"},
                "keep_missing_embeddings": {"type": "bool", "default": True},
            },
        },
        "union": {
            "family": "set_operations",
            "params": {
                "source_recipe": {"type": "str", "default": None},
            },
        },
        # Present in upstream, intentionally not executable here without SAE assets.
        "mona_filter": {
            "family": "task_relevance_selection",
            "params": {
                "fraction": {"type": "float", "default": 0.5, "range": [0.01, 1.0]},
                "top_k": {"type": "int", "default": None, "range": [100, 100000]},
                "threshold": {"type": "float", "default": None, "range": [0.0, 1.0]},
                "descending": {"type": "bool", "default": True},
                "keep_missing_scores": {"type": "bool", "default": False},
            },
            "feature": "mona",
            "blocked": "requires a model-specific SAE and MONA task features",
        },
        "semdedup": {
            "family": "deduplication",
            "params": {
                "num_clusters": {"type": "int", "default": 1000, "range": [100, 10000]},
                "cosine_threshold": {"type": "float", "default": 0.95, "range": [0.7, 0.99]},
                "embedding_path": {"type": "str", "default": "metadata.extra.embedding"},
                "keep_missing_embeddings": {"type": "bool", "default": True},
                "seed": {"type": "int", "default": 42},
            },
            "blocked": "requires SAE sparse features",
        },
    },
}

ENABLED = tuple(name for name, spec in OPERATOR_CATALOG["operators"].items() if not spec.get("blocked"))
BLOCKED = tuple(name for name, spec in OPERATOR_CATALOG["operators"].items() if spec.get("blocked"))


@dataclass(frozen=True)
class RecipeStep:
    operator: str
    params: dict = field(default_factory=dict)
    enabled: bool = True
    name: str | None = None

    def to_dict(self):
        body = {"operator": self.operator, "params": self.params, "enabled": self.enabled}
        if self.name:
            body["name"] = self.name
        return body


@dataclass(frozen=True)
class Recipe:
    recipe_name: str
    steps: tuple[RecipeStep, ...] = ()
    input_split: str = "train"
    input_stage: str = "canonical"
    enabled: bool = True

    def to_dict(self):
        return {
            "recipe_name": self.recipe_name,
            "input_split": self.input_split,
            "input_stage": self.input_stage,
            "enabled": self.enabled,
            "steps": [step.to_dict() for step in self.steps if step.enabled],
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise BaselineError(Codes.INVALID_RECIPE, "Recipe must be an object")
        steps = []
        for row in value.get("steps") or ():
            if not isinstance(row, dict) or "operator" not in row:
                raise BaselineError(Codes.INVALID_RECIPE, "Recipe step must name an operator")
            steps.append(
                RecipeStep(
                    operator=row["operator"],
                    params=dict(row.get("params") or {}),
                    enabled=bool(row.get("enabled", True)),
                    name=row.get("name"),
                )
            )
        return cls(
            recipe_name=value.get("recipe_name") or "unnamed",
            steps=tuple(steps),
            input_split=value.get("input_split") or "train",
            input_stage=value.get("input_stage") or "canonical",
            enabled=bool(value.get("enabled", True)),
        )

    def hash(self):
        return digest(self.to_dict())


def _check_value(operator, name, spec, value):
    if value is None:
        return None
    kind = spec["type"]
    if kind == "bool":
        if type(value) is not bool:
            raise BaselineError(Codes.INVALID_RECIPE, "Parameter must be boolean", operator=operator, param=name)
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise BaselineError(Codes.INVALID_RECIPE, "Parameter must be int", operator=operator, param=name)
    elif kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BaselineError(Codes.INVALID_RECIPE, "Parameter must be numeric", operator=operator, param=name)
        value = float(value)
    elif kind == "str":
        if not isinstance(value, str):
            raise BaselineError(Codes.INVALID_RECIPE, "Parameter must be str", operator=operator, param=name)
    else:
        raise BaselineError(Codes.INVALID_RECIPE, "Unknown parameter type", operator=operator, param=name)
    if "range" in spec and value is not None:
        low, high = spec["range"]
        if not (low <= value <= high):
            raise BaselineError(
                Codes.INVALID_RECIPE,
                "Parameter outside the catalog range",
                operator=operator,
                param=name,
                value=value,
                allowed=list(spec["range"]),
            )
    if "choices" in spec and value not in spec["choices"]:
        raise BaselineError(Codes.INVALID_RECIPE, "Parameter outside the catalog choices", operator=operator, param=name, value=value)
    if spec.get("executable") and value not in spec["executable"]:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Parameter value needs assets this project does not provide",
            operator=operator,
            param=name,
            value=value,
        )
    return value


def validate_recipe(recipe: Recipe, *, registry_hashes=None):
    """Reject blocked/unknown operators and out-of-range parameters."""
    for step in recipe.steps:
        if not step.enabled:
            continue
        spec = OPERATOR_CATALOG["operators"].get(step.operator)
        if spec is None:
            raise BaselineError(Codes.INVALID_RECIPE, "Operator is not in the catalog", operator=step.operator)
        if spec.get("blocked"):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Operator needs assets this project does not provide; refusing to fake its features",
                operator=step.operator,
                reason=spec["blocked"],
            )
        unknown = sorted(set(step.params) - set(spec["params"]))
        if unknown:
            raise BaselineError(Codes.INVALID_RECIPE, "Unknown operator parameters", operator=step.operator, params=unknown)
        for name, value in step.params.items():
            _check_value(step.operator, name, spec["params"][name], value)
        if step.operator == "union":
            source = step.params.get("source_recipe")
            if not source:
                raise BaselineError(Codes.INVALID_RECIPE, "union needs source_recipe")
            if registry_hashes is not None and source not in registry_hashes:
                raise BaselineError(
                    Codes.INVALID_RECIPE,
                    "union references a recipe that was never evaluated",
                    source_recipe=source,
                )
    return recipe


def defaults(operator):
    spec = OPERATOR_CATALOG["operators"].get(operator)
    if spec is None:
        raise BaselineError(Codes.INVALID_RECIPE, "Operator is not in the catalog", operator=operator)
    return {name: param["default"] for name, param in spec["params"].items()}


def encode_recipe(recipe: Recipe, *, dimensions=None):
    """Deterministic numeric encoding for the GP surrogate.

    One block per enabled, executable operator: presence, step position and its
    numeric parameters, all scaled by the catalog range.  String/boolean
    parameters are one-hot per choice.  The order is fixed by ``ENABLED`` and the
    catalog, so two runs encode identically.
    """
    operators = [name for name in ENABLED]
    values = []
    counts = {name: 0 for name in operators}
    for step in recipe.steps:
        if step.enabled and step.operator in counts:
            counts[step.operator] += 1
    values.extend(min(1.0, counts[name] / 3.0) for name in operators)
    values.append(min(1.0, len([s for s in recipe.steps if s.enabled]) / 6.0))
    for name in operators:
        spec = OPERATOR_CATALOG["operators"][name]
        chosen = next((s for s in recipe.steps if s.enabled and s.operator == name), None)
        # Every operator contributes a fixed-width block, present or not, so the
        # encoding width never depends on the recipe.  Absent operators use the
        # catalog defaults with a zeroed presence flag (already emitted above).
        merged = {**defaults(name), **(chosen.params if chosen is not None else {})}
        for param_name in sorted(spec["params"]):
            param = spec["params"][param_name]
            value = merged.get(param_name)
            if param["type"] in ("int", "float"):
                if param.get("range"):
                    low, high = param["range"]
                    fraction = 0.0 if value is None else (float(value) - low) / (high - low)
                else:
                    fraction = 0.0
                values.append(float(fraction))
            elif param["type"] == "bool":
                values.append(1.0 if value else 0.0)
            else:
                for choice in param.get("choices") or ():
                    values.append(1.0 if value == choice else 0.0)
    if dimensions is not None and len(values) != dimensions:
        raise BaselineError(
            Codes.INVALID_RECIPE,
            "Recipe encoding width changed; the surrogate cannot be reused",
            got=len(values),
            expected=dimensions,
        )
    return values


def search_space_size():
    """Rough count of legal one-step recipes, for budget sanity checks only."""
    return len(ENABLED)
