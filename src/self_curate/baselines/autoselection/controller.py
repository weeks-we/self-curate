"""AutoSelection controller adapter (OpenAI-compatible chat endpoint).

The controller proposes a recipe from the current incumbent, evaluated history
and the operator catalog.  It never sees training samples, final benchmarks or
the candidate-SFT result beyond the numeric dev score returned by the broker.
"""

from __future__ import annotations

import json

from ..common import digest
from ..errors import BaselineError, Codes
from .llm_budget import PolicyResponseError
from .recipe import Recipe

SYSTEM = """You are the AutoSelection recipe controller. Return only JSON:
{"recipe_name": "...", "steps": [{"operator": "...", "params": {...}}]}
Use only operators from the supplied catalog. Do not invent operators, data IDs
or evaluation results. Recipes must be executable over the fixed pool."""


class ControllerProposer:
    """Wrap a chat-completion callable ``complete(system, user) -> str``."""

    def __init__(self, complete, *, model_id, catalog):
        if not callable(complete):
            raise BaselineError(Codes.INVALID_CONFIG, "Controller needs a callable `complete`")
        if not model_id or "<" in str(model_id):
            raise BaselineError(Codes.INVALID_CONFIG, "An exact controller model ID is required", value=model_id)
        self.complete = complete
        self.model_id = str(model_id)
        self.catalog = list(catalog)
        self.calls = []
        self.last_usage = None

    def identity(self):
        return {
            "proposer": "autoselection_controller_v1",
            "model_id": self.model_id,
            "catalog": self.catalog,
            "system_sha256": digest(SYSTEM),
        }

    def _prompt(self, state, history, incumbent):
        return json.dumps(
            {
                "incumbent": None if incumbent is None else incumbent.to_dict(),
                "evaluated": len(history),
                "history": [
                    {
                        "recipe": row["recipe"],
                        "score": row["score"],
                        "cost": row.get("cost"),
                        "evaluation_index": row.get("evaluation_index"),
                        "synthetic": row.get("synthetic", False),
                    }
                    for row in history[-8:]
                ],
                "operator_catalog": self.catalog,
                "output": {"recipe_name": "string", "steps": [{"operator": "string", "params": {}}]},
            },
            ensure_ascii=False,
        )

    def propose(self, state, history, incumbent=None):
        user = self._prompt(state, history, incumbent)
        raw = self.complete(SYSTEM, user)
        if isinstance(raw, dict):
            self.last_usage = raw.get("usage")
            text = raw.get("text") or raw.get("content")
        else:
            text = raw
        if not isinstance(text, str):
            raise PolicyResponseError(Codes.INVALID_RECIPE, "Controller returned no text")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PolicyResponseError(Codes.INVALID_RECIPE, "Controller response is not JSON", text=text[:500]) from exc
        try:
            recipe = Recipe.from_dict(payload)
        except BaselineError as exc:
            raise PolicyResponseError(Codes.INVALID_RECIPE, "Controller recipe is invalid: " + str(exc)) from exc
        unknown = sorted({step.operator for step in recipe.steps} - set(self.catalog))
        if unknown:
            raise PolicyResponseError(Codes.INVALID_RECIPE, "Controller used operators outside the catalog", operators=unknown)
        self.calls.append(
            {
                "model_id": self.model_id,
                "prompt_sha256": digest(user),
                "response_sha256": digest(text),
                "recipe_name": recipe.recipe_name,
                "usage": self.last_usage,
            }
        )
        return recipe
