"""Production constructor for the three official AutoSelection LLM agents.

Uses upstream ``ActionLLMGenerator``, ``FeedbackLLM`` and ``SelectionLLM`` with
the upstream ``LLMConfig``.  Credentials/endpoint are read from arguments or
environment; absence blocks the real call, not construction.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..errors import BaselineError, Codes
from .upstream_mcts import load_upstream, vendor_src


def build_agents(*, config=None, model_id=None, base_url=None, api_key=None, catalog_path=None, operators=None, budget=None):
    load_upstream()
    from recipe_sandbox.agents.action_llm import ActionLLMGenerator
    from recipe_sandbox.agents.feedback_llm import FeedbackLLM
    from recipe_sandbox.agents.selection_llm import SelectionLLM
    from recipe_sandbox.pipeline.task_config import LLMConfig
    from recipe_sandbox.agents import action_llm, feedback_llm, selection_llm, base as agent_base

    from .. import api_config

    block = ((config or {}).get("methods") or {}).get("autoselection_k") or {}
    model_id = (
        model_id
        or os.environ.get("AUTOSELECTION_CONTROLLER_MODEL")
        or block.get("controller_model_id")
        or api_config.AUTOSELECTION_DEFAULT_MODEL
    )
    base_url = (
        base_url
        or os.environ.get("OPENAI_BASE_URL")
        or block.get("controller_base_url")
        or api_config.AUTOSELECTION_DEFAULT_BASE_URL
    )
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not model_id or not base_url or not api_key:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "AutoSelection agents need an exact model, endpoint and API key",
            missing=[name for name, value in (("model", model_id), ("base_url", base_url), ("api_key", api_key)) if not value],
            key_env="OPENAI_API_KEY",
        )
    if not catalog_path:
        catalog_path = vendor_src().parent / "examples" / "recipes" / "operator_catalog.yaml"
    if not Path(catalog_path).exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Operator catalog is missing", path=str(catalog_path))
    if operators is None:
        from recipe_sandbox.pipeline.recipe_executor import build_default_operator_registry

        operators = build_default_operator_registry().names()
    if budget is None and config and (config.get("approvals") or {}).get("approved"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal AutoSelection agents require an API budget ledger")
    if budget is not None:
        from .llm_budget import BudgetedLLMClient

        class _BudgetedClient(BudgetedLLMClient):
            def __init__(self, *args, **kwargs):
                kwargs["budget"] = budget
                super().__init__(*args, **kwargs)

        for module in (agent_base, action_llm, feedback_llm, selection_llm):
            module.LLMClient = _BudgetedClient
    llm = LLMConfig(api_key=api_key, base_url=base_url, model=model_id)
    action = ActionLLMGenerator(llm, str(catalog_path), registered_operators=set(operators or ()))
    feedback = FeedbackLLM(llm)
    selection = SelectionLLM(llm)
    return {"action": action, "feedback": feedback, "selection": selection, "llm_config": llm, "budget": budget}
