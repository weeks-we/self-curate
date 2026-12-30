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

    if config is not None:
        api_config.assert_usage_approved(config, action="autoselection_agents")
        api = api_config.autoselection_config(
            config, model_id=model_id, base_url=base_url,
        )
        resolved_model = api["model_id"]
        resolved_base_url = api["base_url"]
        resolved_key, key_env = api_config.api_key_for(api)
        if api_key is not None:
            resolved_key = api_key
        key_env = key_env if resolved_key else "/".join(api["api_key_env_candidates"])
        resolved_provider = api["provider"]
    else:
        block = {}
        resolved_model = (model_id or os.environ.get("AUTOSELECTION_CONTROLLER_MODEL")
                          or api_config.AUTOSELECTION_DEFAULT_MODEL)
        resolved_base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                             or api_config.AUTOSELECTION_DEFAULT_BASE_URL)
        resolved_key, key_env = api_config.api_key_for(
            {"api_key_env": "OPENAI_API_KEY", "api_key_env_candidates": ["OPENAI_API_KEY"]}
        )
        if api_key is not None:
            resolved_key = api_key
        resolved_provider = None
    if not resolved_model or not resolved_base_url or not resolved_key:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "AutoSelection agents need an exact model, endpoint and API key",
            missing=[name for name, value in (("model", resolved_model), ("base_url", resolved_base_url),
                                               ("api_key", resolved_key)) if not value],
            key_env=key_env,
        )
    if not catalog_path:
        catalog_path = vendor_src().parent / "examples" / "recipes" / "operator_catalog.yaml"
    if not Path(catalog_path).exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Operator catalog is missing", path=str(catalog_path))
    if operators is None:
        from recipe_sandbox.pipeline.recipe_executor import build_default_operator_registry

        operators = build_default_operator_registry().names()
    if budget is None and config and ((config.get("approvals") or {}).get("approved")):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal AutoSelection agents require an API budget ledger")
    if budget is not None and config is not None:
        if not getattr(budget, "provider", None):
            budget.provider = resolved_provider
        if not getattr(budget, "default_headers", None) and api.get("headers"):
            budget.default_headers = dict(api["headers"])
        if not getattr(budget, "pricing_source", None):
            budget.pricing_source = (api.get("pricing", {}).get("source")
                                     or api.get("pricing_source_url"))
    originals = {}
    if budget is not None:
        from .llm_budget import BudgetedLLMClient

        class _BudgetedClient(BudgetedLLMClient):
            def __init__(self, *args, **kwargs):
                # Config/primary authority wins over any stale upstream defaults.
                kwargs["budget"] = budget
                if config is not None:
                    kwargs["model"] = resolved_model
                    kwargs["base_url"] = resolved_base_url
                    kwargs["api_key"] = resolved_key
                super().__init__(*args, **kwargs)

        for module in (agent_base, action_llm, feedback_llm, selection_llm):
            originals[module] = getattr(module, "LLMClient", None)
            module.LLMClient = _BudgetedClient
    try:
        llm = LLMConfig(api_key=resolved_key, base_url=resolved_base_url, model=resolved_model)
        action = ActionLLMGenerator(llm, str(catalog_path), registered_operators=set(operators or ()))
        feedback = FeedbackLLM(llm)
        selection = SelectionLLM(llm)
    finally:
        for module, original in originals.items():
            try:
                if original is not None:
                    module.LLMClient = original
            except Exception:
                pass
    for name, agent in (("action", action), ("feedback", feedback), ("selection", selection)):
        if budget is not None:
            client = getattr(agent, "client", None)
            if getattr(client, "budget", None) is not budget:
                raise BaselineError(
                    Codes.INTEGRITY,
                    "AutoSelection agent did not bind the shared budget ledger",
                    agent=name,
                )
            if getattr(client, "model", None) != resolved_model:
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    "AutoSelection agent model differs from resolved controller identity",
                    agent=name, expected=resolved_model,
                    actual=getattr(client, "model", None),
                )
    return {"action": action, "feedback": feedback, "selection": selection,
            "llm_config": llm, "budget": budget,
            "api": {"model_id": resolved_model, "base_url": resolved_base_url,
                    "provider": resolved_provider, "api_key_env": key_env,
                    "api_key_present": bool(resolved_key)}}
