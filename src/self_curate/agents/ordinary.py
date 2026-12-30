"""Factory preserving RoleRuntime and all existing role-adapter contracts.

This is the single shared constructor used by production build_team paths,
site_builder role clients and the guided acceptance entry.  Explicit guided
forms configuration is normalized here and passed unchanged to both the Smol
client and the RoleRuntime so acceptance and production cannot drift.
"""
from pathlib import Path
from .runtime import RoleRuntime
from .roles import RoleTeam
from .prompts import load_prompts
from .smol_client import SmolSharedRoleClient


def _tool_definitions(tools_by_role):
    result = {}
    for role, tools in (tools_by_role or {}).items():
        rows = []
        for tool in tools or ():
            rows.append({
                "name": getattr(tool, "name", type(tool).__name__),
                "description": getattr(tool, "description", ""),
                "inputs": getattr(tool, "inputs", None),
            })
        result[role] = rows
    return result


def _normalized_guided(guided_forms):
    if guided_forms is None:
        return None
    from .knowledge_forms import normalize_guided_forms_config
    return normalize_guided_forms_config(guided_forms, source="shared constructor guided_forms")


def make_role_client(model_ref, *, endpoint, model_id, output, identity_check,
                     tools_by_role, proxy_test=False, token_account=None,
                     tool_budget=None, max_tokens=2048, model_family=None,
                     model_profile=None, dispatch_budget=None, guided_forms=None,
                     form_preview=None, max_steps=24):
    """Create the one shared role client implementation."""
    return SmolSharedRoleClient(
        model_ref, endpoint=endpoint, model_id=model_id, output=output,
        identity_check=identity_check, tools_by_role=tools_by_role,
        proxy_test=proxy_test, token_account=token_account,
        tool_budget=tool_budget, max_tokens=max_tokens,
        model_family=model_family, model_profile=model_profile,
        dispatch_budget=dispatch_budget, guided_forms=_normalized_guided(guided_forms),
        form_preview=form_preview, max_steps=max_steps)


def build_runtime(model_ref,*,endpoint,model_id,output,session_id,identity_check,
                   tools_by_role,prompts_directory=None,proxy_test=False,
                   context_policy=None,token_counter=None,attempt_id=None,
                   token_account=None,tool_budget=None,max_tokens=2048,
                   model_family=None,model_profile=None,guided_forms=None,
                   dispatch_budget=None,form_preview=None,max_steps=24):
    prompts_directory=prompts_directory or Path(__file__).parents[3]/'configs/ordinary/prompts'
    normalized_guided = _normalized_guided(guided_forms)
    client=make_role_client(
        model_ref,endpoint=endpoint,model_id=model_id,output=output,
        identity_check=identity_check,tools_by_role=tools_by_role,
        proxy_test=proxy_test,token_account=token_account,tool_budget=tool_budget,
        max_tokens=max_tokens,model_family=model_family,model_profile=model_profile,
        dispatch_budget=dispatch_budget,guided_forms=normalized_guided,
        form_preview=form_preview,max_steps=max_steps)
    return RoleRuntime(client,model=model_ref,session_id=session_id,
        prompts=load_prompts(prompts_directory),backend='mock' if proxy_test else 'real',
        tool_names={role: [getattr(tool,'name',None) for tool in (tools or ())] for role, tools in (tools_by_role or {}).items()},
        attempt_id=attempt_id,context_policy=context_policy,token_counter=token_counter,
        tool_definitions=_tool_definitions(tools_by_role),guided_forms=normalized_guided)


def build_team(model_ref,*,endpoint,model_id,output,session_id,identity_check,
               tools_by_role,prompts_directory=None,proxy_test=False,
               context_policy=None,token_counter=None,attempt_id=None,
               token_account=None,tool_budget=None,max_tokens=2048,
               model_family=None,model_profile=None,guided_forms=None,
               dispatch_budget=None,form_preview=None,max_steps=24):
    runtime=build_runtime(model_ref,endpoint=endpoint,model_id=model_id,output=output,
        session_id=session_id,identity_check=identity_check,tools_by_role=tools_by_role,
        prompts_directory=prompts_directory,proxy_test=proxy_test,
        context_policy=context_policy,token_counter=token_counter,attempt_id=attempt_id,
        token_account=token_account,tool_budget=tool_budget,max_tokens=max_tokens,
        model_family=model_family,model_profile=model_profile,
        guided_forms=guided_forms,dispatch_budget=dispatch_budget,form_preview=form_preview,
        max_steps=max_steps)
    return RoleTeam.from_runtime(runtime)
