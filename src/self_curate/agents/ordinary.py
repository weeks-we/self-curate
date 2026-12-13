"""Factory preserving RoleRuntime and all existing role-adapter contracts."""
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


def build_runtime(model_ref,*,endpoint,model_id,output,session_id,identity_check,
                  tools_by_role,prompts_directory=None,proxy_test=False,
                  context_policy=None,token_counter=None,attempt_id=None,
                  token_account=None,tool_budget=None,max_tokens=2048,
                  model_family="qwen3_5"):
    prompts_directory=prompts_directory or Path(__file__).parents[3]/'configs/ordinary/prompts'
    client=SmolSharedRoleClient(model_ref,endpoint=endpoint,model_id=model_id,output=output,
        identity_check=identity_check,tools_by_role=tools_by_role,proxy_test=proxy_test,
        token_account=token_account,tool_budget=tool_budget,max_tokens=max_tokens,
        model_family=model_family)
    return RoleRuntime(client,model=model_ref,session_id=session_id,
        prompts=load_prompts(prompts_directory),backend='mock' if proxy_test else 'real',
        tool_names={role: [getattr(tool,'name',None) for tool in (tools or ())] for role, tools in (tools_by_role or {}).items()},
        attempt_id=attempt_id,context_policy=context_policy,token_counter=token_counter,
        tool_definitions=_tool_definitions(tools_by_role))


def build_team(model_ref,*,endpoint,model_id,output,session_id,identity_check,
               tools_by_role,prompts_directory=None,proxy_test=False,
               context_policy=None,token_counter=None,attempt_id=None,
               token_account=None,tool_budget=None,max_tokens=2048,
               model_family="qwen3_5"):
    runtime=build_runtime(model_ref,endpoint=endpoint,model_id=model_id,output=output,
        session_id=session_id,identity_check=identity_check,tools_by_role=tools_by_role,
        prompts_directory=prompts_directory,proxy_test=proxy_test,
        context_policy=context_policy,token_counter=token_counter,attempt_id=attempt_id,
        token_account=token_account,tool_budget=tool_budget,max_tokens=max_tokens,
        model_family=model_family)
    return RoleTeam.from_runtime(runtime)
