"""Non-secret API configuration and a startup preflight.

Only two environment variables are required from the user:

* ``OPENAI_API_KEY``   - AutoSelection Action/Feedback/Selection
* ``ANTHROPIC_API_KEY`` - Claude Code one-time fixed-pool selection

Everything else (endpoint, exact model ID, price, protection caps) is kept in
``configs/baselines/exp-baselines.json``.  ``OPENAI_BASE_URL`` and the model IDs
may be overridden explicitly, but the defaults are the project choices recorded
in the config.  Missing credentials or an unavailable exact model are hard
errors; there is no silent alias/model substitution.
"""

from __future__ import annotations

import copy
from pathlib import Path
import os

from .errors import BaselineError, Codes


AUTOSELECTION_DEFAULT_PROVIDER = "opencode_go"
AUTOSELECTION_DEFAULT_MODEL = "deepseek-v4.1-flash"
AUTOSELECTION_DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
AUTOSELECTION_OPENCODE_KEY_ENVS = ("OPENCODE_API_KEY", "OPENAI_API_KEY")
CLAUDE_DEFAULT_MODEL = "claude-sonnet-5-5"
API_POLICY_SCHEMA = "ordinary-api-service-policy-v1"
API_POLICY_RELATIVE = "configs/ordinary/api_services.json"


def _project_root():
    return Path(__file__).resolve().parents[3]


def load_api_policy(path=None, *, root=None):
    """Load provider/terms policy separately from algorithm and budget ledgers."""
    if path is None:
        path = _project_root() / API_POLICY_RELATIVE
    target = Path(path)
    if not target.is_absolute() and root is not None:
        target = Path(root) / target
    if not target.is_absolute() and not target.is_file():
        target = _project_root() / target
    if not target.is_file():
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "API service policy file is missing", path=str(target))
    import json
    try:
        body = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BaselineError(Codes.INTEGRITY, "API service policy is unreadable",
                            path=str(target), error=str(exc)) from exc
    if not isinstance(body, dict) or body.get("schema") != API_POLICY_SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Unsupported API service policy schema",
                            path=str(target), schema=(body or {}).get("schema")
                            if isinstance(body, dict) else None)
    if not isinstance(body.get("profiles"), dict) or not body["profiles"]:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "API service policy has no profiles", path=str(target))
    return {**body, "_path": str(target.resolve())}


def _policy_reference(config):
    if not isinstance(config, dict):
        return None, None
    ext = ((config.get("external_services") or {}).get("autoselection_k") or {})
    method = ((config.get("methods") or {}).get("autoselection_k") or {})
    runtime = config.get("runtime") or {}
    policy_path = (ext.get("api_policy_file") or method.get("api_policy_file")
                   or runtime.get("api_policy_file") or API_POLICY_RELATIVE)
    profile_name = (ext.get("api_service_profile") or method.get("api_service_profile")
                    or runtime.get("api_service_profile"))
    return policy_path, profile_name


def resolve_service_profile(config, *, model_id=None, base_url=None, environ=None):
    """Resolve an API service from the separate policy, never from a fallback."""
    environ = os.environ if environ is None else environ
    policy_path, profile_name = _policy_reference(config)
    policy = load_api_policy(policy_path)
    profiles = policy["profiles"]
    if profile_name is None:
        # Legacy configs may only declare a provider marker. Treat an
        # unconfirmed Go profile as unapproved rather than silently trusting it.
        method = _method(config or {}, "autoselection_k")
        candidate = method.get("provider") or (config or {}).get("runtime", {}).get(
            "api_provider")
        profile_name = candidate if candidate in profiles else None
    if profile_name not in profiles:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "No confirmed API service profile is selected; no provider switch",
                            profile=profile_name, policy=policy["_path"])
    profile = profiles[profile_name]
    resolved_model = model_id or profile.get("model_id")
    resolved_base_url = base_url or profile.get("base_url")
    if not isinstance(resolved_model, str) or not resolved_model or "<" in resolved_model:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "API service profile lacks an exact model ID",
                            profile=profile_name)
    if not isinstance(resolved_base_url, str) or not resolved_base_url.startswith(
            ("http://", "https://")):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "API service profile lacks an HTTP(S) endpoint",
                            profile=profile_name)
    # DeepSeek official disables thinking explicitly in the request body; do
    # not rely on a model-name blacklist or a 200 response as proof.
    if (profile.get("provider") == "deepseek_official"
            and (profile.get("thinking") != "disabled"
                 or profile.get("thinking_request_field") != "thinking"
                 or profile.get("thinking_request_value") != {"type": "disabled"})):
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "DeepSeek official profile must explicitly request thinking.type=disabled",
            profile=profile_name)
    key_envs = list(profile.get("key_env_candidates") or [])
    if not key_envs:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "API service profile lacks credential env names",
                            profile=profile_name)
    key_env, present = _pick_key_env(key_envs, environ)
    terms = profile.get("terms_review") or {}
    confirmation = profile.get("usage_confirmation") or {}
    controller_only = (profile.get("provider") in ("opencode_models", "opencode_go")
                       and confirmation.get("purpose_scope") == "autoselection_controller_only"
                       and confirmation.get("allowed_purposes") == ["autoselection_controller"])
    approved = (profile.get("approved_for_use") is True
                and confirmation.get("status") == "confirmed"
                and isinstance(confirmation.get("approved_by"), str)
                and isinstance(confirmation.get("approval_receipt"), str)
                and (controller_only or
                     (confirmation.get("batch_annotation_confirmed") is True
                      and confirmation.get("training_or_distillation_confirmed") is True))
                and bool(confirmation.get("allowed_purposes"))
                and isinstance(confirmation.get("execution_site"), str)
                and isinstance(confirmation.get("key_owner"), str))
    return {
        "policy": policy,
        "policy_path": policy["_path"],
        "profile_name": profile_name,
        "profile": profile,
        "provider": profile.get("provider") or profile_name,
        "model_id": resolved_model,
        "base_url": resolved_base_url,
        "api_key_env": key_env,
        "api_key_env_candidates": key_envs,
        "api_key_present": bool(present),
        "thinking": profile.get("thinking"),
        "thinking_mode": profile.get("thinking_mode"),
        "thinking_request_field": profile.get("thinking_request_field"),
        "thinking_request_value": copy.deepcopy(profile.get("thinking_request_value")),
        "documented_model_variant": profile.get("documented_model_variant"),
        "pricing_source_url": profile.get("pricing_source_url"),
        "headers": dict(profile.get("headers") or {}),
        "approved_for_use": bool(approved),
        "terms_review": terms,
        "usage_confirmation": confirmation,
        "execution_site_config": profile.get("execution_site_config") or {},
        "historical_evidence": profile.get("historical_evidence") or {},
    }


def assert_usage_approved(config, *, action="autoselection"):
    """Hard gate before any paid API call or catalog fetch."""
    resolved = resolve_service_profile(config)
    if not resolved["approved_for_use"]:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "API service use is not approved for this purpose; confirm provider terms, "
            "usage, site, key owner and approval receipt before any call",
            action=action,
            profile=resolved["profile_name"],
            provider=resolved["provider"],
            terms_status=resolved["terms_review"].get("status"),
            confirmation_status=resolved["usage_confirmation"].get("status"),
            policy=resolved["policy_path"],
            required=resolved["policy"].get("required_usage_confirmation"),
        )
    return resolved


def load_dotenv(path=".env"):
    """Load a local ``.env`` without printing values or overwriting the environment."""
    candidate = Path(path)
    if not candidate.is_file():
        return {"loaded": False, "path": str(candidate.resolve())}
    loaded = 0
    for raw in candidate.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded += 1
    return {"loaded": True, "path": str(candidate.resolve()), "new_keys": loaded}


def _method(config, name):
    return (config.get("methods") or {}).get(name) or {}


def _pick_key_env(env_names, environ=None):
    environ = os.environ if environ is None else environ
    for name in env_names:
        if environ.get(name):
            return name, True
    return env_names[0], False


def autoselection_config(config, *, model_id=None, base_url=None, environ=None):
    """Resolve the single authoritative AutoSelection controller identity.

    For a config object, non-secret endpoint/model values come only from the
    config (or explicit function arguments).  Legacy process environment
    overrides are intentionally ignored so a stale ``OPENAI_BASE_URL`` or
    ``AUTOSELECTION_CONTROLLER_MODEL`` cannot silently change the model or
    endpoint.  Only credential *presence* is derived from the environment.
    """
    environ = os.environ if environ is None else environ
    policy_resolved = None
    if config is None:
        go = True
        block = {}
        model = model_id or AUTOSELECTION_DEFAULT_MODEL
        endpoint = base_url or AUTOSELECTION_DEFAULT_BASE_URL
        model_source = "explicit" if model_id else "default"
        endpoint_source = "explicit" if base_url else "default"
        provider = AUTOSELECTION_DEFAULT_PROVIDER
    else:
        block = _method(config, "autoselection_k")
        runtime = config.get("runtime") or {}
        policy_path, profile_name = _policy_reference(config)
        if profile_name is not None or policy_path is not None:
            policy_resolved = resolve_service_profile(
                config, model_id=model_id, base_url=base_url, environ=environ)
            # The policy file is the provider/endpoint authority when explicitly
            # referenced; algorithm config remains separate from API wiring.
            provider = policy_resolved["provider"]
            go = provider == "opencode_go"
            model = policy_resolved["model_id"]
            endpoint = policy_resolved["base_url"]
            model_source = "explicit_argument" if model_id else "api_service_policy"
            endpoint_source = "explicit_argument" if base_url else "api_service_policy"
        else:
            provider = runtime.get("api_provider") or block.get("provider") or AUTOSELECTION_DEFAULT_PROVIDER
            go = provider == "opencode_go"
            model = model_id or block.get("controller_model_id") or AUTOSELECTION_DEFAULT_MODEL
            endpoint = base_url or block.get("controller_base_url") or AUTOSELECTION_DEFAULT_BASE_URL
            model_source = "explicit_argument" if model_id else (
                "config" if block.get("controller_model_id") else "default")
            endpoint_source = "explicit_argument" if base_url else (
                "config" if block.get("controller_base_url") else "default")
    if not isinstance(model, str) or not model or "<" in model or not model.strip():
        raise BaselineError(Codes.INVALID_CONFIG, "An exact AutoSelection model ID is required", value=model)
    if not isinstance(endpoint, str) or not endpoint.startswith(("http://", "https://")):
        raise BaselineError(Codes.INVALID_CONFIG, "AutoSelection endpoint must be an HTTP(S) URL", value=endpoint)
    if policy_resolved is not None:
        key_envs = list(policy_resolved["api_key_env_candidates"])
    elif go:
        key_envs = list(AUTOSELECTION_OPENCODE_KEY_ENVS)
    else:
        key_envs = ["OPENAI_API_KEY"]
    api_key_env, present = _pick_key_env(key_envs, environ)
    budget = block.get("controller_budget") or {}
    sampling = block.get("sampling") or {}
    return {
        "provider": provider,
        "model_id": model,
        "base_url": endpoint,
        "model_source": model_source,
        "base_url_source": endpoint_source,
        "api_key_env": api_key_env,
        "api_key_env_candidates": key_envs,
        "api_key_present": bool(present),
        "api_key_presence_by_env": {name: bool(environ.get(name)) for name in key_envs},
        "thinking": policy_resolved["thinking"] if policy_resolved is not None
        else ("disabled" if go else block.get("thinking")),
        "thinking_mode": (policy_resolved.get("thinking_mode") if policy_resolved is not None
                          else ("request_body_field" if go else None)),
        "thinking_request_field": (policy_resolved.get("thinking_request_field")
                                  if policy_resolved is not None else None),
        "thinking_request_value": (copy.deepcopy(policy_resolved.get("thinking_request_value"))
                                   if policy_resolved is not None else None),
        "documented_model_variant": (policy_resolved.get("documented_model_variant")
                                     if policy_resolved is not None else None),
        "pricing_source_url": (policy_resolved.get("pricing_source_url")
                               if policy_resolved is not None else None),
        "headers": (dict(policy_resolved.get("headers") or {})
                    if policy_resolved is not None else {}),
        "max_evaluations": block.get("max_evaluations"),
        "n_lhs_seeds": block.get("n_lhs_seeds"),
        "stagnation_patience": block.get("stagnation_patience"),
        "sampling": dict(sampling),
        "budget": dict(budget),
        "pricing": dict(block.get("pricing") or {}),
        "api_service_policy": (
            {"path": policy_resolved["policy_path"],
             "profile": policy_resolved["profile_name"],
             "approved_for_use": policy_resolved["approved_for_use"],
             "terms_review": policy_resolved["terms_review"],
             "usage_confirmation": policy_resolved["usage_confirmation"],
             "execution_site_config": policy_resolved["execution_site_config"]}
            if policy_resolved is not None else None),
    }


def api_key_for(api, environ=None):
    """Return the selected credential for execution without exposing it in reports."""
    environ = os.environ if environ is None else environ
    for name in api.get("api_key_env_candidates") or [api.get("api_key_env")]:
        if name and environ.get(name):
            return environ[name], name
    return None, api.get("api_key_env")


def claude_config(config, *, model_id=None, cli_path=None, environ=None):
    environ = os.environ if environ is None else environ
    block = _method(config, "claude_code_fixed_pool")
    go = (config.get("runtime") or {}).get("api_provider") == "opencode_go"
    if config is None:
        model = model_id or os.environ.get("ANTHROPIC_MODEL") or CLAUDE_DEFAULT_MODEL
    else:
        model = model_id or block.get("model_id") or CLAUDE_DEFAULT_MODEL
    if not isinstance(model, str) or not model or "<" in model:
        raise BaselineError(Codes.INVALID_CONFIG, "An exact Claude model ID is required (no alias)", value=model)
    key_envs = ["OPENCODE_API_KEY"] if go else ["ANTHROPIC_API_KEY"]
    key_env, present = _pick_key_env(key_envs, environ)
    return {
        "model_id": model,
        "cli_path": cli_path or block.get("cli_path") or "claude",
        "api_key_env": key_env,
        "api_key_env_candidates": key_envs,
        "api_key_present": bool(present),
        "max_turns": block.get("max_turns"),
        "max_cost_usd": block.get("max_cost_usd"),
        "max_reads": block.get("max_reads"),
        "max_evaluations": block.get("max_evaluations"),
        "max_searches_per_dataset": block.get("max_searches_per_dataset"),
        "max_input_tokens": block.get("max_input_tokens"),
        "max_output_tokens": block.get("max_output_tokens"),
        "pricing": dict(block.get("pricing") or {}),
    }


def preflight(config, *, require_keys=False, check_cli=False):
    """Validate non-secret configuration and report credential presence only."""
    auto = autoselection_config(config)
    claude = claude_config(config)
    methods = config.get("methods") or {}
    enabled = set(methods.get("enabled") or ())
    deferred = set((config.get("experiment") or {}).get("deferred_methods") or ())
    deferred |= set(config.get("deferred_methods") or ())
    claude_required = ("claude_code_fixed_pool" in enabled
                       and "claude_code_fixed_pool" not in deferred)
    problems = []
    for name, value in (
        ("autoselection.max_evaluations", auto["max_evaluations"]),
        ("autoselection.n_lhs_seeds", auto["n_lhs_seeds"]),
        ("autoselection.stagnation_patience", auto["stagnation_patience"]),
        ("autoselection.controller_budget.max_cost_usd", auto["budget"].get("max_cost_usd")),
        ("autoselection.controller_budget.max_input_tokens", auto["budget"].get("max_input_tokens")),
        ("autoselection.controller_budget.max_output_tokens", auto["budget"].get("max_output_tokens")),
        ("autoselection.controller_budget.max_calls", auto["budget"].get("max_calls")),
        ("claude.max_turns", claude["max_turns"]),
        ("claude.max_cost_usd", claude["max_cost_usd"]),
        ("claude.max_reads", claude["max_reads"]),
        ("claude.max_input_tokens", claude["max_input_tokens"]),
        ("claude.max_output_tokens", claude["max_output_tokens"]),
    ):
        if value is None:
            problems.append(f"{name}: missing")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            problems.append(f"{name}: must be positive, got {value!r}")
    policy_report = None
    try:
        policy_report = resolve_service_profile(config)
    except BaselineError as exc:
        problems.append("autoselection.api_policy: " + exc.message)
    if policy_report is not None and not policy_report.get("approved_for_use"):
        problems.append(
            "autoselection.api_usage_not_approved: provider terms/use confirmation pending")
    if require_keys:
        if not auto["api_key_present"]:
            problems.append("/".join(auto["api_key_env_candidates"]) + " is missing (AutoSelection)")
        if claude_required and not claude["api_key_present"]:
            problems.append("/".join(claude["api_key_env_candidates"]) + " is missing (Claude Code)")
    cli = None
    if check_cli:
        from .claude_code.launcher import check_cli as check_claude_cli

        try:
            cli = check_claude_cli(claude["cli_path"])
        except BaselineError as exc:
            problems.append(f"Claude CLI: {exc.message}")
    return {
        "autoselection": auto,
        "claude": claude,
        "claude_required": claude_required,
        "claude_cli": cli,
        "api_policy": (
            {"path": policy_report["policy_path"],
             "profile": policy_report["profile_name"],
             "approved_for_use": policy_report["approved_for_use"],
             "terms_review": policy_report["terms_review"],
             "usage_confirmation": policy_report["usage_confirmation"],
             "execution_site_config": policy_report["execution_site_config"]}
            if policy_report is not None else None),
        "problems": problems,
        "ready": not problems,
    }
