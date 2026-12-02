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

from pathlib import Path
import os

from .errors import BaselineError, Codes


AUTOSELECTION_DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"
AUTOSELECTION_DEFAULT_BASE_URL = "https://api.openai.com/v1"
CLAUDE_DEFAULT_MODEL = "claude-sonnet-5-5"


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


def autoselection_config(config, *, model_id=None, base_url=None):
    block = _method(config, "autoselection_k")
    pricing = block.get("pricing") or {}
    go = (config.get("runtime") or {}).get("api_provider") == "opencode_go"
    model = (
        model_id
        or (None if go else os.environ.get("AUTOSELECTION_CONTROLLER_MODEL"))
        or block.get("controller_model_id")
        or AUTOSELECTION_DEFAULT_MODEL
    )
    endpoint = (
        base_url
        or (None if go else os.environ.get("OPENAI_BASE_URL"))
        or block.get("controller_base_url")
        or AUTOSELECTION_DEFAULT_BASE_URL
    )
    if not isinstance(model, str) or not model or "<" in model:
        raise BaselineError(Codes.INVALID_CONFIG, "An exact AutoSelection model ID is required", value=model)
    if not isinstance(endpoint, str) or not endpoint.startswith(("http://", "https://")):
        raise BaselineError(Codes.INVALID_CONFIG, "AutoSelection endpoint must be an HTTP(S) URL", value=endpoint)
    budget = block.get("controller_budget") or {}
    sampling = block.get("sampling") or {}
    return {
        "model_id": model,
        "base_url": endpoint,
        "api_key_env": "OPENCODE_API_KEY" if go else "OPENAI_API_KEY",
        "api_key_present": bool(os.environ.get("OPENCODE_API_KEY" if go else "OPENAI_API_KEY")),
        "max_evaluations": block.get("max_evaluations"),
        "n_lhs_seeds": block.get("n_lhs_seeds"),
        "stagnation_patience": block.get("stagnation_patience"),
        "sampling": dict(sampling),
        "budget": dict(budget),
        "pricing": dict(pricing),
    }


def claude_config(config, *, model_id=None, cli_path=None):
    block = _method(config, "claude_code_fixed_pool")
    go = (config.get("runtime") or {}).get("api_provider") == "opencode_go"
    model = model_id or (None if go else os.environ.get("ANTHROPIC_MODEL")) or block.get("model_id") or CLAUDE_DEFAULT_MODEL
    if not isinstance(model, str) or not model or "<" in model:
        raise BaselineError(Codes.INVALID_CONFIG, "An exact Claude model ID is required (no alias)", value=model)
    return {
        "model_id": model,
        "cli_path": cli_path or block.get("cli_path") or "claude",
        "api_key_env": "OPENCODE_API_KEY" if go else "ANTHROPIC_API_KEY",
        "api_key_present": bool(os.environ.get("OPENCODE_API_KEY" if go else "ANTHROPIC_API_KEY")),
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
    if require_keys:
        if not auto["api_key_present"]:
            problems.append(auto["api_key_env"] + " is missing (AutoSelection)")
        if not claude["api_key_present"]:
            problems.append(claude["api_key_env"] + " is missing (Claude Code)")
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
        "claude_cli": cli,
        "problems": problems,
        "ready": not problems,
    }
