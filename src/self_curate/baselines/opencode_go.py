"""OpenCode Go transport for the explicit baseline short-test profile only."""
from __future__ import annotations
import copy, hashlib, json, math, os, urllib.request
from pathlib import Path
from .errors import BaselineError, Codes

ROOT = "https://opencode.ai/inference/go"
KEY_ENV = "OPENCODE_API_KEY"

def enabled(config):
    """Provider transport is resolved from the separated API service policy."""
    try:
        from . import api_config
        return api_config.resolve_service_profile(config)["provider"] == "opencode_go"
    except Exception:
        return False

def apply_profile(config):
    config = copy.deepcopy(config)
    config.setdefault("runtime", {})["api_provider"] = "opencode_go"
    config["runtime"]["api_validation_scope"] = "short_test_provider_variant"
    auto = config["methods"]["autoselection_k"]
    auto.update(controller_model_id="deepseek-v4.1-flash", controller_base_url=ROOT+"/openai/v1")
    auto["pricing"] = {"source": ROOT+"/v1/models", "status": "resolve_before_call"}
    claude = config["methods"]["claude_code_fixed_pool"]
    claude.update(model_id="claude-haiku-5-5", controller_model_id="claude-haiku-5-5",
                  planned_model="Go short test: Claude Code / Haiku 5.5",
                  billing_path="opencode_go_subscription", pricing={"status":"provider_usage"})
    return config

def headers(session):
    return {"User-Agent":"self-curate-baseline-short/1.0", "x-opencode-session": str(session)}

def session_id(path):
    return "self-curate-"+hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:24]


def resolve_catalog(config, output, *, fetch=None):
    """Read-only catalog lookup. Missing model/rates blocks before paid inference."""
    if not enabled(config): return config
    from . import api_config
    from .offline import require_network_allowed
    if fetch is None: require_network_allowed("OpenCode Go model catalog")
    resolved = api_config.resolve_service_profile(config)
    key_candidates = resolved.get("api_key_env_candidates") or [KEY_ENV]
    key_name, key = next(((name, os.environ.get(name)) for name in key_candidates
                          if os.environ.get(name)), (KEY_ENV, None))
    if not key: raise BaselineError(Codes.BLOCKED_RESOURCE, "OpenCode Go key is missing", key_env=key_name)
    sid=session_id(output)
    receipt_path=Path(output)/"go-catalog-receipt.json"
    if not receipt_path.exists() and (Path(output)/"api-ledger.jsonl").exists():
        raise BaselineError(Codes.INTEGRITY,"Use a fresh Go output directory; existing API ledger has no Go binding")
    catalog_url = resolved["base_url"].rstrip("/") + "/models"
    if fetch is None:
        req=urllib.request.Request(catalog_url, headers={**headers(sid), "Authorization":"Bearer "+key})
        try:
            with urllib.request.urlopen(req, timeout=30) as response: catalog=json.load(response)
        except Exception as exc:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Go catalog unavailable; no inference started", error_type=type(exc).__name__) from None
    else: catalog=fetch()
    models={row["id"]:row for row in catalog.get("data", []) if isinstance(row,dict) and "id" in row}
    auto=config["methods"]["autoselection_k"]; claude=config["methods"]["claude_code_fixed_pool"]
    methods=config.get("methods") or {}
    experiment=config.get("experiment") or {}
    deferred=set(experiment.get("deferred_methods") or ()) | set(config.get("deferred_methods") or ())
    claude_required=("claude_code_fixed_pool" in (methods.get("enabled") or [])
                     and "claude_code_fixed_pool" not in deferred)
    auto_model = resolved["model_id"]
    required_models=[auto_model]
    if claude_required:
        required_models.append(claude["model_id"])
    for mid in required_models:
        if mid not in models: raise BaselineError(Codes.BLOCKED_RESOURCE,"Go model unavailable; no substitution",model=mid)
    model=models[auto_model]
    cost=model.get("cost") or {}
    multipliers = cost.get("multipliers") or []
    if not isinstance(multipliers, list) or any(
        not isinstance(rule, dict) or isinstance(rule.get("factor"), bool)
        or not isinstance(rule.get("factor"), (int, float))
        or not math.isfinite(rule["factor"]) or rule["factor"] <= 0
        for rule in multipliers
    ):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Go catalog has invalid price multipliers")
    # Reserve against every published multiplier, independent of call time.
    price_ceiling_factor = math.prod(max(1.0, rule["factor"]) for rule in multipliers)
    text=cost.get("text") or {}; inp=text.get("input") or {}; out=text.get("output") or {}
    rates={"input_per_mtok":inp.get("price"),"output_per_mtok":out.get("price")}
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in rates.values()):
        raise BaselineError(Codes.BLOCKED_RESOURCE,"Go catalog has no valid prices; no inferred or zero prices")
    base_input = rates["input_per_mtok"]
    cache_write = (inp.get("cache") or {}).get("write", base_input)
    if isinstance(cache_write, bool) or not isinstance(cache_write, (int, float)) or not math.isfinite(cache_write) or cache_write < 0:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Go catalog has invalid cache write price")
    rates = {name: value * price_ceiling_factor for name, value in rates.items()}
    # Use uncached input rate as a conservative ceiling for cached input; actual cash is unknown.
    rates.update(cache_read_per_mtok=rates["input_per_mtok"],cache_write_per_mtok=cache_write * price_ceiling_factor,
                 price_ceiling_factor=price_ceiling_factor,
                 source=ROOT+"/v1/models",status="catalog_estimate_not_cash_charge")
    if receipt_path.exists():
        previous=json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("models") != required_models:
            raise BaselineError(Codes.INTEGRITY,"Go resume model identities changed; use a fresh output directory")
    auto = config["methods"]["autoselection_k"]
    auto["pricing"]=rates
    auto["resolved_model_id"] = auto_model
    auto["resolved_base_url"] = resolved["base_url"]
    from .common import write_json
    write_json(Path(output)/"go-catalog-receipt.json",{"provider":"opencode_go","session_id":sid,
        "models":required_models,"pricing":rates,
        "api_policy_path": resolved["policy_path"],
        "billing_basis":"subscription allowance; cash charge unknown; disable Extra Usage in Console"})
    return config

def claude_environment(config, output):
    if not enabled(config): return None
    key=os.environ.get(KEY_ENV)
    if not key: raise BaselineError(Codes.BLOCKED_RESOURCE,"OpenCode Go key missing",key_env=KEY_ENV)
    env=dict(os.environ)
    for name in ("ANTHROPIC_API_KEY","CLAUDE_CODE_OAUTH_TOKEN","ANTHROPIC_AUTH_TOKEN","OPENAI_API_KEY","OPENCODE_API_KEY"):
        env.pop(name,None)
    mid=config["methods"]["claude_code_fixed_pool"]["model_id"]
    env.update(ANTHROPIC_BASE_URL=ROOT+"/anthropic",ANTHROPIC_AUTH_TOKEN=key,
        ANTHROPIC_DEFAULT_OPUS_MODEL=mid,ANTHROPIC_DEFAULT_SONNET_MODEL=mid,ANTHROPIC_DEFAULT_HAIKU_MODEL=mid,
        CLAUDE_CODE_SUBAGENT_MODEL=mid,ANTHROPIC_CUSTOM_HEADERS="x-opencode-session: "+session_id(output))
    return env


if __name__ == "__main__":
    import argparse
    from .common import read_json, write_json
    parser=argparse.ArgumentParser(description="Create a separate Go short-test config, without network calls")
    parser.add_argument("--config",required=True); parser.add_argument("--out",required=True)
    args=parser.parse_args()
    config=read_json(args.config)
    if config.get("experiment",{}).get("name") != "baseline_short_test":
        raise SystemExit("Only baseline_short_test configs can be converted")
    target=Path(args.out)
    if target.exists(): raise SystemExit("Output exists; refusing to overwrite run configuration")
    write_json(target,apply_profile(config))
    print("Created Go short-test config; credentials remain environment-only")
