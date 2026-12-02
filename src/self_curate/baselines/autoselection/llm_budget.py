"""Budgeted adapters for the three official AutoSelection agents.

The upstream agent classes instantiate ``recipe_sandbox.agents.base.LLMClient``
internally.  ``build_agents`` patches that class for the duration of one run so
Action/Feedback/Selection calls all pass through the same reservation and
settlement ledger.  Usage is settled from the actual API response; missing usage
is recorded as unknown and blocks further formal calls.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..budget import Ledger
from ..common import read_json, read_jsonl
from ..errors import BaselineError, Codes


def _env_int(name):
    value = os.environ.get(name)
    if value in (None, ""):
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise BaselineError(Codes.INVALID_CONFIG, "Environment integer is invalid", name=name, value=value) from exc


def _env_float(name):
    value = os.environ.get(name)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise BaselineError(Codes.INVALID_CONFIG, "Environment float is invalid", name=name, value=value) from exc


@dataclass
class ApiBudget:
    ledger_path: str
    model_id: str
    max_calls: int | None
    max_input_tokens: int | None
    max_output_tokens: int | None
    max_cost_usd: float | None
    input_price_per_mtok: float | None
    output_price_per_mtok: float | None
    cache_read_price_per_mtok: float | None = None
    cache_write_price_per_mtok: float | None = None

    def __post_init__(self):
        if not self.model_id or "<" in str(self.model_id):
            raise BaselineError(Codes.INVALID_CONFIG, "An exact API model ID is required", value=self.model_id)
        for name in ("max_calls", "max_input_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise BaselineError(Codes.INVALID_CONFIG, "API budget must be a positive integer", field=name, value=value)
        for name in ("max_cost_usd", "input_price_per_mtok", "output_price_per_mtok", "cache_read_price_per_mtok", "cache_write_price_per_mtok"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                raise BaselineError(Codes.INVALID_CONFIG, "API price/budget must be nonnegative", field=name, value=value)
        self.ledger = Ledger(self.ledger_path, run_id="autoselection")
        self._lock = threading.RLock()

    @classmethod
    def from_config(cls, config, *, model_id, ledger_path, require=True):
        block = (config.get("methods") or {}).get("autoselection_k") or {}
        cb = block.get("controller_budget") or {}
        pricing = block.get("pricing") or {}
        values = {
            "max_calls": cb.get("max_calls", _env_int("AUTOSELECTION_MAX_CALLS")),
            "max_input_tokens": cb.get("max_input_tokens", _env_int("AUTOSELECTION_MAX_INPUT_TOKENS")),
            "max_output_tokens": cb.get("max_output_tokens", _env_int("AUTOSELECTION_MAX_OUTPUT_TOKENS")),
            "max_cost_usd": cb.get("max_cost_usd", _env_float("AUTOSELECTION_MAX_COST_USD")),
            "input_price_per_mtok": pricing.get("input_per_mtok", _env_float("AUTOSELECTION_INPUT_PRICE_PER_MTOK")),
            "output_price_per_mtok": pricing.get("output_per_mtok", _env_float("AUTOSELECTION_OUTPUT_PRICE_PER_MTOK")),
            "cache_read_price_per_mtok": pricing.get("cache_read_per_mtok", _env_float("AUTOSELECTION_CACHE_READ_PRICE_PER_MTOK")),
            "cache_write_price_per_mtok": pricing.get("cache_write_per_mtok", _env_float("AUTOSELECTION_CACHE_WRITE_PRICE_PER_MTOK")),
        }
        model_id = model_id or block.get("controller_model_id")
        missing = [name for name in ("max_calls", "max_input_tokens", "max_output_tokens", "max_cost_usd") if values[name] is None]
        if require and missing:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "AutoSelection API budget is incomplete", missing=missing)
        if require and values["max_cost_usd"] is not None and (values["input_price_per_mtok"] is None or values["output_price_per_mtok"] is None):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "AutoSelection API prices are required when max_cost_usd is set")
        return cls(ledger_path=str(ledger_path), model_id=str(model_id or ""), **values)

    def _rows(self):
        return self.ledger.rows()

    def _reserved(self):
        rows = self._rows()
        completed = {row.get("call_id") for row in rows if row.get("status") in ("completed", "failed", "unknown")}
        reserved = [row for row in rows if row.get("status") == "reserved" and row.get("call_id") not in completed]
        return {
            "calls": len(reserved),
            "input_tokens": sum(int(row.get("reserved_api_input_tokens") or 0) for row in reserved),
            "output_tokens": sum(int(row.get("reserved_api_output_tokens") or 0) for row in reserved),
            "api_usd": sum(float(row.get("reserved_api_usd") or 0.0) for row in reserved),
        }

    def spent(self):
        rows = self._rows()
        return {
            "calls": sum(1 for row in rows if row.get("status") in ("completed", "failed", "unknown")),
            "input_tokens": sum(int(row.get("api_input_tokens") or 0) for row in rows),
            "output_tokens": sum(int(row.get("api_output_tokens") or 0) for row in rows),
            "api_usd": sum(float(row.get("api_usd") or 0.0) for row in rows),
            "unknown": sum(1 for row in rows if row.get("status") == "unknown"),
        }

    def check(self, *, estimated_input_tokens=0, max_output_tokens=0):
        with self._lock:
            state = self.spent()
            reserved = self._reserved()
            if state["unknown"]:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "Unresolved unknown API call exists; reconcile it before spending more", ledger=str(self.ledger_path))
            if reserved["calls"]:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "Unresolved API reservation exists; reconcile it before retrying", ledger=str(self.ledger_path), reserved=reserved["calls"])
            if self.max_calls is not None and state["calls"] + reserved["calls"] + 1 > self.max_calls:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "API call budget exhausted", spent=state["calls"], reserved=reserved["calls"], limit=self.max_calls)
            if self.max_input_tokens is not None and state["input_tokens"] + reserved["input_tokens"] + int(estimated_input_tokens) > self.max_input_tokens:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "API input-token budget exhausted", spent=state["input_tokens"], reserved=reserved["input_tokens"], limit=self.max_input_tokens)
            if self.max_output_tokens is not None and state["output_tokens"] + reserved["output_tokens"] + int(max_output_tokens) > self.max_output_tokens:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "API output-token budget exhausted", spent=state["output_tokens"], reserved=reserved["output_tokens"], limit=self.max_output_tokens)
            estimated_cost = 0.0
            if self.input_price_per_mtok is not None:
                estimated_cost += estimated_input_tokens * self.input_price_per_mtok / 1_000_000
            if self.output_price_per_mtok is not None:
                estimated_cost += max_output_tokens * self.output_price_per_mtok / 1_000_000
            if self.max_cost_usd is not None and state["api_usd"] + reserved["api_usd"] + estimated_cost > self.max_cost_usd:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "API dollar budget exhausted", spent=state["api_usd"], reserved=reserved["api_usd"], limit=self.max_cost_usd)

    def reserve(self, *, model, prompt_sha256, estimated_input_tokens, max_output_tokens):
        with self._lock:
            self.check(estimated_input_tokens=estimated_input_tokens, max_output_tokens=max_output_tokens)
            call_id = hashlib.sha256(f"{time.time_ns()}|{model}|{prompt_sha256}".encode()).hexdigest()[:32]
            estimate_cost = 0.0
            if self.input_price_per_mtok is not None:
                estimate_cost += estimated_input_tokens * self.input_price_per_mtok / 1_000_000
            if self.output_price_per_mtok is not None:
                estimate_cost += max_output_tokens * self.output_price_per_mtok / 1_000_000
            self.ledger.append(
                "agent_api",
                status="reserved",
                call_id=call_id,
                model=model,
                prompt_sha256=prompt_sha256,
                reserved_api_input_tokens=int(estimated_input_tokens),
                reserved_api_output_tokens=int(max_output_tokens),
                reserved_api_usd=float(estimate_cost),
            )
            return call_id

    def settle(self, call_id, *, model, usage, status="completed", error=None):
        with self._lock:
            if status == "completed" and not isinstance(usage, dict):
                status = "unknown"
            input_tokens = output_tokens = cache_read = cache_write = 0
            if isinstance(usage, dict):
                input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
                cache_read = int(details.get("cached_tokens") or usage.get("cache_read_tokens") or 0)
                cache_write = int(usage.get("cache_write_tokens") or details.get("cache_write_tokens") or 0)
            cost = 0.0
            if self.input_price_per_mtok is not None:
                billable_input = max(0, input_tokens - cache_read)
                cost += billable_input * self.input_price_per_mtok / 1_000_000
            if self.output_price_per_mtok is not None:
                cost += output_tokens * self.output_price_per_mtok / 1_000_000
            if self.cache_read_price_per_mtok is not None:
                cost += cache_read * self.cache_read_price_per_mtok / 1_000_000
            if self.cache_write_price_per_mtok is not None:
                cost += cache_write * self.cache_write_price_per_mtok / 1_000_000
            row = {
                "status": status,
                "call_id": call_id,
                "api_input_tokens": input_tokens,
                "api_output_tokens": output_tokens,
                "api_cache_read_tokens": cache_read,
                "api_cache_write_tokens": cache_write,
                "api_usd": cost,
                "usage_complete": status == "completed" and isinstance(usage, dict),
                "model": model,
                "provider": getattr(self, "provider", "configured_endpoint"),
                "cash_charge_usd": None,
                "cost_basis": "Go catalog estimate; subscription allowance/cash not inferred" if getattr(self, "provider", None) == "opencode_go" else "configured_token_prices",
                "provider_usage": usage.get("opencode") if isinstance(usage, dict) else None,
            }
            if error:
                row["error"] = str(error)[:500]
            self.ledger.append("agent_api", **row)
            state = self.spent()
            if self.max_input_tokens is not None and state["input_tokens"] > self.max_input_tokens:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "Actual API input usage exceeded the hard budget", spent=state["input_tokens"], limit=self.max_input_tokens)
            if self.max_output_tokens is not None and state["output_tokens"] > self.max_output_tokens:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "Actual API output usage exceeded the hard budget", spent=state["output_tokens"], limit=self.max_output_tokens)
            if self.max_cost_usd is not None and state["api_usd"] > self.max_cost_usd:
                raise BaselineError(Codes.BUDGET_EXHAUSTED, "Actual API cost exceeded the hard budget", spent=state["api_usd"], limit=self.max_cost_usd)
            return row

    def unresolved(self):
        rows = self._rows()
        return [row for row in rows if row.get("status") in ("reserved", "unknown")]


class BudgetedLLMClient:
    """Drop-in replacement for upstream ``LLMClient`` with one shared budget."""

    def __init__(self, api_key=None, base_url=None, model="", timeout=1000, max_retries=3, *, budget: ApiBudget):
        self.model = model
        self.budget = budget
        import openai
        kwargs = {"timeout": timeout, "max_retries": 0}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url
        if getattr(budget, "default_headers", None):
            kwargs["default_headers"] = budget.default_headers
        self._client = openai.OpenAI(**kwargs)

    @staticmethod
    def _text(response):
        content = response.choices[0].message.content or ""
        reasoning = getattr(response.choices[0].message, "reasoning_content", None)
        if reasoning:
            return "", content.strip(), content
        from recipe_sandbox.agents.base import _split_thinking
        thinking, answer = _split_thinking(content)
        return thinking, answer, content

    def _call(self, prompt, temperature):
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        estimated_input = max(1, len(prompt) // 4)
        max_output = min(4096, self.budget.max_output_tokens or 4096)
        call_id = self.budget.reserve(
            model=self.model, prompt_sha256=prompt_hash,
            estimated_input_tokens=min(estimated_input, self.budget.max_input_tokens or estimated_input),
            max_output_tokens=max_output,
        )
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_output,
            )
        except BaseException as exc:
            self.budget.settle(call_id, model=self.model, usage=None, status="unknown", error=exc)
            raise
        usage = getattr(response, "usage", None)
        if isinstance(usage, dict):
            usage = usage
        elif usage is not None:
            details = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
            usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "prompt_tokens_details": (
                    {"cached_tokens": getattr(details, "cached_tokens", None)}
                    if details is not None else None
                ),
            }
        if usage and getattr(self.budget, "provider", None) == "opencode_go":
            raw = response.model_dump() if hasattr(response, "model_dump") else {}
            usage["opencode"] = (raw.get("usage") or {}).get("opencode") or raw.get("opencode")
        self.budget.settle(call_id, model=self.model, usage=usage, status="completed" if usage else "unknown")
        if not usage:
            raise BaselineError(Codes.INVALID_SCORE, "API response has no usage; cost is unknown, not zero", model=self.model)
        return self._text(response)

    def chat(self, prompt, temperature=0.6):
        _thinking, answer, _raw = self._call(prompt, temperature)
        return answer

    def chat_with_reasoning(self, prompt, temperature=0.6):
        thinking, answer, raw = self._call(prompt, temperature)
        from recipe_sandbox.agents.base import ReasoningResponse
        return ReasoningResponse(thinking=thinking, answer=answer, raw=raw)


class BudgetedController:
    """Wrap a ``complete(system,user)->{text,usage}`` callable with the ledger."""

    def __init__(self, complete, *, budget: ApiBudget, model_id: str):
        self.complete = complete
        self.budget = budget
        self.model_id = model_id

    def __call__(self, system, user):
        prompt = f"{system}\n\n{user}"
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        estimated = max(1, len(prompt) // 4)
        call_id = self.budget.reserve(
            model=self.model_id, prompt_sha256=prompt_hash,
            estimated_input_tokens=min(estimated, self.budget.max_input_tokens or estimated),
            max_output_tokens=min(4096, self.budget.max_output_tokens or 4096),
        )
        try:
            result = self.complete(system, user)
        except BaseException as exc:
            self.budget.settle(call_id, model=self.model_id, usage=None, status="unknown", error=exc)
            raise
        usage = result.get("usage") if isinstance(result, dict) else None
        self.budget.settle(call_id, model=self.model_id, usage=usage, status="completed" if usage else "unknown")
        if not usage:
            raise BaselineError(Codes.INVALID_SCORE, "Controller response has no usage; cost is unknown, not zero")
        return result
