"""Budgeted adapters for the three official AutoSelection agents.

The upstream agent classes instantiate ``recipe_sandbox.agents.base.LLMClient``
internally.  ``build_agents`` patches that class for the duration of one run so
Action/Feedback/Selection calls all pass through the same reservation and
settlement ledger.  Usage is settled from the actual API response; missing usage
is recorded as unknown and blocks further formal calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from urllib.parse import urlparse
from dataclasses import dataclass
from pathlib import Path

from ..budget import Ledger
from ..common import read_json, read_jsonl
from ..errors import BaselineError, Codes


class PolicyResponseError(BaselineError):
    """The provider answered, but the response is unusable as a policy action.

    The HTTP call and its usage are still settled in the shared budget ledger;
    callers may stop the current local search branch and retain already
    evaluated historical candidates.  This class must never be used for
    identity, evidence, asset or budget uncertainty failures.
    """


def _response_headers(exc):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    return headers or {}


def _header_value(headers, name):
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).lower() == name.lower():
                return value
        return None
    getter = getattr(headers, "get", None)
    return getter(name) if callable(getter) else None


def retry_after_seconds(exc, *, default=1.0):
    """Return a bounded numeric Retry-After wait for a 429-like exception."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status != 429:
        return None
    headers = _response_headers(exc)
    raw = _header_value(headers, "retry-after")
    if raw is None:
        raw = _header_value(headers, "x-ratelimit-reset-after")
    try:
        seconds = float(raw) if raw is not None else float(default)
    except (TypeError, ValueError):
        seconds = float(default)
    if not math.isfinite(seconds) or seconds < 0:
        seconds = float(default)
    return min(seconds, 120.0)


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
    use_provider_catalog_cost: bool = False
    pricing_source: str | None = None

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
        self.default_headers = None
        self.provider = None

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
            "pricing_source": pricing.get("source") or pricing.get("pricing_source"),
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

    def _cancelled_calls(self):
        return {row.get("call_id") for row in self._rows()
                if row.get("status") == "cancelled" and row.get("call_id")}

    def _reserved(self):
        rows = self._rows()
        completed = set(self._settled_by_call()) | self._cancelled_calls()
        reserved = [row for row in rows if row.get("status") == "reserved" and row.get("call_id") not in completed]
        return {
            "calls": len(reserved),
            "input_tokens": sum(int(row.get("reserved_api_input_tokens") or 0) for row in reserved),
            "output_tokens": sum(int(row.get("reserved_api_output_tokens") or 0) for row in reserved),
            "api_usd": sum(float(row.get("reserved_api_usd") or 0.0) for row in reserved),
        }

    def _settled_by_call(self):
        result = {}
        for row in self._rows():
            if row.get("status") in ("completed", "failed", "unknown") and row.get("call_id"):
                result[row["call_id"]] = row
            elif (row.get("status") == "reconciled"
                  and row.get("disposition") == "accept_unknown_estimate"):
                result[row["call_id"]] = row
        return result

    def spent(self):
        rows = list(self._settled_by_call().values())
        def accounted_cost(row):
            fallback = float(row.get("budget_cost_usd", row.get("api_usd")) or 0.0)
            provider = row.get("provider_usage")
            if (self.use_provider_catalog_cost and row.get("status") == "completed"
                    and row.get("response_id") and isinstance(provider, dict)):
                value = provider.get("list_cost")
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value >= 0):
                    return float(value)
            return fallback
        return {
            "calls": len(rows),
            "input_tokens": sum(int(row.get("budget_input_tokens", row.get("api_input_tokens")) or 0) for row in rows),
            "output_tokens": sum(int(row.get("budget_output_tokens", row.get("api_output_tokens")) or 0) for row in rows),
            "api_usd": sum(accounted_cost(row) for row in rows),
            "unknown": sum(1 for row in rows if row.get("status") == "unknown"),
            "accepted_unknown": sum(1 for row in rows if row.get("disposition") == "accept_unknown_estimate"),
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

    def record_rate_limit(self, call_id, *, seconds, error=None, meta=None):
        """Append a shared rate-limit wait notice; never charges tokens/cost."""
        with self._lock:
            wait_until = time.time() + max(0.0, float(seconds))
            return self.ledger.append(
                "agent_api",
                status="rate_limited",
                call_id=call_id,
                retry_after_seconds=float(seconds),
                wait_until_unix=wait_until,
                error=str(error)[:500] if error else None,
                **(meta or {}),
            )

    def wait_for_rate_limit(self):
        """All agents sharing this ledger wait for the latest 429 gate."""
        while True:
            with self._lock:
                waits = [float(row.get("wait_until_unix") or 0.0)
                         for row in self._rows()
                         if row.get("status") == "rate_limited"]
            remaining = max(waits) - time.time() if waits else 0.0
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1.0))

    def settle(self, call_id, *, model, usage, status="completed", error=None, meta=None):
        with self._lock:
            meta = dict(meta or {})
            previous = next((row for row in self._rows()
                             if row.get("call_id") == call_id
                             and row.get("status") in ("completed", "failed", "unknown")),
                            None)
            if previous is not None:
                # Idempotent settlement; a second response cannot charge twice.
                return previous
            if status == "completed" and not isinstance(usage, dict):
                status = "unknown"
            known = status == "completed" and isinstance(usage, dict)
            input_tokens = output_tokens = cache_read = cache_write = None
            cache_miss = reasoning_tokens = None
            if known:
                input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
                output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
                raw_details = (usage.get("prompt_tokens_details")
                               or usage.get("input_tokens_details") or {})
                details = raw_details if isinstance(raw_details, dict) else {}
                cache_read = details.get("cached_tokens", usage.get("cache_read_tokens"))
                cache_write = usage.get("cache_write_tokens", details.get("cache_write_tokens"))
                # DeepSeek official reports cache miss separately; preserve it.
                cache_miss = usage.get("prompt_cache_miss_tokens")
                if cache_miss is None and input_tokens is not None and cache_read is not None:
                    # Only derive miss tokens when provider explicitly supplied
                    # both total input and cache-hit counters; never infer when
                    # either is missing.
                    try:
                        cache_miss = int(input_tokens) - int(cache_read)
                    except (TypeError, ValueError):
                        cache_miss = None
                out_details = (usage.get("completion_tokens_details")
                               or usage.get("output_tokens_details") or {})
                if isinstance(out_details, dict):
                    reasoning_tokens = out_details.get("reasoning_tokens")
                if reasoning_tokens is None:
                    reasoning_tokens = usage.get("reasoning_tokens")

                def _valid_count(value):
                    return (value is not None and not isinstance(value, bool)
                            and isinstance(value, (int, float)) and value >= 0)
                if cache_read is not None and not _valid_count(cache_read):
                    cache_read = None
                if cache_write is not None and not _valid_count(cache_write):
                    cache_write = None
                if cache_miss is not None and not _valid_count(cache_miss):
                    cache_miss = None
                if reasoning_tokens is not None and not _valid_count(reasoning_tokens):
                    reasoning_tokens = None
                # Missing critical counters are unknown, never zero.
                if input_tokens is None or output_tokens is None:
                    known = False
            cost = None
            if known:
                input_i = int(input_tokens)
                output_i = int(output_tokens)
                cache_read_i = int(cache_read or 0)
                cache_write_i = int(cache_write or 0)
                if self.input_price_per_mtok is not None:
                    discounted = cache_read_i if self.cache_read_price_per_mtok is not None else 0
                    cost = (cost or 0.0) + max(0, input_i - discounted) * self.input_price_per_mtok / 1_000_000
                if self.output_price_per_mtok is not None:
                    cost = (cost or 0.0) + output_i * self.output_price_per_mtok / 1_000_000
                if self.cache_read_price_per_mtok is not None:
                    cost = (cost or 0.0) + cache_read_i * self.cache_read_price_per_mtok / 1_000_000
                if self.cache_write_price_per_mtok is not None:
                    cost = (cost or 0.0) + cache_write_i * self.cache_write_price_per_mtok / 1_000_000
            reserved = next((r for r in self._rows() if r.get("call_id") == call_id
                             and r.get("status") == "reserved"), {})
            provider_usage = usage.get("opencode") if isinstance(usage, dict) else None
            if known and isinstance(provider_usage, dict):
                list_cost = provider_usage.get("list_cost")
                if isinstance(list_cost, (int, float)) and list_cost >= 0:
                    cost = max(cost or 0.0, float(list_cost))
            row = {
                "status": "completed" if known else ("unknown" if status == "completed" else status),
                "call_id": call_id,
                "api_input_tokens": int(input_tokens) if known else None,
                "api_output_tokens": int(output_tokens) if known else None,
                "api_cache_read_tokens": int(cache_read or 0) if known else None,
                "api_cache_write_tokens": int(cache_write or 0) if known else None,
                "api_cache_miss_tokens": int(cache_miss) if known and cache_miss is not None else None,
                "api_reasoning_tokens": int(reasoning_tokens) if known and reasoning_tokens is not None else None,
                "reasoning_tokens_present": bool(known and reasoning_tokens is not None),
                "api_usd": cost,
                "usage_complete": known,
                "token_complete": known,
                "cost_complete": cost is not None,
                "usage_source": usage.get("usage_source") if isinstance(usage, dict) else None,
                "reserved_api_input_tokens": reserved.get("reserved_api_input_tokens"),
                "reserved_api_output_tokens": reserved.get("reserved_api_output_tokens"),
                "reserved_api_usd": reserved.get("reserved_api_usd"),
                "model": model,
                "requested_model": model,
                "provider": getattr(self, "provider", None) or "configured_endpoint",
                "pricing_source": getattr(self, "pricing_source", None),
                "response_reasoning_content_present": meta.get("response_reasoning_content_present"),
                "cash_charge_usd": None,
                "cost_basis": "Go catalog estimate; subscription allowance/cash not inferred" if getattr(self, "provider", None) == "opencode_go" else "configured_token_prices",
                "provider_usage": usage.get("opencode") if isinstance(usage, dict) else None,
                "response_id": usage.get("response_id") if isinstance(usage, dict) else None,
                "response_model": usage.get("response_model") if isinstance(usage, dict) else None,
                "finish_reason": usage.get("finish_reason") if isinstance(usage, dict) else None,
                "http_status": meta.get("http_status"),
                "request_sha256": meta.get("request_sha256"),
                "response_sha256": meta.get("response_sha256"),
                "error_type": meta.get("error_type"),
                "retry_after_seconds": meta.get("retry_after_seconds"),
                "attempt": meta.get("attempt"),
            }
            for key in ("provider", "response_model", "finish_reason", "http_status",
                        "request_sha256", "response_sha256", "error_type",
                        "retry_after_seconds", "attempt", "response_reasoning_content_present",
                        "pricing_source"):
                if key in meta and meta.get(key) is not None:
                    row[key] = meta[key]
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
        settled = self._settled_by_call()
        cancelled = self._cancelled_calls()
        reservations = {r["call_id"]: r for r in self._rows()
                        if r.get("status") == "reserved"}
        return ([r for cid, r in reservations.items()
                 if cid not in settled and cid not in cancelled]
                + [r for r in settled.values() if r.get("status") == "unknown"])

    def cancel_reservation(self, call_id, *, reason):
        """Release an unsent reservation without charging a call or tokens."""
        if not reason:
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Cancelled reservation needs a reason")
        with self._lock:
            rows = self._rows()
            existing = [row for row in rows if row.get("call_id") == call_id]
            if not existing:
                raise BaselineError(Codes.INVALID_CONFIG,
                                    "Unknown API reservation", call_id=call_id)
            if any(row.get("status") == "cancelled" for row in existing):
                return next(row for row in existing
                            if row.get("status") == "cancelled")
            if any(row.get("status") in ("completed", "failed", "unknown",
                                         "reconciled")
                   for row in existing):
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    "Settled API call cannot be cancelled as unsent",
                    call_id=call_id)
            if not any(row.get("status") == "reserved" for row in existing):
                raise BaselineError(Codes.INVALID_CONFIG,
                                    "API call has no active reservation",
                                    call_id=call_id)
            return self.ledger.append(
                "agent_api", status="cancelled", call_id=call_id,
                reason=str(reason)[:500], actual_provider_usage=False,
                cancelled_before_send=True, api_input_tokens=None,
                api_output_tokens=None, api_usd=None, usage_complete=False,
                token_complete=False, cost_complete=False,
            )

    def acknowledge_unknown(self, call_id, *, reason, authorization):
        """Accept unknown usage explicitly; estimates consume budget, not actuals.

        The original unknown row remains immutable. A reservation estimate is
        not an upper bound and is never represented as provider consumption.
        """
        if not reason or not authorization:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown disposition needs reason and authorization")
        with self._lock:
            current = self._settled_by_call().get(call_id)
            if current and current.get("disposition") == "accept_unknown_estimate":
                return current
            if not current or current.get("status") != "unknown":
                raise BaselineError(Codes.INVALID_CONFIG, "Only a recorded unknown call can be acknowledged")
            reserved = next((r for r in self._rows() if r.get("call_id") == call_id
                             and r.get("status") == "reserved"), None)
            if reserved is None:
                raise BaselineError(Codes.INVALID_CONFIG, "Unknown call has no reservation evidence")
            return self.ledger.append(
                "agent_api", status="reconciled", call_id=call_id,
                disposition="accept_unknown_estimate", source="explicit_user_authorization",
                reason=reason, authorization=authorization,
                budget_input_tokens=reserved["reserved_api_input_tokens"],
                budget_output_tokens=reserved["reserved_api_output_tokens"],
                budget_cost_usd=reserved["reserved_api_usd"],
                api_input_tokens=None, api_output_tokens=None, api_usd=None,
                actual_provider_usage=False, estimate_is_upper_bound=False,
                token_complete=False, cost_complete=False,
            )

    def reconcile(self, call_id, *, disposition, evidence, source):
        """Append-only reconciliation; never rewrites the original row."""
        with self._lock:
            row = self.ledger.append(
                "agent_api", status="reconciled", call_id=call_id,
                disposition=disposition, evidence=evidence, source=source,
                reconciled_unknown=True)
            return row


def _stable_go_session(ledger_path):
    return "self-curate-" + hashlib.sha256(str(Path(ledger_path).resolve()).encode("utf-8")).hexdigest()[:24]


def _serialize_meta(response, text, *, raw_payload=None, finish_reason=None):
    raw = raw_payload
    if raw is None and response is not None and hasattr(response, "model_dump"):
        try:
            raw = response.model_dump()
        except Exception:
            raw = None
    response_id = getattr(response, "id", None) or (raw or {}).get("id")
    response_model = getattr(response, "model", None) or (raw or {}).get("model")
    if finish_reason is None and response is not None:
        try:
            finish_reason = getattr(response.choices[0], "finish_reason", None)
        except Exception:
            finish_reason = None
    reasoning_content_present = False
    try:
        if isinstance(raw, dict):
            message = ((raw.get("choices") or [{}])[0] or {}).get("message") or {}
            reasoning_content_present = message.get("reasoning_content") is not None
        else:
            reasoning_content_present = getattr(response.choices[0].message,
                                                "reasoning_content", None) is not None
    except Exception:
        reasoning_content_present = False
    response_hash = hashlib.sha256(
        json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest() if raw is not None else hashlib.sha256(
        (str(text) + "|" + str(finish_reason)).encode("utf-8")
    ).hexdigest()
    return {
        "response_id": response_id,
        "response_model": response_model,
        "finish_reason": finish_reason,
        "response_reasoning_content_present": reasoning_content_present,
        "response_sha256": response_hash,
    }


class BudgetedLLMClient:
    """Drop-in replacement for upstream ``LLMClient`` with one shared budget."""

    def __init__(self, api_key=None, base_url=None, model="", timeout=1000, max_retries=3, *, budget: ApiBudget):
        self.model = model
        self.budget = budget
        self.api_key = api_key
        self.base_url = base_url
        self.max_retries = max(0, min(int(max_retries), 3))
        import openai
        kwargs = {"timeout": timeout, "max_retries": 0}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url
        if getattr(budget, "default_headers", None):
            kwargs["default_headers"] = dict(budget.default_headers)
        self._opencode_go = ((urlparse(base_url or "").hostname == "opencode.ai"
                              and "/inference/go/" in (base_url or ""))
                             or getattr(budget, "provider", None) == "opencode_go")
        host = urlparse(base_url or "").hostname or ""
        self._deepseek_official = (getattr(budget, "provider", None) == "deepseek_official"
                                   or host.endswith("api.deepseek.com"))
        if self._opencode_go:
            headers = dict(kwargs.get("default_headers") or {})
            headers.setdefault("User-Agent", "self-curate-baseline-short/1.0")
            headers.setdefault("x-opencode-session", _stable_go_session(budget.ledger_path))
            kwargs["default_headers"] = headers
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

    @staticmethod
    def _usage_dict(response):
        raw = None
        if hasattr(response, "model_dump"):
            try:
                raw = response.model_dump()
            except Exception:
                raw = None
        raw_usage = raw.get("usage") if isinstance(raw, dict) else None
        if isinstance(raw_usage, dict):
            usage = dict(raw_usage)
        else:
            usage = getattr(response, "usage", None)
            if usage is None:
                return None
            if isinstance(usage, dict):
                usage = dict(usage)
            else:
                details = (getattr(usage, "prompt_tokens_details", None)
                           or getattr(usage, "input_tokens_details", None))
                usage = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "prompt_tokens_details": (
                        {"cached_tokens": getattr(details, "cached_tokens", None)}
                        if details is not None else None
                    ),
                }
        # DeepSeek official reports prompt_cache_hit_tokens / prompt_cache_miss_tokens
        # at the top level of usage.  Preserve that distinction and map cache hits
        # to the shared cached-token bookkeeping (never treated as zero or cash).
        if usage.get("prompt_cache_hit_tokens") is not None:
            details = usage.get("prompt_tokens_details")
            if not isinstance(details, dict) or details.get("cached_tokens") is None:
                usage["prompt_tokens_details"] = {
                    **(details if isinstance(details, dict) else {}),
                    "cached_tokens": usage.get("prompt_cache_hit_tokens"),
                }
        if usage.get("prompt_tokens") is None and usage.get("input_tokens") is not None:
            usage["prompt_tokens"] = usage.get("input_tokens")
        if usage.get("completion_tokens") is None and usage.get("output_tokens") is not None:
            usage["completion_tokens"] = usage.get("output_tokens")
        return usage

    def _call(self, prompt, temperature):
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        estimated_input = max(1, len(prompt) // 4)
        max_output = min(4096, self.budget.max_output_tokens or 4096)
        call_id = self.budget.reserve(
            model=self.model, prompt_sha256=prompt_hash,
            estimated_input_tokens=estimated_input,
            max_output_tokens=max_output,
        )
        self.budget.wait_for_rate_limit()
        attempt = 0
        while True:
            attempt += 1
            try:
                # Go and official DeepSeek both disable thinking explicitly in
                # the request body (DeepSeek defaults to thinking enabled).
                thinking_extra = ({"extra_body": {"thinking": {"type": "disabled"}}}
                                  if (self._opencode_go or self._deepseek_official) else {})
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_output,
                    **thinking_extra,
                )
                break
            except BaseException as exc:
                wait = retry_after_seconds(exc)
                if wait is not None and attempt <= self.max_retries:
                    self.budget.record_rate_limit(
                        call_id, seconds=wait, error=exc,
                        meta={"request_sha256": prompt_hash, "attempt": attempt,
                              "error_type": type(exc).__name__},
                    )
                    self.budget.wait_for_rate_limit()
                    continue
                self.budget.settle(
                    call_id, model=self.model, usage=None,
                    status="failed" if wait is not None else "unknown", error=exc,
                    meta={"request_sha256": prompt_hash, "attempt": attempt,
                          "error_type": type(exc).__name__,
                          "http_status": getattr(exc, "status_code", None),
                          "retry_after_seconds": wait},
                )
                raise
        usage = self._usage_dict(response)
        raw = response.model_dump() if hasattr(response, "model_dump") else None
        if usage and getattr(self.budget, "provider", None) == "opencode_go":
            usage["opencode"] = (raw or {}).get("usage", {}).get("opencode") if isinstance(raw, dict) else None
            if usage["opencode"] is None and isinstance(raw, dict):
                usage["opencode"] = raw.get("opencode")
        meta = _serialize_meta(response, None)
        meta["request_sha256"] = prompt_hash
        meta["attempt"] = attempt
        if usage:
            meta["response_id"] = meta.get("response_id") or usage.get("response_id")
        self.budget.settle(call_id, model=self.model, usage=usage,
                           status="completed" if usage else "unknown", meta=meta)
        if not usage:
            raise BaselineError(Codes.INVALID_SCORE, "API response has no usage; cost is unknown, not zero", model=self.model)
        if meta.get("finish_reason") in ("length", "content_filter"):
            raise PolicyResponseError(
                Codes.INVALID_RECIPE,
                "Policy model response was truncated or filtered; usage was charged",
                finish_reason=meta.get("finish_reason"), model=self.model,
                response_id=meta.get("response_id"),
            )
        try:
            return self._text(response)
        except Exception as exc:
            raise PolicyResponseError(
                Codes.INVALID_RECIPE,
                "Policy model response has no valid assistant message",
                finish_reason=meta.get("finish_reason"), model=self.model,
            ) from exc

    def chat(self, prompt, temperature=0.6):
        _thinking, answer, _raw = self._call(prompt, temperature)
        return answer

    def chat_with_reasoning(self, prompt, temperature=0.6):
        thinking, answer, raw = self._call(prompt, temperature)
        from recipe_sandbox.agents.base import ReasoningResponse
        return ReasoningResponse(thinking=thinking, answer=answer, raw=raw)


class BudgetedController:
    """Wrap a ``complete(system,user)->{text,usage}`` callable with the ledger."""

    def __init__(self, complete, *, budget: ApiBudget, model_id: str, max_retries: int = 2):
        self.complete = complete
        self.budget = budget
        self.model_id = model_id
        self.max_retries = max(0, min(int(max_retries), 3))

    def __call__(self, system, user):
        prompt = f"{system}\n\n{user}"
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        estimated = max(1, len(prompt) // 4)
        call_id = self.budget.reserve(
            model=self.model_id, prompt_sha256=prompt_hash,
            estimated_input_tokens=estimated,
            max_output_tokens=min(4096, self.budget.max_output_tokens or 4096),
        )
        self.budget.wait_for_rate_limit()
        attempt = 0
        while True:
            attempt += 1
            try:
                result = self.complete(system, user)
                break
            except BaseException as exc:
                wait = retry_after_seconds(exc)
                if wait is not None and attempt <= self.max_retries:
                    self.budget.record_rate_limit(
                        call_id, seconds=wait, error=exc,
                        meta={"request_sha256": prompt_hash, "attempt": attempt,
                              "error_type": type(exc).__name__},
                    )
                    self.budget.wait_for_rate_limit()
                    continue
                self.budget.settle(
                    call_id, model=self.model_id, usage=None,
                    status="failed" if wait is not None else "unknown", error=exc,
                    meta={"request_sha256": prompt_hash, "attempt": attempt,
                          "error_type": type(exc).__name__,
                          "http_status": getattr(exc, "status_code", None),
                          "retry_after_seconds": wait},
                )
                raise
        usage = result.get("usage") if isinstance(result, dict) else None
        meta = {"request_sha256": prompt_hash, "attempt": attempt}
        if isinstance(result, dict):
            for key in ("response_model", "finish_reason", "response_sha256", "response_id",
                        "http_status", "reasoning_content_present"):
                if result.get(key) is not None:
                    if key == "reasoning_content_present":
                        meta["response_reasoning_content_present"] = result.get(key)
                    else:
                        meta[key] = result.get(key)
            if result.get("response_model") is None and result.get("model") is not None:
                meta["response_model"] = result.get("model")
            raw_text = result.get("text", result.get("content"))
            if raw_text is not None and "response_sha256" not in meta:
                meta["response_sha256"] = hashlib.sha256(str(raw_text).encode("utf-8")).hexdigest()
        self.budget.settle(call_id, model=self.model_id, usage=usage,
                           status="completed" if usage else "unknown", meta=meta)
        if not usage:
            raise BaselineError(Codes.INVALID_SCORE, "Controller response has no usage; cost is unknown, not zero")
        if meta.get("finish_reason") in ("length", "content_filter"):
            raise PolicyResponseError(
                Codes.INVALID_RECIPE,
                "Controller response was truncated or filtered; usage was charged",
                finish_reason=meta.get("finish_reason"), model=self.model_id,
            )
        return result
