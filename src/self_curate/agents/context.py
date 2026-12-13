"""Context packing for role requests.

The packer accounts for the complete request: system prompt (template, manual
and protocol), tool definitions, current task/state, selected history, tool
observations and reserved output space.  It reduces context in a fixed order
and blocks when the mandatory part cannot fit.  A caller may supply an exact
tokenizer counter; otherwise the estimator and margin are recorded explicitly.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

from self_curate.contracts import ContractError, ErrorCode, canonical_json, digest
from self_curate.contracts.types import require


class ContextBudgetExceeded(ContractError):
    """Recoverable refusal raised before an over-budget model request is sent."""

    def __init__(self, message="Context budget exceeded", **details):
        super().__init__(ErrorCode.ENVIRONMENT_FAILURE, message, **details)


def char_token_counter(text):
    # Deliberately conservative for Chinese/JSON; the exact counter is preferred.
    return max(1, math.ceil(len(text) / 3))


def tokenizer_counter(tokenizer, *, kind="transformers"):
    """Build a counter over a real tokenizer; the identity is recorded."""
    if tokenizer is None:
        raise ValueError("A tokenizer counter needs a tokenizer")

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    count.kind = kind
    count.tokenizer_hash = getattr(getattr(tokenizer, "init_kwargs", {}), "get", lambda *_: None)("name_or_path") or "tokenizer"
    return count


@dataclass(frozen=True)
class ContextPolicy:
    limit: int
    output_reserve: int = 512
    tool_tokens: int = 0
    estimator: str = "chars_div_3"
    margin_tokens: int = 64
    counter_kind: str | None = None

    def __post_init__(self):
        require(type(self.limit) is int and self.limit > 0, "Context budget must be positive")
        require(type(self.output_reserve) is int and 0 <= self.output_reserve < self.limit,
                "Output reserve is outside the context budget")
        require(type(self.tool_tokens) is int and self.tool_tokens >= 0, "Tool token estimate is invalid")
        require(type(self.margin_tokens) is int and self.margin_tokens >= 0, "Margin is invalid")

    def to_dict(self):
        return {
            "limit": self.limit,
            "output_reserve": self.output_reserve,
            "tool_tokens": self.tool_tokens,
            "estimator": self.estimator,
            "margin_tokens": self.margin_tokens,
            "counter_kind": self.counter_kind,
        }


def tool_token_estimate(tool_definitions):
    """Estimate the serialized tool schema of one role's tools."""
    if not tool_definitions:
        return 0
    rows = []
    for tool in tool_definitions:
        if isinstance(tool, dict):
            rows.append(tool)
        else:
            rows.append({
                "name": getattr(tool, "name", type(tool).__name__),
                "description": getattr(tool, "description", ""),
                "inputs": getattr(tool, "inputs", None),
            })
    return max(1, math.ceil(len(canonical_json(rows)) / 3))


def _count(counter, text):
    return int(counter(text))


def _summarize(value, *, limit=24):
    """Bounded task summary carrying original record references."""
    if isinstance(value, dict):
        keys = sorted(value)
        refs = [k for k in keys if k in ("flow_id", "batch_id", "report_hash", "program_hash",
                                         "parent_hash", "evidence_report", "round", "attempt")]
        summary = {k: value[k] for k in refs}
        summary["keys"] = keys[:limit]
        return summary
    if isinstance(value, list):
        return {"count": len(value), "first": value[:4]}
    return value


def reduce_optional(payload, changes):
    """Remove only recoverable presentation details, never objective or action data."""
    work = payload.get("work") or {}
    if not work.get("task_card_id"):
        return False

    def record(path, value):
        changes.append({"field": path, "sha256": digest(value)})
        return True

    if work.get("work_guide"):
        return record("work_guide", work.pop("work_guide"))
    node = work.get("node") or {}
    for key in ("output_ids", "exclusions"):
        if isinstance(node, dict) and node.get(key):
            return record("node." + key, node.pop(key))
    history = work.get("history")
    if isinstance(history, list) and len(history) > 1 and work.get("history_refs"):
        removed = history[:-1]
        work["history"] = history[-1:]
        work["older_history_on_demand"] = len(removed)
        return record("work.history[:-1]", removed)
    # Preserve global citation indexes. Replace only old drill-down data,
    # never the validity checks, distributions, current tool result or sample path.
    observations = work.get("observations") or []
    for row in observations[:-1]:
        if not isinstance(row, dict) or row.get("tool") not in {
                "node_samples", "metric_coverage", "round_history", "representative_samples"}:
            continue
        value = row.get("observation")
        if isinstance(value, dict) and not value.get("on_demand") and len(canonical_json(value)) > 400:
            row["observation"] = {"on_demand": True, "total": value.get("total"),
                                  "note": "Read this tool again before citing omitted details."}
            return record("observations.call." + str(row.get("call")), value)
    return False


def fit_messages(account, *, role, call_id, messages, tools, max_tokens, payload):
    """Check the actual SDK messages. Repack a copy, keeping tool pairs intact."""
    messages = deepcopy(messages)
    local = deepcopy(payload)
    changes = []
    original = json.dumps(payload, ensure_ascii=False)
    stage = (payload.get("work") or {}).get("task_card_id")
    initial = None
    while True:
        try:
            account.check(role=role, call_id=call_id, messages=messages, tools=tools,
                          max_tokens=max_tokens, stage=stage, trimmed=changes,
                          initial_total=initial)
            return messages
        except ContextBudgetExceeded as exc:
            receipt = exc.details.get("receipt")
            if not receipt or receipt["output_max_tokens"] != account.output_reserve:
                raise
            initial = initial or receipt["total_tokens"]
            # The user task is embedded in Smol's message. Only replace its
            # exact JSON serialization, never an arbitrary substring of evidence.
            replaced = False
            for msg in messages:
                if msg.get("role") != "user":
                    continue
                content = msg.get("content")
                pieces = content if isinstance(content, list) else [msg]
                for piece in pieces:
                    key = "text" if isinstance(content, list) else "content"
                    if not isinstance(piece, dict) or original not in (piece.get(key) or ""):
                        continue
                    if reduce_optional(local, changes):
                        updated = json.dumps(local, ensure_ascii=False)
                        piece[key] = piece[key].replace(original, updated, 1)
                        original = updated
                        replaced = True
                    break
                if replaced:
                    break
            if replaced:
                continue
            # Only previous read-only exchanges can be dropped. Keep the latest
            # result and every outstanding call, including parallel calls.
            groups = []
            for i, msg in enumerate(messages):
                calls = msg.get("tool_calls") or []
                if msg.get("role") != "assistant" or not calls:
                    continue
                ids = {c.get("id") for c in calls}
                end = i + 1
                while end < len(messages) and messages[end].get("role") == "tool":
                    end += 1
                if None not in ids and ids == {x.get("tool_call_id") for x in messages[i+1:end]}:
                    groups.append((i, end, calls))
            for start, end, calls in groups[:-1]:
                names = [(c.get("function") or {}).get("name") for c in calls]
                if all(n in {"node_samples", "round_history", "representative_samples",
                             "training_exposure", "operator_catalog", "sample_path"} for n in names):
                    changes.append({"field": "old_tool_exchange", "tools": names,
                                    "sha256": digest(messages[start:end])})
                    del messages[start:end]
                    break
            else:
                raise


def pack_role_context(
    *,
    role,
    system_prompt,
    work,
    history,
    task_state,
    namespace,
    prompt_hash,
    model_ref,
    session_id,
    context_policy: ContextPolicy,
    counter: Callable[[str], int],
    tool_definitions=None,
):
    """Return ``(payload, decision)`` or raise if the mandatory part cannot fit.

    Reduction order: bounded tool output (enforced by the toolbox), drop oldest
    history, replace task state with a bounded summary that keeps record refs,
    then block.  Current work is never silently truncated.
    """
    policy = context_policy
    if tool_definitions is not None:
        policy = ContextPolicy(
            limit=policy.limit,
            output_reserve=policy.output_reserve,
            tool_tokens=tool_token_estimate(tool_definitions),
            estimator=policy.estimator,
            margin_tokens=policy.margin_tokens,
            counter_kind=policy.counter_kind,
        )
    available = policy.limit - policy.output_reserve - policy.tool_tokens - policy.margin_tokens
    if available <= 0:
        raise ContractError(
            ErrorCode.INVALID_CONFIG,
            "Context budget leaves no room after tools/output reserve",
            role=role,
            budget=policy.to_dict(),
        )
    payload = {
        "schema": "role-work-v1",
        "role": role,
        "session_id": session_id,
        "model_ref": model_ref,
        "memory_namespace": namespace,
        "prompt_hash": prompt_hash,
        "work": deepcopy(work),
        "history": list(history),
        "task_state": task_state,
        "history_omitted": 0,
    }
    omitted = []
    summarised = False
    tool_truncated = []
    initial_used = None
    while True:
        used = (_count(counter, canonical_json(payload))
                + _count(counter, system_prompt))
        initial_used = initial_used or used
        if used <= available:
            break
        if payload["history"]:
            omitted.append(payload["history"].pop(0))
            payload["history_omitted"] = len(omitted)
            continue
        if not summarised and payload.get("task_state"):
            payload["task_state"] = _summarize(payload["task_state"])
            payload["task_state_summary"] = True
            summarised = True
            continue
        if reduce_optional(payload, tool_truncated):
            continue
        mandatory = _count(counter, canonical_json({
            "system": system_prompt, "work": payload["work"],
            "task_state": payload["task_state"], "protocol": payload["schema"],
        }))
        raise ContractError(
            ErrorCode.ENVIRONMENT_FAILURE,
            "Mandatory role context exceeds the context budget; blocking instead of truncating work",
            role=role,
            budget=policy.to_dict(),
            estimated_mandatory_tokens=mandatory,
            available_tokens=available,
            history_omitted=len(omitted), initial_tokens=initial_used, trimmed=tool_truncated,
        )
    payload["history_omitted"] = len(omitted)

    decision = {
        "limit": policy.limit,
        "output_reserve": policy.output_reserve,
        "tool_tokens": policy.tool_tokens,
        "margin_tokens": policy.margin_tokens,
        "available_tokens": available,
        "estimated_tokens": (_count(counter, canonical_json(payload))
                             + _count(counter, system_prompt)),
        "estimator": policy.estimator,
        "counter_kind": policy.counter_kind,
        "history_omitted": len(omitted),
        "initial_tokens": initial_used,
        "history_dropped_call_ids": [e.get("call_id") for e in omitted if isinstance(e, dict)],
        "retained_work_fields": sorted(payload["work"]),
        "task_state_summarised": summarised,
        "tool_results_truncated": tool_truncated,
        "policy_hash": digest(policy.to_dict()),
    }
    # Accounting belongs in the audit log, not the model input.
    return payload, decision


def _message_text(message):
    if isinstance(message, dict):
        content = message.get("content")
        role = message.get("role")
    else:
        content = getattr(message, "content", None)
        role = str(getattr(message, "role", ""))
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    if tool_calls is not None and not isinstance(tool_calls, (str, int, float, bool, list, dict)):
        tool_calls = str(tool_calls)
    try:
        return canonical_json({"role": str(role), "content": content, "tool_calls": tool_calls})
    except Exception:
        return str({"role": str(role), "content": content, "tool_calls": tool_calls})


class TokenAccount:
    """Exact request-shape accounting immediately before a model call.

    Counts the actual messages, tool schemas and output cap.  A real chat
    tokenizer/template is used when supplied; otherwise the estimator label is
    explicit and is never reported as a tokenizer count.
    """

    def __init__(self, *, limit, output_reserve, margin_tokens=64, counter=None,
                 tokenizer=None, tokenizer_identity="unknown", receipts_path=None,
                 estimator="chars_div_3", model_hash="", fallback="error"):
        self.limit = int(limit)
        self.output_reserve = int(output_reserve)
        self.margin_tokens = int(margin_tokens)
        self.counter = counter or char_token_counter
        self.tokenizer = tokenizer
        self.tokenizer_identity = tokenizer_identity
        self.receipts_path = Path(receipts_path) if receipts_path else None
        self.estimator = estimator
        self.model_hash = model_hash
        self.fallback = fallback
        self.sequence = 0
        self.receipts = []
        require(fallback in ("error", "estimate"), "Token fallback must be error or estimate")
        require(self.limit > self.output_reserve, "Context limit must exceed output reserve")

    def _fallback_text(self, text, exc):
        reason = type(exc).__name__ + ": " + str(exc)[:160]
        if self.fallback == "error":
            raise ContextBudgetExceeded(
                "Tokenizer/chat-template counting failed and fallback is disabled",
                fallback_reason=reason,
                tokenizer_hash=self.tokenizer_identity,
            ) from exc
        return int(self.counter(text)), "fallback_chars_div_3", False, True, reason

    def _count_text(self, text):
        if self.tokenizer is None:
            return int(self.counter(text)), "chars_div_3", False, False, None
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False)), "tokenizer_encode", True, False, None
        except Exception as exc:
            return self._fallback_text(text, exc)

    def _count_messages(self, messages):
        serialized = "\n".join(_message_text(message) for message in messages)
        if self.tokenizer is None:
            return int(self.counter(serialized)), "chars_div_3", False, False, None
        try:
            rendered = self.tokenizer.apply_chat_template(
                list(messages), tokenize=True, add_generation_prompt=True,
            )
            if hasattr(rendered, "keys"):
                rendered = rendered["input_ids"]
            return len(rendered), "chat_template", True, False, None
        except Exception as chat_exc:
            try:
                return (len(self.tokenizer.encode(serialized, add_special_tokens=False)),
                        "tokenizer_encode_messages", False, False, None)
            except Exception as exc:
                return self._fallback_text(serialized, exc)

    def check(self, *, role, call_id, messages, tools=(), max_tokens=None,
              tool_definitions=None, stage=None, trimmed=(), initial_total=None):
        self.sequence += 1
        try:
            (message_tokens, message_method, message_exact,
             fallback_used, fallback_reason) = self._count_messages(messages)
        except ContextBudgetExceeded as exc:
            receipt = {
                "role": role, "call_id": call_id, "sequence": self.sequence,
                "model_hash": self.model_hash, "tokenizer_hash": self.tokenizer_identity,
                "message_count_method": "tokenizer_failed",
                "message_tokens": None, "message_exact": False,
                "tool_count_method": "chars_div_3", "tool_tokens": None,
                "tool_exact": False,
                "protocol_overhead_method": "configured_margin",
                "protocol_overhead_tokens": self.margin_tokens,
                "fallback_used": True,
                "fallback_reason": exc.details.get("fallback_reason"),
                "output_max_tokens": max_tokens,
                "output_reserve": self.output_reserve,
                "context_limit": self.limit,
                "margin_tokens": self.margin_tokens,
                "total_tokens": None, "exact": False, "passed": False,
                "trimmed": list(trimmed), "stage": stage, "initial_total": initial_total,
            }
            self.receipts.append(receipt)
            if self.receipts_path is not None:
                self.receipts_path.parent.mkdir(parents=True, exist_ok=True)
                with self.receipts_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
            raise
        tool_payload = tool_definitions if tool_definitions is not None else tools
        tool_tokens = tool_token_estimate(tool_payload)
        tool_method = "chars_div_3" if tool_tokens else "none"
        tool_exact = False
        if tool_tokens and self.tokenizer is not None and all(isinstance(t, dict) for t in tool_payload):
            try:
                tool_tokens = len(self.tokenizer.encode(canonical_json(tool_payload), add_special_tokens=False))
                tool_method = "tokenizer_encode_schema"
            except Exception:
                # Keep tool accounting explicitly estimated if only the chat template works.
                tool_method = "chars_div_3"
        protocol_tokens = self.margin_tokens
        protocol_method = "configured_margin"
        protocol_exact = False
        output = int(max_tokens if max_tokens is not None else self.output_reserve)
        total = message_tokens + tool_tokens + protocol_tokens + output
        exact = bool(message_exact and tool_exact and protocol_exact)
        receipt = {
            "role": role,
            "call_id": call_id,
            "sequence": self.sequence,
            "model_hash": self.model_hash,
            "tokenizer_hash": self.tokenizer_identity,
            "message_count_method": message_method,
            "message_tokens": message_tokens,
            "message_exact": message_exact,
            "tool_count_method": tool_method,
            "tool_tokens": tool_tokens,
            "tool_exact": tool_exact,
            "protocol_overhead_method": protocol_method,
            "protocol_overhead_tokens": protocol_tokens,
            "protocol_overhead_exact": protocol_exact,
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
            "output_max_tokens": output,
            "output_reserve": self.output_reserve,
            "margin_tokens": self.margin_tokens,
            "context_limit": self.limit,
            "total_tokens": total,
            "exact": exact,
            "passed": total <= self.limit and output == self.output_reserve,
            "trimmed": list(trimmed), "stage": stage, "initial_total": initial_total or total,
        }
        self.receipts.append(receipt)
        if self.receipts_path is not None:
            self.receipts_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipts_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
        if output != self.output_reserve:
            raise ContextBudgetExceeded(
                "Request max_tokens differs from the configured output reserve",
                role=role, call_id=call_id, receipt=receipt,
            )
        if total > self.limit:
            raise ContextBudgetExceeded(
                "Actual model request exceeds the context budget before sending",
                role=role, call_id=call_id, receipt=receipt,
            )
        return receipt

