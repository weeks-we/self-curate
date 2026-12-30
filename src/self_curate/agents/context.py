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


def _counter_identity(tokenizer):
    identity = getattr(tokenizer, "identity", None)
    if identity is not None:
        for attr in ("tokenizer_hash", "template_hash"):
            value = getattr(identity, attr, None)
            if value:
                return str(value)
    for attr in ("tokenizer_hash", "tokenizer_identity"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, str) and value:
            return value
    name = getattr(tokenizer, "name_or_path", None)
    if isinstance(name, str) and name:
        return name
    return "tokenizer"


def tokenizer_counter(tokenizer, *, kind="transformers"):
    """Build a counter over a real native tokenizer; the identity is recorded."""
    if tokenizer is None:
        raise ValueError("A tokenizer counter needs a tokenizer")
    if not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("Tokenizer counter requires encode(text, add_special_tokens=False)")

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    count.kind = kind
    count.tokenizer_hash = _counter_identity(tokenizer)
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


def refresh_guided_card_hash(payload):
    """Hash the effective visible card, including correction/retention overlays."""
    body = {key: payload[key] for key in (
        "current_step", "verified_facts", "guidance_and_limits", "allowed_choices",
        "answer_shape", "form_id", "tool_call", "correction", "history_retention") if key in payload}
    payload["card_hash"] = digest(body)
    if "tool_call" in payload:
        call = payload.pop("tool_call")
        payload["tool_call"] = call
    return payload["card_hash"]


def _reduce_guided_history(payload, changes):
    """Evict one oldest optional summary; preserve the latest/current facts."""
    step = payload.get("current_step") or {}
    if step.get("stage") not in ("inner_revision", "leval_evidence") or step.get("mode") != "DECIDE":
        return False
    facts = payload.get("verified_facts") or []
    latest = next((f.get("value", {}).get("previous_attempt") for f in facts
                   if isinstance(f, dict) and f.get("ref") == "R1"
                   and isinstance(f.get("value"), dict)), None)
    for fact in facts:
        if (not isinstance(fact, dict) or fact.get("kind") != "same_round_revision_history"
                or not isinstance(fact.get("value"), list)):
            continue
        rows = fact["value"]
        attempts = [row.get("previous_attempt") for row in rows if isinstance(row, dict)]
        if (len(attempts) != len(rows) or not attempts
                or any(type(a) is not int for a in attempts)
                or len(set(attempts)) != len(attempts)):
            continue
        # Without a measured R1, keep the newest available history summary.
        boundary = latest if type(latest) is int else max(attempts)
        eligible = [a for a in attempts if a < boundary]
        if not eligible:
            continue
        oldest = min(eligible)
        index = attempts.index(oldest)
        removed = rows.pop(index)
        changes.append({"field": "verified_facts." + str(fact.get("ref")) + ".history",
                        "previous_attempt": oldest, "sha256": digest(removed),
                        "policy": "evict_oldest_optional_history_v1"})
        retention = payload.setdefault("history_retention", {
            "policy": "evict_oldest_optional_history_v1", "omitted_attempts": [],
            "full_history_preserved_by_coordinator": True})
        retention["omitted_attempts"].append(oldest)
        if not rows:
            facts.remove(fact)
        refresh_guided_card_hash(payload)
        return True
    return False


def _fit_evidence_card(payload, tools, changes):
    """Re-encode evidence only on pressure. Keep every citation and exact number."""
    step = payload.get("current_step") or {}
    if step.get("mode") != "DECIDE" or step.get("stage") not in (
            "leval_nice_validity", "leval_distribution", "leval_trace", "leval_evidence",
            "inner_revision"):
        return False
    choices = payload.get("allowed_choices") or {}
    shape = payload.get("answer_shape") or {}
    facts = payload.get("verified_facts") or []
    rules = payload.get("guidance_and_limits")
    if not isinstance(rules, list) or not choices or not isinstance(choices, dict):
        return False
    before = digest(payload)
    if not choices.get("evidence_encoding"):
        if step["stage"] == "inner_revision":
            findings = [f for f in facts if f.get("kind") == "finding"]
            if any(not isinstance(f.get("value"), dict)
                                   or not {"ref", "supports", "statement_type", "skill"} <= f.keys()
                                   or {"evidence_alias", "supports", "statement_type", "skill"} & f["value"].keys()
                                   for f in findings):
                return False
            rows = [{"evidence_alias": f["ref"], "supports": f["supports"],
                     "statement_type": f["statement_type"], "skill": f["skill"], **f["value"]}
                    for f in findings]
            if rows:
                facts[:] = [{"kind": "visible_findings", "citable_as_finding": True,
                             "value": rows}] + [f for f in facts if f.get("kind") != "finding"]
        schema = shape.get("schema")
        if isinstance(schema, dict) and choices.get("fields") == schema.get("properties"):
            choices.pop("fields", None)
        rows = [row for fact in facts if fact.get("kind") == "visible_findings"
                for row in fact.get("value", [])]
        index = {row["evidence_alias"]: row for row in rows}
        aliases = choices.get("ref_aliases") or {}
        if (aliases and len(index) == len(rows) and set(index) == set(aliases)
                and all(isinstance(meta, dict) and all(
                    key not in index[name] or index[name][key] == meta[key]
                    for key in ("skill", "supports", "statement_type") if key in meta)
                    for name, meta in aliases.items())):
            for name, meta in aliases.items():
                row = index[name]
                for key in ("skill", "supports", "statement_type"):
                    if key in meta:
                        row.setdefault(key, meta[key])
            choices["ref_aliases"] = list(aliases)
        choices["evidence_encoding"] = "grouped_v1"
        for fact in facts:
            kind = fact.get("kind")
            if kind not in ("visible_findings", "leval_skill_cards"):
                continue
            groups = {}
            for row in fact["value"]:
                groups.setdefault(row.get("statement_type"), []).append(row)
            grouped = []
            for group in groups.values():
                shared = {k: v for k,v in group[0].items()
                          if k not in ("skill", "evidence_alias", "evidence_aliases")
                          and len(group) > 1 and all(k in r and canonical_json(r[k]) == canonical_json(v)
                                                     for r in group[1:])}
                grouped.append({"shared": shared,
                                "rows": [{k:v for k,v in r.items() if k not in shared}
                                         for r in group]})
            fact["value"] = grouped
        rules.append("In each group, shared fields apply to every row. "
                     "When this form asks for a citation, use the row's evidence_alias.")
    elif choices.get("evidence_encoding") == "grouped_v1":
        choices["evidence_encoding"] = "columns_v1"
        for fact in facts:
            if fact.get("kind") not in ("visible_findings", "leval_skill_cards"):
                continue
            for group in fact["value"]:
                rows = group["rows"]
                keys = list(rows[0])
                if len(rows) > 1 and all(r.keys() == rows[0].keys() for r in rows):
                    group["columns"] = keys
                    group["rows"] = [[r[k] for k in keys] for r in rows]
        rules.append("For array rows read values in columns order. Never infer a missing value.")
        # The exact schema is still in the native tool declaration.
        for tool in tools or ():
            fn = tool.get("function") or {}
            native = ((fn.get("parameters") or {}).get("properties") or {}).get("answer")
            if fn.get("name") == "final_answer" and native and native == shape.get("schema"):
                shape["schema"] = "Use the final_answer tool's answer schema."
    elif step["stage"] == "inner_revision" and choices.get("evidence_encoding") == "columns_v1":
        # The same node parameters are repeated for every legal edit.
        params = {}
        conflicting = set()
        for action in choices.get("actions") or ():
            node = action.get("node")
            if node and "params" in action:
                params.setdefault(node, action["params"])
                if canonical_json(params[node]) != canonical_json(action["params"]):
                    conflicting.add(node)
        for node in conflicting:
            params.pop(node)
        for action in choices.get("actions") or ():
            if action.get("node") in params:
                action.pop("params", None)
        if params:
            choices["params_by_node"] = params
            rules.append("Look up each action's current params by node in params_by_node.")
        choices["evidence_encoding"] = "revision_summary_v1"
        omitted = set()
        for fact in facts:
            if fact.get("kind") != "skill_comparison" or fact.get("citable_as_finding") is not False:
                continue
            for row in fact["value"].get("skills_low_to_high", ()):
                for key in ("lowest", "top_routes"):
                    if key in row:
                        omitted.add(key)
                        del row[key]
        if omitted:
            rules.append("Non-citable comparison details omitted for space: "
                         + ", ".join(sorted(omitted)) + ". Do not infer missing routes or examples.")
    elif step["stage"] == "inner_revision" and choices.get("evidence_encoding") == "revision_summary_v1":
        choices["evidence_encoding"] = "revision_tables_v1"
        # Preserve exact numbers and skill order, including rows with missing cells.
        for fact in facts:
            if fact.get("kind") != "skill_comparison":
                continue
            value = fact["value"]
            rows = value.get("skills_low_to_high") or []
            if rows and all(isinstance(r, dict) and r.keys() == rows[0].keys() for r in rows):
                keys = list(rows[0])
                value["skills_low_to_high"] = {
                    "columns": keys, "rows": [[r[k] for k in keys] for r in rows]}
        # Every alias is already printed in the evidence table.
        aliases = choices.get("ref_aliases")
        if isinstance(aliases, list):
            choices.pop("ref_aliases")
            rules.append("Use only evidence_alias values in visible_findings as finding references.")
    elif step["stage"] == "inner_revision" and choices.get("evidence_encoding") == "revision_tables_v1":
        choices["evidence_encoding"] = "revision_actions_v1"
        actions = choices.get("actions") or []
        blocks = []
        for row in actions:
            keys = list(row)
            if not blocks or blocks[-1]["columns"] != keys:
                blocks.append({"columns": keys, "rows": []})
            blocks[-1]["rows"].append(list(row.values()))
        if actions and len(canonical_json(blocks)) < len(canonical_json(actions)):
            choices["actions"] = blocks
            rules.append("Read actions in columns order. Return the choice ID, not a row number.")
    elif step["stage"] == "inner_revision" and choices.get("evidence_encoding") == "revision_actions_v1":
        choices["evidence_encoding"] = "revision_distribution_v1"
        # Exact thresholds matter when filling a node edit. For other forms the
        # pool coverage remains visible and the full READ stays on disk.
        target = choices.get("confirmed_target") or {}
        for fact in facts:
            if (fact.get("kind") != "distribution_summary_context"
                    or fact.get("citable_as_finding") is not False):
                continue
            if target.get("kind") == "node":
                continue
            for item in fact["value"].values():
                if isinstance(item, dict):
                    item.pop("quantiles", None)
            fact.pop("quantile_columns", None)
            fact["note"] = ("Coverage follows coverage_columns. Quantiles omitted for space, "
                            "not missing. Do not cite D_SUMMARY or infer numeric cutoffs.")
    elif step["stage"] == "inner_revision" and choices.get("evidence_encoding") == "revision_distribution_v1":
        choices["evidence_encoding"] = "revision_aggregates_v1"
        # Keep all citable facts and the latest revision. Remove only ancillary
        # comparison detail already available to the upstream Leval investigation.
        for fact in facts:
            if fact.get("kind") == "skill_comparison" and fact.get("citable_as_finding") is False:
                fact["value"].pop("skills_low_to_high", None)
        rules.append("Skill comparison detail omitted. Compare skill means and low groups "
                     "using visible_findings. Missing evidence is unknown, never zero.")
    else:
        return False
    changes.append({"field": "evidence_card", "policy": choices["evidence_encoding"], "sha256": before})
    refresh_guided_card_hash(payload)
    return True


def reduce_optional(payload, changes):
    """Remove only recoverable presentation details, never objective or action data."""
    if _reduce_guided_history(payload, changes):
        return True
    work = payload.get("work") or {}
    if not work.get("task_card_id"):
        return False

    def record(path, value):
        changes.append({"field": path, "sha256": digest(value)})
        return True

    history = work.get("history")
    if isinstance(history, list) and len(history) > 1 and work.get("history_refs"):
        removed = history.pop(0)
        work["older_history_on_demand"] = int(work.get("older_history_on_demand") or 0) + 1
        return record("work.history[oldest]", removed)
    if work.get("work_guide"):
        return record("work_guide", work.pop("work_guide"))
    node = work.get("node") or {}
    for key in ("output_ids", "exclusions"):
        if isinstance(node, dict) and node.get(key):
            return record("node." + key, node.pop(key))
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


def fit_messages(account, *, role, call_id, messages, tools, max_tokens, payload, compact=False,
                 fitted_payload_out=None):
    """Check the actual SDK messages. Repack a copy, keeping tool pairs intact."""
    messages = deepcopy(messages)
    local = deepcopy(payload)
    changes = []
    separators = (",", ":") if compact else None
    original = json.dumps(payload, ensure_ascii=False, separators=separators)
    stage = ((payload.get("current_step") or {}).get("stage")
             or (payload.get("work") or {}).get("task_card_id"))
    initial = None
    while True:
        try:
            account.check(role=role, call_id=call_id, messages=messages, tools=tools,
                          max_tokens=max_tokens, stage=stage, trimmed=changes,
                          initial_total=initial)
            if fitted_payload_out is not None:
                fitted_payload_out["payload"] = deepcopy(local)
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
                    # Preserve Leval trend context while lossless table encodings still fit.
                    pack_first = ((local.get("current_step") or {}).get("stage") == "leval_evidence"
                                  and any(f.get("kind") == "same_round_revision_history"
                                          for f in local.get("verified_facts") or () if isinstance(f, dict)))
                    if ((pack_first and _fit_evidence_card(local, tools, changes))
                            or reduce_optional(local, changes)
                            or (not pack_first and _fit_evidence_card(local, tools, changes))):
                        updated = json.dumps(local, ensure_ascii=False, separators=separators)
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
    """Exact-shape request accounting immediately before a model call.

    When a native tokenizer/wrapper is supplied, the complete request template
    (messages + tools + generation prompt) is rendered with the same profile
    kwargs and tokenized in one call.  Supervision renderers
    (preparation.rendering.ChatTemplateTokenizer) do not implement this
    interface and are rejected rather than silently estimated.  Even a local
    template render is not proof the server uses the same template, so the
    receipt is explicitly non-exact unless every component is independently
    proven; the current protocol margin/config fields are never exact.
    """

    def __init__(self, *, limit, output_reserve, margin_tokens=64, counter=None,
                 tokenizer=None, tokenizer_identity="unknown", receipts_path=None,
                 estimator="chars_div_3", model_hash="", fallback="error",
                 chat_template_kwargs=None):
        self.limit = int(limit)
        self.output_reserve = int(output_reserve)
        self.margin_tokens = int(margin_tokens)
        self.counter = counter or char_token_counter
        self.tokenizer = tokenizer
        self.tokenizer_identity = tokenizer_identity
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.receipts_path = Path(receipts_path) if receipts_path else None
        self.estimator = estimator
        self.model_hash = model_hash
        self.fallback = fallback
        self.sequence = 0
        self.receipts = []
        require(fallback in ("error", "estimate"), "Token fallback must be error or estimate")
        require(self.limit > self.output_reserve, "Context limit must exceed output reserve")

    def _fallback_text(self, text, exc):
        reason = type(exc).__name__ + ": " + str(exc)[:200]
        if self.fallback == "error":
            raise ContextBudgetExceeded(
                "Native tokenizer/chat-template request counting failed and fallback is disabled",
                fallback_reason=reason,
                tokenizer_hash=self.tokenizer_identity,
            ) from exc
        return int(self.counter(text)), "fallback_chars_div_3", False, True, reason

    @staticmethod
    def _wire_tools(tool_payload):
        if tool_payload is None:
            return []
        if not isinstance(tool_payload, (list, tuple)):
            raise TypeError("tools must be a list for actual request-template counting")
        result = []
        for item in tool_payload:
            if isinstance(item, dict):
                result.append(item)
                continue
            to_dict = getattr(item, "to_dict", None)
            if callable(to_dict):
                value = to_dict()
                if isinstance(value, dict):
                    result.append(value)
                    continue
            raise TypeError("tool entry is not an OpenAI tool definition object")
        return result

    def _count_request(self, messages, tools):
        if self.tokenizer is None:
            serialized = "\n".join(_message_text(message) for message in messages)
            return int(self.counter(serialized)), "chars_div_3", False, False, None
        if not callable(getattr(self.tokenizer, "apply_chat_template", None)):
            reason = type(self.tokenizer).__name__ + " lacks native apply_chat_template"
            if self.fallback == "error":
                raise ContextBudgetExceeded(
                    "Supplied tokenizer is not a native chat-template tokenizer "
                    "(supervision renderer cannot count full requests) and fallback is disabled",
                    fallback_reason=reason,
                    tokenizer_hash=self.tokenizer_identity,
                )
            return self._fallback_text(
                "\n".join(_message_text(message) for message in messages),
                TypeError(reason))
        if not callable(getattr(self.tokenizer, "encode", None)):
            reason = type(self.tokenizer).__name__ + " lacks native encode"
            if self.fallback == "error":
                raise ContextBudgetExceeded(
                    "Supplied tokenizer lacks native encode and fallback is disabled",
                    fallback_reason=reason,
                    tokenizer_hash=self.tokenizer_identity,
                )
            return self._fallback_text(
                "\n".join(_message_text(message) for message in messages),
                TypeError(reason))
        tools_list = self._wire_tools(tools)
        options = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools_list:
            options["tools"] = tools_list
        merged = {}
        wrapper_kwargs = getattr(self.tokenizer, "chat_template_kwargs", None)
        if isinstance(wrapper_kwargs, dict):
            merged.update(wrapper_kwargs)
        merged.update(self.chat_template_kwargs)
        options.update(merged)
        try:
            rendered = self.tokenizer.apply_chat_template(list(messages), **options)
            if hasattr(rendered, "keys"):
                rendered = rendered["input_ids"]
            if (not isinstance(rendered, (list, tuple)) or not rendered
                    or not all(isinstance(item, int) and not isinstance(item, bool)
                               for item in rendered)):
                raise TypeError("apply_chat_template(tokenize=True) did not return token IDs")
            method = "chat_template_with_tools" if tools_list else "chat_template"
            # Local template rendering is exact for the local template only;
            # server template equivalence is unproven, so receipt exact=False.
            return len(rendered), method, False, False, None
        except ContextBudgetExceeded:
            raise
        except Exception as exc:
            return self._fallback_text(
                "\n".join(_message_text(message) for message in messages)
                + "\n" + canonical_json(tools_list), exc)

    def _count_messages(self, messages):
        return self._count_request(messages, ())

    def _write_receipt(self, receipt):
        self.receipts.append(receipt)
        if self.receipts_path is not None:
            self.receipts_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipts_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")

    def check(self, *, role, call_id, messages, tools=(), max_tokens=None,
              tool_definitions=None, stage=None, trimmed=(), initial_total=None):
        self.sequence += 1
        tools_for_count = tool_definitions if tool_definitions is not None else tools
        template_tools = ()
        try:
            template_tools = self._wire_tools(tools_for_count)
        except Exception:
            template_tools = ()
        try:
            (message_tokens, message_method, message_exact,
             fallback_used, fallback_reason) = self._count_request(
                 messages, tools_for_count)
        except ContextBudgetExceeded as exc:
            receipt = {
                "role": role, "call_id": call_id, "sequence": self.sequence,
                "model_hash": self.model_hash, "tokenizer_hash": self.tokenizer_identity,
                "message_count_method": "tokenizer_failed",
                "estimator": self.estimator,
                "estimate": True,
                "message_tokens": None, "message_exact": False,
                "tool_count_method": "not_counted", "tool_tokens": None,
                "tool_exact": False,
                "tools_included_in_template": False,
                "server_template_equivalent": False,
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
            self._write_receipt(receipt)
            raise
        if self.tokenizer is not None and fallback_used:
            tool_tokens = 0
            tool_method = "not_counted_fallback"
            tool_exact = False
        elif self.tokenizer is not None:
            # Tools are counted inside the single actual template render.  A
            # separate schema encode is never added as if it were template tokens.
            tool_tokens = 0
            tool_method = ("included_in_chat_template" if template_tools else "none")
            tool_exact = False
        else:
            tool_tokens = tool_token_estimate(tool_definitions if tool_definitions is not None else tools)
            tool_method = "chars_div_3" if tool_tokens else "none"
            tool_exact = False
        protocol_tokens = self.margin_tokens
        protocol_method = "configured_margin"
        protocol_exact = False
        output = int(max_tokens if max_tokens is not None else self.output_reserve)
        total = message_tokens + tool_tokens + protocol_tokens + output
        # exact is never claimed from tokenizer presence alone: local template
        # equivalence to the started server is not proven and margin is fixed.
        exact = False
        receipt = {
            "role": role,
            "call_id": call_id,
            "sequence": self.sequence,
            "model_hash": self.model_hash,
            "tokenizer_hash": self.tokenizer_identity,
            "estimator": self.estimator,
            "estimate": True,
            "message_count_method": message_method,
            "message_tokens": message_tokens,
            "message_exact": bool(message_exact),
            "local_template_render": self.tokenizer is not None and not fallback_used,
            "local_template_exact": self.tokenizer is not None and not fallback_used,
            "server_template_equivalent": False,
            "template_proof": ("local_apply_chat_template_only_not_server_verified"
                               if self.tokenizer is not None and not fallback_used
                               else "not_template_counted"),
            "tools_included_in_template": bool(
                self.tokenizer is not None and not fallback_used and template_tools),
            "tool_declaration_count": len(template_tools),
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
        self._write_receipt(receipt)
        if output != self.output_reserve:
            raise ContextBudgetExceeded(
                "Request max_tokens differs from the configured output reserve",
                role=role, call_id=call_id, receipt=receipt,
            )
        if total > self.limit:
            raise ContextBudgetExceeded(
                f"Actual model request exceeds the context budget before sending "
                f"(stage={stage}, total={total}, limit={self.limit}, reserve={self.output_reserve})",
                role=role, call_id=call_id, receipt=receipt,
            )
        return receipt

