"""Shared provider-response validation for runtime and acceptance paths.

The same rule set classifies the raw SDK/HTTP response before any role tool can
execute or a guided decision can commit.  The acceptance recording proxy reuses
these functions for its persisted response classification.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re

PROVIDER_RESPONSE_VALIDATION_CONTRACT = "provider-response-validation-v1"
GUIDED_ACCEPTANCE_EVENTS_CONTRACT = "guided-acceptance-events-v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ProviderResponseRejected(ValueError):
    """Provider response failed shared pre-execution/pre-commit validation."""

    def __init__(self, classification):
        if not isinstance(classification, dict):
            classification = {"ok": False, "layer": "schema",
                              "category": "service_protocol_failure",
                              "reason": "Invalid response classification"}
        self.classification = deepcopy(classification)
        self.category = classification.get("category")
        self.layer = classification.get("layer")
        self.reason = classification.get("reason")
        self.disposition = classification.get("disposition")
        self.truncated = bool(classification.get("truncated"))
        self.content_filtered = bool(classification.get("content_filtered"))
        self.usage_known = bool(classification.get("usage_known"))
        super().__init__(
            "Provider response rejected [" + str(self.category) + "/"
            + str(self.layer) + "]: " + str(self.reason))


def find_tool_schema(tools, name):
    if not isinstance(tools, list) or not name:
        return None
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        if isinstance(fn, dict) and fn.get("name") == name:
            params = fn.get("parameters")
            return params if isinstance(params, dict) else None
    return None


def _type_matches(value, type_name):
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return type(value) is int
    if type_name == "number":
        return type(value) in (int, float) and math.isfinite(float(value))
    if type_name == "boolean":
        return type(value) is bool
    if type_name == "null":
        return value is None
    return True


def _schema_failure(path, expected, actual, message, *, rule=None):
    return {
        "path": path,
        "expected": expected,
        "actual": actual,
        "rule": rule or message,
        "message": message,
    }


def validate_arguments_schema_details(value, schema, path="arguments"):
    """Return the first declared-schema failure with path/expected/actual details."""
    if not isinstance(schema, dict):
        return None
    declared_type = schema.get("type")
    if declared_type is not None:
        allowed = declared_type if isinstance(declared_type, list) else [declared_type]
        if not any(_type_matches(value, item) for item in allowed):
            expected = "/".join(str(x) for x in allowed)
            return _schema_failure(
                path, expected, type(value).__name__,
                f"{path} expects {expected}, got {type(value).__name__}",
                rule="type_mismatch")
    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"] or (
                isinstance(value, bool) and not any(isinstance(x, bool) and x == value
                                                    for x in schema["enum"])):
            expected = "one of " + json.dumps(schema["enum"], ensure_ascii=False)
            return _schema_failure(
                path, expected, value,
                f"{path} is outside the declared enum",
                rule="enum_mismatch")
    if isinstance(value, dict):
        properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        for key in required:
            if key not in value:
                prop = properties.get(key) if isinstance(properties.get(key), dict) else {}
                prop_type = prop.get("type", "any")
                expected = (prop_type if isinstance(prop_type, str)
                            else "/".join(str(x) for x in prop_type))
                return _schema_failure(
                    f"{path}.{key}", expected, "missing",
                    f"{path}.{key} is required by the tool schema",
                    rule="required_missing")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(properties))
            if extra:
                allowed_keys = sorted(properties)
                failure = _schema_failure(
                    path, "properties " + json.dumps(allowed_keys, ensure_ascii=False),
                    "extra " + json.dumps(extra, ensure_ascii=False),
                    f"{path} has undeclared properties {extra}",
                    rule="additional_property")
                failure["unexpected_fields"] = extra
                return failure
        for key, item in value.items():
            if key in properties:
                error = validate_arguments_schema_details(item, properties[key],
                                                          f"{path}.{key}")
                if error:
                    return error
    if isinstance(value, list):
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            return _schema_failure(path, f"at most {schema['maxItems']} items", len(value),
                                   f"{path} exceeds maxItems", rule="max_items")
        if isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                error = validate_arguments_schema_details(item, schema["items"],
                                                          f"{path}[{index}]")
                if error:
                    return error
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            return _schema_failure(
                path, f"at least {schema['minItems']} items", len(value),
                f"{path} has fewer than {schema['minItems']} items",
                rule="min_items")
        if schema.get("uniqueItems") is True:
            encoded = [json.dumps(item, sort_keys=True, ensure_ascii=False)
                       for item in value]
            if len(encoded) != len(set(encoded)):
                return _schema_failure(
                    path, "unique items", len(encoded) - len(set(encoded)),
                    f"{path} has duplicate items where uniqueItems=true",
                    rule="unique_items")
    if isinstance(value, str) and isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
        return _schema_failure(path, f"at most {schema['maxLength']} characters", len(value),
                               f"{path} exceeds maxLength", rule="max_length")
    if isinstance(value, str) and isinstance(schema.get("minLength"), int):
        if len(value.strip()) < schema["minLength"]:
            return _schema_failure(
                path, f"minLength {schema['minLength']}", len(value.strip()),
                f"{path} is shorter than minLength {schema['minLength']}",
                rule="min_length")
    if type(value) in (int, float) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            return _schema_failure(
                path, f"minimum {schema['minimum']}", value,
                f"{path} is below minimum", rule="minimum")
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            return _schema_failure(
                path, f"maximum {schema['maximum']}", value,
                f"{path} is above maximum", rule="maximum")
    return None


def validate_arguments_schema(value, schema, path="arguments"):
    details = validate_arguments_schema_details(value, schema, path)
    return details["message"] if details else None


def valid_usage(usage):
    if not isinstance(usage, dict):
        return False
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if type(prompt) is not int or prompt < 0:
        return False
    if type(completion) is not int or completion < 0:
        return False
    if total is not None:
        if type(total) is not int or total < 0 or total != prompt + completion:
            return False
    return True


def _unwrapped_object(text):
    """Read exactly one extra JSON layer without changing field values."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate argument key")
        return obj
    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected an object")
    json.dumps(obj, allow_nan=False)
    return obj


def execution_response(raw, classification):
    """Adapt only the SDK execution copy. Receipts retain the wire bytes."""
    if not classification.get("ok") or not classification.get("wrapped_arguments"):
        return raw
    result = deepcopy(raw)
    def field(x, name):
        return x[name] if isinstance(x, dict) else getattr(x, name)
    message = field(field(result, "choices")[0], "message")
    fn = field(field(message, "tool_calls")[0], "function")
    text = json.loads(field(fn, "arguments"))
    _unwrapped_object(text)
    if isinstance(fn, dict):
        fn["arguments"] = text
    else:
        fn.arguments = text
    return result


def classify_response_payload(payload, status, *, forced_tool=None,
                              parallel_tool_calls=None, raw_body=None,
                              json_error=None, request_tools=None,
                              accept_complete_truncated=False):
    """Return a layered classification of one provider response payload.

    Layers: transport (HTTP/disconnect/invalid bytes), service (usage/termination),
    schema (OpenAI payload shape and JSON arguments), tool_call (declared tool
    schema), truncated (length stop), content (provider content_filter).
    Business validators remain in GuidedSteps/stage validators.
    """
    result = {
        "ok": False,
        "layer": None,
        "category": None,
        "reason": None,
        "disposition": None,
        "finish_reason": None,
        "truncated": False,
        "content_filtered": False,
        "usage_known": False,
        "recoverable": False,
        "schema_error": None,
    }

    def fail(layer, category, reason, **extra):
        result.update({"layer": layer, "category": category, "reason": reason})
        result.update(extra)
        if result.get("truncated"):
            disposition = "truncated"
        elif category == "provider_content_filter":
            disposition = "content_filter"
        elif category == "service_protocol_failure":
            disposition = "protocol_error"
        elif category == "output_format_failure":
            disposition = "output_format_error"
        else:
            disposition = "rejected"
        result["disposition"] = disposition
        return result

    if status != 200:
        layer = "transport" if status in (408, 502, 503, 504) else "service"
        return fail(layer, "service_protocol_failure",
                    "HTTP status " + str(status))
    if json_error:
        return fail("transport", "service_protocol_failure",
                    "Response body is not complete valid JSON: " + str(json_error))
    if not isinstance(payload, dict):
        return fail("schema", "service_protocol_failure",
                    "Response is not a JSON object (got "
                    + type(payload).__name__ + ")")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return fail("schema", "service_protocol_failure",
                    "Response lacks a nonempty choices array")
    if len(choices) != 1:
        return fail("schema", "service_protocol_failure",
                    "Response returned " + str(len(choices))
                    + " choices where exactly one is required")
    first = choices[0]
    if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
        return fail("schema", "service_protocol_failure",
                    "Response choice lacks a message object")
    usage = payload.get("usage")
    if not valid_usage(usage):
        return fail("service", "service_protocol_failure",
                    "Response lacks valid provider token usage "
                    "(prompt_tokens/completion_tokens integers, total consistent)")
    result["usage_known"] = True
    message = first["message"]
    if message.get("role") is not None and message.get("role") != "assistant":
        return fail("schema", "service_protocol_failure",
                    "Response message role is not assistant")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return fail("schema", "service_protocol_failure",
                    "Response message content is neither string nor null")
    finish = first.get("finish_reason")
    if not isinstance(finish, str) or finish not in (
            "stop", "length", "tool_calls", "content_filter"):
        return fail("schema", "service_protocol_failure",
                    "Response lacks a supported finish_reason", finish_reason=finish)
    result["finish_reason"] = finish
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        return fail("schema", "service_protocol_failure",
                    "tool_calls is not an array")
    if finish == "content_filter":
        result["content_filtered"] = True
        return fail("content", "provider_content_filter",
                    "Provider content_filter stopped the response",
                    content_filtered=True)
    if finish == "length":
        result["truncated"] = True
        if not accept_complete_truncated:
            return fail("truncated", "truncated_output",
                        "Provider stopped at length limit; complete/partial text is "
                        "marked truncated and not silently accepted",
                        truncated=True)
        result["truncated"] = True
    if finish == "tool_calls" and not calls:
        return fail("service", "service_protocol_failure",
                    "finish_reason=tool_calls returned no tool calls")
    # vLLM named structured generation can end with stop. Keep the original
    # finish reason and still validate the exact function, call ID and schema.
    named_stop = (
        finish == "stop" and bool(forced_tool) and parallel_tool_calls is False
        and len(calls) == 1 and not (content or "").strip()
        and find_tool_schema(request_tools, forced_tool) is not None
    )
    if finish == "stop" and calls and not named_stop:
        return fail("service", "service_protocol_failure",
                    "finish_reason=stop returned tool calls")
    if parallel_tool_calls is False and len(calls) > 1:
        return fail("service", "service_protocol_failure",
                    "parallel_tool_calls=false returned multiple tool calls",
                    tool_call_count=len(calls))
    if forced_tool is not None and len(calls) != 1:
        return fail("service", "service_protocol_failure",
                    "Forced named tool_choice returned " + str(len(calls))
                    + " tool calls", tool_call_count=len(calls))
    if not calls and not (isinstance(content, str) and content.strip()):
        return fail("schema", "service_protocol_failure",
                    "Assistant message has neither content nor tool calls")
    seen_ids = set()
    seen_signatures = set()
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}] is not an object")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}] lacks a nonempty id")
        if call_id in seen_ids:
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}] repeats call id {call_id}")
        seen_ids.add(call_id)
        if call.get("type") not in (None, "function"):
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}] type is not function")
        fn = call.get("function")
        if not isinstance(fn, dict):
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}] lacks a function object")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}].function.name is missing")
        if forced_tool is not None and name != forced_tool:
            return fail("service", "service_protocol_failure",
                        "Forced named tool_choice returned another function: "
                        + str(name), expected_tool=forced_tool, actual_tool=name)
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str):
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}].function.arguments is not JSON text")
        try:
            parsed = json.loads(raw_args)
        except Exception as exc:
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}].function.arguments is invalid JSON: {exc}")
        if (isinstance(parsed, str) and len(calls) == 1 and parallel_tool_calls is False
                and finish in ("stop", "tool_calls") and not (content or "").strip()
                and call.get("type") == "function"
                and find_tool_schema(request_tools, name) is not None):
            try:
                parsed = _unwrapped_object(parsed)
            except (ValueError, RecursionError):
                return fail("schema", "service_protocol_failure",
                            "Wrapped arguments must encode one finite JSON object with unique keys")
            result["wrapped_arguments"] = True
        if not isinstance(parsed, dict):
            return fail("schema", "service_protocol_failure",
                        f"tool_calls[{index}].function.arguments is a JSON "
                        + type(parsed).__name__ + ", not an object")
        signature = (name, json.dumps(parsed, sort_keys=True, ensure_ascii=False))
        if signature in seen_signatures:
            return fail("service", "service_protocol_failure",
                        f"tool_calls[{index}] duplicates an earlier tool call")
        seen_signatures.add(signature)
        schema = find_tool_schema(request_tools, name)
        if schema is not None:
            schema_details = validate_arguments_schema_details(parsed, schema)
            if schema_details:
                recoverable = (
                    schema_details.get("rule") in (
                        "required_missing", "type_mismatch", "additional_property",
                        "enum_mismatch", "min_items", "max_items", "unique_items",
                        "min_length", "max_length", "minimum", "maximum")
                    and len(calls) == 1 and (finish == "tool_calls" or named_stop)
                    and (forced_tool is None or name == forced_tool))
                return fail(
                    "tool_call", "output_format_failure",
                    f"tool_calls[{index}].function.arguments violates "
                    f"declared schema: {schema_details['message']}",
                    schema_error=schema_details,
                    recoverable=recoverable,
                    tool_name=name)
    result.update({"ok": True, "layer": "accepted", "category": None,
                   "disposition": None})
    return result


def validate_real_response_payload(payload, status, *, forced_tool=None):
    """Classifier pair API retained for the acceptance proxy/tests."""
    result = classify_response_payload(payload, status, forced_tool=forced_tool)
    if result["ok"]:
        return None, None
    return result["category"], result["reason"]


SENSITIVE_FIELD_HINTS = (
    "hash", "seed", "path", "run", "token", "evidence_id", "finding_id",
    "program_id", "artifact", "endpoint", "key", "url", "feedback_id",
)


def safe_actual_value(actual, field_path=""):
    """Correction display: minimal legal difference; sensitive values type-only."""
    import re as _re
    if actual is None:
        return "missing"
    path = str(field_path or "").lower()
    if isinstance(actual, str):
        looks_sensitive = (
            any(hint in path for hint in SENSITIVE_FIELD_HINTS)
            or len(actual) > 64
            or "\\" in actual
            or any(part.startswith("/") and len(part) > 1 for part in actual.split())
            or bool(_re.fullmatch(r"[0-9a-fA-F]{16,}", actual)))
        if looks_sensitive:
            return "string (type only; value withheld)"
        return actual if len(actual) <= 80 else actual[:77] + "..."
    if isinstance(actual, bool):
        return "boolean"
    if isinstance(actual, int):
        if any(hint in path for hint in ("seed", "hash")):
            return "integer (type only; value withheld)"
        return str(actual)
    if isinstance(actual, float):
        return "number"
    if isinstance(actual, dict):
        return "object"
    if isinstance(actual, list):
        return "array"
    return type(actual).__name__


def schema_correction_payload(classification, *, tool_name, allowed_actions,
                              draft=False):
    """Build one bounded correction instruction with exact field/type/call facts."""
    details = dict(classification.get("schema_error") or {})
    path = details.get("path") or "arguments"
    expected = details.get("expected") or "schema-compliant value"
    actual = details.get("actual")
    safe_actual = safe_actual_value(actual, path)
    allowed = list(allowed_actions or [tool_name])
    allowed_action = tool_name or (allowed[0] if allowed else "final_answer")
    message = (
        f"Repair {path}. Expected {expected}. Received {safe_actual}. "
        f"Keep valid choices unchanged. Use only {allowed_action}. "
        "Submit one corrected call."
    )
    if details.get("rule") == "additional_property":
        names = details.get("unexpected_fields") or []
        message = "Remove these undeclared keys at " + path + ": " + json.dumps(names[:24]) + ". " + message
        message += (
            " Remove only the explicitly undeclared keys. "
            "Seed, node IDs, hashes and program wiring are coordinator-owned. "
            "Do not remove valid fields or add a replacement key.")
    from .correction_guidance import repair_facts
    facts = repair_facts(code=details.get('rule'),path=path,actual=actual,expected=expected)
    return {
        "repair_facts": facts,
        "error": message,
        "code": "TOOL_ARGUMENT_SCHEMA",
        "tool": tool_name,
        "allowed_action": allowed_action,
        "field_path": path,
        "expected_type": expected,
        "actual": safe_actual,
        "safe_actual": safe_actual,
        "schema_rule": details.get("rule"),
        "allowed_actions": allowed,
        "allowed_call": {
            "tool": tool_name,
            "allowed_actions": allowed,
        },
        "immutable_draft": bool(draft),
        "rule": "Correct only the fields allowed by the current tool schema.",
    }


def response_to_payload(raw):
    """Normalize an SDK response object/dict to a JSON-like validated payload."""
    if isinstance(raw, dict):
        return raw
    dump = getattr(raw, "model_dump", None)
    if callable(dump):
        # Prefer fields actually present on the wire (exclude_unset) so the
        # validation receipt response_sha256 matches the acceptance proxy's
        # raw response_sha256 rather than SDK-added null defaults.
        for kwargs in ({"exclude_unset": True}, {}):
            try:
                value = dump(**kwargs)
                if isinstance(value, dict) and value:
                    return value
            except Exception:
                continue
    result = {}
    for name in ("id", "object", "created", "model"):
        if hasattr(raw, name):
            result[name] = getattr(raw, name)
    choices = getattr(raw, "choices", None)
    if isinstance(choices, list):
        rows = []
        for choice in choices:
            if isinstance(choice, dict):
                rows.append(choice)
                continue
            row = {"index": getattr(choice, "index", 0),
                   "finish_reason": getattr(choice, "finish_reason", None)}
            message = getattr(choice, "message", None)
            if isinstance(message, dict):
                row["message"] = message
            elif message is not None:
                msg = {"role": getattr(message, "role", None),
                       "content": getattr(message, "content", None)}
                calls = getattr(message, "tool_calls", None)
                if calls is not None:
                    call_rows = []
                    for call in calls:
                        if isinstance(call, dict):
                            call_rows.append(call)
                        else:
                            fn = getattr(call, "function", None)
                            call_rows.append({
                                "id": getattr(call, "id", None),
                                "type": getattr(call, "type", None),
                                "function": {
                                    "name": getattr(fn, "name", None) if fn is not None else None,
                                    "arguments": getattr(fn, "arguments", None) if fn is not None else None,
                                }})
                    msg["tool_calls"] = call_rows
                row["message"] = msg
            rows.append(row)
        result["choices"] = rows
    usage = getattr(raw, "usage", None)
    if usage is None:
        result["usage"] = None
    elif isinstance(usage, dict):
        result["usage"] = usage
    elif hasattr(usage, "model_dump"):
        result["usage"] = usage.model_dump()
    else:
        result["usage"] = {key: getattr(usage, key, None)
                           for key in ("prompt_tokens", "completion_tokens",
                                       "total_tokens")}
    return result


def forced_tool_from_request(request):
    choice = request.get("tool_choice") if isinstance(request, dict) else None
    if isinstance(choice, dict):
        fn = choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
    return None


def classify_sdk_response(raw, request):
    """Shared runtime classification from the exact raw SDK response + request."""
    payload = response_to_payload(raw)
    classification = classify_response_payload(
        payload, 200,
        forced_tool=forced_tool_from_request(request),
        parallel_tool_calls=(request.get("parallel_tool_calls")
                             if isinstance(request, dict) else None),
        request_tools=(request.get("tools") if isinstance(request, dict) else None))
    return classification, payload


def response_sha256(payload):
    from self_curate.contracts import digest
    return digest(payload)


def make_provider_validation_receipt(*, request_id, dispatch_id, classification,
                                     usage_known, payload):
    if not isinstance(classification, dict) or not classification.get("ok"):
        raise ValueError("Only accepted provider responses can produce a validation receipt")
    return {
        "contract": PROVIDER_RESPONSE_VALIDATION_CONTRACT,
        "request_id": str(request_id),
        "dispatch_id": dispatch_id,
        "response_sha256": response_sha256(payload),
        "finish_reason": classification.get("finish_reason"),
        "usage_known": bool(usage_known),
        "layer": "accepted",
        "category": None,
        "ok": True,
    }


def _read_event_rows(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return rows
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except Exception:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _event_rows_with_lines(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return rows
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except Exception:
            continue
        if isinstance(value, dict):
            rows.append((line_no, value))
    return rows


def find_guided_acceptance_event(output_root, role, *, identity, decision_hash,
                                 receipt, stage=None):
    """Verify a committed state against independent persisted runtime events.

    Strict per-request chain in one role invocation log:
    ``guided_request(identity) < dispatch < response < provider_response_validated
    < guided_decision_complete(COMMITTED)``.  Matching checks actual logged
    fields (task identity, request_id, optional dispatch_id, response_sha256,
    finish_reason, usage_known, decision_hash/response_sha256) and rejects
    reordered, conflicting duplicate, foreign or missing events.  Historical
    records whose ``guided_decision_complete`` lacks a separate ``identity``
    field remain compatible; that field was never part of the original event.
    Rewriting state and every event file consistently together is outside this
    local integrity boundary.
    """
    if output_root is None or not isinstance(role, str) or not role:
        raise ValueError(
            "Guided committed checkpoint lacks a persistent acceptance-event root")
    role_root = Path(output_root) / role
    paths = sorted(role_root.glob("*/events.jsonl")) if role_root.is_dir() else []
    if not paths:
        raise ValueError(
            "Guided committed checkpoint lacks persistent acceptance events "
            "(events.jsonl) for independent verification")
    request_id = receipt.get("request_id")
    dispatch_id = receipt.get("dispatch_id")
    response_sha = receipt.get("response_sha256")
    finish_reason = receipt.get("finish_reason")
    usage_known = bool(receipt.get("usage_known"))
    saw_identity = False
    saw_validated_for_request = False
    mismatch_errors = []
    matches = []
    for path in paths:
        rows = _event_rows_with_lines(path)
        guided_requests = [
            (line_no, row) for line_no, row in rows
            if row.get("event") == "guided"
            and row.get("kind") == "guided_request"
        ]
        if not guided_requests:
            continue
        identity_rows = [
            (line_no, row) for line_no, row in guided_requests
            if row.get("identity") == identity
        ]
        if not identity_rows:
            continue
        saw_identity = True

        def rows_for(event, *, require_request=True):
            return [
                (line_no, row) for line_no, row in rows
                if row.get("event") == event
                and (not require_request or row.get("request_id") == request_id)
            ]

        dispatch_rows = rows_for("dispatch")
        response_rows = rows_for("response")
        validated_rows = rows_for("provider_response_validated")
        decision_rows = [
            (line_no, row) for line_no, row in rows
            if row.get("event") == "guided"
            and row.get("kind") == "guided_decision_complete"
        ]
        if not validated_rows:
            # This file may belong to another request/task invocation (for
            # example a failed earlier role call); keep looking.
            continue
        saw_validated_for_request = True
        if len(validated_rows) > 1:
            mismatch_errors.append(
                "conflicting duplicate provider_response_validated events for request")
            continue
        validated_line, validated = validated_rows[0]
        if (validated.get("dispatch_id") != dispatch_id
                or validated.get("response_sha256") != response_sha
                or validated.get("finish_reason") != finish_reason
                or bool(validated.get("usage_known")) is not usage_known):
            mismatch_errors.append(
                "provider_response_validated fields differ from committed receipt")
            continue
        if len(dispatch_rows) == 0:
            mismatch_errors.append("dispatch event is missing for accepted request")
            continue
        if len(dispatch_rows) > 1:
            mismatch_errors.append("conflicting duplicate dispatch events for request")
            continue
        if len(response_rows) == 0:
            mismatch_errors.append("response event is missing for accepted request")
            continue
        if len(response_rows) > 1:
            mismatch_errors.append("conflicting duplicate response events for request")
            continue
        dispatch_line, dispatch = dispatch_rows[0]
        response_line, response = response_rows[0]
        if dispatch.get("dispatch_id") != dispatch_id:
            mismatch_errors.append(
                "dispatch event dispatch_id differs from committed receipt")
            continue
        if dispatch.get("role") not in (None, role):
            mismatch_errors.append("dispatch event role differs from accepted role")
            continue
        if stage is not None and dispatch.get("stage") not in (None, stage):
            mismatch_errors.append("dispatch event stage differs from accepted stage")
            continue
        if not all(row.get("identity") == identity for _, row in guided_requests):
            mismatch_errors.append(
                "log contains guided_request with another task identity")
            continue
        request_lines = [line_no for line_no, _ in identity_rows if line_no < dispatch_line]
        if not request_lines:
            mismatch_errors.append(
                "no matching guided_request identity precedes actual dispatch")
            continue
        if not (dispatch_line < response_line < validated_line):
            mismatch_errors.append(
                "event order must satisfy dispatch < response < provider_response_validated")
            continue
        if len(decision_rows) == 0:
            mismatch_errors.append("guided_decision_complete event is missing")
            continue
        if len(decision_rows) > 1:
            mismatch_errors.append(
                "conflicting duplicate guided_decision_complete events")
            continue
        decision_line, decision_event = decision_rows[0]
        if decision_line <= validated_line:
            mismatch_errors.append(
                "guided_decision_complete must follow provider_response_validated")
            continue
        if (decision_event.get("state") != "COMMITTED"
                or decision_event.get("decision_hash") != decision_hash
                or decision_event.get("response_sha256") != response_sha):
            mismatch_errors.append(
                "guided_decision_complete does not bind committed decision/response")
            continue
        matches.append({
            "contract": GUIDED_ACCEPTANCE_EVENTS_CONTRACT,
            "event_file": str(path),
            "event_line": decision_line,
            "identity": identity,
            "request_id": request_id,
            "dispatch_id": dispatch_id,
            "response_sha256": response_sha,
            "decision_hash": decision_hash,
            "finish_reason": finish_reason,
            "usage_known": usage_known,
            "dispatch_line": dispatch_line,
            "response_line": response_line,
            "validated_line": validated_line,
            "decision_line": decision_line,
        })
    if len(matches) > 1:
        raise ValueError(
            "Ambiguous persistent acceptance events: multiple logs bind the same "
            "committed request/decision")
    if len(matches) == 1:
        return matches[0]
    if not saw_identity:
        raise ValueError(
            "Persistent acceptance events do not bind this task identity")
    if mismatch_errors:
        raise ValueError(
            "Persistent acceptance events do not bind the accepted request/response "
            "and actual dispatch record: " + mismatch_errors[-1])
    if not saw_validated_for_request:
        raise ValueError(
            "Persistent acceptance events do not bind the accepted request/response "
            "and actual dispatch record")
    raise ValueError(
        "Persistent acceptance events do not bind the committed decision hash "
        "and response")


def validate_provider_validation_receipt(receipt, *, expected_identity=None,
                                         expected_decision_hash=None, role=None,
                                         output_root=None, stage=None):
    if not isinstance(receipt, dict):
        raise ValueError("Guided committed decision lacks provider response validation receipt")
    if receipt.get("contract") != PROVIDER_RESPONSE_VALIDATION_CONTRACT:
        raise ValueError("Unsupported provider response validation receipt contract")
    request_id = receipt.get("request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("Provider response validation receipt lacks request_id")
    if receipt.get("dispatch_id") is not None and (
            not isinstance(receipt.get("dispatch_id"), str)
            or not receipt["dispatch_id"].strip()):
        raise ValueError("Provider response validation receipt dispatch_id is invalid")
    digest_value = receipt.get("response_sha256")
    if not isinstance(digest_value, str) or not _HEX64.fullmatch(digest_value):
        raise ValueError("Provider response validation receipt lacks response_sha256")
    if receipt.get("ok") is not True or receipt.get("layer") != "accepted" \
            or receipt.get("category") is not None:
        raise ValueError("Provider response validation receipt is not an accepted response")
    if receipt.get("finish_reason") not in ("stop", "tool_calls"):
        raise ValueError("Provider response validation receipt finish_reason is not acceptable")
    if type(receipt.get("usage_known")) is not bool or not receipt["usage_known"]:
        raise ValueError("Provider response validation receipt lacks known usage")
    if (expected_identity is not None or expected_decision_hash is not None
            or role is not None or output_root is not None):
        if (expected_identity is None or expected_decision_hash is None
                or role is None or output_root is None):
            raise ValueError(
                "Acceptance-event binding requires identity, decision hash, "
                "role and output root")
        find_guided_acceptance_event(
            output_root, role, identity=expected_identity,
            decision_hash=expected_decision_hash, receipt=receipt, stage=stage)
    return True
