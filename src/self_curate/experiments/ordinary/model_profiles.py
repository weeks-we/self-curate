"""Explicit frozen model profiles for server role-service acceptance.

The three pinned families have distinct tool parsers, chat templates and
non-thinking behaviour.  This module owns those values so an acceptance run or
config validator never guesses a parser from a model name or silently uses a
legacy default.  Real weights, tokenizers, GPU and vLLM execution remain
server-only checks.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "ordinary-model-profiles-v1"


class ModelProfileError(ValueError):
    """Explicit model-profile/config/launch refusal."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


_PROFILE_VALUES = {
    "qwen3_4b": {
        "key": "qwen3_4b",
        "hf": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "family": "qwen3",
        "thinking": False,
        "tool_parser": "hermes",
        "config_model_type": "qwen3",
        "request_chat_template_kwargs": {"enable_thinking": False},
        "renderer_chat_template_kwargs": {"enable_thinking": False},
        "template_required_markers": ["enable_thinking", "tools"],
        "template_required_any": [["<tool_call>", "tool_call", "tool_calls"]],
        "template_forbidden_markers": [],
        "require_thinking_toggle_render": True,
        "native_assistant_trim": False,
        "stop_token_strings": ["<|im_end|>"],
        "serving": {
            "backend": "vllm",
            "host": "127.0.0.1",
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "max_model_len": 32768,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 2048,
            "gpu_memory_utilization": 0.75,
            "enable_chunked_prefill": True,
            "enable_tool_calling": True,
            "max_lora_rank": 16,
            "context_output_reserve": 2048,
            "context_margin": 64,
            "required_free_gpu_gb": 20.0,
        },
    },
    "llama8b": {
        "key": "llama8b",
        "hf": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "family": "llama3",
        "thinking": False,
        "tool_parser": "llama3_json",
        "config_model_type": "llama",
        "request_chat_template_kwargs": {},
        "renderer_chat_template_kwargs": {},
        "template_required_markers": ["tools"],
        "template_required_any": [[
            "<|eot_id|>", "eot_id", "<|python_tag|>", "tool_call", "tool_calls"]],
        "template_forbidden_markers": ["enable_thinking"],
        "require_thinking_toggle_render": False,
        "native_assistant_trim": False,
        "stop_token_strings": ["<|eot_id|>"],
        "serving": {
            "backend": "vllm",
            "host": "127.0.0.1",
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "max_model_len": 32768,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 2048,
            "gpu_memory_utilization": 0.90,
            "enable_chunked_prefill": True,
            "enable_tool_calling": True,
            "max_lora_rank": 16,
            "context_output_reserve": 2048,
            "context_margin": 64,
            "required_free_gpu_gb": 20.0,
        },
    },
    "mistral7b": {
        "key": "mistral7b",
        "hf": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "family": "mistral",
        "thinking": False,
        "tool_parser": "mistral",
        "config_model_type": "mistral",
        "request_chat_template_kwargs": {},
        "renderer_chat_template_kwargs": {},
        "template_required_markers": ["[INST]", "trim"],
        "template_required_any": [[
            "[AVAILABLE_TOOLS]", "tools", "tool_call", "tool_calls"]],
        "template_forbidden_markers": ["enable_thinking"],
        "require_thinking_toggle_render": False,
        "native_assistant_trim": True,
        "stop_token_strings": ["</s>"],
        "serving": {
            "backend": "vllm",
            "host": "127.0.0.1",
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "max_model_len": 32768,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 2048,
            "gpu_memory_utilization": 0.90,
            "enable_chunked_prefill": True,
            "enable_tool_calling": True,
            "max_lora_rank": 16,
            "context_output_reserve": 2048,
            "context_margin": 64,
            "required_free_gpu_gb": 20.0,
        },
    },
}

# Public immutable-by-convention constant.  Callers receive deep copies.
MODEL_PROFILES = deepcopy(_PROFILE_VALUES)
PROFILE_KEYS = tuple(MODEL_PROFILES)

_ALLOWED_FAMILIES = ("qwen3", "llama3", "mistral")
_ALLOWED_PARSERS = ("hermes", "llama3_json", "mistral")
_TRIM_PATTERN = re.compile(r"message\[['\"]content['\"]\]\s*\|\s*trim")


def profiles_payload():
    return {"schema": SCHEMA, "profiles": deepcopy(_PROFILE_VALUES)}


def load_profiles_document(path):
    path = Path(path)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelProfileError("Model profiles file is unreadable",
                                path=str(path), error=str(exc)) from exc
    result = validate_profiles_document(body)
    return {**result, "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def profile(key):
    if key not in MODEL_PROFILES:
        raise ModelProfileError("Unknown explicit model profile", profile=key,
                                allowed=list(PROFILE_KEYS))
    return deepcopy(MODEL_PROFILES[key])


def _same(left, right):
    return json.dumps(left, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")) == json.dumps(
                          right, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))


def validate_profiles_document(document):
    """Validate the explicit model_profiles.json against the canonical table."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ModelProfileError("Invalid model profiles document schema")
    entries = document.get("profiles")
    if not isinstance(entries, dict) or set(entries) != set(PROFILE_KEYS):
        raise ModelProfileError("Model profiles document must contain exactly the three pinned profiles",
                                found=sorted(entries) if isinstance(entries, dict) else None)
    for key in PROFILE_KEYS:
        expected = _PROFILE_VALUES[key]
        actual = entries.get(key)
        if not isinstance(actual, dict):
            raise ModelProfileError("Model profile entry must be an object", profile=key)
        for field, value in expected.items():
            if field not in actual:
                raise ModelProfileError("Model profile missing required field",
                                        profile=key, field=field)
            if not _same(actual[field], value):
                raise ModelProfileError("Model profile differs from canonical definition",
                                        profile=key, field=field, expected=value,
                                        actual=actual.get(field))
        extra = sorted(set(actual) - set(expected))
        if extra:
            raise ModelProfileError("Model profile has unexpected fields",
                                    profile=key, fields=extra)
    return {"schema": SCHEMA, "profiles": list(PROFILE_KEYS)}


def validate_profile_metadata(key, meta, *, require_tool_parser=True):
    """Require explicit, matching model metadata (no missing-value defaults)."""
    if key not in MODEL_PROFILES:
        raise ModelProfileError("Unknown model profile", profile=key)
    if not isinstance(meta, dict):
        raise ModelProfileError("Model metadata must be an explicit object", profile=key)
    expected = MODEL_PROFILES[key]
    fields = ["hf", "revision", "family", "thinking"]
    if require_tool_parser:
        fields.append("tool_parser")
    missing = [field for field in fields
               if field not in meta or meta[field] in (None, "")]
    if missing:
        raise ModelProfileError("Model metadata is missing explicit fields",
                                profile=key, missing=missing)
    for field in ("hf", "revision", "family", "tool_parser"):
        if field in meta and field in fields and meta[field] != expected[field]:
            raise ModelProfileError("Model metadata differs from frozen profile",
                                    profile=key, field=field,
                                    expected=expected[field], actual=meta[field])
    if type(meta.get("thinking")) is not bool or meta["thinking"] is not False:
        raise ModelProfileError("Model profile requires explicit thinking=false",
                                profile=key, thinking=meta.get("thinking"))
    if meta.get("family") not in _ALLOWED_FAMILIES:
        raise ModelProfileError("Unsupported explicit model family",
                                profile=key, family=meta.get("family"))
    if "tool_parser" in meta and meta["tool_parser"] not in _ALLOWED_PARSERS:
        raise ModelProfileError("Unsupported explicit tool_parser",
                                profile=key, tool_parser=meta["tool_parser"])
    return {"profile": key, "verified_fields": fields}


def request_extra_body(key):
    """Extra OpenAI-compatible request body for the pinned non-thinking mode."""
    p = profile(key)
    kwargs = p["request_chat_template_kwargs"]
    if key == "qwen3_4b":
        if kwargs != {"enable_thinking": False}:
            raise ModelProfileError("Qwen3 profile requires enable_thinking=false")
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if kwargs:
        raise ModelProfileError("Native non-thinking models must not send thinking flags",
                                profile=key, kwargs=kwargs)
    return {}


def _native_trim_detected(tokenizer, template):
    return bool(
        isinstance(template, str)
        and "[INST]" in template
        and getattr(tokenizer, "eos_token", None) == "</s>"
        and _TRIM_PATTERN.search(template)
    )


_THINK_OPEN_RE = re.compile(r"<\s*think\s*>")
_THINK_CLOSE_RE = re.compile(r"<\s*/\s*think\s*>")
_MISTRAL_TOOL_CALL_ID_RE = re.compile(r"^[A-Za-z0-9]{9}$")
_MISTRAL_ID_PREFIX = "Ab3"


def _render_probe(tokenizer, messages, tools, kwargs, *, tokenize=False,
                  add_generation_prompt=True):
    options = {"tokenize": tokenize,
               "add_generation_prompt": add_generation_prompt}
    if tools is not None:
        options["tools"] = tools
    options.update(kwargs or {})
    return tokenizer.apply_chat_template(messages, **options)


def _extract_probe_token_ids(value):
    if hasattr(value, "keys"):
        try:
            value = value["input_ids"]
        except Exception as exc:
            raise ModelProfileError(
                "Tokenizer apply_chat_template(tokenize=True) mapping lacks input_ids",
                error=str(exc)) from exc
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ModelProfileError("Tokenizer tokenize probe must return one sequence")
        value = value[0]
    if (not isinstance(value, (list, tuple)) or not value
            or not all(isinstance(item, int) and not isinstance(item, bool)
                       for item in value)):
        raise ModelProfileError("Tokenizer tokenize probe did not return token IDs")
    return list(value)


def _probe_values(key):
    nonce = hashlib.sha256(("ordinary-model-probe-v2|" + str(key)).encode("utf-8")).hexdigest()[:12]
    tool_name = "probe_lookup_" + nonce[:8]
    values = {
        "nonce": nonce,
        "tool_name": tool_name,
        "description": "TOOLDESC_" + nonce,
        "parameter_description": "PARAMDESC_" + nonce,
        "argument": "ARGVAL_" + nonce,
        "result": "RESULTVAL_" + nonce,
        "system": "SYSTEM_" + nonce,
        "user": "USER_" + nonce,
        "final": "FINAL_" + nonce,
        "user2": "USER2_" + nonce,
    }
    if key == "mistral7b":
        call_id = _MISTRAL_ID_PREFIX + nonce[:6]
    else:
        call_id = "call_probe_" + nonce
    values["call_id"] = call_id
    tool = {"type": "function", "function": {
        "name": tool_name,
        "description": values["description"],
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string",
                        "description": values["parameter_description"]},
                "count": {"type": "integer"},
            },
            "required": ["key"],
            "additionalProperties": False,
        },
    }}
    arguments = json.dumps({"key": values["argument"]}, ensure_ascii=False,
                           separators=(",", ":"))
    messages = [
        {"role": "system", "content": values["system"] + " 系统约束"},
        {"role": "user",
         "content": values["user"] + " 请读取 " + tool_name + " (非 ASCII: 你好 café)"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": call_id, "type": "function",
                         "function": {"name": tool_name, "arguments": arguments}}]},
        {"role": "tool",
         "content": json.dumps({"status": "ok", "value": values["result"]},
                               ensure_ascii=False, separators=(",", ":")),
         "tool_call_id": call_id, "name": tool_name},
        {"role": "assistant", "content": "  " + values["final"] + "  "},
        {"role": "user", "content": values["user2"]},
    ]
    return values, tool, messages


def _require_probe(condition, message, *, profile, **details):
    if not condition:
        raise ModelProfileError(message, profile=profile, **details)


def _probe_template_contract(tokenizer, key, p, template):
    values, tool, messages = _probe_values(key)
    kwargs = dict(p["renderer_chat_template_kwargs"])
    profile = key
    try:
        full = _render_probe(tokenizer, messages, [tool], kwargs,
                             tokenize=False, add_generation_prompt=True)
    except ModelProfileError:
        raise
    except Exception as exc:
        raise ModelProfileError("Tokenizer chat_template tool render failed",
                                profile=profile, error=str(exc)) from exc
    _require_probe(isinstance(full, str) and full.strip(),
                   "Tokenizer chat_template returned empty tool render",
                   profile=profile)
    for label in ("system", "user", "description", "parameter_description",
                  "tool_name", "argument", "result", "final", "user2"):
        _require_probe(values[label] in full,
                       "Tokenizer template dropped a required probe value",
                       profile=profile, missing=label)
    _require_probe("你好" in full and "café" in full,
                   "Tokenizer template did not preserve non-ASCII content",
                   profile=profile)
    order = [full.index(values[label]) for label in
             ("system", "user", "argument", "result", "final", "user2")]
    _require_probe(order == sorted(order),
                   "Tokenizer template reordered probe conversation",
                   profile=profile, positions=order)
    # Tool definitions must be rendered from the tools argument, not merely
    # present as marker words in the template text.
    try:
        plain = _render_probe(tokenizer, messages, None, kwargs,
                              tokenize=False, add_generation_prompt=True)
    except Exception as exc:
        raise ModelProfileError("Tokenizer chat_template failed without tools",
                                profile=profile, error=str(exc)) from exc
    _require_probe(isinstance(plain, str) and plain.strip(),
                   "Tokenizer template returned empty render without tools",
                   profile=profile)
    _require_probe(values["description"] not in plain
                   and values["parameter_description"] not in plain,
                   "Tool schema text was not supplied by the rendered tools argument",
                   profile=profile)
    try:
        no_generation = _render_probe(tokenizer, messages, [tool], kwargs,
                                      tokenize=False, add_generation_prompt=False)
    except Exception as exc:
        raise ModelProfileError("Tokenizer chat_template failed without generation prompt",
                                profile=profile, error=str(exc)) from exc
    _require_probe(no_generation != full,
                   "Tokenizer template ignored add_generation_prompt",
                   profile=profile)
    probe = {
        "schema_rendered": True,
        "schema_absent_without_tools": True,
        "call_payload_rendered": True,
        "tool_result_rendered": True,
        "non_ascii_preserved": True,
        "generation_prompt_changes_render": True,
        "rendered_sha256": hashlib.sha256(full.encode("utf-8")).hexdigest(),
        "plain_rendered_sha256": hashlib.sha256(plain.encode("utf-8")).hexdigest(),
    }
    toggle_receipt = None
    native_id_probe = None
    trim_probe = None

    if key == "qwen3_4b":
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", full, re.S)
        call_ok = any(values["tool_name"] in block
                      and values["argument"] in block
                      and "arguments" in block for block in calls)
        _require_probe(call_ok,
                       "Qwen3 template did not render a native <tool_call> payload",
                       profile=profile, blocks=len(calls))
        try:
            enabled = _render_probe(
                tokenizer, messages, [tool],
                {**kwargs, "enable_thinking": True},
                tokenize=False, add_generation_prompt=True)
        except Exception as exc:
            raise ModelProfileError("Qwen3 template did not accept enable_thinking",
                                    profile=profile, error=str(exc)) from exc
        _require_probe(isinstance(enabled, str) and enabled.strip(),
                       "Qwen3 enable_thinking render was empty", profile=profile)
        _require_probe(enabled != full,
                       "Qwen3 template ignores enable_thinking; non-thinking mode cannot be verified",
                       profile=profile)
        false_suffix = full[full.rfind("<|im_start|>"):] if "<|im_start|>" in full else full
        true_suffix = enabled[enabled.rfind("<|im_start|>"):] if "<|im_start|>" in enabled else enabled
        false_closed = bool(_THINK_OPEN_RE.search(false_suffix)
                            and _THINK_CLOSE_RE.search(false_suffix))
        true_closed = bool(_THINK_OPEN_RE.search(true_suffix)
                           and _THINK_CLOSE_RE.search(true_suffix))
        _require_probe(false_closed,
                       "Qwen3 enable_thinking=false render lacks the closed empty think block",
                       profile=profile,
                       false_suffix=false_suffix[-160:])
        _require_probe(not true_closed,
                       "Qwen3 enable_thinking=true render still carries the non-thinking closed block",
                       profile=profile,
                       true_suffix=true_suffix[-160:])
        toggle_receipt = {
            "true_sha256": hashlib.sha256(enabled.encode("utf-8")).hexdigest(),
            "false_sha256": hashlib.sha256(full.encode("utf-8")).hexdigest(),
            "differs": True,
            "false_closed_think_block": True,
            "true_closed_think_block": False,
            "direction": "enable_thinking=false adds closed empty think block; true leaves thinking open",
        }
        probe["protocol"] = "qwen3_hermes_xml_tool_call"
    elif key == "llama8b":
        for marker in ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"):
            _require_probe(marker in template and marker in full,
                           "Llama3 template lacks native header/tool markers",
                           profile=profile, marker=marker)
        _require_probe("<tool_call>" not in full and "[TOOL_CALLS]" not in full,
                       "Llama3 render contains another family's tool-call markup",
                       profile=profile)
        assistant_segments = re.findall(
            r"<\|start_header_id\|>assistant<\|end_header_id\|>\s*(.*?)<\|eot_id\|>",
            full, re.S)
        call_ok = any(values["tool_name"] in seg and values["argument"] in seg
                      and "arguments" in seg or
                      (values["tool_name"] in seg and values["argument"] in seg
                       and "parameters" in seg)
                      for seg in assistant_segments)
        _require_probe(call_ok,
                       "Llama3 template did not render tool call payload in an assistant turn",
                       profile=profile, assistant_segments=len(assistant_segments))
        result_segments = re.findall(
            r"<\|start_header_id\|>(?:tool|ipython)<\|end_header_id\|>\s*(.*?)<\|eot_id\|>",
            full, re.S)
        _require_probe(any(values["result"] in seg for seg in result_segments),
                       "Llama3 template did not render the tool result as a native tool turn",
                       profile=profile, result_segments=len(result_segments))
        probe["protocol"] = "llama3_native_headers_json_arguments"
    elif key == "mistral7b":
        _require_probe(_MISTRAL_TOOL_CALL_ID_RE.fullmatch(values["call_id"]) is not None,
                       "Mistral probe call ID is not 9 alphanumeric characters",
                       profile=profile)
        for marker in ("[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]",
                       "[TOOL_RESULTS]", "[/TOOL_RESULTS]"):
            _require_probe(marker in full,
                           "Mistral render lacks a native tool protocol marker",
                           profile=profile, marker=marker)
        available = re.search(r"\[AVAILABLE_TOOLS\](.*?)\[/AVAILABLE_TOOLS\]", full, re.S)
        _require_probe(available is not None
                       and values["description"] in available.group(1)
                       and values["parameter_description"] in available.group(1),
                       "Mistral AVAILABLE_TOOLS block lacks actual function schema",
                       profile=profile)
        call_block = full[full.index("[TOOL_CALLS]"):]
        _require_probe(values["tool_name"] in call_block
                       and values["argument"] in call_block
                       and values["call_id"] in call_block,
                       "Mistral TOOL_CALLS block lacks name/arguments/native ID",
                       profile=profile)
        results_blocks = re.findall(
            r"\[TOOL_RESULTS\](.*?)\[/TOOL_RESULTS\]", full, re.S)
        _require_probe(any(values["result"] in block and values["call_id"] in block
                           for block in results_blocks),
                       "Mistral TOOL_RESULTS block lacks result or matching call ID",
                       profile=profile)
        mismatched_id = "Zz9" + values["nonce"][6:12]
        mismatch_messages = list(messages)
        mismatch_messages[3] = {**mismatch_messages[3], "tool_call_id": mismatched_id}
        try:
            mismatch = _render_probe(tokenizer, mismatch_messages, [tool], kwargs,
                                     tokenize=False, add_generation_prompt=True)
        except Exception as exc:
            mismatch = None
            mismatch_reason = type(exc).__name__ + ": " + str(exc)
        _require_probe(mismatch is None or mismatch != full,
                       "Mistral template ignored tool_call_id when pairing tool results",
                       profile=profile)
        native_id_probe = {
            "pattern": "^[A-Za-z0-9]{9}$",
            "probe_id": values["call_id"],
            "matched_call_block": True,
            "matched_tool_result_block": True,
            "mismatch_changes_or_rejects": True,
            "mismatch_result": ("rejected:" + mismatch_reason)
            if mismatch is None else "rendered_differently",
        }
        trim_messages = [
            {"role": "user", "content": "TRIM_USER_" + values["nonce"]},
            {"role": "assistant", "content": "  " + values["final"] + "  "},
            {"role": "user", "content": "TRIM_USER2_" + values["nonce"]},
        ]
        trim_render = _render_probe(tokenizer, trim_messages, None, kwargs,
                                    tokenize=False, add_generation_prompt=False)
        _require_probe(values["final"] in trim_render
                       and ("  " + values["final"] + "  ") not in trim_render,
                       "Mistral template did not trim assistant content whitespace",
                       profile=profile)
        trim_probe = {"assistant_trim_applied": True}
        probe["protocol"] = "mistral_native_tools_with_9char_call_ids_and_trim"
    else:
        raise ModelProfileError("Unknown template probe protocol", profile=profile)

    # Tokenization/counting interface probes: keep the same wrapper/kwargs path
    # the acceptance runtime uses for full-request TokenAccount counting.
    try:
        tokenized = _extract_probe_token_ids(_render_probe(
            tokenizer, messages, [tool], kwargs, tokenize=True,
            add_generation_prompt=True))
    except ModelProfileError:
        raise
    except Exception as exc:
        raise ModelProfileError("Tokenizer chat-template tokenize probe failed",
                                profile=profile, error=str(exc)) from exc
    if not callable(getattr(tokenizer, "encode", None)):
        raise ModelProfileError("Tokenizer lacks native encode(text, add_special_tokens=...)",
                                profile=profile)
    try:
        encoded = tokenizer.encode(full, add_special_tokens=False)
        if not isinstance(encoded, (list, tuple)) or not encoded:
            raise ValueError("encode did not return a nonempty token list")
    except Exception as exc:
        raise ModelProfileError("Tokenizer lacks native encode(text, add_special_tokens=False)",
                                profile=profile, error=str(exc)) from exc
    return {
        "rendered": full,
        "plain_rendered": plain,
        "rendered_sha256": probe["rendered_sha256"],
        "rendered_chars": len(full),
        "probe": probe,
        "toggle_receipt": toggle_receipt,
        "native_id_probe": native_id_probe,
        "trim_probe": trim_probe,
        "tokenize_probe": {
            "tokens": len(tokenized),
            "method": "apply_chat_template(tokenize=True,tools=...)",
        },
        "native_encode_probe": {
            "tokens": len(encoded),
            "add_special_tokens": False,
        },
    }


def validate_tokenizer_profile(tokenizer, key):
    """Validate the native tokenizer's actual tool/render protocol, not markers.

    The probes render real tool definitions, an assistant tool call, the tool
    result and assistant history through the tokenizer's chat template.  This
    proves the local template/primitives are wired for the profile protocol;
    it does not prove tokenizer files came from the declared HF revision.
    """
    p = profile(key)
    if tokenizer is None or not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise ModelProfileError("Tokenizer lacks apply_chat_template", profile=key)
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or not template.strip():
        raise ModelProfileError("Tokenizer lacks a non-empty chat_template", profile=key)
    missing = [marker for marker in p["template_required_markers"]
               if marker not in template]
    if missing:
        raise ModelProfileError("Tokenizer chat_template lacks required markers",
                                profile=key, missing=missing)
    for group in p["template_required_any"]:
        if not any(marker in template for marker in group):
            raise ModelProfileError("Tokenizer chat_template lacks tool-calling markers",
                                    profile=key, expected_any=list(group))
    forbidden = [marker for marker in p["template_forbidden_markers"]
                 if marker in template]
    if forbidden:
        raise ModelProfileError("Tokenizer chat_template contains another family's thinking flag",
                                profile=key, forbidden=forbidden)
    eos = getattr(tokenizer, "eos_token", None)
    if not isinstance(eos, str) or not eos:
        raise ModelProfileError("Tokenizer lacks explicit eos_token", profile=key)
    stop_tokens = list(p.get("stop_token_strings") or [])
    if not stop_tokens or not all(isinstance(item, str) and item for item in stop_tokens):
        raise ModelProfileError("Model profile lacks explicit stop token strings", profile=key)
    if not any(item == eos or item in template for item in stop_tokens):
        raise ModelProfileError(
            "Tokenizer template/eos does not expose the profile stop tokens",
            profile=key, stop_token_strings=stop_tokens, eos_token=eos)
    native_trim = _native_trim_detected(tokenizer, template)
    if native_trim != bool(p["native_assistant_trim"]):
        raise ModelProfileError("Tokenizer assistant trim alignment differs from profile",
                                profile=key,
                                expected=p["native_assistant_trim"],
                                actual=native_trim)
    rendered_probe = _probe_template_contract(tokenizer, key, p, template)
    kwargs = dict(p["renderer_chat_template_kwargs"])
    return {
        "profile": key,
        "family": p["family"],
        "tool_parser": p["tool_parser"],
        "thinking": False,
        "renderer_kwargs": kwargs,
        "request_kwargs": deepcopy(p["request_chat_template_kwargs"]),
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "rendered_sha256": rendered_probe["rendered_sha256"],
        "rendered_chars": rendered_probe["rendered_chars"],
        "native_assistant_trim": native_trim,
        "eos_token": eos,
        "stop_token_strings": stop_tokens,
        "toggle_render": rendered_probe["toggle_receipt"],
        "template_probe": rendered_probe["probe"],
        "native_tool_call_id_probe": rendered_probe["native_id_probe"],
        "trim_render_probe": rendered_probe["trim_probe"],
        "tokenize_probe": rendered_probe["tokenize_probe"],
        "native_encode_probe": rendered_probe["native_encode_probe"],
        "template_required_markers": list(p["template_required_markers"]),
        "template_required_any": deepcopy(p["template_required_any"]),
        "provenance_verified": False,
        "revision_provenance": "declared_only_local_tokenizer_files_not_verified_against_hf_revision",
    }


def native_tool_call_id(key, raw_id, *, used=None):
    """Return the profile-compatible tool call ID for outbound messages.

    Mistral's native protocol uses nine alphanumeric characters.  The mapping
    is deterministic per raw ID and collision-free within one conversation.
    Other profiles preserve the provider's opaque ID string unchanged.
    """
    if key != "mistral7b":
        return str(raw_id)
    if not isinstance(raw_id, str) or not raw_id:
        raise ModelProfileError("Tool call ID must be nonempty text", profile=key)
    used = used if used is not None else set()
    for attempt in range(1000):
        seed = raw_id if attempt == 0 else f"{raw_id}\x00{attempt}"
        digest_value = hashlib.sha256(("ordinary-mistral-id|" + seed).encode("utf-8")).digest()
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        value = "".join(alphabet[byte % len(alphabet)] for byte in digest_value[:9])
        if value not in used:
            used.add(value)
            return value
    raise ModelProfileError("Could not allocate a unique Mistral tool call ID",
                            profile=key)


def normalize_request_messages(messages, *, profile_key=None, model_family=None):
    """Validate tool-call/result pairing and normalize native IDs per profile.

    This runs on the exact outbound request messages immediately before HTTP.
    It does not alter user/assistant content or tool results.
    """
    key = profile_key
    family = (MODEL_PROFILES[key]["family"] if key in MODEL_PROFILES else model_family)
    if not isinstance(messages, list):
        raise ModelProfileError("Request messages must be a list")
    result = deepcopy(messages)
    mapping = {}
    used = set()
    known_calls = []
    open_calls = []
    for index, message in enumerate(result):
        if not isinstance(message, dict):
            raise ModelProfileError("Request message must be an object", index=index)
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif (isinstance(part, dict) and part.get("type") == "text"
                      and isinstance(part.get("text"), str)):
                    parts.append(part["text"])
                else:
                    raise ModelProfileError(
                        "Unsupported non-text message content part; "
                        "multimodal input is rejected explicitly",
                        index=index)
            message["content"] = "\n".join(parts)
        elif content is None:
            # OpenAI tool-call assistant turns use null content; native chat
            # templates expect a string for trim/serialization operations.
            message["content"] = ""
        elif not isinstance(content, str):
            raise ModelProfileError("Message content must be text or null",
                                    index=index)
        if open_calls and role != "tool":
            raise ModelProfileError("Unanswered assistant tool call before next model dispatch",
                                    index=index, open_call_ids=list(open_calls))
        if role == "assistant":
            calls = message.get("tool_calls")
            if calls is None:
                continue
            if not isinstance(calls, list):
                raise ModelProfileError("Assistant tool_calls must be a list", index=index)
            for call in calls:
                if not isinstance(call, dict):
                    raise ModelProfileError("Assistant tool call must be an object", index=index)
                raw_id = call.get("id")
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise ModelProfileError("Assistant tool call lacks explicit id",
                                            index=index)
                if raw_id in mapping:
                    raise ModelProfileError("Duplicate assistant tool call ID",
                                            index=index, call_id=raw_id)
                call_id = native_tool_call_id(key or family, raw_id, used=used)
                mapping[raw_id] = call_id
                call["id"] = call_id
                known_calls.append(call_id)
                open_calls.append(call_id)
                fn = call.get("function")
                if fn is not None:
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) \
                            or not fn["name"].strip():
                        raise ModelProfileError("Assistant tool call lacks function name",
                                                index=index)
                    if not isinstance(fn.get("arguments"), str):
                        raise ModelProfileError("Assistant tool call arguments must be JSON text",
                                                index=index)
        elif role == "tool":
            raw_id = message.get("tool_call_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ModelProfileError("Tool message lacks tool_call_id", index=index)
            if raw_id in mapping:
                call_id = mapping[raw_id]
            elif raw_id in known_calls:
                call_id = raw_id
            else:
                raise ModelProfileError("Tool result references an unknown tool call ID",
                                        index=index, call_id=raw_id)
            if call_id not in open_calls:
                raise ModelProfileError("Tool result repeats or lacks an open tool call",
                                        index=index, call_id=call_id)
            open_calls.remove(call_id)
            message["tool_call_id"] = call_id
            if isinstance(message.get("name"), str):
                # Tool name stays as supplied; templates may use it or not.
                pass
    if open_calls:
        raise ModelProfileError("Unanswered assistant tool call before next model dispatch",
                                open_call_ids=list(open_calls))
    return result


def validate_model_directory(model_path, key):
    """Check local model config identity/quantization without loading weights."""
    p = profile(key)
    path = Path(model_path)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ModelProfileError("Model directory lacks config.json",
                                profile=key, model_path=str(path))
    try:
        body = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelProfileError("Model config.json is unreadable",
                                profile=key, error=str(exc)) from exc
    if body.get("quantization_config"):
        raise ModelProfileError("Quantized model weights are forbidden",
                                profile=key, model_path=str(path),
                                quantization=body.get("quantization_config"))
    model_type = str(body.get("model_type") or "")
    if model_type.lower() != p["config_model_type"]:
        raise ModelProfileError("Model config model_type differs from profile",
                                profile=key, expected=p["config_model_type"],
                                actual=model_type)
    dtype = body.get("torch_dtype") or body.get("dtype")
    if dtype is not None and str(dtype).lower() not in (
            "bfloat16", "bf16", "float32", "float"):
        raise ModelProfileError("Model config dtype is not BF16/FP32 base",
                                profile=key, dtype=str(dtype))
    return {
        "profile": key, "model_path": str(path.resolve()),
        "model_type": model_type, "torch_dtype": dtype,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }


def _serving_settings(profile_key, serving=None):
    base = profile(profile_key)["serving"]
    if serving is None:
        return deepcopy(base)
    if not isinstance(serving, dict):
        raise ModelProfileError("serving settings must be an object")
    unknown = sorted(set(serving) - set(base))
    if unknown:
        raise ModelProfileError("Unknown serving settings", fields=unknown)
    merged = {**base, **serving}
    for key, expected in base.items():
        if not _same(merged[key], expected):
            # Host/port are supplied by acceptance launch, not profile config.
            if key in ("host",):
                continue
            raise ModelProfileError("Serving setting differs from frozen profile",
                                    profile=profile_key, field=key,
                                    expected=expected, actual=merged.get(key))
    return merged


def validate_launch_environment(env, *, gpu_uuid, required_extra=()):
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-") or "," in gpu_uuid:
        raise ModelProfileError("Exactly one explicit physical GPU UUID is required",
                                gpu_uuid=gpu_uuid)
    visible = str((env or {}).get("CUDA_VISIBLE_DEVICES", ""))
    if visible != gpu_uuid:
        raise ModelProfileError("Child CUDA_VISIBLE_DEVICES must equal the explicit GPU UUID",
                                expected=gpu_uuid, actual=visible)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        if str((env or {}).get(key)) != "1":
            raise ModelProfileError("Offline environment flag is required",
                                    field=key, actual=(env or {}).get(key))
    if str((env or {}).get("TOKENIZERS_PARALLELISM", "")).lower() != "false":
        raise ModelProfileError("TOKENIZERS_PARALLELISM=false is required",
                                actual=(env or {}).get("TOKENIZERS_PARALLELISM"))
    for key in required_extra:
        if not (env or {}).get(key):
            raise ModelProfileError("Required launch environment is missing", field=key)
    return {"gpu_uuid": gpu_uuid, "cuda_visible_devices": visible,
            "offline": True, "tokenizers_parallelism": "false"}


def build_vllm_launch_args(profile_key, *, python, model_path, served_model_name,
                           host, port, serving=None, adapter=None,
                           lora_name=None, max_lora_rank=None):
    p = profile(profile_key)
    settings = _serving_settings(profile_key, serving)
    if not isinstance(served_model_name, str) or not served_model_name.strip():
        raise ModelProfileError("served_model_name must be explicit text")
    if not isinstance(host, str) or not host:
        raise ModelProfileError("host must be explicit text")
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        raise ModelProfileError("port must be an integer in 1..65535", port=port)
    command = [
        str(python), "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(Path(model_path)),
        "--dtype", settings["dtype"],
        "--served-model-name", served_model_name,
        "--host", host,
        "--port", str(port),
        "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", str(settings["max_model_len"]),
        "--max-num-seqs", str(settings["max_num_seqs"]),
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-batched-tokens", str(settings["max_num_batched_tokens"]),
    ]
    if settings["enable_tool_calling"]:
        command += ["--enable-auto-tool-choice", "--tool-call-parser",
                    p["tool_parser"]]
    if settings["enable_chunked_prefill"]:
        command += ["--enable-chunked-prefill"]
    if adapter:
        if not lora_name:
            raise ModelProfileError("Adapter serving needs explicit lora_name")
        command += ["--enable-lora", "--max-lora-rank",
                    str(max_lora_rank if max_lora_rank is not None
                        else settings["max_lora_rank"]),
                    "--lora-modules", f"{lora_name}={Path(adapter)}"]
    receipt = validate_vllm_launch_args(
        profile_key, command, serving=settings, model_path=model_path,
        served_model_name=served_model_name, host=host, port=port,
        adapter=adapter, lora_name=lora_name,
        max_lora_rank=max_lora_rank)
    return command, receipt


_BOOLEAN_FLAGS = frozenset({
    "--enable-auto-tool-choice", "--enable-chunked-prefill", "--enable-lora",
})


def _parse_flags(command):
    if not isinstance(command, list) or len(command) < 3:
        raise ModelProfileError("vLLM command must be an argument list")
    values = {}
    tokens = [str(item) for item in command]
    index = 3
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ModelProfileError("Unexpected positional vLLM argument", token=token)
        if "=" in token:
            flag, value = token.split("=", 1)
            index += 1
        else:
            flag = token
            if flag in _BOOLEAN_FLAGS:
                values[flag] = True
                index += 1
                continue
            if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
                raise ModelProfileError("vLLM flag lacks an explicit value", flag=flag)
            value = tokens[index + 1]
            index += 2
        if flag in values:
            raise ModelProfileError("Duplicate vLLM flag", flag=flag)
        values[flag] = value
    return tokens[:3], values


def validate_vllm_launch_args(profile_key, command, *, serving=None, model_path,
                              served_model_name, host, port, adapter=None,
                              lora_name=None, max_lora_rank=None):
    """Reject missing, duplicate, extra or mismatched final vLLM arguments."""
    p = profile(profile_key)
    settings = _serving_settings(profile_key, serving)
    prefix, flags = _parse_flags(command)
    if prefix[1:] != ["-m", "vllm.entrypoints.openai.api_server"]:
        raise ModelProfileError("vLLM command must launch vllm.entrypoints.openai.api_server",
                                prefix=prefix)
    required = {
        "--model": str(Path(model_path)),
        "--dtype": settings["dtype"],
        "--served-model-name": served_model_name,
        "--host": host,
        "--port": str(port),
        "--tensor-parallel-size": str(settings["tensor_parallel_size"]),
        "--max-model-len": str(settings["max_model_len"]),
        "--max-num-seqs": str(settings["max_num_seqs"]),
        "--gpu-memory-utilization": str(settings["gpu_memory_utilization"]),
        "--max-num-batched-tokens": str(settings["max_num_batched_tokens"]),
    }
    if settings["enable_tool_calling"]:
        required["--enable-auto-tool-choice"] = None
        required["--tool-call-parser"] = p["tool_parser"]
    if settings["enable_chunked_prefill"]:
        required["--enable-chunked-prefill"] = None
    allowed = set(required)
    if adapter:
        if not lora_name:
            raise ModelProfileError("Adapter serving needs explicit lora_name")
        expected_rank = str(max_lora_rank if max_lora_rank is not None
                            else settings["max_lora_rank"])
        required["--enable-lora"] = None
        required["--max-lora-rank"] = expected_rank
        required["--lora-modules"] = f"{lora_name}={Path(adapter)}"
        allowed |= {"--enable-lora", "--max-lora-rank", "--lora-modules"}
    forbidden = {"--quantization", "--load-format", "--tool-call-parser-xml",
                 "--chat-template", "--max-model-len-xml"}
    present_forbidden = sorted(flag for flag in flags if flag in forbidden)
    if present_forbidden:
        raise ModelProfileError("Forbidden vLLM launch flag", flags=present_forbidden)
    unknown = sorted(set(flags) - allowed)
    if unknown:
        raise ModelProfileError("Unexpected vLLM launch flags", flags=unknown)
    missing = sorted(flag for flag, value in required.items()
                     if (flag not in flags or (value is not None and flags[flag] != value)))
    if missing:
        raise ModelProfileError("vLLM launch arguments missing or mismatched",
                                flags=missing)
    numeric = {
        "--port": (int(port), 1, 65535),
        "--max-model-len": (int(settings["max_model_len"]), 1, 10 ** 6),
        "--max-num-seqs": (int(settings["max_num_seqs"]), 1, 1024),
        "--max-num-batched-tokens": (int(settings["max_num_batched_tokens"]), 1, 10 ** 6),
    }
    for flag, (expected, low, high) in numeric.items():
        if flags[flag] != str(expected) or not low <= expected <= high:
            raise ModelProfileError("vLLM numeric launch argument differs",
                                    flag=flag, expected=str(expected),
                                    actual=flags.get(flag))
    util = float(flags["--gpu-memory-utilization"])
    if not math.isfinite(util) or not 0 < util < 1:
        raise ModelProfileError("Invalid vLLM gpu-memory-utilization", value=util)
    return {
        "schema": "ordinary-guided-acceptance-vllm-launch-v1",
        "profile": profile_key,
        "tool_parser": p["tool_parser"],
        "family": p["family"],
        "thinking": False,
        "non_thinking_mode": ("chat_template_kwargs_enable_thinking_false"
                              if p["request_chat_template_kwargs"] else "native_template"),
        "request_chat_template_kwargs": deepcopy(p["request_chat_template_kwargs"]),
        "command": [str(item) for item in command],
        "flags": flags,
        "adapter": str(adapter) if adapter else None,
        "lora_name": lora_name if adapter else None,
        "served_model_name": served_model_name,
        "effective_serving": settings,
    }


def validate_framework_config(config, *, profile_key=None):
    """Validate one framework config's model/serving metadata."""
    if not isinstance(config, dict):
        raise ModelProfileError("Config must be an object")
    # Generated bundles keep the runtime model key in ``config.model`` and the
    # pinned profile metadata in ``config.model_metadata``; in-memory configs
    # may still carry the metadata object directly under ``config.model``.
    model_metadata = (config.get("model") if isinstance(config.get("model"), dict)
                      else config.get("model_metadata"))
    key = profile_key or _key_for_model_meta(model_metadata)
    meta = model_metadata if isinstance(model_metadata, dict) else {}
    meta_receipt = validate_profile_metadata(key, meta, require_tool_parser=False)
    serving = config.get("serving")
    if isinstance(serving, dict):
        parser = serving.get("tool_parser")
        expected = MODEL_PROFILES[key]["tool_parser"]
        if not isinstance(parser, str) or not parser:
            raise ModelProfileError("Framework serving needs explicit tool_parser",
                                    config_profile=config.get("profile"),
                                    expected=expected)
        if parser != expected:
            raise ModelProfileError("Framework serving tool_parser differs from model profile",
                                    config_profile=config.get("profile"),
                                    expected=expected, actual=parser)
    return {"profile": key, **meta_receipt,
            "serving_tool_parser": (serving or {}).get("tool_parser")
            if isinstance(serving, dict) else None}


def _key_for_model_meta(meta):
    if not isinstance(meta, dict):
        raise ModelProfileError("Model metadata cannot select a profile")
    hf = meta.get("hf")
    family = meta.get("family")
    for key, value in MODEL_PROFILES.items():
        if hf == value["hf"] or (hf is None and family == value["family"]):
            return key
    raise ModelProfileError("Model metadata does not match any frozen profile",
                            hf=hf, family=family)


def validate_model_registry_entry(key, meta, *, require_tool_parser=True):
    return validate_profile_metadata(key, meta, require_tool_parser=require_tool_parser)


def validate_repo_configs(root=None):
    """Validate the current explicit model configs on disk (CPU only)."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[4]
    ordinary = root / "configs" / "ordinary"
    checked = []

    def read_json(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    profiles_path = ordinary / "model_profiles.json"
    if profiles_path.is_file():
        validate_profiles_document(read_json(profiles_path))
        checked.append({"config": str(profiles_path.relative_to(root)).replace("\\", "/"),
                        "kind": "model_profiles", "status": "ok"})

    three = ordinary / "exp003_three_models.json"
    if three.is_file():
        body = read_json(three)
        models = body.get("models") or {}
        if set(models) != set(PROFILE_KEYS):
            raise ModelProfileError("Three-model config must define all three profiles",
                                    found=sorted(models))
        for key in PROFILE_KEYS:
            validate_profile_metadata(key, models[key])
        checked.append({"config": str(three.relative_to(root)).replace("\\", "/"),
                        "kind": "three_models", "profiles": list(PROFILE_KEYS),
                        "status": "ok"})

    formal = ordinary / "exp002_formal.json"
    if formal.is_file():
        body = read_json(formal)
        registry = body.get("model_registry") or {}
        if set(registry) != set(PROFILE_KEYS):
            raise ModelProfileError("Formal model_registry must define all three profiles",
                                    found=sorted(registry))
        for key in PROFILE_KEYS:
            validate_profile_metadata(key, registry[key])
        evaluation = ((body.get("evaluation_protocol_ref") or {}).get("evaluation") or {})
        if evaluation.get("model_family") != "qwen3" or evaluation.get("tool_parser") != "hermes":
            raise ModelProfileError("Formal evaluation protocol Qwen parser differs",
                                    expected={"model_family": "qwen3",
                                              "tool_parser": "hermes"},
                                    actual={k: evaluation.get(k) for k in
                                            ("model_family", "tool_parser")})
        checked.append({"config": str(formal.relative_to(root)).replace("\\", "/"),
                        "kind": "formal_registry", "profiles": list(PROFILE_KEYS),
                        "status": "ok"})

    framework_configs = (
        ("exp003_framework_lora_lab24.json", "qwen3_4b"),
        ("exp003_framework_lora_dual4090.json", "qwen3_4b"),
        ("exp003_knowledge_forms_qwen3_4b_lora_lab24.json", "qwen3_4b"),
        ("exp003_knowledge_forms_qwen3_4b_lora_dual4090.json", "qwen3_4b"),
        ("exp003_knowledge_forms_qwen3_4b_lora_dual4090_20261229.json", "qwen3_4b"),
        ("exp003_knowledge_forms_qwen3_4b.json", "qwen3_4b"),
        ("exp003_knowledge_forms_llama8b.json", "llama8b"),
        ("exp003_knowledge_forms_mistral7b.json", "mistral7b"),
        ("exp002_agent_qwen3_4b.json", "qwen3_4b"),
        ("exp002_agent_llama8b.json", "llama8b"),
        ("exp002_agent_mistral7b.json", "mistral7b"),
    )
    for name, profile_key in framework_configs:
        path = ordinary / name
        if path.is_file():
            body = read_json(path)
            receipt = validate_framework_config(body, profile_key=profile_key)
            expected_parser = MODEL_PROFILES[profile_key]["tool_parser"]
            if isinstance(body.get("serving"), dict) and \
                    receipt["serving_tool_parser"] != expected_parser:
                raise ModelProfileError(
                    "Framework config serving parser is stale",
                    config=name, expected=expected_parser,
                    actual=receipt["serving_tool_parser"])
            if body.get("guided_forms") is not None:
                from self_curate.agents.knowledge_forms import (
                    guided_block_from_config, GUIDED_FORMS_PROTOCOL,
                    KNOWLEDGE_FORMS_VERSION, GuidedFormsConfigError,
                )
                try:
                    block = guided_block_from_config(body)
                except GuidedFormsConfigError as exc:
                    # Older engineering configs retain their original resource
                    # hash as historical records. New active configs must match.
                    if "resource_sha256 differs" in str(exc) and not name.startswith(
                            ("exp002_agent_", "exp003_knowledge_forms_qwen3_4b_lora_dual4090_20261229")):
                        checked.append({
                            "config": str(path.relative_to(root)).replace("\\", "/"),
                            "kind": "framework_historical_stale_resource",
                            "profile": profile_key, "status": "historical_superseded"})
                        continue
                    raise
                if not block or not block.get("enabled"):
                    raise ModelProfileError("Guided framework config is not enabled",
                                            config=name)
                if block.get("protocol") != GUIDED_FORMS_PROTOCOL or \
                        block.get("knowledge_forms_version") != KNOWLEDGE_FORMS_VERSION:
                    raise ModelProfileError("Guided framework config protocol/version differs",
                                            config=name)
            checked.append({"config": str(path.relative_to(root)).replace("\\", "/"),
                            "kind": "framework", "profile": profile_key,
                            "tool_parser": expected_parser, "status": "ok"})

    for name in ("exp001_qwen3_4b.json", "exp003_runtime.example.json"):
        path = ordinary / name
        if path.is_file():
            body = read_json(path)
            evaluation = body.get("evaluation") or {}
            if (evaluation.get("model_family") != "qwen3"
                    or evaluation.get("tool_parser") != "hermes"
                    or evaluation.get("thinking") is not False):
                raise ModelProfileError("Evaluation protocol Qwen metadata differs",
                                        config=name,
                                        actual={k: evaluation.get(k) for k in
                                                ("model_family", "tool_parser", "thinking")})
            checked.append({"config": str(path.relative_to(root)).replace("\\", "/"),
                            "kind": "evaluation_protocol", "profile": "qwen3_4b",
                            "status": "ok"})

    for name, source_keys in (("sources_qwen3_4b.json", ("qwen3_4b",)),
                              ("sources_next.json", ("qwen3_4b", "llama8b", "mistral7b"))):
        path = ordinary / name
        if not path.is_file():
            continue
        body = read_json(path)
        sources = body.get("sources") or {}
        for key in source_keys:
            meta = sources.get(key) or {}
            if meta.get("repo") != MODEL_PROFILES[key]["hf"]:
                raise ModelProfileError("Source config repo differs from profile",
                                        config=name, profile=key,
                                        actual=meta.get("repo"))
            if meta.get("revision") != MODEL_PROFILES[key]["revision"]:
                raise ModelProfileError("Source config revision differs from profile",
                                        config=name, profile=key,
                                        actual=meta.get("revision"))
            if meta.get("family") != MODEL_PROFILES[key]["family"]:
                raise ModelProfileError("Source config family differs from profile",
                                        config=name, profile=key,
                                        actual=meta.get("family"))
            if meta.get("tool_parser") != MODEL_PROFILES[key]["tool_parser"]:
                raise ModelProfileError("Source config tool_parser differs from profile",
                                        config=name, profile=key,
                                        expected=MODEL_PROFILES[key]["tool_parser"],
                                        actual=meta.get("tool_parser"))
        checked.append({"config": str(path.relative_to(root)).replace("\\", "/"),
                        "kind": "sources", "profiles": list(source_keys),
                        "status": "ok"})
    return {"schema": "ordinary-model-config-check-v1", "checked": checked,
            "count": len(checked)}
