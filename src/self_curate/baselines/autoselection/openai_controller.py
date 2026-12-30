"""OpenAI-compatible chat adapter for the AutoSelection controller.

Construction does not read credentials.  The first call checks the endpoint and
key; missing credentials block real execution only, not this adapter.  The
formal path wraps this callable in ``BudgetedController`` so reservation,
usage and cost settlement remain in the shared ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request

from ..errors import BaselineError, Codes


def _key_from_env(api_key_env, environ=None):
    environ = os.environ if environ is None else environ
    if isinstance(api_key_env, (list, tuple)):
        for name in api_key_env:
            if environ.get(name):
                return environ[name], name
        return None, "/".join(api_key_env)
    name = api_key_env or "OPENAI_API_KEY"
    return environ.get(name), name


def build_controller(
    model_id,
    *,
    base_url=None,
    base_url_env="OPENAI_BASE_URL",
    api_key_env="OPENAI_API_KEY",
    temperature=0.2,
    timeout=120,
    session_id=None,
    thinking_disabled=None,
    headers=None,
    provider=None,
):
    """Build a raw HTTP controller callable without hidden retries.

    429 responses are raised unchanged so ``BudgetedController`` can apply the
    shared Retry-After wait without losing the reservation/ledger identity.
    """
    resolved_headers = dict(headers or {})

    def complete(system, user):
        endpoint = base_url or os.environ.get(base_url_env) or "https://api.openai.com/v1"
        api_key, key_env = _key_from_env(api_key_env)
        if not api_key:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Controller API key is not configured; real AutoSelection cannot run",
                missing=[key_env],
            )
        go = (provider == "opencode_go"
              or "/inference/go/" in endpoint
              or ("opencode.ai" in endpoint and "/inference/go/" in endpoint))
        deepseek_official = (provider == "deepseek_official"
                             or "api.deepseek.com" in endpoint)
        if deepseek_official and thinking_disabled is False:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "DeepSeek official profile requires thinking.type=disabled; "
                "default thinking is enabled and cannot be left enabled by this client",
                model_id=model_id)
        request_headers = {"Content-Type": "application/json",
                           "Authorization": f"Bearer {api_key}"}
        if go:
            request_headers["User-Agent"] = resolved_headers.get(
                "User-Agent", "self-curate-baseline-short/1.0")
            request_headers["x-opencode-session"] = resolved_headers.get(
                "x-opencode-session", session_id or "self-curate-autoselection")
        request_headers.update({k: v for k, v in resolved_headers.items() if k not in request_headers})
        payload = {
            "model": model_id,
            "temperature": float(temperature),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        # Both Go and the official DeepSeek Chat Completions profile disable
        # thinking explicitly in the request body.  DeepSeek's documented
        # default is thinking enabled, so a model name/200 status alone is not
        # accepted as proof and no model-name blacklist is used.
        if (go and (thinking_disabled is None or thinking_disabled)) or deepseek_official:
            payload["thinking"] = {"type": "disabled"}
        raw_payload = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        request = urllib.request.Request(
            endpoint.rstrip("/") + "/chat/completions",
            data=raw_payload.encode("utf-8"),
            headers=request_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_bytes = response.read()
                status = getattr(response, "status", 200)
        except urllib.error.HTTPError as exc:
            # Keep HTTPError intact for 429 Retry-After handling and record the
            # status for other failures without hiding the provider response.
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            if exc.code == 429:
                raise
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Controller request failed",
                status=exc.code,
                body=body,
            ) from exc
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise BaselineError(
                Codes.INVALID_RECIPE,
                "Controller response body is not JSON",
                status=status,
            ) from exc
        try:
            choice = body["choices"][0]
            message = choice.get("message") or {}
            text = message.get("content")
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise BaselineError(Codes.INVALID_RECIPE, "Controller response has no message content") from exc
        if not isinstance(text, str):
            raise BaselineError(Codes.INVALID_RECIPE, "Controller response content is not text")
        return {
            "text": text,
            "usage": body.get("usage"),
            "requested_model": model_id,
            "model": body.get("model"),
            "response_model": body.get("model"),
            "response_id": body.get("id"),
            "finish_reason": finish_reason,
            "reasoning_content_present": message.get("reasoning_content") is not None,
            "thinking_request": payload.get("thinking"),
            "http_status": status,
            "request_sha256": hashlib.sha256(raw_payload.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    return complete
