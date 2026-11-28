"""OpenAI-compatible chat adapter for the AutoSelection controller.

Construction does not read credentials.  The first call checks the endpoint and
key; missing credentials block real execution only, not this adapter.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ..errors import BaselineError, Codes


def build_controller(
    model_id,
    *,
    base_url_env="OPENAI_BASE_URL",
    api_key_env="OPENAI_API_KEY",
    temperature=0.2,
    timeout=120,
):
    def complete(system, user):
        base_url = os.environ.get(base_url_env)
        api_key = os.environ.get(api_key_env)
        if not base_url or not api_key:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Controller endpoint/key are not configured; real AutoSelection cannot run",
                missing=[name for name in (base_url_env, api_key_env) if not os.environ.get(name)],
            )
        payload = {
            "model": model_id,
            "temperature": float(temperature),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Controller request failed",
                status=exc.code,
                body=exc.read().decode("utf-8", errors="replace")[:500],
            ) from exc
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BaselineError(Codes.INVALID_RECIPE, "Controller response has no message content", body=body) from exc
        return {"text": text, "usage": body.get("usage"), "model": body.get("model")}

    return complete
