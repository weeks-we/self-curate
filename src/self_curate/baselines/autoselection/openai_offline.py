"""Offline OpenAI SDK shim for local agent-chain tests.

Only used when the real ``openai`` package is absent and the caller explicitly
asks for an offline shim.  The official AutoSelection agent classes still build
their prompts and parse responses; this module replaces only the HTTP SDK.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import types
import urllib.request


def install():
    """Install the shim for an explicit test process only."""
    if os.environ.get("SELF_CURATE_OFFLINE_OPENAI") != "1":
        raise RuntimeError("openai_offline is test-only; set SELF_CURATE_OFFLINE_OPENAI=1")
    if "openai" in sys.modules:
        return
    try:
        import openai  # noqa: F401

        return
    except ImportError:
        pass

    class _Message:
        def __init__(self, content):
            self.content = content
            self.reasoning_content = None

    class _Choice:
        def __init__(self, content):
            self.message = _Message(content)

    class _Response:
        def __init__(self, payload):
            self.choices = [_Choice(payload["choices"][0]["message"]["content"])]
            self.usage = payload.get("usage")

    class _Completions:
        def __init__(self, base_url):
            self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")

        def create(self, *, model, messages, temperature=0.6, **kwargs):
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                return _Response(json.loads(response.read().decode("utf-8")))

    class _Chat:
        def __init__(self, base_url):
            self.completions = _Completions(base_url)

    class OpenAI:
        def __init__(self, api_key=None, base_url=None, **kwargs):
            self.chat = _Chat(base_url)

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    sys.modules["openai"] = module


@contextlib.contextmanager
def offline_openai():
    """Temporarily install the shim and restore ``sys.modules`` afterwards."""
    previous = sys.modules.get("openai")
    install()
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("openai", None)
        else:
            sys.modules["openai"] = previous
