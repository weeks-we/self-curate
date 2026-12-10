"""Deterministic replay wrapper for role model calls during interruption tests.

A resumed attempt re-executes deterministic selection from the start.  This
wrapper returns a previously persisted response for the exact same role/system
prompt/payload instead of paying for a duplicate model call.  It is not a
research cache: the key includes the complete request identity.
"""
from __future__ import annotations

from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.parsing import fields, load_json
from self_curate.experiments.ordinary.common import read, write


class ReplayClient:
    def __init__(self, inner, root):
        self.inner = inner
        self.root = Path(root)
        self.calls = 0
        self.replayed = 0

    @property
    def model_ref(self):
        return self.inner.model_ref

    @property
    def max_tokens(self):
        return getattr(self.inner, "max_tokens", None)

    @property
    def tool_budget(self):
        return getattr(self.inner, "tool_budget", None)

    def generate_json(self, *, role, system_prompt, payload, timeout_seconds):
        key = digest({"role": role, "system": system_prompt, "payload": payload,
                      "timeout": timeout_seconds})
        path = self.root / (key + ".json")
        if path.is_file():
            saved = read(path)
            self.replayed += 1
            return saved["response"]
        response = self.inner.generate_json(
            role=role, system_prompt=system_prompt, payload=payload,
            timeout_seconds=timeout_seconds,
        )
        self.calls += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, {"role": role, "response": response,
                     "request_hash": key})
        return response
