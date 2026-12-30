"""Project-owned standalone role endpoint identity probe.

The dual4090 runtime additionally verifies served base/adapter file
fingerprints through its owned vLLM service.  This callable is the real
endpoint-level probe used by the framework site contract when the runtime does
not replace ``identity_check``: it requires an explicit HTTP endpoint and
checks ``/v1/models`` serves the exact requested model/LoRA module id.  It
never falls back to a structural-only ``True``.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request


def _parse_ref(model_ref):
    from self_curate.contracts import ModelRef
    from self_curate.contracts.parsing import model_ref as parse_model_ref

    if isinstance(model_ref, ModelRef):
        return model_ref
    if isinstance(model_ref, dict):
        if isinstance(model_ref.get("model_ref"), dict):
            return parse_model_ref(model_ref["model_ref"])
        return parse_model_ref(model_ref)
    raise ValueError("Role identity probe received an invalid ModelRef")


def check_identity(model_ref, model_id, *, timeout=15):
    """Verify the live OpenAI-compatible endpoint serves the expected model."""
    try:
        ref = _parse_ref(model_ref)
    except Exception:
        return False
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    if ref.parameterization == "lora" and not ref.adapter_hash:
        return False
    if ref.parameterization not in ("lora", "full"):
        return False
    endpoint = (os.environ.get("FRAMEWORK_ROLE_ENDPOINT")
                or os.environ.get("FRAMEWORK_DEV_ENDPOINT")
                or os.environ.get("ROLE_ENDPOINT"))
    if not endpoint or not str(endpoint).startswith(("http://", "https://")):
        raise RuntimeError(
            "Role identity probe needs FRAMEWORK_ROLE_ENDPOINT or "
            "FRAMEWORK_DEV_ENDPOINT pointing at the live service")
    url = str(endpoint).rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        # Program-owned loopback probe: bypass environment HTTP(S)_PROXY.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()
    try:
        with opener.open(request, timeout=float(timeout)) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return False
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return False
    ids = {row.get("id") for row in entries if isinstance(row, dict)}
    if model_id not in ids:
        return False
    expected_revision = os.environ.get("FRAMEWORK_ROLE_REVISION")
    if expected_revision:
        matching = [row for row in entries
                    if isinstance(row, dict) and row.get("id") == model_id]
        observed = [row.get("revision") for row in matching
                    if row.get("revision") not in (None, "")]
        if observed and expected_revision not in observed:
            return False
    expected_model = os.environ.get("FRAMEWORK_ROLE_MODEL_ID")
    if expected_model and expected_model != model_id:
        return False
    return True
