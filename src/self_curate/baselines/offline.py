"""Offline mode: the cluster must never reach the network by accident.

Activation is explicit (``SELF_CURATE_OFFLINE=1``) and also detected from the
standard Hugging Face offline variables, so a half-configured host cannot
silently download a model or hit an API.

Nothing here blocks local files: only network-dependent operations are refused.
"""

from __future__ import annotations

import os

from .errors import BaselineError, Codes

TRUE = ("1", "true", "yes", "on")
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def enabled(environ=None):
    environ = environ or os.environ
    if str(environ.get("SELF_CURATE_OFFLINE", "")).strip().lower() in TRUE:
        return True
    # HF's own switches are enough evidence that this host is meant to be offline.
    return str(environ.get("HF_HUB_OFFLINE", "")).strip().lower() in TRUE


def require_network_allowed(operation):
    if enabled():
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Offline mode is active; this operation needs network and is refused",
            operation=operation,
            hint="run it on the networked workstation before transferring the bundle, or unset SELF_CURATE_OFFLINE",
        )


def apply(environ=None):
    """Set the offline variables for this process and for spawned children."""
    environ = environ if environ is not None else os.environ
    environ["SELF_CURATE_OFFLINE"] = "1"
    environ.update(OFFLINE_ENV)
    return {key: environ[key] for key in ("SELF_CURATE_OFFLINE", *OFFLINE_ENV)}


def describe(environ=None):
    environ = environ or os.environ
    return {
        "offline": enabled(environ),
        "SELF_CURATE_OFFLINE": environ.get("SELF_CURATE_OFFLINE"),
        "HF_HUB_OFFLINE": environ.get("HF_HUB_OFFLINE"),
        "HF_DATASETS_OFFLINE": environ.get("HF_DATASETS_OFFLINE"),
        "TRANSFORMERS_OFFLINE": environ.get("TRANSFORMERS_OFFLINE"),
    }
