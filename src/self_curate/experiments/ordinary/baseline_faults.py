"""Deterministic failure localization for baseline/GPU/cluster tasks.

Classifies common platform/API/grader failures without swallowing them and
records whether completed artifacts remain reusable, whether the failure is
retryable, and whether a fresh parameter/approval change is required.
"""
from __future__ import annotations
import re

FAILURE_SCHEMA = "exp002-baseline-failure-classification-v1"


def classify_failure(error, *, exit_code=None, status_code=None, context=None):
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    low = text.lower()
    code = status_code if status_code is not None else exit_code
    category = "unknown"
    retryable = False
    action = "inspect original log and evidence; do not silently restart"
    if ("cuda out of memory" in low or "outofmemoryerror" in low or
            "out of memory" in low or code in (137, "137") or "oom" in low and "memory" in low):
        category = "oom"
        retryable = True
        action = "preserve completed checkpoints/parts; requeue with verified layout/OOM policy; replay only from last committed boundary"
    elif code == 401 or "401" in low or "unauthorized" in low or "invalid api key" in low:
        category = "api_auth"
        retryable = False
        action = "block before paid retry; require valid approved key and policy; preserve prior ledger and partial outputs"
    elif code == 429 or "429" in low or "rate limit" in low or "too many requests" in low:
        category = "api_rate_limit"
        retryable = True
        action = "respect provider Retry-After/shared budget ledger; resume without resetting budget/retry history"
    elif ("failed" in low and "grader" in low) or "grading incomplete" in low or "grader" in low and ("exit" in low or "error" in low):
        category = "grader_failure"
        retryable = True
        action = "reuse completed task/shard grading parts and predictions; never publish partial average as complete"
    elif ("ioerror" in low or "oserror" in low or "no space left" in low or
          "disk full" in low or "permission denied" in low or "input/output error" in low):
        category = "io_error"
        retryable = True
        action = "preserve files; verify disk/quota/read-only mount; recover from last complete marker/checkpoint"
    elif ("connection refused" in low or "connection reset" in low or "server exited" in low or
          "service exited" in low or "unavailable" in low or code in (143, "143")):
        category = "service_exit"
        retryable = True
        action = "reuse durable predictions/select state; restart only the failed service/lane and resume missing work"
    elif "timeout" in low or "timed out" in low:
        category = "timeout"
        retryable = True
        action = "treat as uncertain in-flight for API calls (reconcile explicitly); reuse completed artifacts and bounded retry"
    elif "identity changed" in low or "tamper" in low or "hash changed" in low or "checksum" in low:
        category = "integrity_tamper"
        retryable = False
        action = "refuse new work; preserve evidence for audit; never delete state to force resume"
    return {
        "schema": FAILURE_SCHEMA,
        "category": category,
        "retryable": retryable,
        "exit_code": code,
        "message": text[:1000],
        "recommended_action": action,
        "preserve_artifacts": True,
        "context": context or {},
        "no_fake_completion": True,
    }
