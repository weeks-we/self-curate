"""UDS engineering budgets: effective update batch and logits memory.

The handoff requires the candidate microbatch and the effective update batch to
be reported separately, and the long-sequence cost to be estimated before an SVD
is attempted.  Nothing here trains; ``preflight_logits`` refuses a configuration
whose logits tensor alone already exceeds the configured budget.
"""

from __future__ import annotations

from ..errors import BaselineError, Codes

DTYPE_BYTES = {"float32": 4, "fp32": 4, "bfloat16": 2, "bf16": 2, "float16": 2, "fp16": 2}


def effective_update_batch(world_size, selected_per_microbatch, gradient_accumulation_steps, *, equal_lengths=True):
    """``world * k * accumulation`` — only valid when every row has equal length."""
    for name, value in (
        ("world_size", world_size),
        ("selected_per_microbatch", selected_per_microbatch),
        ("gradient_accumulation_steps", gradient_accumulation_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, f"{name} must be a positive integer", value=repr(value))
    if not equal_lengths:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "Unequal lengths make the closed-form effective batch invalid; report measured counts instead",
        )
    return {
        "effective_update_batch": world_size * selected_per_microbatch * gradient_accumulation_steps,
        "formula": "world_size * selected_per_microbatch * gradient_accumulation_steps",
        "equal_lengths_assumed": True,
        "candidate_microbatch_is_not_update_batch": True,
    }


def logits_tensor_bytes(batch, seq_len, vocab, dtype="bfloat16"):
    if dtype not in DTYPE_BYTES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown dtype", value=dtype)
    for name, value in (("batch", batch), ("seq_len", seq_len), ("vocab", vocab)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, f"{name} must be a positive integer", value=repr(value))
    return batch * seq_len * vocab * DTYPE_BYTES[dtype]


def preflight_logits(batch, seq_len, vocab, *, dtype="bfloat16", limit_bytes=None, working_set_factor=1.0):
    """Estimate the logits tensor and refuse before allocating it.

    ``working_set_factor`` accounts for the SVD workspace, saved tensors and the
    projection buffer; 1.0 is the raw tensor only.  The estimate is capacity, not
    a measured peak, and is labelled that way.
    """
    raw = logits_tensor_bytes(batch, seq_len, vocab, dtype)
    estimate = int(raw * float(working_set_factor))
    result = {
        "batch": batch,
        "seq_len": seq_len,
        "vocab": vocab,
        "dtype": dtype,
        "logits_bytes": raw,
        "logits_gib": round(raw / 2**30, 3),
        "working_set_gib": round(estimate / 2**30, 3),
        "working_set_factor": float(working_set_factor),
        "kind": "capacity_estimate_not_measured_peak",
    }
    if limit_bytes is not None and estimate > int(limit_bytes):
        raise BaselineError(
            Codes.BUDGET_EXHAUSTED,
            "Logits working set exceeds the configured capacity budget; reduce the candidate batch or split scoring",
            **{k: result[k] for k in ("batch", "seq_len", "vocab", "working_set_gib")},
            limit_gib=round(int(limit_bytes) / 2**30, 3),
        )
    return result
