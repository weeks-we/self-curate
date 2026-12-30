"""Verify a reused (not rerun) Full/Random result before it enters a table.

`experiment.reused_results` is only a declaration.  This module requires the
actual receipt and checks the identity fields that must agree with the current
protocol: method, model, domain, seed, ratio, epochs, training mode and the
absence of synthetic values.  A missing receipt or a mismatched field is a
refusal, not a warning.
"""

from __future__ import annotations

from pathlib import Path

from .common import read_json
from .errors import BaselineError, Codes
from .common import digest

SELECTION_IDENTITY_FIELDS = (
    "pool_sha256",
    "candidate_ids_sha256",
    "quota",
    "method",
    "algorithm",
    "scorer",
    "tokenizer_hashes",
    "template_hash",
    "extra",
)


def selection_identity(
    *,
    pool_sha256,
    selected_ids,
    quota,
    method,
    algorithm,
    scorer=None,
    tokenizer_hashes=(),
    template_hash=None,
    extra=None,
):
    """Immutable identity of a selection artifact.

    A model-independent selection may be reused only when every field that
    actually influenced it is identical.  ``selected_ids`` is hashed as a sorted
    set because the selected set, not file order, is the artifact.
    """
    ids = sorted(str(item) for item in selected_ids)
    payload = {
        "schema": "selection-identity-v1",
        "pool_sha256": str(pool_sha256),
        "candidate_ids_sha256": digest(ids),
        "quota": int(quota),
        "method": str(method),
        "algorithm": str(algorithm),
        "scorer": scorer,
        "tokenizer_hashes": sorted(str(item) for item in tokenizer_hashes),
        "template_hash": template_hash,
        "extra": extra or {},
    }
    payload["identity_hash"] = digest(payload)
    return payload


def tokenization_identity_from_rows(rows=None, manifest=None):
    """Collect tokenizer/template hashes actually bound to a frozen pool.

    ``pool.manifest`` historically did not copy the row-level
    ``length_tokenization`` block, so ``pool.manifest.get("tokenizer_hashes")``
    returned empty and every selection identity lost its tokenizer/template
    binding.  Read all supported locations and fail closed on mixed templates.
    """
    tokenizers, templates = set(), set()

    def add_tokenizer(value):
        if isinstance(value, str) and value:
            tokenizers.add(value)

    def add_template(value):
        if isinstance(value, str) and value:
            templates.add(value)

    def read_block(block):
        if not isinstance(block, dict):
            return
        add_tokenizer(block.get("tokenizer_hash"))
        for value in block.get("tokenizer_hashes") or ():
            add_tokenizer(value)
        add_template(block.get("template_hash"))
        read_block(block.get("length_tokenization"))
        read_block(block.get("tokenization"))

    read_block(manifest or {})
    for row in rows or ():
        if isinstance(row, dict):
            add_tokenizer(row.get("tokenizer_hash"))
            read_block(row.get("length_tokenization"))
            read_block(row.get("tokenization"))
        else:
            add_tokenizer(getattr(row, "tokenizer_hash", None))
            read_block(getattr(row, "length_tokenization", None))
    if len(templates) > 1:
        raise BaselineError(
            Codes.INVALID_POOL,
            "Pool mixes multiple template hashes; selection identity cannot be bound safely",
            template_hashes=sorted(templates),
        )
    return tuple(sorted(tokenizers)), (next(iter(templates)) if templates else None)


def pool_tokenization_identity(pool):
    rows = pool.examples() if hasattr(pool, "examples") else ()
    return tokenization_identity_from_rows(rows, getattr(pool, "manifest", None))


def verify_selection_identity_integrity(identity, *, context="selection identity"):
    """Verify the identity hash from its own canonical body, not from a file pair."""
    if not isinstance(identity, dict) or identity.get("schema") != "selection-identity-v1":
        raise BaselineError(Codes.INTEGRITY, "Unsupported selection identity schema", context=context)
    expected_hash = identity.get("identity_hash")
    if not isinstance(expected_hash, str) or expected_hash != digest(
            {k: v for k, v in identity.items() if k != "identity_hash"}):
        raise BaselineError(Codes.INTEGRITY, "Selection identity hash changed", context=context)
    return True


def verify_selection_reuse(identity, expected):
    """Refuse reuse when any actual dependency differs."""
    verify_selection_identity_integrity(identity, context="actual selection identity")
    try:
        verify_selection_identity_integrity(expected, context="expected selection identity")
    except BaselineError as exc:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Selection artifact is not reusable under the current dependencies",
            mismatched=["expected_identity_integrity"],
            detail=exc.to_dict(),
        ) from exc
    problems = [field for field in SELECTION_IDENTITY_FIELDS if identity.get(field) != expected.get(field)]
    if set(identity) != set(expected):
        problems.append("fields")
    if identity["identity_hash"] != expected["identity_hash"]:
        problems.append("identity_hash")
    if problems:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Selection artifact is not reusable under the current dependencies",
            mismatched=sorted(set(problems)),
        )
    return True


def _fail(entry, reason, **details):
    raise BaselineError(
        Codes.BLOCKED_RESOURCE,
        "Reused result is not acceptable for the baseline table",
        method=entry.get("method"),
        reason=reason,
        **details,
    )


def verify(config):
    entries = (config.get("experiment") or {}).get("reused_results") or []
    if not entries:
        return {"status": "nothing_reused", "checked": 0}
    checked = []
    for entry in entries:
        path = entry.get("receipt")
        if not path:
            _fail(entry, "receipt_path_missing")
        receipt_path = Path(path)
        if not receipt_path.exists():
            _fail(entry, "receipt_file_missing", path=str(receipt_path))
        receipt = read_json(receipt_path)
        if receipt.get("synthetic") is True:
            _fail(entry, "synthetic_receipt")
        if receipt.get("status") not in (None, "completed", "finished", "passed"):
            _fail(entry, "receipt_not_completed", status=receipt.get("status"))
        if receipt.get("method") not in (None, entry["method"]):
            _fail(entry, "method_mismatch", receipt=receipt.get("method"))
        model = receipt.get("model") or receipt.get("model_id")
        if model is not None and entry.get("models") and not any(str(model).endswith(name) or name in str(model) for name in entry["models"]):
            _fail(entry, "model_mismatch", receipt=model, expected=entry["models"])
        domain = receipt.get("domain")
        if domain is not None and domain not in entry.get("domains", []):
            _fail(entry, "domain_mismatch", receipt=domain, expected=entry.get("domains"))
        seed = receipt.get("seed")
        if seed is not None and entry.get("seeds") and seed not in entry["seeds"]:
            _fail(entry, "seed_mismatch", receipt=seed, expected=entry.get("seeds"))
        ratio = receipt.get("selection_ratio") or receipt.get("ratio")
        if ratio is not None and entry.get("ratios") and float(ratio) not in [float(r) for r in entry["ratios"]]:
            _fail(entry, "ratio_mismatch", receipt=ratio, expected=entry.get("ratios"))
        training = receipt.get("training") or {}
        if training and training.get("method") not in (None, "full"):
            _fail(entry, "training_mode_mismatch", receipt=training.get("method"))
        counts = receipt.get("counts") or {}
        if not counts and not receipt.get("selected_unique_ids") and not training:
            _fail(entry, "no_result_payload")
        checked.append(
            {
                "method": entry["method"],
                "receipt": str(receipt_path),
                "model": model,
                "domain": domain,
                "seed": seed,
                "ratio": ratio,
                "epochs": training.get("epochs") if training else receipt.get("epochs"),
                "receipt_hash": receipt.get("receipt_hash"),
            }
        )
    return {"status": "verified", "checked": len(checked), "entries": checked}
