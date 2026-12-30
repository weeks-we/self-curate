"""Target-model bound answer-length assets for the Length baseline.

A shared pool usually carries one ``answer_tokens`` column.  That column is not
evidence of which tokenizer/template produced it.  This module defines a
content-addressed, per-model length asset and refuses any Length selection
unless the lengths were produced for the exact target model key, base model,
revision, family, tokenizer files, chat template, pool bytes and sample rows.

No character-count or other-model fallback exists.  Missing or mismatched
assets block only the corresponding target-model Length job.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .common import digest, sha256_file
from .errors import BaselineError, Codes

ASSET_SCHEMA = "length-asset-v1"
BINDING_SCHEMA = "length-binding-v1"
IDENTITY_FIELDS = (
    "schema", "model", "model_id", "revision", "family", "field",
    "tokenizer_files", "tokenizer_files_hash", "tokenizer_hash",
    "template_hash", "pool_sha256", "pool_ids_sha256", "pool_content_hash",
    "rows_sha256", "synthetic",
)
_ROW_FIELDS = ("sample_id", "content_hash", "row_sha256", "answer_tokens")
_ASSET_FIELDS = (
    "schema", "model", "model_id", "revision", "family", "field",
    "tokenizer_files", "tokenizer_files_hash", "tokenizer_hash",
    "template_hash", "pool_sha256", "pool_ids_sha256", "pool_content_hash",
    "rows_sha256", "rows", "synthetic", "producer", "notes",
)


def _hex64(value):
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def tokenizer_files_hashes(tokenizer_path):
    """Hash every regular tokenizer file under an explicit directory/file."""
    path = Path(tokenizer_path)
    if path.is_file():
        return {"file": sha256_file(path)}
    if not path.is_dir():
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target tokenizer path is missing for Length",
                            path=str(path))
    files = {}
    for item in sorted(path.rglob("*")):
        if item.is_file() and not item.is_symlink():
            files[item.relative_to(path).as_posix()] = sha256_file(item)
    if not files:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target tokenizer directory is empty for Length",
                            path=str(path))
    return files


def tokenizer_files_hash(files):
    if (not isinstance(files, dict) or not files
            or any(not isinstance(name, str) or not name for name in files)
            or any(not _hex64(value) for value in files.values())):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length tokenizer file hashes are incomplete or invalid")
    return digest(sorted(files.items()))


def _pool_identity(pool):
    rows = list(pool.examples())
    ids = [example.sample_id for example in rows]
    content = {example.sample_id: example.row_sha256 for example in rows}
    return {
        "pool_sha256": pool.manifest.get("pool_sha256"),
        "pool_ids_sha256": digest(ids),
        "pool_content_hash": digest(content),
        "ids": ids,
    }


def _row_hash_fields(example):
    return {
        "sample_id": example.sample_id,
        "content_hash": example.content_hash,
        "row_sha256": example.row_sha256,
    }


def _validate_target_meta(target_model_key, target_meta):
    if not isinstance(target_model_key, str) or not target_model_key:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length requires an explicit target model key")
    if not isinstance(target_meta, dict):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length target model metadata must be an object",
                            model=target_model_key)
    model_id = target_meta.get("hf") or target_meta.get("model_id")
    revision = target_meta.get("revision")
    family = target_meta.get("family")
    if not isinstance(model_id, str) or not model_id or not isinstance(revision, str) or not revision:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length target model requires explicit model_id and revision",
                            model=target_model_key)
    if not isinstance(family, str) or not family:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length target model requires an explicit family",
                            model=target_model_key)
    return model_id, revision, family


def build_length_asset(
    pool,
    *,
    target_model_key,
    target_meta,
    tokenizer_files,
    tokenizer_hash,
    template_hash,
    token_counts=None,
    tokenize_answer=None,
    synthetic=False,
    producer=None,
    notes=None,
):
    """Create a complete length asset from explicit target-tokenizer counts.

    Exactly one of ``token_counts`` (mapping ID -> int) or ``tokenize_answer``
    callable is accepted.  The callable receives the pool ``Example`` and must
    return the supervised answer token count from the target tokenizer and
    template for that exact sample.  Absent counts are an error, never zero or
    character length.
    """
    if type(synthetic) is not bool:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length asset synthetic marker must be boolean")
    if (token_counts is None) == (tokenize_answer is None):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length asset needs exactly one count source")
    model_id, revision, family = _validate_target_meta(target_model_key, target_meta)
    if not _hex64(tokenizer_hash):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length tokenizer hash must be 64-hex",
                            model=target_model_key)
    if not _hex64(template_hash):
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length template hash must be 64-hex",
                            model=target_model_key)
    files = dict(tokenizer_files or {})
    files_hash = tokenizer_files_hash(files)
    identity = _pool_identity(pool)
    rows = []
    for example in pool.examples():
        if token_counts is not None:
            if example.sample_id not in token_counts:
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "Length token counts are missing a pool sample",
                                    sample_id=example.sample_id,
                                    model=target_model_key)
            value = token_counts[example.sample_id]
        else:
            value = tokenize_answer(example)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_SCORE,
                                "Target-tokenizer answer length must be a positive integer",
                                sample_id=example.sample_id, value=repr(value),
                                model=target_model_key)
        rows.append({**_row_hash_fields(example), "answer_tokens": int(value)})
    rows_sha = digest(rows)
    asset = {
        "schema": ASSET_SCHEMA,
        "model": target_model_key,
        "model_id": model_id,
        "revision": revision,
        "family": family,
        "field": "answer_tokens",
        "tokenizer_files": files,
        "tokenizer_files_hash": files_hash,
        "tokenizer_hash": tokenizer_hash,
        "template_hash": template_hash,
        "pool_sha256": identity["pool_sha256"],
        "pool_ids_sha256": identity["pool_ids_sha256"],
        "pool_content_hash": identity["pool_content_hash"],
        "rows_sha256": rows_sha,
        "rows": rows,
        "synthetic": synthetic,
        "producer": deepcopy(producer) if isinstance(producer, dict) else {
            "kind": "explicit_target_tokenizer_counts",
            "tokenizer_file_count": len(files),
        },
        "notes": notes,
    }
    return asset


def build_length_asset_from_tokenizer(
    pool,
    tokenizer,
    *,
    target_model_key,
    target_meta,
    tokenizer_path,
    synthetic=False,
    notes=None,
):
    """Build a real length asset from a loaded Hugging Face fast tokenizer.

    Counts use the project's exact supervision alignment after the common
    non-thinking renderer.  This helper does not download models and never
    replaces a failed tokenizer call with character counts.
    """
    if tokenizer is None or not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length asset builder requires a native tokenizer",
                            model=target_model_key)
    if getattr(tokenizer, "is_offline", False) or not tokenizer_path:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length asset builder requires explicit local tokenizer files",
                            model=target_model_key)
    from self_curate.preparation import ordinary_tokenization
    from self_curate.training.ordinary import encode_example
    tokenizer_identity = ordinary_tokenization.renderer(tokenizer).identity
    tokenizer_hash = getattr(tokenizer_identity, "tokenizer_hash", None)
    template_hash = getattr(tokenizer_identity, "template_hash", None)
    if not tokenizer_hash or not template_hash:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Tokenizer renderer identity is incomplete",
                            model=target_model_key)
    if getattr(tokenizer, "is_fast", False) is not True:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length asset builder needs a real fast tokenizer with offsets",
                            model=target_model_key)
    files = tokenizer_files_hashes(tokenizer_path)

    def count(example):
        record = {
            "messages": [{"role": role, "content": content}
                         for role, content in example.messages],
        }
        encoded = encode_example(record, tokenizer, 2 ** 63 - 1)
        value = sum(1 for label in encoded["labels"] if label != -100)
        if value < 1:
            raise BaselineError(Codes.INVALID_SCORE,
                                "Target tokenizer produced no supervised answer tokens",
                                sample_id=example.sample_id)
        return value

    return build_length_asset(
        pool, target_model_key=target_model_key, target_meta=target_meta,
        tokenizer_files=files, tokenizer_hash=tokenizer_hash,
        template_hash=template_hash, tokenize_answer=count,
        synthetic=synthetic, notes=notes,
        producer={
            "kind": "hf_tokenizer_encode_example_last_assistant_alignment",
            "tokenizer_path_hashed_files": len(files),
            "tokenizer_identity": (tokenizer_identity.to_dict()
                                   if hasattr(tokenizer_identity, "to_dict")
                                   else tokenizer_identity),
        },
    )


def validate_length_asset(asset, pool, *, target_model_key, target_meta,
                          allow_synthetic=False):
    """Validate every identity component and return rows-by-id plus binding."""
    if not isinstance(asset, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Length asset must be an object")
    unknown = sorted(set(asset) - set(_ASSET_FIELDS))
    if unknown:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length asset has unknown fields", fields=unknown)
    if asset.get("schema") != ASSET_SCHEMA:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Unsupported Length asset schema", actual=asset.get("schema"))
    model_id, revision, family = _validate_target_meta(target_model_key, target_meta)
    for field, expected in (("model", target_model_key), ("model_id", model_id),
                            ("revision", revision), ("family", family),
                            ("field", "answer_tokens")):
        if asset.get(field) != expected:
            raise BaselineError(
                Codes.STALE_CACHE,
                "Length asset belongs to another target model/tokenizer contract",
                field=field, expected=expected, actual=asset.get(field),
                target_model=target_model_key,
            )
    synthetic = asset.get("synthetic")
    if type(synthetic) is not bool:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length asset synthetic marker must be explicit boolean")
    if synthetic and not allow_synthetic:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic Length asset cannot be used for a formal target model",
                            model=target_model_key)
    files = asset.get("tokenizer_files")
    files_hash = tokenizer_files_hash(files)
    if asset.get("tokenizer_files_hash") != files_hash:
        raise BaselineError(Codes.INTEGRITY,
                            "Length tokenizer files hash differs from asset rows",
                            model=target_model_key)
    for field in ("tokenizer_hash", "template_hash"):
        if not _hex64(asset.get(field)):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length asset lacks a 64-hex " + field,
                                model=target_model_key)
    identity = _pool_identity(pool)
    if asset.get("pool_sha256") != identity["pool_sha256"]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length asset pool sha256 differs from frozen pool",
                            expected=identity["pool_sha256"],
                            actual=asset.get("pool_sha256"))
    if asset.get("pool_ids_sha256") != identity["pool_ids_sha256"]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length asset pool ID order differs from frozen pool",
                            model=target_model_key)
    if asset.get("pool_content_hash") != identity["pool_content_hash"]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length asset sample content identities differ from frozen pool",
                            model=target_model_key)
    rows = asset.get("rows")
    if not isinstance(rows, list) or len(rows) != len(pool.examples()):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length asset row count differs from frozen pool",
                            model=target_model_key,
                            actual=len(rows) if isinstance(rows, list) else None)
    rows_by_id = {}
    normalized_rows = []
    for example, row in zip(pool.examples(), rows):
        if not isinstance(row, dict) or set(row) != set(_ROW_FIELDS):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Length asset row fields are invalid",
                                sample_id=getattr(example, "sample_id", None))
        expected = _row_hash_fields(example)
        for field, value in expected.items():
            if row.get(field) != value:
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Length asset row identity differs from frozen sample",
                    field=field, expected=value, actual=row.get(field),
                    sample_id=example.sample_id, model=target_model_key,
                )
        value = row.get("answer_tokens")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_SCORE,
                                "Length asset has an invalid answer_tokens value",
                                sample_id=example.sample_id, value=repr(value))
        normalized_rows.append(dict(row))
        rows_by_id[example.sample_id] = int(value)
    if asset.get("rows_sha256") != digest(normalized_rows):
        raise BaselineError(Codes.INTEGRITY,
                            "Length asset rows hash changed",
                            model=target_model_key)
    binding = {
        "schema": BINDING_SCHEMA,
        "model": target_model_key,
        "model_id": model_id,
        "revision": revision,
        "family": family,
        "field": "answer_tokens",
        "tokenizer_files": deepcopy(files),
        "tokenizer_files_hash": files_hash,
        "tokenizer_hash": asset["tokenizer_hash"],
        "template_hash": asset["template_hash"],
        "pool_sha256": identity["pool_sha256"],
        "pool_ids_sha256": identity["pool_ids_sha256"],
        "pool_content_hash": identity["pool_content_hash"],
        "rows_sha256": asset["rows_sha256"],
        "synthetic": synthetic,
    }
    binding["binding_hash"] = digest(binding)
    return {"rows_by_id": rows_by_id, "binding": binding,
            "asset_sha256": digest(asset)}


def load_length_asset(path, pool, *, target_model_key, target_meta,
                      allow_synthetic=False):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target-model Length asset is missing",
                            path=str(path), model=target_model_key)
    try:
        asset = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BaselineError(Codes.INTEGRITY,
                            "Target-model Length asset is unreadable",
                            path=str(path), error=str(exc)) from exc
    verified = validate_length_asset(
        asset, pool, target_model_key=target_model_key, target_meta=target_meta,
        allow_synthetic=allow_synthetic)
    verified.update({
        "path": str(path.resolve()),
        "file_sha256": sha256_file(path),
        "asset": asset,
    })
    return verified


def write_length_asset(path, asset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise BaselineError(Codes.INTEGRITY,
                            "Length asset output already exists; refuse overwrite",
                            path=str(path))
    path.write_text(json.dumps(asset, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def expected_length_order(rows_by_id, quota):
    """Deterministic Length ranking: answer_tokens descending, then sample_id."""
    ordered = sorted(rows_by_id, key=lambda sample_id: (-int(rows_by_id[sample_id]),
                                                        str(sample_id)))
    return ordered[:int(quota)]


def verify_length_selection_identity(*, identity, binding, receipt, selected_ids,
                                     rows_by_id, quota, allow_synthetic=False):
    """Strictly bind published Length receipt/artifact to target-model lengths."""
    if not isinstance(binding, dict) or binding.get("schema") != BINDING_SCHEMA:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length selection lacks a target-model length binding")
    if binding.get("synthetic") and not allow_synthetic:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic length binding cannot authorize formal training")
    recomputed = dict(binding)
    claimed = recomputed.pop("binding_hash", None)
    if claimed != digest(recomputed):
        raise BaselineError(Codes.INTEGRITY,
                            "Length binding hash changed")
    extra = (identity or {}).get("extra") or {}
    length_extra = extra.get("length") if isinstance(extra, dict) else None
    if not isinstance(length_extra, dict):
        raise BaselineError(Codes.INTEGRITY,
                            "Length selection identity lacks its bound length block")
    if length_extra.get("binding") != binding or \
            length_extra.get("binding_hash") != binding["binding_hash"]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length selection identity differs from current target-model length asset")
    if length_extra.get("ordering") != "answer_tokens_desc_then_id" or \
            length_extra.get("length_field") != "answer_tokens":
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Length selection ordering/field differs from protocol")
    if list((identity or {}).get("tokenizer_hashes") or []) != [binding["tokenizer_hash"]]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length selection tokenizer hash differs from target-model asset")
    if (identity or {}).get("template_hash") != binding["template_hash"]:
        raise BaselineError(Codes.STALE_CACHE,
                            "Length selection template hash differs from target-model asset")
    article_meta = ((receipt or {}).get("artifacts") or {})
    if isinstance(article_meta, dict):
        receipt_binding = article_meta.get("length_identity")
        if receipt_binding is not None and receipt_binding != binding:
            raise BaselineError(Codes.STALE_CACHE,
                                "Length receipt binding differs from artifact identity")
    ids = list(selected_ids)
    if len(ids) != int(quota) or len(set(ids)) != len(ids):
        raise BaselineError(Codes.INFEASIBLE_QUOTA,
                            "Length selection does not fill exact K with unique IDs")
    missing = [sample_id for sample_id in ids if sample_id not in rows_by_id]
    if missing:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Length selected IDs are absent from bound length asset",
                            missing=missing[:5])
    expected = expected_length_order(rows_by_id, quota)
    if ids != expected:
        raise BaselineError(
            Codes.INTEGRITY,
            "Length selected ID order differs from target-model answer_tokens ranking",
            expected_prefix=expected[:5], actual_prefix=ids[:5],
        )
    return {
        "binding": copy_binding(binding),
        "selected_lengths": [int(rows_by_id[sample_id]) for sample_id in ids],
        "selected_answer_tokens": sum(int(rows_by_id[sample_id]) for sample_id in ids),
        "ordered_ids_sha256": digest(ids),
    }


def copy_binding(binding):
    return deepcopy(binding)
