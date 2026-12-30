"""Target-model training consumption gates for one shared GIP+SC selection artifact.

Two layers are kept distinct to avoid recursion:

* base selection-artifact verification lives in ``selection_artifact``;
* this module verifies the frozen control binding, target model/tokenizer,
  template supervision, data order/content and target fingerprint; the plan
  anchor/final gate is applied in ``training_gate``.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common import canonical_json, digest, read_json, sha256_file
from ..errors import BaselineError, Codes
from ..selection_artifact import (load_selection_artifact,
                                  verify_selection_job_fields)
from .binding import (binding_from_identity, resolve_trusted_binding,
                      strict_synthetic, verify_binding)
from .inputs import canonical_pool_identity

TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
    "chat_template.json", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model",
)
ANCHOR_SCHEMA = "gip-sc-training-anchor-v1"
VERIFICATION_SCHEMA = "gip-sc-target-model-verification-v2"


def _load_tokenizer(tokenizer=None, tokenizer_path=None):
    if tokenizer is not None:
        return tokenizer
    if not tokenizer_path:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Per-model GIP+SC training gate needs target tokenizer path or object")
    path = Path(tokenizer_path)
    if not path.exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Target tokenizer path is missing",
                            path=str(path))
    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target tokenizer validation needs transformers") from exc
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def _tokenizer_fingerprint(tokenizer, *, tokenizer_path=None, max_length=None,
                          supervision_policy="last_assistant_only_v1"):
    """Real tokenizer content/template/special-token/supervision fingerprint."""
    from ...preparation.ordinary_tokenization import renderer
    from ...training.supervision import POLICIES, training_config
    if supervision_policy not in POLICIES:
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported supervision policy",
                            supervision_policy=supervision_policy)
    try:
        rid = renderer(tokenizer).identity
        template_identity = {
            "template_id": getattr(rid, "template_id", None),
            "template_hash": getattr(rid, "template_hash", None),
            "tokenizer_hash": getattr(rid, "tokenizer_hash", None),
        }
    except Exception as exc:
        raise BaselineError(Codes.INVALID_CONFIG,
                            "Target tokenizer cannot be rendered by the ordinary template",
                            reason=str(exc)) from exc
    backend = getattr(tokenizer, "backend_tokenizer", None)
    backend_text = backend.to_str() if backend is not None and callable(getattr(backend, "to_str", None)) else None
    if backend_text is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target tokenizer is not a real fast tokenizer with serialized content")
    file_hashes = {}
    root = Path(tokenizer_path) if tokenizer_path else None
    if root is not None and root.is_dir():
        for name in TOKENIZER_FILES:
            path = root / name
            if path.is_file():
                file_hashes[name] = sha256_file(path)
    if not file_hashes:
        # Object-only tokenizer: bind the serialized backend content and template.
        file_hashes["<backend>"] = digest(backend_text)
    special = {
        "special_tokens_map": getattr(tokenizer, "special_tokens_map", None),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "unk_token": getattr(tokenizer, "unk_token", None),
        "sep_token": getattr(tokenizer, "sep_token", None),
        "cls_token": getattr(tokenizer, "cls_token", None),
        "mask_token": getattr(tokenizer, "mask_token", None),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "unk_token_id": getattr(tokenizer, "unk_token_id", None),
        "sep_token_id": getattr(tokenizer, "sep_token_id", None),
        "cls_token_id": getattr(tokenizer, "cls_token_id", None),
        "mask_token_id": getattr(tokenizer, "mask_token_id", None),
        "additional_special_tokens": list(getattr(tokenizer, "additional_special_tokens", ()) or ()),
        "additional_special_tokens_ids": list(getattr(tokenizer, "additional_special_tokens_ids", ()) or ()),
    }
    raw_template = getattr(tokenizer, "chat_template", None)
    template_sha = digest(raw_template)
    content_sha = digest({
        "backend_tokenizer": digest(backend_text),
        "tokenizer_files": file_hashes,
        "tokenizer_class": tokenizer.__class__.__name__,
    })
    special_sha = digest(special)
    supervision_meta = training_config({"supervision_policy": supervision_policy})
    supervision_fingerprint = digest({
        "schema": "gip-sc-supervision-fingerprint-v1",
        "policy": supervision_policy,
        "policy_version": supervision_meta.get("supervision_policy_version"),
        "last_assistant_only": supervision_policy == "last_assistant_only_v1",
        "max_length": int(max_length) if max_length is not None else None,
        "ordinary_supervision_policy": "assistant-payload-and-template-eos-v2",
    })
    tokenizer_sha256 = digest({
        "schema": "gip-sc-target-tokenizer-fingerprint-v1",
        "tokenizer_content_sha256": content_sha,
        "template_sha256": template_sha,
        "renderer_template_identity": template_identity,
        "special_tokens_sha256": special_sha,
        "supervision_fingerprint": supervision_fingerprint,
    })
    return {
        "tokenizer_sha256": tokenizer_sha256,
        "tokenizer_content_sha256": content_sha,
        "template_sha256": template_sha,
        "raw_template_sha256": template_sha,
        "renderer_identity": template_identity,
        "special_tokens_sha256": special_sha,
        "supervision_fingerprint": supervision_fingerprint,
        "supervision_policy": supervision_policy,
        "supervision_policy_version": supervision_meta.get("supervision_policy_version"),
        "supervision_constants_fingerprint": digest({
            "ordinary": "assistant-payload-and-template-eos-v2",
            "last_assistant": "last_assistant_only_v1",
        }),
        "tokenizer_files": file_hashes,
        "max_length": int(max_length) if max_length is not None else None,
    }


def _model_asset_identity(job, target_model, *, model_path=None, formal=False):
    path_value = model_path or job.get("model_path") or job.get("model_asset_path")
    model_hash = (job.get("model_hash")
                  or (job.get("target_model_asset") or {}).get("model_hash"))
    if formal and not (path_value or model_hash):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Formal target training job must bind a target model asset path or hash",
                            target_model=target_model)
    result = {"model_path": None, "config_sha256": None,
              "checkpoint_fingerprint": None, "model_hash": model_hash}
    if path_value:
        path = Path(path_value)
        if not path.exists():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Target job model asset path is missing",
                                target_model=target_model, path=str(path))
        result["model_path"] = str(path.resolve())
        if path.is_dir():
            config = path / "config.json"
            if not config.is_file():
                raise BaselineError(Codes.BLOCKED_RESOURCE,
                                    "Target model directory lacks config.json",
                                    target_model=target_model, path=str(path))
            result["config_sha256"] = sha256_file(config)
            if formal:
                from ...training.artifacts import checkpoint_fingerprint
                try:
                    result["checkpoint_fingerprint"] = checkpoint_fingerprint(path)[0]
                except Exception as exc:
                    raise BaselineError(Codes.INTEGRITY,
                                        "Target job model assets cannot be fingerprinted",
                                        target_model=target_model, reason=str(exc)) from exc
        elif path.is_file():
            result["config_sha256"] = sha256_file(path)
    if not result["model_path"] and not result["checkpoint_fingerprint"] and not result["model_hash"]:
        if formal:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Target job lacks a bound model asset identity",
                                target_model=target_model)
        result["nonformal_unbound"] = True
    return result


def normalize_training_contract(job, *, max_length=None, supervision_policy=None):
    """Bind explicit max_length/policy and reject conflicting trainer config."""
    from ...training.supervision import SUPERVISION_POLICY, training_config
    raw = job.get("training") if isinstance(job, dict) else None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Training job training block must be an object")
    normalized_in = dict(raw)
    if supervision_policy is not None:
        if (normalized_in.get("supervision_policy") is not None
                and normalized_in.get("supervision_policy") != supervision_policy):
            raise BaselineError(Codes.STALE_CACHE,
                                "Requested supervision policy conflicts with training config",
                                requested=supervision_policy,
                                configured=normalized_in.get("supervision_policy"))
        normalized_in["supervision_policy"] = supervision_policy
    elif normalized_in.get("supervision_policy") is None:
        normalized_in["supervision_policy"] = SUPERVISION_POLICY
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "max_length must be a positive integer",
                                value=repr(max_length))
        if (normalized_in.get("max_length") is not None
                and normalized_in.get("max_length") != max_length):
            raise BaselineError(Codes.STALE_CACHE,
                                "Requested max_length conflicts with training config",
                                requested=max_length,
                                configured=normalized_in.get("max_length"))
        normalized_in["max_length"] = max_length
    elif normalized_in.get("max_length") is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC training gate requires an explicit max_length from training config or request")
    else:
        value = normalized_in.get("max_length")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "training.max_length must be a positive integer",
                                value=repr(value))
    try:
        normalized = training_config(normalized_in)
    except ValueError as exc:
        raise BaselineError(Codes.INVALID_CONFIG, str(exc)) from exc
    if job.get("pool_max_length") is not None and int(job["pool_max_length"]) != int(normalized["max_length"]):
        raise BaselineError(Codes.STALE_CACHE,
                            "Training max_length differs from pool_max_length",
                            training=normalized["max_length"],
                            pool=job.get("pool_max_length"))
    return normalized


def _verify_receipt_relation(receipt, binding, loaded, *, formal=False):
    from ..contracts import verify_receipt
    verify_receipt(receipt)
    if receipt.get("method") != "gip_sc" or receipt.get("status") != "completed":
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Frozen selection receipt is not a completed GIP+SC result",
                            method=receipt.get("method"), status=receipt.get("status"))
    receipt_binding = receipt.get("selection_binding")
    if receipt_binding is None:
        receipt_binding = (receipt.get("artifacts") or {}).get("selection_binding")
    if receipt_binding is None:
        receipt_binding = ((receipt.get("artifacts") or {}).get("gip_sc") or {}).get("selection_binding")
    if not isinstance(receipt_binding, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Frozen selection receipt lacks its GIP+SC binding")
    verify_binding(receipt_binding, formal=formal)
    if receipt_binding.get("binding_hash") != binding.get("binding_hash"):
        raise BaselineError(Codes.INTEGRITY,
                            "Trusted receipt binding differs from the expected binding")
    if receipt_binding.get("identity_hash") != loaded["identity"].get("identity_hash"):
        raise BaselineError(Codes.INTEGRITY,
                            "Trusted receipt binding differs from artifact identity hash")
    if list(receipt.get("ids") or []) != list(loaded.get("ids") or []):
        raise BaselineError(Codes.INTEGRITY,
                            "Trusted receipt IDs differ from artifact ordered IDs")
    if int(receipt.get("quota", -1)) != int(binding.get("quota")):
        raise BaselineError(Codes.INTEGRITY, "Trusted receipt quota differs from binding")
    synthetic = strict_synthetic(receipt.get("synthetic"), field="receipt.synthetic")
    if synthetic != binding.get("synthetic"):
        raise BaselineError(Codes.INTEGRITY,
                            "Trusted receipt synthetic marker conflicts with binding")
    metadata = loaded.get("metadata") or {}
    if metadata.get("receipt_hash") != receipt.get("receipt_hash"):
        raise BaselineError(Codes.INTEGRITY,
                            "Selection artifact metadata does not bind the trusted receipt hash",
                            metadata=metadata.get("receipt_hash"),
                            receipt=receipt.get("receipt_hash"))
    gip = (receipt.get("artifacts") or {}).get("gip_sc") or {}
    for field in ("algorithm", "lambda", "k", "ordered_ids_sha256", "selected_set_sha256",
                  "vector_identity_hash", "vector_manifest_hash"):
        if gip.get(field) != binding.get(field):
            raise BaselineError(Codes.INTEGRITY,
                                "Trusted receipt GIP+SC fields differ from binding",
                                field=field)
    return receipt


def _verify_outer_complete(selection_dir, receipt, binding, loaded):
    complete_path = Path(selection_dir) / "complete.json"
    if not complete_path.is_file():
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC selection output lacks complete.json",
                            path=str(selection_dir))
    complete = read_json(complete_path)
    if complete.get("schema") != "baseline-complete-v1" or complete.get("method") != "gip_sc":
        raise BaselineError(Codes.INTEGRITY, "GIP+SC outer complete marker is invalid")
    body = {k: v for k, v in complete.items() if k != "complete_hash"}
    if complete.get("complete_hash") != digest(body):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC outer complete hash changed")
    if complete.get("receipt_hash") != receipt.get("receipt_hash"):
        raise BaselineError(Codes.INTEGRITY, "Outer complete receipt hash differs")
    synthetic = strict_synthetic(complete.get("synthetic"), field="complete.synthetic")
    if synthetic != binding.get("synthetic"):
        raise BaselineError(Codes.INTEGRITY, "Outer complete synthetic marker conflicts")
    selection = complete.get("selection") or {}
    if selection.get("identity_hash") != binding.get("identity_hash"):
        raise BaselineError(Codes.INTEGRITY, "Outer complete selection identity differs")
    if selection.get("ordered_ids_sha256") != digest(loaded["ids"]):
        raise BaselineError(Codes.INTEGRITY, "Outer complete ordered IDs hash differs")
    if selection.get("synthetic") != synthetic:
        raise BaselineError(Codes.INTEGRITY, "Outer complete selection synthetic differs")
    files = complete.get("file_sha256") or {}
    for name, expected_sha in files.items():
        path = Path(selection_dir) / name
        if not path.is_file() or sha256_file(path) != expected_sha:
            raise BaselineError(Codes.INTEGRITY, "Published GIP+SC selection file changed",
                                file=name)
    return complete


def _normalized_messages(example):
    if getattr(example, "messages", None):
        return [{"role": role, "content": content} for role, content in example.messages]
    return [{"role": "user", "content": example.prompt},
            {"role": "assistant", "content": example.answer}]


def _verify_selected_data_file(job, *, ids, pool, require_exists=False):
    raw_path = job.get("data")
    data_sha = job.get("data_sha256")
    placeholder = raw_path in (None, "", "unused", "unused-before-consume")
    if placeholder:
        if require_exists:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC training job has no materialized training data file")
        if data_sha not in (None, ""):
            raise BaselineError(Codes.INTEGRITY,
                                "Training job has data_sha256 without a materialized data file")
        return None
    path = Path(raw_path)
    if not path.is_file():
        if require_exists or data_sha not in (None, ""):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "GIP+SC training data file is missing", path=str(path))
        return None
    actual_sha = sha256_file(path)
    if not isinstance(data_sha, str) or data_sha != actual_sha:
        raise BaselineError(Codes.STALE_CACHE,
                            "GIP+SC training data changed after the job was verified",
                            expected=data_sha, actual=actual_sha, path=str(path))
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except Exception as exc:
        raise BaselineError(Codes.INTEGRITY, "GIP+SC training data is not valid JSONL",
                            path=str(path), reason=str(exc)) from exc
    if len(rows) != len(ids):
        raise BaselineError(Codes.INTEGRITY, "GIP+SC training data row count differs from K",
                            rows=len(rows), k=len(ids))
    actual_ids = [row.get("id") for row in rows if isinstance(row, dict)]
    if len(actual_ids) != len(ids) or actual_ids != list(ids):
        raise BaselineError(Codes.INTEGRITY,
                            "GIP+SC training data row IDs/order differ from frozen selection",
                            expected=list(ids), actual=actual_ids)
    for row, sample_id in zip(rows, ids):
        example = pool.example(sample_id)
        expected_messages = _normalized_messages(example)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != len(expected_messages):
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training data messages differ from target pool",
                                sample_id=sample_id)
        for left, right in zip(messages, expected_messages):
            if (not isinstance(left, dict) or left.get("role") != right["role"]
                    or left.get("content") != right["content"]):
                raise BaselineError(Codes.INTEGRITY,
                                    "GIP+SC training data message content differs from target pool",
                                    sample_id=sample_id)
        if row.get("content_hash") is not None and row.get("content_hash") != example.content_hash:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training data content_hash differs from target pool",
                                sample_id=sample_id)
        if row.get("domain") is not None and str(row.get("domain")) != str(example.domain):
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC training data domain differs from target pool",
                                sample_id=sample_id)
    return {"path": str(path.resolve()), "sha256": actual_sha}


def build_training_anchor(*, job, verification, binding, normalized_training,
                          synthetic, formal, receipt_hash=None,
                          plan_context=None):
    ids = list(job.get("ids") or [])
    data_path = job.get("data")
    resolved_data = None
    if isinstance(data_path, str) and data_path not in ("", "unused", "unused-before-consume"):
        p = Path(data_path)
        if p.exists():
            resolved_data = str(p.resolve())
        elif job.get("data_sha256") in (None, ""):
            resolved_data = data_path
    def _resolved(value):
        if value in (None, ""):
            return None
        path = Path(value)
        return str(path.resolve()) if path.exists() else str(value)
    body = {
        "schema": ANCHOR_SCHEMA,
        "job_id": job.get("job_id"),
        "method": "gip_sc",
        "model": str(job.get("model")),
        "target_model": str(job.get("target_model")),
        "domain": str(job.get("domain")),
        "ids": ids,
        "count": len(ids),
        "ordered_ids_sha256": digest(ids),
        "selection_binding_hash": binding["binding_hash"],
        "selection_identity_hash": binding["identity_hash"],
        "vector_identity_hash": binding["vector_identity_hash"],
        "vector_manifest_hash": binding["vector_manifest_hash"],
        "canonical_pool_identity": binding["canonical_pool_identity"],
        "algorithm": binding["algorithm"],
        "lambda": binding["lambda"],
        "k": binding["k"],
        "profile": binding["profile"],
        "selection_synthetic": binding["synthetic"],
        "synthetic": bool(synthetic),
        "formal": bool(formal),
        "data_path": resolved_data,
        "data_sha256": job.get("data_sha256"),
        "model_path": _resolved(job.get("model_path")),
        "tokenizer_path": _resolved(job.get("tokenizer_path")),
        "target_pool_path": _resolved(job.get("target_pool_path")),
        "training": normalized_training,
        "training_digest": digest(normalized_training),
        "tokenizer_sha256": verification["tokenizer_sha256"],
        "tokenizer_content_sha256": verification["tokenizer_content_sha256"],
        "template_sha256": verification["template_sha256"],
        "special_tokens_sha256": verification["special_tokens_sha256"],
        "supervision_fingerprint": verification["supervision_fingerprint"],
        "model_asset": verification["model_asset"],
        "verification_hash": verification["verification_hash"],
        "receipt_hash": receipt_hash,
        "plan_context": plan_context,
    }
    body["anchor_hash"] = digest(body)
    return body


def verify_target_training_job(base_job, *, artifact_path, pool, target_model,
                                target_tokenizer=None, tokenizer_path=None,
                                max_length=None, require_tokenized=True,
                                expected_identity=None, expected_binding=None,
                                trusted_receipt=None, trusted_plan=None,
                                formal=False, supervision_policy=None,
                                profile=None, plan_context=None,
                                model_path=None, target_pool_path=None,
                                require_data=False):
    """Verify and materialize one target-model GIP+SC training job.

    Expected selection identity/binding must come from a control-side frozen
    receipt/plan/binding; the artifact is never its own authority.  Training
    max_length and supervision policy are taken from the trainer contract and
    must agree with any explicit preflight values.
    """
    if not isinstance(base_job, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Target training base job must be an object")
    job_model = base_job.get("model")
    if job_model is not None and str(job_model) != str(target_model):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Target training base job belongs to another model",
                            expected=target_model, actual=job_model)
    for key in ("target_model", "expected_model"):
        if base_job.get(key) is not None and str(base_job[key]) != str(target_model):
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Target training job model differs from requested target",
                                field=key, expected=target_model, actual=base_job[key])
    if base_job.get("method") not in (None, "gip_sc"):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC target job base declares another method",
                            method=base_job.get("method"))
    baseline = base_job.get("baseline")
    if isinstance(baseline, dict) and baseline.get("method") not in (None, "gip_sc"):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "GIP+SC target job baseline declares another method",
                            method=baseline.get("method"))

    normalized_training = normalize_training_contract(
        base_job, max_length=max_length, supervision_policy=supervision_policy)
    effective_policy = normalized_training["supervision_policy"]
    effective_max_length = int(normalized_training["max_length"])

    binding, trusted_identity = resolve_trusted_binding(
        expected_identity=expected_identity, expected_binding=expected_binding,
        trusted_receipt=trusted_receipt, trusted_plan=trusted_plan,
        base_job=base_job, formal=formal,
    )
    synthetic = strict_synthetic(binding.get("synthetic"), field="binding.synthetic")
    if formal and synthetic:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Synthetic GIP+SC selection binding is forbidden in formal consumption")
    if base_job.get("synthetic") is not None:
        base_synthetic = strict_synthetic(base_job.get("synthetic"), field="job.synthetic")
        if base_synthetic != synthetic:
            raise BaselineError(Codes.INTEGRITY,
                                "Training base job synthetic marker conflicts with selection binding",
                                job=base_synthetic, selection=synthetic)
    if "formal" in base_job and base_job.get("formal") is not None and bool(base_job.get("formal")) != bool(formal):
        raise BaselineError(Codes.INTEGRITY,
                            "Training base job formal marker conflicts with gate mode",
                            job=base_job.get("formal"), gate=bool(formal))

    loaded = load_selection_artifact(artifact_path)
    if loaded["identity"].get("method") != "gip_sc":
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Target gate only accepts GIP+SC selection artifacts",
                            method=loaded["identity"].get("method"))
    verify_binding(binding, loaded=loaded, pool=pool, formal=formal)
    metadata = loaded.get("metadata") or {}
    if "synthetic" not in metadata:
        raise BaselineError(Codes.INTEGRITY,
                            "GIP+SC selection artifact lacks an explicit synthetic marker")
    metadata_synthetic = strict_synthetic(metadata.get("synthetic"),
                                          field="selection artifact metadata.synthetic")
    if metadata_synthetic != synthetic:
        raise BaselineError(Codes.INTEGRITY,
                            "Selection artifact synthetic marker conflicts with frozen binding",
                            artifact=metadata_synthetic, binding=synthetic)
    receipt = None
    receipt_hash = None
    receipt_path = None
    if trusted_receipt is not None:
        if isinstance(trusted_receipt, (str, Path)):
            receipt_path = str(Path(trusted_receipt).resolve())
            receipt = read_json(trusted_receipt)
        else:
            receipt = trusted_receipt
        if not isinstance(receipt, dict):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Trusted receipt must be an object")
        _verify_receipt_relation(receipt, binding, loaded, formal=formal)
        receipt_hash = receipt.get("receipt_hash")
        outer = _verify_outer_complete(Path(artifact_path).resolve().parent, receipt, binding, loaded)
        if outer.get("synthetic") != synthetic:
            raise BaselineError(Codes.INTEGRITY, "Outer complete synthetic differs")
    if canonical_pool_identity(pool) != binding.get("canonical_pool_identity"):
        raise BaselineError(Codes.STALE_CACHE, "Selection artifact canonical pool differs from target pool")
    if str(pool.domain) != binding.get("domain"):
        raise BaselineError(Codes.STALE_CACHE, "Selection artifact domain differs from target pool")
    ids = list(loaded["ids"])
    if ids != list(binding.get("selection_identity", {}).get("selected_ids", ids)):
        # binding itself pins ordered ids hash; verify_binding already checked both
        pass
    missing = [sample_id for sample_id in ids if sample_id not in pool]
    if missing:
        raise BaselineError(Codes.INTEGRITY,
                            "Selected ID missing from target pool", sample_id=missing[0])
    if not loaded["identity"].get("scorer") or loaded["identity"]["scorer"].get("method") != "gip_sc":
        raise BaselineError(Codes.INTEGRITY, "GIP+SC artifact scorer/method identity changed")

    used_model_path = model_path if model_path is not None else (
        base_job.get("model_path") or base_job.get("model_asset_path"))
    used_tokenizer_path = tokenizer_path if tokenizer_path is not None else (
        base_job.get("tokenizer_path") or base_job.get("tokenizer"))
    tokenizer = _load_tokenizer(target_tokenizer, used_tokenizer_path)
    tokenizer_meta = _tokenizer_fingerprint(
        tokenizer, tokenizer_path=used_tokenizer_path, max_length=effective_max_length,
        supervision_policy=effective_policy,
    )
    model_asset = _model_asset_identity(base_job, target_model,
                                        model_path=used_model_path, formal=formal)

    from ...training.ordinary import encode_example
    from ...training.supervision import validate_encoded_example
    supervised = 0
    details = []
    outside = 0
    assistant_eos_labeled = 0
    for sample_id in ids:
        example = pool.example(sample_id)
        messages = _normalized_messages(example)
        if not messages or messages[-1].get("role") != "assistant":
            raise BaselineError(Codes.INVALID_POOL,
                                "Selected row does not end in an assistant answer",
                                target_model=target_model, sample_id=sample_id)
        try:
            encoded = encode_example(
                {"messages": messages}, tokenizer, int(effective_max_length),
                last_assistant_only=(effective_policy == "last_assistant_only_v1"))
            expected = validate_encoded_example(
                encoded, tokenizer=tokenizer, messages=messages,
                max_length=int(effective_max_length), supervision_policy=effective_policy,
                allow_padding=False)
        except Exception as exc:
            raise BaselineError(
                Codes.INVALID_POOL if require_tokenized else Codes.INVALID_SCORE,
                "Selected row is not trainable for target model/tokenizer",
                target_model=target_model, sample_id=sample_id,
                max_length=int(effective_max_length), supervision_policy=effective_policy,
                reason=str(exc),
            ) from exc
        labels = list(encoded["labels"])
        count = sum(1 for value in labels if value != -100)
        if count < 1 or expected["payload_supervised_tokens"] < 1:
            raise BaselineError(Codes.INVALID_POOL,
                                "Selected row has no supervised payload tokens",
                                target_model=target_model, sample_id=sample_id)
        eos_id = expected["eos_token_id"]
        end_index = expected["end_index"]
        if labels[end_index] != eos_id:
            raise BaselineError(Codes.INVALID_POOL,
                                "Selected row lacks supervised final assistant trailing EOS",
                                target_model=target_model, sample_id=sample_id)
        if any(labels[i] == eos_id for i in range(len(labels)) if i != end_index):
            raise BaselineError(Codes.INVALID_POOL,
                                "Selected row supervises an EOS token outside the final assistant end",
                                target_model=target_model, sample_id=sample_id)
        supervised += count
        outside += sum(1 for value in labels if value == -100)
        assistant_eos_labeled += 1
        details.append({
            "sample_id": sample_id, "tokens": len(encoded["input_ids"]),
            "supervised_tokens": count,
            "payload_supervised_tokens": expected["payload_supervised_tokens"],
            "masked_tokens": sum(1 for value in labels if value == -100),
            "eos_token_id": eos_id,
            "eos_index": end_index,
            "eos_supervised": True,
            "final_assistant_span": expected["final_assistant_span"],
            "supervision_policy": effective_policy,
            "message_count": len(messages),
            "roles": [m["role"] for m in messages],
            "input_ids_sha256": digest(encoded["input_ids"]),
            "labels_sha256": digest(labels),
        })
    if assistant_eos_labeled != len(ids) or len(details) != len(ids):
        raise BaselineError(Codes.INVALID_POOL,
                            "Encoded target rows lack supervised assistant trailing EOS",
                            target_model=target_model,
                            rows=len(details), expected=len(ids))

    job = dict(base_job)
    job["method"] = "gip_sc"
    job["target_model"] = str(target_model)
    job["model"] = str(target_model)
    job["domain"] = str(pool.domain)
    job["ids"] = list(ids)
    job["count"] = len(ids)
    job["selection_artifact"] = str(Path(artifact_path).resolve())
    job["selection_binding"] = dict(binding)
    if isinstance(trusted_identity, dict):
        job["selection_identity"] = dict(trusted_identity)
    else:
        job["selection_identity"] = dict(loaded["identity"])
    job["synthetic"] = synthetic
    job["formal"] = bool(formal)
    job["training"] = normalized_training
    job["pool_max_length"] = effective_max_length
    job["tokenizer_path"] = _resolved_path(used_tokenizer_path)
    if used_model_path not in (None, ""):
        job["model_path"] = _resolved_path(used_model_path)
    job["target_pool_path"] = _resolved_path(target_pool_path if target_pool_path is not None
                                             else getattr(pool, "root", None))
    if receipt_path is not None:
        job["selection_receipt_path"] = receipt_path
    if receipt_hash is not None:
        job["control_receipt_hash"] = receipt_hash

    data_info = _verify_selected_data_file(job, ids=ids, pool=pool,
                                           require_exists=require_data)
    if data_info is not None:
        job["data"] = data_info["path"]
        job["data_sha256"] = data_info["sha256"]
    elif base_job.get("data") in (None, ""):
        job.pop("data", None)
        job.pop("data_sha256", None)

    verification = {
        "schema": VERIFICATION_SCHEMA,
        "target_model": str(target_model),
        "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "tokenizer_content_sha256": tokenizer_meta["tokenizer_content_sha256"],
        "template_sha256": tokenizer_meta["template_sha256"],
        "special_tokens_sha256": tokenizer_meta["special_tokens_sha256"],
        "supervision_fingerprint": tokenizer_meta["supervision_fingerprint"],
        "supervision_policy": tokenizer_meta["supervision_policy"],
        "supervision_policy_version": tokenizer_meta["supervision_policy_version"],
        "renderer_identity": tokenizer_meta["renderer_identity"],
        "tokenizer_files": tokenizer_meta["tokenizer_files"],
        "max_length": int(effective_max_length),
        "selected_rows": len(ids),
        "selection_identity_hash": binding["identity_hash"],
        "selection_binding_hash": binding["binding_hash"],
        "ordered_ids_sha256": binding["ordered_ids_sha256"],
        "vector_identity_hash": binding["vector_identity_hash"],
        "algorithm": binding["algorithm"],
        "lambda": binding["lambda"],
        "k": binding["k"],
        "canonical_pool_identity": binding["canonical_pool_identity"],
        "domain": binding["domain"],
        "synthetic": synthetic,
        "formal": bool(formal),
        "model_asset": model_asset,
        "total_tokens": sum(row["tokens"] for row in details),
        "supervised_tokens": supervised,
        "masked_tokens": outside,
        "rows": details,
        "training_digest": digest(normalized_training),
    }
    verification["verification_hash"] = digest(verification)

    prior_verification = (base_job.get("target_model_verification")
                          if isinstance(base_job, dict) else None)
    if isinstance(prior_verification, dict) and prior_verification.get("verification_hash"):
        if prior_verification.get("verification_hash") != verification["verification_hash"]:
            raise BaselineError(Codes.STALE_CACHE,
                                "Target job tokenizer/model/supervision verification changed",
                                expected=prior_verification.get("verification_hash"),
                                actual=verification["verification_hash"])
        prior_body = {k: v for k, v in prior_verification.items() if k != "verification_hash"}
        current_body = {k: v for k, v in verification.items() if k != "verification_hash"}
        if prior_body != current_body:
            raise BaselineError(Codes.STALE_CACHE,
                                "Target job verification body changed")
    job["target_model_verification"] = verification
    job["verification_hash"] = verification["verification_hash"]

    anchor = build_training_anchor(
        job=job, verification=verification, binding=binding,
        normalized_training=normalized_training, synthetic=synthetic,
        formal=bool(formal), receipt_hash=receipt_hash, plan_context=plan_context)
    prior_anchor = base_job.get("gip_training_anchor")
    if isinstance(prior_anchor, dict):
        if prior_anchor.get("anchor_hash") != anchor.get("anchor_hash") or prior_anchor != anchor:
            raise BaselineError(Codes.STALE_CACHE,
                                "GIP+SC training anchor differs from independently recomputed values")
    job["gip_training_anchor"] = anchor
    return job


def _resolved_path(value):
    if value in (None, ""):
        return None
    path = Path(value)
    return str(path.resolve()) if path.exists() else str(value)
