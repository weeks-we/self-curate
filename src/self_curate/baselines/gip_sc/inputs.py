"""Fixed, target-model-independent text adaptation for GIP+SC vectors."""
from __future__ import annotations
import re
from ..common import digest, sha256_text

INPUT_SCHEMES = ("paper_v1", "math_question_solution_v1")
SERIALIZATION_VERSION = "gip_sc_fixed_role_text_v1"
ALLOWED_DOMAINS = ("coding", "math", "if")


def _normalized_messages(example):
    if getattr(example, "messages", None):
        return list(example.messages)
    return [("user", example.prompt), ("assistant", example.answer)]


def serialize_example(example, *, input_view="paper_v1"):
    """Return fixed text plus explicit adaptation metadata.

    The serialization is deliberately target-model independent: it never
    applies a student chat template, never reads final benchmarks or target
    skill labels, and uses each canonical message exactly once.
    """
    if input_view not in INPUT_SCHEMES:
        from ..errors import BaselineError, Codes
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown GIP+SC input view", input_view=input_view)
    messages = _normalized_messages(example)
    if len(messages) < 2 or messages[-1][0] != "assistant" or messages[-2][0] != "user":
        from ..errors import BaselineError, Codes
        raise BaselineError(Codes.INVALID_POOL, "GIP+SC expects user/assistant turns ending in final assistant answer",
                            sample_id=example.sample_id)
    history = messages[:-2]
    instruction = messages[-2][1]
    response = messages[-1][1]
    domain = str(example.domain)
    if domain not in ALLOWED_DOMAINS:
        from ..errors import BaselineError, Codes
        raise BaselineError(Codes.INVALID_POOL, "GIP+SC unsupported domain", domain=domain, sample_id=example.sample_id)
    parts = []
    if history:
        # Preserve complete allowed history roles exactly once.  This is the
        # context block for both IF and Coding; no flattening/re-concatenation.
        parts.append("history:")
        for role, content in history:
            parts.append(f"{role}: {content}")
    if domain == "if":
        # Alpaca instruction/context/response semantics.  Canonical source
        # context, when present at all, is already part of the canonical
        # user/instruction message or allowed history; it is not appended twice.
        parts.append("instruction:")
        parts.append(instruction)
        parts.append("response:")
        parts.append(response)
        adaptation = {
            "domain": domain, "paper_mapping": "alpaca_instruction_context_response",
            "instruction_source": "final_user_message",
            "context_source": "allowed_history_messages_only",
            "response_source": "final_assistant_message",
            "answer_included": True,
        }
    elif domain == "coding":
        # Project adaptation: canonical user message contains the problem and
        # starter-code context; final assistant message is the reference solution.
        parts.append("instruction_and_context:")
        parts.append(instruction)
        parts.append("reference_solution:")
        parts.append(response)
        adaptation = {
            "domain": domain, "paper_mapping": "project_coding_question_context_reference_solution",
            "instruction_source": "canonical_user_prompt_with_starter_context",
            "context_source": "canonical_prompt_metadata_starter_code",
            "response_source": "final_assistant_reference_solution",
            "answer_included": True,
        }
    else:  # math
        # Default follows the paper wording: question as instruction.  The
        # answer is an explicit engineering choice excluded from the encoder.
        parts.append("instruction:")
        parts.append(instruction)
        include_answer = input_view == "math_question_solution_v1"
        if include_answer:
            parts.append("reference_solution:")
            parts.append(response)
        adaptation = {
            "domain": domain, "paper_mapping": "gsm8k_question_as_instruction",
            "instruction_source": "canonical_question_prompt",
            "context_source": "none_after_canonical_adapter",
            "response_source": "excluded_from_encoder_default" if not include_answer else "final_assistant_solution",
            "answer_included": bool(include_answer),
            "paper_unspecified_choice": "answer_excluded_by_default_for_paper_v1; explicit independent scheme includes it",
        }
    text = "\n".join(parts)
    if not text.strip():
        from ..errors import BaselineError, Codes
        raise BaselineError(Codes.INVALID_POOL, "GIP+SC serialized empty text", sample_id=example.sample_id)
    meta = {
        "schema": "gip-sc-input-v1", "serialization_version": SERIALIZATION_VERSION,
        "input_view": input_view, "domain": domain,
        "sample_id": example.sample_id, "content_hash": example.content_hash,
        "message_count": len(messages),
        "message_roles": [role for role, _ in messages],
        "input_sha256": sha256_text(text),
        "adaptation": adaptation,
    }
    return text, meta


def serialize_pool(pool, *, input_view="paper_v1"):
    rows = []
    for example in sorted(pool.examples(), key=lambda item: item.sample_id):
        text, meta = serialize_example(example, input_view=input_view)
        rows.append({"sample_id": example.sample_id, "text": text, "meta": meta})
    return rows


def canonical_pool_identity(pool):
    """Target-tokenizer-independent canonical content identity for GIP+SC.

    Keeps the source PoolView fingerprint separately, but does not let a
    target tokenizer render decide whether a frozen canonical pool is shared.
    """
    rows = []
    for example in sorted(pool.examples(), key=lambda item: item.sample_id):
        rows.append({
            "sample_id": example.sample_id,
            "content_hash": example.content_hash,
            "messages": [[role, content] for role, content in _normalized_messages(example)],
            "domain": str(example.domain),
        })
    return digest({
        "schema": "gip-sc-canonical-pool-v1", "domain": str(pool.domain),
        "rows": rows,
    })


def _redact_preview(text):
    cleaned = re.sub(r"(?i)(https?://\S+|\S+@\S+)", "[redacted]", text)
    cleaned = re.sub(r"\b\d{4,}\b", "[digits]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:160] + ("..." if len(cleaned) > 160 else "")


def input_identity(pool, *, input_view="paper_v1"):
    rows = []
    previews = []
    for example in sorted(pool.examples(), key=lambda item: item.sample_id):
        text, meta = serialize_example(example, input_view=input_view)
        rows.append({"sample_id": example.sample_id, "input_sha256": meta["input_sha256"],
                     "content_hash": example.content_hash, "meta": meta})
        if len(previews) < 3:
            previews.append({"sample_id": example.sample_id,
                             "input_sha256": meta["input_sha256"],
                             "text_preview": _redact_preview(text)})
    return {
        "schema": "gip-sc-input-identity-v1",
        "serialization_version": SERIALIZATION_VERSION,
        "input_view": input_view,
        "domain": str(pool.domain),
        "canonical_pool_identity": canonical_pool_identity(pool),
        "source_pool_fingerprint": pool.fingerprint(),
        "source_pool_sha256": pool.manifest.get("pool_sha256"),
        "ordered_ids": [row["sample_id"] for row in rows],
        "rows": rows,
        "input_identity_hash": digest(rows),
        "ordered_ids_hash": digest([row["sample_id"] for row in rows]),
        "content_hashes_hash": digest([row["content_hash"] for row in rows]),
        "input_hashes_hash": digest([row["input_sha256"] for row in rows]),
        "deidentified_samples": previews,
    }
