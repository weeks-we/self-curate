"""Ordinary SFT supervision contract; shared M1 payload masks stay unchanged."""

SUPERVISION_POLICY = "assistant-payload-and-template-eos-v2"
LAST_ASSISTANT_POLICY = "last_assistant_only_v1"
POLICIES = (SUPERVISION_POLICY, LAST_ASSISTANT_POLICY)


def training_config(config):
    value = dict(config)
    policy = value.get("supervision_policy", SUPERVISION_POLICY)
    if policy not in POLICIES:
        raise ValueError("Unsupported ordinary SFT supervision policy: " + str(policy))
    value["supervision_policy"] = policy
    value["supervision_policy_version"] = "ordinary-supervision-v1"
    for _ckpt_key in ("checkpoint_interval_updates", "recovery_save_steps"):
        if value.get(_ckpt_key) is not None:
            _v = value[_ckpt_key]
            if isinstance(_v, bool) or not isinstance(_v, int) or _v < 1:
                raise ValueError(_ckpt_key + " must be a positive integer")
    if value.get("epochs") is not None:
        if isinstance(value.get("epochs"), bool) or not isinstance(value.get("epochs"), (int, float)) or value.get("epochs") <= 0:
            raise ValueError("epochs must be positive")
    parameterization = value.get("parameterization", "full")
    if parameterization not in ("full", "lora"):
        raise ValueError("parameterization must be full or lora")
    if parameterization == "lora":
        lora = dict(value.get("lora") or {})
        if (type(lora.get("rank")) is not int or lora["rank"] < 1
                or type(lora.get("alpha")) is not int or lora["alpha"] < 1
                or not lora.get("target_modules")):
            raise ValueError("LoRA needs explicit rank/alpha/target_modules")
        value["lora"] = lora
    return value


def assistant_eos_index(tokenizer, input_ids, rendered, offsets, payload_end):
    """Locate the final assistant's native EOS, never an EOS inside user text.

    Ordinary SFT accepts exactly one user/assistant pair. Refuse unknown framing
    rather than append tokens or guess from the last occurrence of a token ID.
    """
    token = tokenizer.eos_token
    token_id = tokenizer.eos_token_id
    if not isinstance(token, str) or not token or not isinstance(token_id, int):
        raise ValueError("Native tokenizer must declare a single EOS token")
    suffix = rendered[payload_end:]
    if suffix.strip() != token:
        raise ValueError("Unsupported assistant suffix: expected native EOS plus whitespace")
    start = payload_end + len(suffix) - len(suffix.lstrip())
    end = start + len(token)
    positions = [i for i, span in enumerate(offsets) if tuple(span) == (start, end)]
    if len(positions) != 1 or input_ids[positions[0]] != token_id:
        raise ValueError("Native assistant EOS is not one exactly aligned token")
    return positions[0]


def build_expected_example(tokenizer, messages, max_length, supervision_policy):
    """Render the production template and build the exact expected supervision.

    The trailing native EOS is located by the production renderer/offset
    alignment, never by searching labels or input_ids for an EOS token in the
    body.  Labels are the payload masks for the selected policy plus exactly
    that trailing EOS; template framing/newlines after it and padding stay
    unsupervised.
    """
    from self_curate.contracts.parsing import message
    from self_curate.preparation.ordinary_tokenization import renderer

    if supervision_policy not in POLICIES:
        raise ValueError("Unsupported ordinary SFT supervision policy: " + str(supervision_policy))
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Expected a trailing assistant answer")
    if not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
        raise ValueError("Expected a trailing assistant answer")
    final_content = messages[-1].get("content")
    if not isinstance(final_content, str) or not final_content.strip():
        raise ValueError("empty_supervision: final assistant answer is empty")
    if any(not isinstance(m, dict) or not isinstance(m.get("role"), str)
           or not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("Expected text role/content messages")
    parsed = tuple(message(dict(m)) for m in messages)
    encoded, rendered, offsets, payloads = renderer(tokenizer).align(parsed)
    full = list(encoded.input_ids)
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if len(full) > max_length:
            raise ValueError("over_length")
    assistant_indices = [i for i, m in enumerate(parsed) if m.role == "assistant"]
    if not assistant_indices:
        raise ValueError("empty_supervision")
    final_span = encoded.message_spans[assistant_indices[-1]]
    f_start = final_span.start if hasattr(final_span, "start") else final_span[0]
    f_end = final_span.end if hasattr(final_span, "end") else final_span[1]
    if f_end <= f_start:
        raise ValueError("empty_supervision: final assistant answer has no tokens")
    labels = [-100] * len(full)
    if supervision_policy == LAST_ASSISTANT_POLICY:
        supervised_positions = list(range(f_start, f_end))
    else:
        supervised_positions = [i for i, flag in enumerate(encoded.assistant_mask) if flag]
    for i in supervised_positions:
        labels[i] = full[i]
    if not any(labels[i] != -100 for i in range(len(labels))):
        raise ValueError("empty_supervision")
    end_index = assistant_eos_index(tokenizer, full, rendered, offsets, payloads[-1][1])
    eos_id = tokenizer.eos_token_id
    if full[end_index] != eos_id:
        raise ValueError("Native assistant EOS is not the declared EOS token")
    # Only the template's final assistant EOS may be supervised as EOS; a
    # literal EOS token inside the supervised body must not masquerade as tail.
    for i in supervised_positions:
        if i != end_index and full[i] == eos_id:
            raise ValueError("supervised EOS inside assistant body")
    if labels[end_index] != -100:
        raise ValueError("overlapping assistant payload and trailing EOS")
    labels[end_index] = full[end_index]
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": labels,
        "end_index": end_index,
        "eos_token_id": eos_id,
        "supervision_policy": supervision_policy,
        "supervised_tokens": sum(1 for x in labels if x != -100),
        "payload_supervised_tokens": sum(1 for i in supervised_positions
                                         if labels[i] != -100),
        "final_assistant_span": [f_start, f_end],
    }


def validate_encoded_example(encoded, *, tokenizer, messages, max_length,
                             supervision_policy, allow_padding=True):
    """Check actual trainer input_ids/labels against the template contract."""
    expected = build_expected_example(tokenizer, messages, max_length, supervision_policy)
    if not isinstance(encoded, dict):
        raise ValueError("Encoded example must be an object")
    ids = encoded.get("input_ids")
    labels = encoded.get("labels")
    if not isinstance(ids, (list, tuple)) or not isinstance(labels, (list, tuple)):
        raise ValueError("Encoded example lacks input_ids/labels")
    ids = list(ids)
    labels = list(labels)
    if len(ids) != len(labels):
        raise ValueError("Encoded input_ids/labels length differs")
    exp_ids = expected["input_ids"]
    exp_labels = expected["labels"]
    if len(ids) < len(exp_ids):
        raise ValueError("Encoded input_ids truncated before template end")
    if len(ids) > len(exp_ids) and not allow_padding:
        raise ValueError("Encoded example has unexpected trailing tokens")
    if ids[:len(exp_ids)] != exp_ids:
        raise ValueError("Encoded input_ids differ from production template")
    if labels[:len(exp_labels)] != exp_labels:
        raise ValueError("Encoded labels differ from template/policy supervision")
    extra = len(ids) - len(exp_ids)
    if extra:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if not isinstance(pad_id, int) or any(token != pad_id for token in ids[len(exp_ids):]):
            raise ValueError("Trailing padding uses a non-pad token")
        if any(label != -100 for label in labels[len(exp_ids):]):
            raise ValueError("Trailing padding carries supervised labels")
        mask = encoded.get("attention_mask")
        if mask is not None:
            if len(mask) != len(ids) or list(mask[:len(exp_ids)]) != [1] * len(exp_ids) \
                    or any(int(value) != 0 for value in mask[len(exp_ids):]):
                raise ValueError("Padding attention mask differs")
    end = expected["end_index"]
    if labels[end] != expected["eos_token_id"]:
        raise ValueError("Final assistant trailing EOS is not supervised")
    if any(labels[i] == expected["eos_token_id"] for i in range(len(labels)) if i != end):
        raise ValueError("Supervised EOS appears outside final assistant tail")
    return expected
