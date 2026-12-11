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
