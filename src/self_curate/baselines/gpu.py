"""Torch runtime helpers for baseline feature collection.

All model loading is local-only.  A missing library, GPU or checkpoint is a
refusal, never a silent CPU fallback: the cluster run must be reproducible.
"""

from __future__ import annotations

from pathlib import Path

from .errors import BaselineError, Codes
from .offline import apply as apply_offline


def torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - cluster only
        raise BaselineError(Codes.BLOCKED_RESOURCE, "torch is required for GPU feature collection") from exc
    return torch


def device_of(spec="auto"):
    tor = torch()
    if spec == "auto":
        if not tor.cuda.is_available():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "No CUDA device; baseline feature collection needs a GPU")
        return tor.device("cuda")
    device = tor.device(spec)
    if device.type == "cuda" and not tor.cuda.is_available():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Requested CUDA device is not available", device=spec)
    return device


def dtype_of(name):
    tor = torch()
    table = {"bf16": tor.bfloat16, "bfloat16": tor.bfloat16, "fp16": tor.float16, "float16": tor.float16, "fp32": tor.float32}
    if name not in table:
        raise BaselineError(Codes.INVALID_CONFIG, "Unknown dtype", value=name)
    return table[name]


def require_gpu_count(minimum=1):
    tor = torch()
    count = tor.cuda.device_count() if tor.cuda.is_available() else 0
    if count < minimum:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Not enough GPUs", visible=count, required=minimum)
    return count


def load_tokenizer(model_path, *, revision=None):
    apply_offline()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise BaselineError(Codes.BLOCKED_RESOURCE, "transformers is required") from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, revision=revision)
    except Exception as exc:  # noqa: BLE001
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Tokenizer is not available locally; prepare assets on the workstation",
            path=str(model_path),
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_path, *, loader=None, dtype="bfloat16", device="auto", revision=None):
    apply_offline()
    try:
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    except ImportError as exc:  # pragma: no cover
        raise BaselineError(Codes.BLOCKED_RESOURCE, "transformers is required") from exc
    target = device_of(device)
    cls = AutoModelForImageTextToText if loader == "AutoModelForImageTextToText" else AutoModelForCausalLM
    try:
        model = cls.from_pretrained(
            str(model_path), local_files_only=True, revision=revision, torch_dtype=dtype_of(dtype)
        )
    except Exception as exc:  # noqa: BLE001
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Model is not available locally; prepare assets on the workstation",
            path=str(model_path),
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    model.to(target)
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, target


def encode_record(record, tokenizer, max_length):
    """Use the exact training renderer; never a second template."""
    from ..training.ordinary import encode_example

    return encode_example(record, tokenizer, max_length)


def tensorize(batch, device):
    tor = torch()
    output = {}
    for key, value in batch.items():
        tensor = tor.tensor(value, dtype=tor.long, device=device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        output[key] = tensor
    return output


def answer_mask(labels):
    tor = torch()
    labels = labels if hasattr(labels, "shape") else tor.tensor(labels)
    return (labels[..., 1:] != -100)


def shard_ids(ids, rank, world_size):
    if world_size < 1 or not (0 <= rank < world_size):
        raise BaselineError(Codes.INVALID_CONFIG, "Invalid rank/world_size", rank=rank, world_size=world_size)
    return [sample_id for index, sample_id in enumerate(ids) if index % world_size == rank]


def write_shard(path, rows):
    from .common import write_jsonl

    write_jsonl(path, rows)
    return path


def model_identity(model_path, loader, dtype, revision):
    from .common import digest

    return digest({"path": str(Path(model_path).resolve()), "loader": loader, "dtype": dtype, "revision": revision})
