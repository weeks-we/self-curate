"""Warmup LoRA training for LESS.

Upstream LESS warms up on 5% of the pool with LoRA and saves optimizer state at
several checkpoints; features are then read from those checkpoints.  This module
does the same with the project's tokenizer/renderer and records the parameter
order so the collector can bind Adam moments by name.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..errors import BaselineError, Codes
from ..common import digest
from ..offline import apply as apply_offline


def default_lora_targets():
    # Upstream LESS: q/k/v/o projections, rank 128, alpha 512.
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def run_warmup(
    *,
    pool,
    records,
    model_path,
    output,
    tokenizer,
    epochs=4,
    learning_rate=5e-6,
    fraction=0.05,
    checkpoints=4,
    lora_r=128,
    lora_alpha=512,
    lora_dropout=0.05,
    target_modules=None,
    max_length=8192,
    micro_batch_size=1,
    gradient_accumulation_steps=8,
    seed=42,
    device="cuda",
    ledger=None,
):
    """Train the warmup adapter and write resumable LoRA checkpoints.

    The output layout is::

        output/checkpoint-<step>/{adapter files, optimizer-state.json,
                                  lora-parameter-names.json, optimizer.pt}
    """
    apply_offline()
    try:
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup needs torch/transformers/peft") from exc
    from ...training.ordinary import encode_example
    from ..gpu import load_model
    from ..common import write_json

    if not 0 < float(fraction) <= 1:
        raise BaselineError(Codes.INVALID_CONFIG, "fraction must be in (0,1]", value=fraction)
    if checkpoints < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "checkpoints must be >= 1")
    pool_ids = sorted(pool.ids)
    keep = max(1, int(round(len(pool_ids) * float(fraction))))
    import random

    selected = list(pool_ids)
    random.Random(seed).shuffle(selected)
    selected = sorted(selected[:keep])

    encoded = []
    for sample_id in selected:
        value = encode_example(records[sample_id], tokenizer, max_length)
        encoded.append(
            {
                **value,
                "length": len(value["input_ids"]),
                "supervised_tokens": sum(1 for label in value["labels"] if label != -100),
            }
        )
    if not encoded:
        raise BaselineError(Codes.INSUFFICIENT_POOL if hasattr(Codes, "INSUFFICIENT_POOL") else Codes.INVALID_POOL, "No warmup rows")

    model, target_device = load_model(model_path, dtype="bfloat16", device=device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=list(target_modules or default_lora_targets()),
        bias="none",
    )
    model = get_peft_model(model, config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.train()
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise BaselineError(Codes.INVALID_CONFIG, "LoRA attached no trainable parameters; check target modules")
    layout = [
        {"name": name, "numel": int(parameter.numel()), "shape": list(parameter.shape)}
        for name, parameter in trainable
    ]

    class Collator:
        def __call__(self, batch):
            size = max(len(value["input_ids"]) for value in batch)
            return {
                key: torch.tensor(
                    [value[key] + [(-100 if key == "labels" else tokenizer.pad_token_id if key == "input_ids" else 0)] * (size - len(value[key])) for value in batch],
                    dtype=torch.long,
                )
                for key in ("input_ids", "attention_mask", "labels")
            }

    # Epoch boundaries come from Trainer's real dataloader/update schedule.
    # Dividing an estimated step count can save in the middle of an epoch.
    if int(checkpoints) != int(epochs) or int(epochs) != epochs:
        raise BaselineError(Codes.INVALID_CONFIG, "Warmup requires one checkpoint per complete epoch")
    learning_rate_trace = []
    saved_steps = []

    class SaveAt(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            optimizer = kwargs.get("optimizer")
            if optimizer is None or not optimizer.param_groups:
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Actual warmup optimizer LR is unavailable")
            # This is the LR used by the upcoming optimizer update, before
            # scheduler.step(). Do not substitute the initial configured LR.
            learning_rate_trace.append((int(state.global_step) + 1,
                                        float(optimizer.param_groups[0]["lr"])))
            return control

    save_callback = SaveAt()

    class SaveAtSteps(Trainer):
        def _save_checkpoint(self, model, trial, *args, **kwargs):
            import inspect

            parent = super()._save_checkpoint
            parameters = list(inspect.signature(parent).parameters.values())
            if any(p.kind == p.VAR_POSITIONAL for p in parameters):
                parent(model, trial, *args, **kwargs)
            else:
                positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
                extra_allowed = max(0, len(positional) - 2)
                allowed_kwargs = {k: v for k, v in kwargs.items() if k in {p.name for p in parameters}}
                parent(model, trial, *args[:extra_allowed], **allowed_kwargs)
            step = int(self.state.global_step)
            saved_steps.append(step)
            folder = Path(self.args.output_dir) / f"checkpoint-{step}"
            self._write_moments(folder)

        def _write_moments(self, folder):
            optimizer = self.optimizer
            names = [name for name, _ in trainable]
            ordered = [parameter for _, parameter in trainable]
            state = {}
            for name, parameter in zip(names, ordered):
                entry = optimizer.state.get(parameter)
                if entry is None:
                    index = next(
                        (position for group in optimizer.param_groups for position, candidate in enumerate(group["params"]) if candidate is parameter),
                        None,
                    )
                    entry = optimizer.state.get(index) if index is not None else None
                if not entry or "exp_avg" not in entry:
                    raise BaselineError(
                        Codes.BLOCKED_RESOURCE,
                        "Adam moments are absent at the save step; cannot write optimizer state",
                        parameter=name,
                    )
                state[name] = {
                    "exp_avg": entry["exp_avg"].detach().float().cpu().tolist(),
                    "exp_avg_sq": entry["exp_avg_sq"].detach().float().cpu().tolist(),
                }
            write_json(folder / "optimizer-state.json", {"state": state, "layout": layout})
            write_json(folder / "lora-parameter-names.json", {"names": names, "layout": layout})

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise BaselineError(Codes.INTEGRITY, "Warmup output is nonempty; preserve it and choose a fresh directory", path=str(output))
    output.mkdir(parents=True, exist_ok=True)
    arguments = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=float(epochs),
        learning_rate=float(learning_rate),
        per_device_train_batch_size=int(micro_batch_size),
        gradient_accumulation_steps=int(gradient_accumulation_steps),
        bf16=True,
        max_grad_norm=1.0,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=None,
        gradient_checkpointing=True,
        report_to="none",
        seed=int(seed),
        data_seed=int(seed),
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = SaveAtSteps(model=model, args=arguments, train_dataset=encoded, data_collator=Collator(), callbacks=[save_callback] if save_callback else None)
    trainer.train()
    final = int(trainer.state.global_step)
    folder = output / f"checkpoint-{final}"
    if not (folder / "optimizer-state.json").exists():
        trainer._write_moments(folder)
    checkpoint_steps = sorted(set(saved_steps))
    if len(checkpoint_steps) != int(checkpoints) or checkpoint_steps[-1] != final:
        raise BaselineError(Codes.INTEGRITY, "Warmup must save every complete epoch", steps=checkpoint_steps)
    trace = sorted(learning_rate_trace)
    if not trace:
        raise BaselineError(Codes.INTEGRITY, "Actual optimizer LR trace is missing")
    rates, previous_step = [], 0
    for step in checkpoint_steps:
        values = [rate for trace_step, rate in trace if previous_step < trace_step <= step]
        if not values:
            raise BaselineError(Codes.INTEGRITY, "Warmup checkpoint has no actual LR observations", step=step)
        rates.append(sum(values) / len(values))
        previous_step = step
    checkpoint_names = [f"checkpoint-{step}" for step in checkpoint_steps]
    metadata = {
        "schema": "baseline-less-warmup-v1",
        "fraction": float(fraction),
        "rows": len(encoded),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "lora": {"r": int(lora_r), "alpha": int(lora_alpha), "targets": list(target_modules or default_lora_targets())},
        "checkpoints": checkpoint_names,
        "checkpoint_names": checkpoint_names,
        "checkpoint_steps": checkpoint_steps,
        "average_learning_rates": rates,
        "weight_rule": "epoch_average_lr",
        "global_step": final,
        "final_checkpoint": f"checkpoint-{final}",
        "learning_rate_trace": [{"step": step, "lr": rate} for step, rate in trace],
        "learning_rate_average_basis": "mean of optimizer param-group learning rates over the interval ending at each checkpoint",
        "synthetic": False,
        "pool_fingerprint": pool.fingerprint(),
        "selected_ids": selected,
        "selected_ids_hash": digest(selected),
        "model_path": str(Path(model_path).resolve()),
        "max_length": int(max_length),
        "seed": int(seed),
        "save_rule": "one_native_checkpoint_per_epoch",
    }
    from .collector import checkpoint_digest
    metadata["checkpoint_hashes"] = {name: checkpoint_digest(output / name) for name in checkpoint_names}
    write_json(output / "warmup-complete.json", metadata)
    return {"checkpoints": checkpoint_steps, "checkpoint_names": checkpoint_names,
            "average_learning_rates": rates, "rows": len(encoded), "layout": layout,
            "metadata": metadata}


def read_warmup_metadata(path):
    """Read the producer-written checkpoint list and epoch-average LRs."""
    root = Path(path)
    metadata_path = root / "warmup-complete.json"
    if not metadata_path.is_file():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup metadata is missing; run the packaged warmup", path=str(metadata_path))
    import json

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    names = metadata.get("checkpoint_names") or metadata.get("checkpoints")
    steps = metadata.get("checkpoint_steps")
    rates = metadata.get("average_learning_rates")
    if not isinstance(names, list) or not names:
        raise BaselineError(Codes.INTEGRITY, "Warmup metadata has no checkpoint list")
    if not isinstance(steps, list) or len(steps) != len(names):
        raise BaselineError(Codes.INTEGRITY, "Warmup metadata checkpoint steps differ from names")
    if not isinstance(rates, list) or len(rates) != len(names):
        raise BaselineError(Codes.INTEGRITY, "Warmup metadata lacks one epoch-average LR per checkpoint")
    import math
    if len(set(names)) != len(names) or steps != sorted(set(steps)):
        raise BaselineError(Codes.INTEGRITY, "Warmup checkpoint list is duplicated or unordered")
    if any(not math.isfinite(float(rate)) or float(rate) < 0 for rate in rates) or not any(float(rate) > 0 for rate in rates):
        raise BaselineError(Codes.INTEGRITY, "Invalid observed warmup learning rates")
    for name, step in zip(names, steps):
        if name != f"checkpoint-{int(step)}":
            raise BaselineError(Codes.INTEGRITY, "Invalid warmup checkpoint name", name=name)
        folder = root / name
        if not folder.is_dir():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup checkpoint is missing", path=str(folder))
        if int(name.split("-")[-1]) != int(step):
            raise BaselineError(Codes.INTEGRITY, "Warmup checkpoint name/step differ", name=name, step=step)
    hashes = metadata.get("checkpoint_hashes")
    if hashes is not None:
        from .collector import checkpoint_digest
        if set(hashes) != set(names):
            raise BaselineError(Codes.INTEGRITY, "Warmup checkpoint hash set differs")
        for name in names:
            if checkpoint_digest(root / name) != hashes[name]:
                raise BaselineError(Codes.INTEGRITY, "Warmup checkpoint content changed", checkpoint=name)
    return metadata
