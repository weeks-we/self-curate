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

    total_steps = max(1, (len(encoded) * int(epochs) + micro_batch_size * gradient_accumulation_steps - 1) // (micro_batch_size * gradient_accumulation_steps))
    fractions = [index / checkpoints for index in range(1, checkpoints + 1)]
    save_steps = sorted({max(1, int(round(total_steps * value))) for value in fractions})

    class SaveAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if int(state.global_step) in save_steps:
                control.should_save = True
            return control

    save_callback = SaveAt()

    class SaveAtSteps(Trainer):
        def _save_checkpoint(self, model, trial, metrics=None):
            super()._save_checkpoint(model, trial, metrics)
            step = int(self.state.global_step)
            if step not in save_steps:
                return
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
    if (output / "warmup-complete.json").exists():
        raise BaselineError(Codes.INTEGRITY, "Warmup output already exists", path=str(output))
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
        save_strategy="steps",
        save_steps=save_steps[0] if save_steps else 1000000,
        save_total_limit=checkpoints + 1,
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
    write_json(
        output / "warmup-complete.json",
        {
            "schema": "baseline-less-warmup-v1",
            "fraction": float(fraction),
            "rows": len(encoded),
            "epochs": int(epochs),
            "learning_rate": float(learning_rate),
            "lora": {"r": int(lora_r), "alpha": int(lora_alpha), "targets": list(target_modules or default_lora_targets())},
            "checkpoints": [f"checkpoint-{step}" for step in save_steps],
            "global_step": final,
            "synthetic": False,
        },
    )
    return {"checkpoints": save_steps, "rows": len(encoded), "layout": layout}
