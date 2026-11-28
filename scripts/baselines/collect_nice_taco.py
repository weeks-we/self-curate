"""NICE development-side feature collection for TACO.

Each warmup checkpoint gets its own Monte-Carlo rollouts, rewards and
teacher-forced policy gradient, matching upstream ``collect_grad_reps.py``
(``policy_codex`` branch) rather than reusing one checkpoint for every weight.
The projected, row-normalised feature is written per checkpoint; selecting among
checkpoints is done later by ``matching_nice`` semantics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from self_curate.baselines import gpu  # noqa: E402
from self_curate.baselines.common import digest, write_json  # noqa: E402
from self_curate.baselines.errors import BaselineError, Codes  # noqa: E402
from self_curate.baselines.less.gradient_store import GradientCache  # noqa: E402
from self_curate.baselines.less.projection import make_projector  # noqa: E402
from self_curate.baselines.nice.collector import collect_target_features  # noqa: E402
from self_curate.experiments.ordinary.taco_grade import check  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--warmup", required=True)
    parser.add_argument("--checkpoints", help="comma-separated checkpoint names; default: every checkpoint under --warmup")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-hash", required=True)
    parser.add_argument("--taco-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mc", type=int, default=20)
    parser.add_argument("--allow-mc-override", action="store_true", help="explicit non-EXP002 override; never use in the formal table")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--policy", default="vanilla")
    parser.add_argument("--do-normalize", action="store_true")
    parser.add_argument("--worst-case-protect", action="store_true", default=True)
    parser.add_argument("--projection-dim", type=int, default=8192)
    parser.add_argument("--projector", choices=("trak", "torch_rademacher", "countsketch"), default="trak")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--candidate-manifest", help="LESS features-manifest.json over the NICE candidate subpool")
    return parser.parse_args()


def checkpoint_list(args):
    root = Path(args.warmup)
    found = sorted(root.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    if not found:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup has no checkpoint; NICE needs the warmup epoch checkpoints", path=args.warmup)
    if not args.checkpoints:
        return found
    wanted = [name.strip() for name in args.checkpoints.split(",") if name.strip()]
    by_name = {path.name: path for path in found}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Requested checkpoint is missing", missing=missing)
    return [by_name[name] for name in wanted]


def generate_tasks(model, tokenizer, tasks, args, device, torch):
    prepared = []
    rewards = []
    for task in tasks:
        prompt = task["prompt"]
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention = torch.ones_like(input_ids)
        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.mc,
                pad_token_id=tokenizer.eos_token_id,
            )
        rollouts = []
        prompt_len = input_ids.shape[1]
        for row in generated:
            answer = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            result = check(task, answer, args.taco_root)
            reward = 1.0 if result.get("correct") else 0.0
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] or [tokenizer.eos_token_id]
            rollouts.append({"ids": answer_ids, "reward": reward})
            rewards.append(reward)
        reference = task["record"]["messages"][1]["content"]
        reference_reward = 1.0 if check(task, reference, args.taco_root).get("correct") else 0.0
        prepared.append(
            {
                "sample_id": task["id"],
                "group": "taco_dev",
                "prompt_ids": prompt_ids,
                "rollouts": rollouts,
                "reference": {"ids": tokenizer(reference, add_special_tokens=False)["input_ids"], "reward": reference_reward},
            }
        )
    return prepared, rewards


def main():
    args = parse_args()
    if args.mc != 20 and not args.allow_mc_override:
        raise SystemExit("EXP002 NICE uses exactly 20 rollouts per task; pass --allow-mc-override only for a named variant")
    import torch
    from peft import PeftModel

    tokenizer = gpu.load_tokenizer(args.model_path)
    base, device = gpu.load_model(args.model_path, dtype="bfloat16", device=args.device)
    checkpoints = checkpoint_list(args)
    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]

    sketch = make_projector(args.projector, args.projection_dim, args.seed, block_size=128, device=device)
    cache = None
    layout_hash = None
    identity = None
    outputs = {}
    diagnostics = {}
    all_prepared = None
    for checkpoint in checkpoints:
        label = checkpoint.name
        model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=True)
        model.eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("lora" in name.lower())
        parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not parameters:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup adapter exposes no LoRA parameters", checkpoint=str(checkpoint))
        current_layout = digest([(name, list(parameter.shape)) for name, parameter in parameters])
        if layout_hash is not None and current_layout != layout_hash:
            raise BaselineError(Codes.INTEGRITY, "Warmup checkpoints disagree on the parameter layout", checkpoint=label)
        layout_hash = current_layout

        prepared, rewards = generate_tasks(model, tokenizer, tasks, args, device, torch)
        if not any(rewards):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Every sampled reward is zero; increase MC or fix the checker before calling this a NICE run",
                checkpoint=label,
                mc=args.mc,
                tasks=len(tasks),
            )
        if identity is None:
            identity = {
                "method": "nice",
                "pool_fingerprint": digest({"tasks": [task["question_hash"] for task in tasks]}),
                "model_hash": args.model_hash,
                "tokenizer_hash": getattr(tokenizer, "name_or_path", "local"),
                "template_hash": "training_renderer",
                "max_length": args.max_new_tokens + max(len(task["prompt_ids"]) for task in prepared),
                "mask": "generated_answer_only",
                "reduction": "token_sum",
                "gradient_type": "policy_reward",
                "adam": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "optimizer_state": "absent"},
                "parameter_layout_hash": layout_hash,
                "projection": sketch.identity(),
                "projection_dtype": "float32",
                "feature_dtype": "float32",
                "normalization": "row_l2",
                "reward": "taco_dev_binary",
                "mc": args.mc,
                "policy": args.policy,
                "do_normalize": args.do_normalize,
            }
            cache = GradientCache(args.out, identity)
        result = collect_target_features(
            tasks=prepared,
            checkpoints=[label],
            model_for=lambda _: model,
            parameters_for=lambda _: parameters,
            sketch=sketch,
            cache=cache,
            device=device,
            policy=args.policy,
            do_normalize=args.do_normalize,
            worst_case_protect=args.worst_case_protect,
        )
        outputs[label] = result[label]
        diagnostics[label] = {
            "tasks": len(prepared),
            "mc": args.mc,
            "reward_mean": sum(rewards) / len(rewards),
            "nonzero": sum(1 for reward in rewards if reward > 0),
        }
        all_prepared = prepared
        del model
        if hasattr(base, "zero_grad"):
            base.zero_grad()

    write_json(
        Path(args.out) / "nice-features.json",
        {
            "schema": "baseline-nice-features-v1",
            "checkpoints": [path.name for path in checkpoints],
            "checkpoint_setting": "upstream CKPTS list; weights are applied by matching",
            "tasks": len(all_prepared or []),
            "mc": args.mc,
            "keys": outputs,
            "reward_diagnostics": diagnostics,
            "identity": identity,
        },
    )
    if args.candidate_manifest:
        from self_curate.baselines.common import read_json

        manifest = read_json(args.candidate_manifest)
        dev = {label: {group: f"{Path(args.out) / 'features' / label / group}.npy" for group in groups} for label, groups in outputs.items()}
        import shutil

        for label, groups in outputs.items():
            for group, key in groups.items():
                source = Path(cache.directory(key)) / "features.npy"
                target = Path(dev[label][group])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        manifest["dev"] = dev
        manifest["checkpoints"] = [path.name for path in checkpoints]
        manifest["reward_diagnostics"] = diagnostics
        manifest["policy_variant"] = args.policy
        manifest["do_normalize"] = args.do_normalize
        manifest["mc_samples"] = args.mc
        manifest["sign_check"] = "pending"
        manifest["normalization"] = "row_l2"
        manifest["weights"] = None
        manifest["weight_rule"] = "epoch_average_lr_or_explicit"
        write_json(Path(args.out) / "features-manifest.json", manifest)
    print(json.dumps({"checkpoints": list(outputs), "keys": outputs, "reward_diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
