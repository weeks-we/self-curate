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
from self_curate.baselines.less.collector import checkpoint_digest  # noqa: E402
from self_curate.baselines.less.projection import make_projector  # noqa: E402
from self_curate.baselines.nice.collector import collect_target_features  # noqa: E402
from self_curate.experiments.ordinary.taco_grade import check as taco_check  # noqa: E402
from self_curate.experiments.ordinary.grade import if_grade, math_grade  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--warmup", required=True)
    parser.add_argument("--checkpoints", help="comma-separated checkpoint names; default: every checkpoint under --warmup")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-hash", required=True)
    parser.add_argument("--domain", choices=("coding", "math", "if"), default="coding")
    parser.add_argument("--taco-root")
    parser.add_argument("--if-key", choices=("ifeval", "ifbench", "multi_if"), default="ifeval")
    parser.add_argument("--if-grader-root")
    parser.add_argument("--out", required=True)
    parser.add_argument("--mc", type=int, default=20)
    parser.add_argument("--allow-mc-override", action="store_true", help="explicit non-EXP002 override; never use in the formal table")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--rollout-batch-size", type=int, default=1, help="Generation concurrency only; MC remains 20")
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
    parser.add_argument("--sign-check", action="store_true", help="run and attach the real NICE sign receipt")
    parser.add_argument("--sign-check-out", help="receipt path; default <out>/sign-check-receipt.json")
    return parser.parse_args()


def checkpoint_list(args):
    root = Path(args.warmup)
    metadata = None
    metadata_path = root / "warmup-complete.json"
    if metadata_path.is_file():
        from self_curate.baselines.less.warmup import read_warmup_metadata

        metadata = read_warmup_metadata(root)
        names = list(metadata["checkpoint_names"])
    else:
        names = [path.name for path in sorted(root.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))]
    if not names:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup has no checkpoint; NICE needs the warmup epoch checkpoints", path=args.warmup)
    if args.checkpoints:
        wanted = [name.strip() for name in args.checkpoints.split(",") if name.strip()]
        missing = [name for name in wanted if name not in set(names)]
        if missing:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Requested checkpoint is missing", missing=missing)
        names = wanted
    return [root / name for name in names], metadata


def reward_for(task, answer, args):
    domain = task.get("domain") or args.domain
    if domain == "coding":
        if not args.taco_root:
            raise BaselineError(Codes.INVALID_CONFIG, "Coding NICE reward needs --taco-root")
        return bool(taco_check(task, answer, args.taco_root).get("correct"))
    if domain == "math":
        reference = task.get("reference")
        if reference is None:
            reference = task["record"]["messages"][1]["content"]
        return bool(math_grade(reference, answer).get("correct"))
    if domain == "if":
        if not args.if_grader_root:
            raise BaselineError(Codes.INVALID_CONFIG, "IF NICE reward needs --if-grader-root")
        return bool(if_grade(args.if_key, task, [answer], args.if_grader_root).get("correct"))
    raise BaselineError(Codes.INVALID_CONFIG, "Unknown NICE reward domain", domain=domain)


def generate_tasks(model, tokenizer, tasks, args, device, torch):
    prepared = []
    rewards = []
    for task in tasks:
        # Use the target model's chat boundary and retain the actual sampled IDs.
        # Re-decoding/re-tokenizing a completion loses its termination tokens.
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention = torch.ones_like(input_ids)
        rollouts = []
        concurrency = int(getattr(args, "rollout_batch_size", 1))
        if concurrency < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "rollout batch size must be positive")
        while len(rollouts) < args.mc:
            count = min(concurrency, args.mc - len(rollouts))
            with torch.no_grad():
                generated = model.generate(
                    input_ids=input_ids, attention_mask=attention,
                    do_sample=True, temperature=args.temperature,
                    top_p=args.top_p, top_k=args.top_k,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=count,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                )
            for row in generated:
                sampled = row[len(prompt_ids):].tolist()
                eos = model.generation_config.eos_token_id
                eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
                # Drop batch padding after the first real generated EOS; keep EOS itself.
                end = next((i + 1 for i, token in enumerate(sampled) if token in eos_ids), len(sampled))
                sampled = sampled[:end]
                if not sampled:
                    raise BaselineError(Codes.INVALID_SCORE, "NICE generated an empty token sequence")
                answer = tokenizer.decode(sampled, skip_special_tokens=True)
                reward = 1.0 if reward_for(task, answer, args) else 0.0
                rollouts.append({"ids": sampled, "reward": reward})
                rewards.append(reward)
        reference = task["record"]["messages"][1]["content"]
        reference_reward = 1.0 if reward_for(task, reference, args) else 0.0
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
    device = gpu.device_of(args.device)
    checkpoints, warmup_metadata = checkpoint_list(args)
    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
    candidate = None
    if args.candidate_manifest:
        from self_curate.baselines.common import read_json
        candidate = read_json(args.candidate_manifest)
        if candidate.get("schema") != "baseline-features-manifest-v2" or candidate.get("method") != "less":
            raise BaselineError(Codes.INVALID_CONFIG, "NICE needs the packaged LESS v2 manifest")
    candidate_pool_fingerprint = (candidate or {}).get("pool", {}).get("fingerprint")
    if candidate is not None and not candidate_pool_fingerprint:
        raise BaselineError(Codes.INVALID_CONFIG, "LESS manifest has no frozen pool fingerprint")

    if warmup_metadata and warmup_metadata.get("pool_fingerprint") and candidate_pool_fingerprint and warmup_metadata["pool_fingerprint"] != candidate_pool_fingerprint:
        raise BaselineError(Codes.STALE_CACHE, "NICE warmup and candidate manifest use different pools")
    if warmup_metadata and warmup_metadata.get("model_path") and Path(warmup_metadata["model_path"]).resolve() != Path(args.model_path).resolve():
        raise BaselineError(Codes.STALE_CACHE, "NICE warmup uses a different base model path")
    sketch = make_projector(args.projector, args.projection_dim, args.seed, block_size=128, device=device)
    from self_curate.preparation.ordinary_tokenization import renderer
    tokenizer_identity = renderer(tokenizer).identity.to_dict()
    cache = None
    layout_hash = None
    identity = None
    outputs = {}
    diagnostics = {}
    all_prepared = None
    prepared_by_checkpoint = {}
    for checkpoint in checkpoints:
        label = checkpoint.name
        base, device = gpu.load_model(args.model_path, dtype="bfloat16", device=args.device)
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
                "pool_fingerprint": candidate_pool_fingerprint or digest({"tasks": [task["question_hash"] for task in tasks]}),
                "model_hash": args.model_hash,
                "tokenizer_hash": tokenizer_identity.get("tokenizer_hash"),
                "template_hash": tokenizer_identity.get("template_hash"),
                "max_length": args.max_new_tokens + max(len(task["prompt_ids"]) for task in prepared),
                "mask": "generated_answer_only",
                "reduction": "token_sum",
                "loss_reduction": "per_rollout_generated_token_sum",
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
            checkpoints=[checkpoint],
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
        prepared_by_checkpoint[label] = prepared
        del model, base, parameters

    write_json(
        Path(args.out) / "nice-features.json",
        {
            "schema": "baseline-nice-features-v1",
            "checkpoints": [path.name for path in checkpoints],
            "checkpoint_hashes": {path.name: checkpoint_digest(path) for path in checkpoints},
            "checkpoint_setting": "upstream CKPTS list; weights are applied by matching",
            "tasks": len(all_prepared or []),
            "mc": args.mc,
            "keys": outputs,
            "reward_diagnostics": diagnostics,
            "identity": identity,
        },
    )
    from self_curate.baselines.common import write_jsonl
    task_files = {}
    tasks_by_checkpoint = {}
    for label, rows in prepared_by_checkpoint.items():
        task_path = Path(args.out) / f"dev-tasks-{label}.jsonl"
        write_jsonl(task_path, rows)
        task_files[label] = {"path": str(task_path.resolve()),
                             "sha256": __import__("hashlib").sha256(task_path.read_bytes()).hexdigest()}
        tasks_by_checkpoint[label] = {"rows": [{
            "sample_id": task["sample_id"], "group": task["group"],
            "prompt_sha256": digest(task["prompt_ids"]),
            "rollout_sha256": digest(task["rollouts"]),
            "reference_sha256": digest(task["reference"]),
        } for task in rows]}
    if args.candidate_manifest:
        from self_curate.baselines.common import digest, read_json, sha256_file
        from self_curate.baselines import feature_manifest
        from self_curate.baselines.less.collector import checkpoint_digest

        candidate = read_json(args.candidate_manifest)
        if candidate.get("schema") != feature_manifest.SCHEMA or candidate.get("method") != "less":
            raise BaselineError(Codes.INVALID_CONFIG, "NICE needs the packaged LESS features manifest as its training side")
        names = [path.name for path in checkpoints]
        if candidate.get("checkpoints") != names:
            raise BaselineError(Codes.STALE_CACHE, "NICE dev checkpoints differ from the LESS training checkpoints", expected=candidate.get("checkpoints"), actual=names)
        hashes = {path.name: checkpoint_digest(path) for path in checkpoints}
        if candidate.get("checkpoint_hashes") != hashes:
            raise BaselineError(Codes.STALE_CACHE, "NICE checkpoint contents differ from the LESS training manifest")
        dev = {}
        for name, groups in outputs.items():
            dev[name] = {}
            for group, key in groups.items():
                dev[name][group] = feature_manifest._entry(
                    cache.root, key, checkpoint=name, checkpoint_hash=hashes[name], role="dev", group=group
                )
        dev_tasks = {"rows": [{"sample_id": task["sample_id"], "group": task["group"],
                               "prompt_sha256": digest(task["prompt_ids"]),
                               "rollout_sha256": digest(task["rollouts"]),
                               "reference_sha256": digest(task["reference"])} for task in (all_prepared or [])]}
        value = {
            "schema": feature_manifest.SCHEMA,
            "method": "nice",
            "pool": candidate["pool"],
            "identity": identity,
            "identity_hash": digest(identity),
            "training_identity": candidate["training_identity"],
            "training_identity_hash": candidate["training_identity_hash"],
            "checkpoints": names,
            "checkpoint_hashes": hashes,
            "checkpoint_paths": {path.name: str(path.resolve()) for path in checkpoints},
            "training": candidate["training"],
            "dev": dev,
            "weight_rule": candidate.get("weight_rule") or ((warmup_metadata or {}).get("weight_rule")),
            "weights": candidate.get("weights"),
            "average_learning_rates": candidate.get("average_learning_rates") or ((warmup_metadata or {}).get("average_learning_rates")),
            "weight_variant": candidate.get("weight_variant"),
            "dev_tasks": dev_tasks,
            "dev_task_sha256": digest(dev_tasks),
            "dev_task_files": task_files,
            "dev_tasks_by_checkpoint": tasks_by_checkpoint,
            "reward_diagnostics": diagnostics,
            "policy_variant": args.policy, "reward": "taco_dev_binary",
            "do_normalize": args.do_normalize,
            "mc_samples": args.mc,
            "sign_check": "pending",
            "normalization": "row_l2",
            "meta": {**candidate.get("meta", {}), "normalization": "normalized",
                     "nice_reward": "taco_dev_binary", "sign_check": "pending"},
            "synthetic": False,
            "source": "collect_nice_taco.py",
        }
        value["features_id"] = digest({k: v for k, v in value.items() if k != "features_id"})
        write_json(Path(args.out) / "features-manifest.json", value)
        nice = read_json(Path(args.out) / "nice-features.json")
        nice["manifest_sha256"] = sha256_file(Path(args.out) / "features-manifest.json")
        nice["features_id"] = value["features_id"]
        write_json(Path(args.out) / "nice-features.json", nice)
    if args.sign_check:
        from self_curate.baselines.nice.sign_check import build_sketch, run_sign_check

        if not args.candidate_manifest:
            raise BaselineError(Codes.INVALID_CONFIG, "--sign-check needs the packaged candidate manifest and its dev task files")
        manifest_path = Path(args.out) / "features-manifest.json"
        cached_models = {}
        def model_for(checkpoint):
            key = str(checkpoint)
            if key not in cached_models:
                model = PeftModel.from_pretrained(base, key, is_trainable=True)
                model.eval()
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                for name, parameter in model.named_parameters():
                    parameter.requires_grad_("lora" in name.lower())
                cached_models[key] = (model, tuple((n, p) for n, p in model.named_parameters() if p.requires_grad))
            return cached_models[key][0]
        def parameters_for(checkpoint):
            model_for(checkpoint)
            return cached_models[str(checkpoint)][1]
        receipt = run_sign_check(
            manifest_path=manifest_path,
            tasks=all_prepared or [],
            checkpoints=[path.name for path in checkpoints],
            checkpoint_hashes={path.name: checkpoint_digest(path) for path in checkpoints},
            model_for=model_for,
            parameters_for=parameters_for,
            sketch=build_sketch(read_json(manifest_path), device=device, block_size=128),
            output=Path(args.sign_check_out or (Path(args.out) / "sign-check-receipt.json")),
            backend="real",
            policy=args.policy,
            do_normalize=args.do_normalize,
            device=device,
            task_file=args.tasks,
            tasks_by_checkpoint={path.name: prepared_by_checkpoint[path.name] for path in checkpoints},
        )
        diagnostics["sign_check"] = {"passed": receipt["passed"], "synthetic": receipt["synthetic"]}
    print(json.dumps({"checkpoints": list(outputs), "keys": outputs, "reward_diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
