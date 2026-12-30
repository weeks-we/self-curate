"""Six-run (three families x two profiles) plan and execution selector."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from self_curate.experiments.ordinary.common import digest, read, write

MODELS = {
    "qwen3_4b": {"repo": "Qwen/Qwen3-4B",
                 "revision": "1cfa9a7208912126459214e8b04321603b3df60c"},
    "llama8b": {"repo": "meta-llama/Llama-3.1-8B-Instruct",
                "revision": "0e9e39f249a16976918f6564b8830bc894c89659"},
    "mistral7b": {"repo": "mistralai/Mistral-7B-Instruct-v0.3",
                  "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71"},
}
FAMILIES = {"qwen3_4b": "qwen3", "llama8b": "llama3", "mistral7b": "mistral"}
PROFILE_VALUES = {
    "lora": {"nice_rollouts": 1, "max_length": 2048,
             "dev_per_skill": 20, "resources": {"gpus": 1, "gpu_memory_gb": 48}},
    "lora_lab24": {"nice_rollouts": 1, "max_length": 2048,
                   "dev_per_skill": 20, "resources": {"gpus": 1, "gpu_memory_gb": 24}},
    "lora_dual4090": {"nice_rollouts": 1, "max_length": 2048,
                      "dev_per_skill": 20, "resources": {"gpus": 2, "gpu_memory_gb": 24}},
    "full": {"nice_rollouts": 4, "max_length": 8192, "dev_per_skill": 20,
             "resources": {"gpus": 4, "gpu_memory_gb": 80,
                           "optional_gpus": 8}},
}
PROFILES = {
    "lora": "configs/ordinary/exp003_framework_lora_smoke.json",
    "full": "configs/ordinary/exp003_framework_full_smoke.json",
}
OPTIONAL_PROFILES = {
    "lora_lab24": os.environ.get(
        "LAB24_CONFIG",
        "configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_lab24.json"),
    "lora_dual4090": os.environ.get(
        "DUAL4090_CONFIG",
        "configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_dual4090.json"),
}
LEGACY_PROFILE_CONFIGS = {
    "lora_lab24": "configs/ordinary/exp003_framework_lora_lab24.json",
    "lora_dual4090": "configs/ordinary/exp003_framework_lora_dual4090.json",
}
ALL_PROFILES = {**PROFILES, **OPTIONAL_PROFILES}


def profile_parameterization(profile):
    return "full" if profile == "full" else "lora"
SCHEMA = "framework-six-run-plan-v1"


def expand(models=None, profiles=None, root="runs/framework-six-run", *, full_gpus=4,
           config_overrides=None):
    if full_gpus not in (4, 8):
        raise ValueError("Full training requires a 4- or 8-GPU group")
    models = list(models or MODELS)
    profiles = list(profiles or PROFILES)
    unknown = [m for m in models if m not in MODELS] + [
        p for p in profiles if p not in ALL_PROFILES]
    if unknown:
        raise ValueError("Unknown models/profiles: " + str(unknown))
    if "lora_lab24" in profiles and any(m != "qwen3_4b" for m in models):
        raise ValueError("The explicit lora_lab24 profile is only defined for qwen3_4b")
    if "lora_dual4090" in profiles and any(m != "qwen3_4b" for m in models):
        raise ValueError("The explicit lora_dual4090 profile is only defined for qwen3_4b")
    root = Path(root)
    entries = []
    for model in models:
        for profile in profiles:
            key = model + "-" + profile
            world = full_gpus if profile == "full" else 1
            values = PROFILE_VALUES[profile]
            profile_config = ((config_overrides or {}).get(profile)
                              or ALL_PROFILES[profile])
            entries.append({
                "key": key, "model": model, "profile": profile,
                "family": FAMILIES[model],
                "repo": MODELS[model]["repo"], "revision": MODELS[model]["revision"],
                "config": str(Path(profile_config).resolve()),
                "bundle_dir": str((root / key / "bundle").resolve()),
                "run_dir": str((root / key / "run").resolve()),
                "protocol": "skill_conditioned_v1",
                "history_protocol": "structured_round_v1",
                **values,
                "resources": {"gpus": (2 if profile == "lora_dual4090" else world),
                              "gpu_memory_gb": values["resources"]["gpu_memory_gb"]},
                "training_batch": {"world_size": world, "micro_batch_size": 1,
                                   "gradient_accumulation_steps": 32 // world,
                                   "global_batch_size": 32},
                "quota_fraction": 0.10, "rounds": 3,
                "max_inner_attempts": 5,
                "approved": False, "synthetic": False,
            })
    payload = {"schema": SCHEMA, "models": models, "profiles": profiles,
               "entries": entries, "approved": False,
               "protocol": "skill_conditioned_v1"}
    payload["plan_hash"] = digest(payload)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        if load_plan(root / "plan.json") != payload:
            raise ValueError("Plan changed; use a new run root, never overwrite a frozen topology")
        return payload
    write(root / "plan.json", payload)
    return payload


def execute(plan_path, *, bundle_root, resume=False, models=None, profiles=None):
    from self_curate.experiments.ordinary.exp002_entry import build_bundle
    plan = load_plan(plan_path)
    selected = [e for e in plan["entries"]
                if (not models or e["model"] in models)
                and (not profiles or e["profile"] in profiles)]
    if not selected:
        raise ValueError("No six-run entries selected")
    results = []
    for entry in selected:
        bundle = Path(bundle_root) / entry["key"] / "bundle.json"
        if not bundle.is_file():
            bundle = Path(bundle_root) / entry["key"] / "bundle" / "bundle.json"
        if not bundle.is_file():
            raise FileNotFoundError("Missing bundle for " + entry["key"] + ": " + str(bundle))
        spec = read(bundle)
        plan_config_path = Path(entry.get("config") or "")
        if plan_config_path.is_file():
            from self_curate.agents.knowledge_forms import guided_block_from_config
            plan_config = read(plan_config_path)
            expected_guided = guided_block_from_config(plan_config)
            bundle_guided = (guided_block_from_config(spec)
                             or guided_block_from_config(
                                 {"guided_forms": (spec.get("config") or {}).get(
                                     "guided_forms")}
                                 if isinstance(spec.get("config"), dict) else {}))
            if expected_guided and expected_guided.get("enabled"):
                if not bundle_guided or not bundle_guided.get("enabled"):
                    raise ValueError(
                        "Guided six-run plan cannot execute a legacy/unguided bundle: "
                        + entry["key"])
                if bundle_guided.get("protocol") != expected_guided.get("protocol") or \
                        bundle_guided.get("knowledge_forms_version") != expected_guided.get(
                            "knowledge_forms_version"):
                    raise ValueError("Bundle guided protocol differs from plan config: "
                                     + entry["key"])
            elif bundle_guided and bundle_guided.get("enabled"):
                raise ValueError("Legacy six-run plan cannot execute a guided bundle: "
                                 + entry["key"])
        if "training_batch" in entry:
            cfg = spec["config"]
            if isinstance(cfg, str):
                cfg = read(cfg)
            if (cfg["model"] != entry["model"]
                    or spec["parameterization"] != profile_parameterization(entry["profile"])
                    or (not spec.get("test_profile") and any(
                        cfg["training"].get(k) != v for k, v in entry["training_batch"].items()))):
                raise ValueError("Bundle model/profile/training geometry differs from plan: " + entry["key"])
        state_path = Path(entry["run_dir"]) / "v3-state.json"
        if state_path.is_file():
            state = read(state_path)
            if state.get("complete"):
                if state.get("protocol", {}).get("rounds") != 3:
                    raise ValueError("Completed state is not the three-round protocol: "
                                     + entry["key"])
                results.append({"key": entry["key"], "status": "already_complete",
                                "run_dir": entry["run_dir"],
                                "protocol": state.get("protocol")})
                continue
        state_path = build_bundle(bundle, mode="v3", output=entry["run_dir"],
                                  resume=resume)
        state = read(state_path)
        results.append({"key": entry["key"], "status": "completed",
                        "run_dir": entry["run_dir"], "state": str(state_path),
                        "protocol": state.get("protocol")})
    summary = {"schema": "framework-six-run-results-v1",
               "plan_hash": plan["plan_hash"], "results": results,
               "completed": sum(1 for r in results if r["status"] in
                                ("completed", "already_complete"))}
    root = Path(plan_path).parent
    write(root / "results.json", summary)
    return summary


def load_plan(path):
    value = read(path)
    if value.get("schema") != SCHEMA:
        raise ValueError("Unsupported six-run plan")
    if value.get("plan_hash") != digest({k: v for k, v in value.items()
                                         if k != "plan_hash"}):
        raise ValueError("Six-run plan changed")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--models", action="append", choices=tuple(MODELS))
    p.add_argument("--profiles", action="append", choices=tuple(ALL_PROFILES))
    p.add_argument("--full-gpus", type=int, choices=(4, 8), default=4)
    p.add_argument("--root", default="runs/framework-six-run")
    p.add_argument("--config", action="append", default=[],
                   metavar="PROFILE=PATH",
                   help="Explicit config path override for one profile (repeatable)")
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--bundle-root", required=True)
    p.add_argument("--models", action="append", choices=tuple(MODELS))
    p.add_argument("--profiles", action="append", choices=tuple(ALL_PROFILES))
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("validate")
    p.add_argument("--plan", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        overrides = {}
        for item in args.config:
            if "=" not in item:
                raise SystemExit("--config must be PROFILE=PATH")
            profile_name, path_value = item.split("=", 1)
            if profile_name not in ALL_PROFILES:
                raise SystemExit("Unknown profile in --config: " + profile_name)
            overrides[profile_name] = path_value
        value = expand(args.models, args.profiles, args.root,
                       full_gpus=args.full_gpus, config_overrides=overrides)
        print(json.dumps({"entries": [e["key"] for e in value["entries"]],
                          "plan": str(Path(args.root) / "plan.json")}))
    elif args.command == "validate":
        value = load_plan(args.plan)
        print(json.dumps({"entries": [e["key"] for e in value["entries"]]}))
    else:
        value = execute(args.plan, bundle_root=args.bundle_root,
                        resume=args.resume, models=args.models,
                        profiles=args.profiles)
        print(json.dumps({"completed": value["completed"],
                          "results": value["results"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
