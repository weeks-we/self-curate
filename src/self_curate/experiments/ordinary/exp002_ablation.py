"""Versioned four-ablation plan and production-shaped local orchestration.

Commands: ``plan``, ``validate``, ``shared-init``, ``preflight``, ``run``,
``resume`` and ``summary``.  ``run``/``resume`` always run the full preflight
first: variant identity, shared M0/S0/P0 consumption, budgets and existing
state are checked before the first training step.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha, write

VARIANTS = {
    "v0": {"policy": "frozen", "metrics": "s0", "execution": "single",
           "nice": False, "trace": False},
    "v1": {"policy": "frozen", "metrics": "refreshed", "execution": "single",
           "nice": False, "trace": False},
    "v3_no_trace": {"policy": "replan", "metrics": "refreshed",
                    "execution": "search", "nice": True, "trace": False},
    "v3": {"policy": "replan", "metrics": "refreshed",
           "execution": "search", "nice": True, "trace": True},
}
MODEL_FAMILIES = {"qwen3_4b": "qwen3", "llama8b": "llama", "mistral7b": "mistral"}
MODELS = tuple(MODEL_FAMILIES)
SCHEMA = "exp002-ablation-plan-v1"
RESULTS_SCHEMA = "exp002-ablation-results-v2"


def expand(*, models=None, variants=None, root="runs/exp002-ablation",
           profile="full", seed=42, epochs=1, dataset=None,
           framework_epoch_policy="legacy_per_round", protocol_revision=None,
           benchmark_policy="initial_and_final"):
    models = list(models or MODELS)
    variants = list(variants or VARIANTS)
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError("Unknown ablation variant: " + str(unknown))
    unknown = [m for m in models if m not in MODEL_FAMILIES]
    if unknown:
        raise ValueError("Unknown model: " + str(unknown))
    if profile not in ("full", "lora"):
        raise ValueError("Ablation profile must be full or lora")
    if type(epochs) is not int or epochs not in (1, 2):
        raise ValueError("Ablation epochs must be explicit 1 or 2")
    if framework_epoch_policy not in ("legacy_per_round", "dataset_epochs"):
        raise ValueError("Unknown framework epoch policy: " + repr(framework_epoch_policy))
    if framework_epoch_policy == "dataset_epochs":
        if protocol_revision != "exp002-domain-epochs-20261230-v2":
            raise ValueError("dataset_epochs ablation plan requires protocol_revision "
                             "exp002-domain-epochs-20261230-v2")
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset_epochs ablation plan requires explicit dataset")
    root = Path(root)
    if benchmark_policy not in ("initial_and_final", "final_only"):
        raise ValueError("Unknown ablation benchmark policy")
    entries = []
    for model in models:
        for variant in variants:
            key = model + "-" + variant
            entries.append({
                "key": key, "model": model, "variant": variant,
                "family": MODEL_FAMILIES[model], "profile": profile,
                "protocol": VARIANTS[variant],
                "variant_hash": digest({"variant": variant,
                                        "protocol": VARIANTS[variant]}),
                "shared_key": model + "-" + profile,
                "bundle_dir": str((root / key / "bundle").resolve()),
                "run_dir": str((root / key / "run").resolve()),
                "inner_mode": ("candidate_sft" if variant in ("v0", "v1")
                               else "nice"),
                "trace_enabled": VARIANTS[variant]["trace"],
                "max_inner_attempts": (0 if variant in ("v0", "v1") else 5),
                "fixed_program": variant in ("v0", "v1"),
                "selection_rule": ("fixed_program" if variant in ("v0", "v1")
                                   else "evaluated_best"),
                "epochs": int(epochs),
                "round_epochs": int(epochs),
                "dataset": dataset,
                "framework_epoch_policy": framework_epoch_policy,
                "approved": False,
            })
    payload = {"schema": SCHEMA, "models": models, "variants": variants,
               "profile": profile, "seed": int(seed),
               "epochs": int(epochs), "round_epochs": int(epochs),
               "dataset": dataset,
               "framework_epoch_policy": framework_epoch_policy,
               "protocol_revision": protocol_revision,
               "entries": entries, "approved": False,
               "protocol_hash": digest({"variants": VARIANTS,
                                        "models": list(models),
                                        "profile": profile,
                                        "seed": int(seed),
                                        "epochs": int(epochs),
                                        "dataset": dataset,
                                        "framework_epoch_policy": framework_epoch_policy,
                                        "protocol_revision": protocol_revision})}
    payload["plan_hash"] = digest(payload)
    if benchmark_policy != "initial_and_final":
        payload["benchmark_policy"] = benchmark_policy
        payload["plan_hash"] = digest({k: v for k, v in payload.items() if k != "plan_hash"})
    root.mkdir(parents=True, exist_ok=True)
    write(root / "plan.json", payload)
    return payload


def load_plan(path):
    value = read(path)
    if value.get("schema") != SCHEMA:
        raise ValueError("Unsupported ablation plan")
    if value.get("plan_hash") != digest({k: v for k, v in value.items()
                                         if k != "plan_hash"}):
        raise ValueError("Ablation plan changed")
    policy = value.get("framework_epoch_policy", "legacy_per_round")
    if policy not in ("legacy_per_round", "dataset_epochs"):
        raise ValueError("Unknown ablation plan epoch policy")
    if policy == "dataset_epochs" and value.get("protocol_revision") != "exp002-domain-epochs-20261230-v2":
        raise ValueError("Ablation dataset_epochs plan lacks protocol revision")
    plan_epochs = value.get("epochs", 1)
    if type(plan_epochs) is not int or plan_epochs not in (1, 2):
        raise ValueError("Ablation plan epochs must be 1 or 2")
    for entry in value.get("entries") or []:
        if entry.get("epochs") is not None:
            if type(entry.get("epochs")) is not int or entry.get("epochs") not in (1, 2):
                raise ValueError("Ablation entry epochs must be 1 or 2")
            if entry.get("epochs") != plan_epochs:
                raise ValueError("Ablation entry epochs differ from plan epochs")
        if policy == "dataset_epochs" and not entry.get("dataset"):
            raise ValueError("Ablation dataset_epochs entries need explicit dataset")
        if entry.get("run_dir") and ".." in str(entry.get("run_dir")):
            raise ValueError("Ablation entry run_dir is unsafe")
    return value


def load_records(path):
    values = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            values.append(json.loads(line))
    if not values:
        raise ValueError("Shared initialization records are empty")
    return values


def shared_init(plan_path, *, root, records_path, skills, program_path=None,
                test_profile=True, dev_per_skill=20, models_json=None,
                variants=None, tokenizer=None, device="cpu",
                max_refresh_records=None, max_context_tokens=None,
                bootstrap_bundle=None, bootstrap_output=None, site_module=None):
    from self_curate.experiments.ordinary.ablation_shared import prepare_shared

    plan = load_plan(plan_path)
    rows = load_records(records_path)
    program = read(program_path) if program_path else None
    if program is not None and not test_profile:
        raise ValueError("Formal shared-init forbids direct --program input")
    if program is None and not bootstrap_bundle:
        raise ValueError("Formal shared init requires a bootstrap bundle for Lopt P0")
    model_paths = read(models_json) if models_json else {}

    def bootstrap_path(model):
        return Path(str(bootstrap_bundle).format(model=model))

    def _sha_tree(path):
        target = Path(path)
        if target.is_dir():
            files = {str(p.relative_to(target)): sha(p)
                     for p in sorted(target.rglob("*")) if p.is_file()}
            if not files:
                raise ValueError("Asset directory is empty: " + str(target))
            return digest(files)
        if target.is_file():
            return sha(target)
        raise FileNotFoundError("Asset path is missing: " + str(target))

    def _site_info(spec):
        from self_curate.experiments.ordinary.v3_production import _load_site_module
        if not spec:
            raise ValueError("Bootstrap site module is missing")
        path = Path(str(spec))
        if path.is_file():
            module = _load_site_module(str(path))
            if not callable(getattr(module, "build_site", None)):
                raise ValueError("Bootstrap site module has no build_site factory")
            return {"kind": "file", "path": str(path.resolve()), "sha": sha(path)}
        if path.suffix == ".py" or "/" in str(spec) or "\\" in str(spec):
            raise FileNotFoundError("Bootstrap site module is missing: " + str(spec))
        module = _load_site_module(str(spec))
        if not callable(getattr(module, "build_site", None)):
            raise ValueError("Bootstrap site module has no build_site factory")
        module_file = getattr(module, "__file__", None)
        return {"kind": "module", "name": str(spec),
                "file": str(Path(module_file).resolve()) if module_file else None,
                "sha": sha(Path(module_file)) if module_file and Path(module_file).is_file() else None}

    def _tools_identity():
        from self_curate.analysis.evidence import EvidenceToolbox
        from self_curate.agents.stage_artifacts import described_tools
        import self_curate.analysis.evidence as evidence_module
        import self_curate.agents.stage_artifacts as stage_artifacts_module
        return digest({
            "evidence_toolbox_names": {k: list(v) for k, v in EvidenceToolbox.NAMES.items()},
            "stage_names": {k: list(v) for k, v in EvidenceToolbox.STAGE_NAMES.items()},
            "no_trace": sorted(EvidenceToolbox.NO_TRACE_TOOLS),
            "described_tools": described_tools(),
            "evidence_sha": sha(Path(evidence_module.__file__).resolve()),
            "stage_artifacts_sha": sha(Path(stage_artifacts_module.__file__).resolve()),
        })

    def bootstrap_identity(bundle_path, *, provided_site=None):
        bundle = read(bundle_path)
        if not test_profile:
            test_flags = [name for name in
                          ("test_profile", "proxy_test", "fixture", "allow_fixture",
                           "mock_assets", "tiny", "synthetic") if bundle.get(name)]
            if test_flags:
                raise ValueError("Test-profile bootstrap cannot enter a formal shared package: "
                                 + ",".join(test_flags))
            if not plan.get("approved") or not bundle.get("approved"):
                raise ValueError("Formal shared initialization needs plan and site approval")
            if not bundle.get("site_approval"):
                raise ValueError("Formal bootstrap has no site approval identity")
            if bundle.get("run_initial_dev") is not True:
                raise ValueError("Formal bootstrap must run initial development")
        bundle_site = bundle.get("site_module")
        if not bundle_site:
            raise ValueError("Bootstrap site module is missing")
        site_info = _site_info(bundle_site)
        if provided_site:
            if _site_info(provided_site) != site_info:
                raise ValueError("site_module differs from bootstrap generator")
        prompts_path = bundle.get("prompts")
        if prompts_path is None:
            prompts_path = Path(__file__).resolve().parents[4] / "configs" / "ordinary" / "prompts"
        prompts_hash = _sha_tree(prompts_path)
        if isinstance(bundle.get("prompt_hashes"), dict):
            prompts_hash = digest({"tree": prompts_hash,
                                   "declared": digest(bundle["prompt_hashes"])})
        bundle_model_fingerprint = None
        if bundle.get("model_path"):
            from self_curate.training.artifacts import checkpoint_fingerprint
            declared_path = Path(bundle["model_path"])
            if not declared_path.exists():
                raise FileNotFoundError("Bootstrap model path is missing: " + str(declared_path))
            bundle_model_fingerprint = checkpoint_fingerprint(declared_path)[0]
        dev_rows_hash = None
        if bundle.get("if_dev_rows"):
            dev_path = Path(bundle["if_dev_rows"])
            if dev_path.is_file():
                dev_rows_hash = sha(dev_path)
            elif not test_profile:
                raise FileNotFoundError("Bootstrap dev rows file is missing: " + str(dev_path))
        dev_usage_hash = None
        if bundle.get("if_dev_usage"):
            usage_path = Path(bundle["if_dev_usage"])
            if usage_path.is_file():
                dev_usage_hash = sha(usage_path)
            elif not test_profile:
                raise FileNotFoundError("Bootstrap dev usage file is missing: " + str(usage_path))
        bindings_hash = None
        if bundle.get("bindings"):
            bindings_path = Path(bundle["bindings"])
            if bindings_path.is_file():
                bindings_hash = sha(bindings_path)
            elif not test_profile:
                raise FileNotFoundError("Bootstrap bindings file is missing: " + str(bindings_path))
        tokenizer_hash = None
        if bundle.get("tokenizer") and not bundle.get("test_profile"):
            tokenizer_hash = _sha_tree(bundle["tokenizer"])
        semantic = {key: value for key, value in bundle.items()
                    if key not in ("pool", "program", "model_path", "bindings",
                                   "tokenizer", "if_dev_rows", "if_dev_usage",
                                   "role_endpoint", "site_module", "shared_init",
                                   "plan_hash", "plan_entry_key", "approved",
                                   "site_approval", "prompts", "prompt_hashes")}
        return {
            "bundle_semantic": digest(semantic),
            "site": site_info,
            "role_model_id": bundle.get("role_model_id"),
            "role_endpoint_hash": digest(bundle.get("role_endpoint")),
            "role_identity_check": bundle.get("role_identity_check"),
            "model_path_fingerprint": bundle_model_fingerprint,
            "bindings_hash": bindings_hash,
            "tokenizer_hash": tokenizer_hash,
            "prompts_hash": prompts_hash,
            "tools_hash": _tools_identity(),
            "dev_rows_hash": dev_rows_hash,
            "dev_usage_hash": dev_usage_hash,
            "test_profile": bool(bundle.get("test_profile")),
        }

    def lopt_factory_for(model, bundle_path, extra_identity):
        def factory(*, skills, seed, expected_m0_fingerprint=None,
                    expected_train_ids=None, expected_dev_ids=None,
                    expected_pool_rows_hash=None, extra_identity=None):
            from self_curate.experiments.ordinary.v3_production import (
                ServerV3BundleRuntime, _load_site_module,
            )
            from self_curate.training.artifacts import checkpoint_fingerprint
            bundle = read(bundle_path)
            current_extra = bootstrap_identity(bundle_path, provided_site=site_module)
            if current_extra != extra_identity:
                raise ValueError("Bootstrap configuration changed before role requests")
            if expected_m0_fingerprint is not None and bundle.get("model_path"):
                declared = Path(bundle["model_path"])
                if (not declared.exists()
                        or checkpoint_fingerprint(declared)[0] != expected_m0_fingerprint):
                    raise ValueError("Bootstrap runtime M0 differs from shared M0")
            site_path = site_module or bundle.get("site_module")
            module = _load_site_module(str(site_path))
            builder = getattr(module, "build_site", None)
            if not callable(builder):
                raise ValueError("Bootstrap site module has no build_site factory")
            out = (Path(bootstrap_output) if bootstrap_output
                   else Path(root) / "bootstrap") / model
            site = builder(bundle=bundle, output=out)
            runtime = ServerV3BundleRuntime(bundle, site, out)
            if tuple(runtime.skills) != tuple(skills):
                raise ValueError("Bootstrap runtime skill catalog differs from shared init")
            if expected_train_ids is not None:
                actual_ids = {record.data_id for record in runtime.records}
                if actual_ids != set(expected_train_ids):
                    raise ValueError("Bootstrap runtime train pool differs from shared dev split")
            if expected_pool_rows_hash is not None:
                if not runtime.rows:
                    raise ValueError("Bootstrap runtime exposes no source rows for pool validation")
                rows_hash = digest({row["id"]: digest(row) for row in runtime.rows})
                if rows_hash != expected_pool_rows_hash:
                    raise ValueError("Bootstrap runtime pool rows differ from shared init")
            seed_values = []
            if isinstance(runtime.config, dict):
                if "seed" in runtime.config:
                    seed_values.append(runtime.config["seed"])
                training = runtime.config.get("training") or {}
                if isinstance(training, dict) and "seed" in training:
                    seed_values.append(training["seed"])
            if not seed_values:
                raise ValueError("Bootstrap runtime exposes no seed for validation")
            if any(int(value) != int(seed) for value in seed_values):
                raise ValueError("Bootstrap runtime seed differs from shared init")
            if expected_dev_ids is not None:
                dev_evaluator = getattr(runtime, "dev_evaluator", None)
                tasks = getattr(dev_evaluator, "tasks", None)
                if tasks is None:
                    raise ValueError("Bootstrap dev evaluator exposes no task list for validation")
                task_ids = {str(task.get("id") or task.get("task_id"))
                            for task in tasks if isinstance(task, dict)}
                if task_ids != set(expected_dev_ids):
                    raise ValueError("Bootstrap runtime dev split differs from shared init")
            if expected_m0_fingerprint is not None:
                initial_path = bundle.get("model_path") or runtime.initial.get("base_path")
                if (not initial_path
                        or checkpoint_fingerprint(Path(initial_path))[0] != expected_m0_fingerprint):
                    raise ValueError("Bootstrap runtime M0 differs from shared M0")
            runtime._initial_development()
            report_path = out / "initial-dev-report.json"
            if not report_path.is_file():
                raise ValueError("Bootstrap initial dev produced no receipt")
            report = read(report_path)
            from self_curate.analysis.evidence import _report_hash
            if report.get("report_hash") != _report_hash(report):
                raise ValueError("Bootstrap initial dev receipt hash is invalid")
            if report.get("model_hash") != runtime.current_model_ref.model_hash:
                raise ValueError("Bootstrap initial dev receipt belongs to another model")
            report_ids = {str(row["task_id"]) for row in report.get("tasks") or []}
            if expected_dev_ids is not None and report_ids != set(expected_dev_ids):
                raise ValueError("Bootstrap initial dev tasks differ from shared dev")
            policy = runtime.policy(model_ref=runtime.model_ref, round_index=1,
                                    history=(), skills=runtime.skills)
            if policy["program"].parent_id is not None:
                raise ValueError("Lopt P0 must have parent_id=null")
            return {"program": policy["program"].to_dict(),
                    "policy_record": policy.get("round_policy") or policy,
                    "focus": list(policy.get("focus") or ())}
        return factory
    packages = []
    seen = set()
    for entry in plan["entries"]:
        if variants and entry["variant"] not in variants:
            continue
        key = entry["shared_key"]
        if key in seen:
            continue
        seen.add(key)
        model_path = model_paths.get(entry["model"])
        model_tokenizer = tokenizer
        bundle_path = bootstrap_path(entry["model"]) if bootstrap_bundle else None
        extra_identity = None
        if bundle_path is not None:
            extra_identity = bootstrap_identity(bundle_path, provided_site=site_module)
            bundle = read(bundle_path)
            declared_model = bundle.get("model_path")
            if declared_model:
                if model_path is not None:
                    from self_curate.training.artifacts import checkpoint_fingerprint
                    if (checkpoint_fingerprint(Path(model_path))[0]
                            != checkpoint_fingerprint(Path(declared_model))[0]):
                        raise ValueError("models_json M0 differs from bootstrap bundle M0 for "
                                         + entry["model"])
                else:
                    model_path = declared_model
            declared_tokenizer = bundle.get("tokenizer")
            if declared_tokenizer:
                if model_tokenizer and Path(model_tokenizer).resolve() != Path(declared_tokenizer).resolve():
                    raise ValueError("CLI tokenizer differs from bootstrap tokenizer for "
                                     + entry["model"])
                model_tokenizer = declared_tokenizer
        if model_path is None and not test_profile:
            raise ValueError("Missing explicit model path for " + entry["model"])
        if model_tokenizer is None and not test_profile:
            raise ValueError("Missing explicit tokenizer for " + entry["model"])
        shared = prepare_shared(
            model=entry["model"], family=entry["family"],
            profile=entry["profile"], rows=rows, skills=skills,
            program=program, program_factory=(
                None if program is not None
                else lopt_factory_for(entry["model"], bundle_path, extra_identity)),
            seed=plan["seed"], root=root,
            output=Path(root) / entry["model"], test_profile=test_profile,
            dev_per_skill=dev_per_skill, model_path=model_path,
            tokenizer=model_tokenizer, device=device,
            max_refresh_records=max_refresh_records,
            max_context_tokens=max_context_tokens,
            extra_identity=extra_identity)
        packages.append({"model": entry["model"], "profile": entry["profile"],
                         "manifest_hash": shared["manifest_hash"],
                         "m0": shared["m0"]["fingerprint"],
                         "s0": shared["s0"]["s0_hash"],
                         "p0": shared["p0"]["program_hash"],
                         "dev": shared["dev"]["identity"],
                         "train_size": shared["pool"]["train_size"],
                         "skills": shared["dev"]["skills"]})
    summary = {"schema": "exp002-ablation-shared-init-receipt-v1",
               "plan_hash": plan["plan_hash"], "packages": packages,
               "test_profile": bool(test_profile)}
    write(Path(plan_path).parent / "shared-init.json", summary)
    return summary


def _bundle_path(entry, bundle_root):
    base = Path(bundle_root) / entry["key"]
    for candidate in (base / "bundle" / "bundle.json", base / "bundle.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Missing ablation bundle for " + entry["key"])


def preflight(plan_path, *, bundle_root, shared_root, output, models=None,
              variants=None):
    from self_curate.experiments.ordinary.ablation_shared import (
        validate_bundle_shared,
    )

    plan = load_plan(plan_path)
    entries = [e for e in plan["entries"]
               if (not models or e["model"] in models)
               and (not variants or e["variant"] in variants)]
    if not entries:
        raise ValueError("No ablation entries selected")
    checks = []
    failures = []
    for entry in entries:
        item = {"key": entry["key"], "variant": entry["variant"]}
        try:
            bundle_path = _bundle_path(entry, bundle_root)
            bundle = read(bundle_path)
            if bundle.get("ablation_variant") != entry["variant"]:
                raise ValueError("Bundle ablation variant differs from plan")
            if bundle.get("inner_mode") != entry["inner_mode"]:
                raise ValueError("Bundle inner_mode differs from plan")
            if bool(bundle.get("trace_enabled")) != bool(entry["trace_enabled"]):
                raise ValueError("Bundle trace_enabled differs from plan")
            if bundle.get("ablation_profile") not in (None, entry["profile"]):
                raise ValueError("Bundle ablation profile differs from plan")
            if bundle.get("plan_hash") != plan["plan_hash"]:
                raise ValueError("Bundle plan_hash differs from plan")
            if not bundle.get("test_profile"):
                if not plan.get("approved") or not bundle.get("approved"):
                    raise ValueError("Formal ablation requires plan and site approval")
                if not bundle.get("site_approval"):
                    raise ValueError("Formal ablation bundle has no site approval identity")
            if bundle.get("plan_entry_key") != entry["key"]:
                raise ValueError("Bundle branch key differs from plan")
            entry_epochs = int(entry.get("epochs", plan.get("epochs", 1)))
            bundle_epochs = int((bundle.get("epoch_policy") or {}).get("epochs", 1))
            config_epochs = int(((bundle.get("config") or {}).get("training") or {}).get("epochs", 1))
            if bundle_epochs != entry_epochs or config_epochs != entry_epochs:
                raise ValueError("Bundle/embedded config epochs differ from ablation plan epoch policy")
            block = bundle.get("shared_init") or {}
            if Path(block.get("root", "")).resolve() != Path(shared_root).resolve():
                raise ValueError("Bundle consumes a different --shared-root")
            shared = validate_bundle_shared(bundle)
            if shared["model"] != entry["model"]:
                raise ValueError("Shared package model differs from plan")
            if shared["family"] != entry["family"]:
                raise ValueError("Shared package family differs from plan")
            if shared["profile"] != entry["profile"]:
                raise ValueError("Shared package profile differs from plan")
            if int(bundle.get("config", {}).get("seed", plan["seed"])) != int(plan["seed"]):
                raise ValueError("Bundle seed differs from plan")
            state_path = Path(entry["run_dir"]) / "v3-state.json"
            profile_path = Path(entry["run_dir"]) / "run-profile.json"
            if profile_path.is_file():
                profile = read(profile_path)
                if profile.get("bundle_hash") != digest(bundle):
                    raise ValueError("Existing run profile bundle hash changed")
            if state_path.is_file():
                state = read(state_path)
                if state.get("ablation_variant") != entry["variant"]:
                    raise ValueError("Existing state variant differs from plan")
                if state.get("plan_hash") != plan["plan_hash"]:
                    raise ValueError("Existing state has no matching plan_hash")
                if state.get("branch_key") != entry["key"]:
                    raise ValueError("Existing state belongs to another branch")
            budget = bundle.get("budget") or {}
            item.update({
                "bundle": str(bundle_path),
                "shared_manifest_hash": shared["manifest_hash"],
                "m0_fingerprint": shared["m0"]["fingerprint"],
                "s0_hash": shared["s0"]["s0_hash"],
                "p0_program_hash": shared["p0"]["program_hash"],
                "effective": {
                    "max_tool_calls": bundle.get("max_tool_calls"),
                    "leval_max_steps": bundle.get("leval_max_steps", 10),
                    "leval_max_tool_calls": bundle.get("leval_max_tool_calls", 10),
                    "max_refresh_records": bundle.get("max_refresh_records"),
                    "token_tolerance": budget.get("token_tolerance"),
                    "token_target": budget.get("token_target"),
                },
            })
            item["status"] = "ok"
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = type(exc).__name__ + ": " + str(exc)
            failures.append(item)
        checks.append(item)
    report = {"schema": "exp002-ablation-preflight-v1",
              "plan_hash": plan["plan_hash"], "checks": checks,
              "failures": failures, "status": "blocked" if failures else "ready",
              "complete": not failures}
    write(Path(output) / "preflight.json", report)
    if failures:
        raise SystemExit("Ablation preflight failed: "
                         + json.dumps(failures, ensure_ascii=False))
    return report


def execute(plan_path, *, bundle_root, shared_root, output, resume=False,
            models=None, variants=None):
    from self_curate.experiments.ordinary.exp002_entry import build_bundle

    plan = load_plan(plan_path)
    preflight(plan_path, bundle_root=bundle_root, shared_root=shared_root,
              output=output, models=models, variants=variants)
    selected = [e for e in plan["entries"]
                if (not models or e["model"] in models)
                and (not variants or e["variant"] in variants)]
    results = []
    for entry in selected:
        bundle = _bundle_path(entry, bundle_root)
        state = Path(entry["run_dir"]) / "v3-state.json"
        if state.is_file():
            value = read(state)
            if value.get("complete"):
                if value.get("ablation_variant") != entry["variant"]:
                    raise ValueError("Completed ablation variant mismatch")
                if value.get("plan_hash") != plan["plan_hash"]:
                    raise ValueError("Completed ablation plan mismatch")
                from self_curate.experiments.ordinary.v3_experiment import (
                    validate_snapshot_history_state,
                )
                validate_snapshot_history_state(
                    value, variant=entry["variant"])
                results.append({"key": entry["key"], "status": "already_complete",
                                "run_dir": entry["run_dir"]})
                continue
            if not resume:
                raise ValueError("Incomplete state exists; use resume instead of "
                                 "overwriting: " + str(state))
        state_path = build_bundle(bundle, mode="v3", output=entry["run_dir"],
                                  resume=resume)
        value = read(state_path)
        if value.get("ablation_variant") != entry["variant"]:
            raise ValueError("Ablation state variant mismatch")
        if not value.get("complete"):
            results.append({"key": entry["key"], "status": "blocked",
                            "run_dir": entry["run_dir"],
                            "blocked": value.get("blocked")})
            continue
        results.append({"key": entry["key"], "status": "completed",
                        "run_dir": entry["run_dir"]})
    summary = {"schema": RESULTS_SCHEMA,
               "plan_hash": plan["plan_hash"], "results": results,
               "completed": sum(1 for row in results
                                if row["status"] in ("completed", "already_complete")),
               "blocked": [row for row in results if row["status"] == "blocked"]}
    write(Path(output) / "results.json", summary)
    return summary


BENCHMARK_SCHEMA = "exp002-benchmark-receipt-v1"


def _benchmark_receipt(path, expected_model=None):
    value = read(path)
    required = ("schema", "model_hash", "benchmark", "protocol_hash",
                "data_hash", "complete", "metrics")
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError("Benchmark receipt misses " + str(missing))
    if value["schema"] != BENCHMARK_SCHEMA:
        raise ValueError("Unsupported benchmark receipt schema")
    if value.get("complete") is not True:
        raise ValueError("Benchmark receipt is incomplete")
    if expected_model and value["model_hash"] != expected_model:
        raise ValueError("Benchmark receipt belongs to another model")
    if not isinstance(value["metrics"], dict) or not value["metrics"]:
        raise ValueError("Benchmark receipt has no metrics")
    body = {key: value[key] for key in value if key != "receipt_hash"}
    if value.get("receipt_hash") != digest(body):
        raise ValueError("Benchmark receipt hash changed")
    return value


def _benchmark_summary(plan):
    rows = []
    missing = []
    invalid = []
    for entry in plan["entries"]:
        run_dir = Path(entry["run_dir"])
        item = {"key": entry["key"], "model": entry["model"],
                "variant": entry["variant"], "initial": {}, "final": {}}
        stages = (("final",) if plan.get("benchmark_policy") == "final_only"
                  else ("initial", "final"))
        for stage in stages:
            path = run_dir / ("benchmark-" + stage + ".json")
            if not path.is_file():
                missing.append({"key": entry["key"], "stage": stage,
                                "reason": "receipt missing"})
                continue
            try:
                value = _benchmark_receipt(path)
                item[stage] = value["metrics"]
                item[stage + "_receipt_hash"] = value["receipt_hash"]
            except Exception as exc:
                invalid.append({"key": entry["key"], "stage": stage,
                                "error": str(exc)})
        if item["initial"] and item["final"]:
            item["delta"] = {key: float(item["final"][key]) - float(item["initial"][key])
                             for key in set(item["initial"]) & set(item["final"])}
        rows.append(item)
    complete = not missing and not invalid
    return {"rows": rows, "status": ("complete" if complete else
                                     "invalid" if invalid else "missing"),
            "missing": missing, "invalid": invalid}


def _cost_totals(rounds):
    totals = {}
    for item in rounds:
        path = item.get("cost_receipt")
        if not path or not Path(path).is_file():
            continue
        value = read(path)
        for key, amount in value.items():
            if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                totals[key] = totals.get(key, 0) + amount
    return totals


def summarize(plan_path, *, bundle_root, shared_root, output):
    plan = load_plan(plan_path)
    benchmark = _benchmark_summary(plan)
    benchmark_by_key = {row["key"]: row for row in benchmark["rows"]}
    rows = []
    for entry in plan["entries"]:
        state_path = Path(entry["run_dir"]) / "v3-state.json"
        row = {"key": entry["key"], "model": entry["model"],
               "variant": entry["variant"]}
        if not state_path.is_file():
            row.update({"status": "missing", "reason": "no state"})
            rows.append(row)
            continue
        state = read(state_path)
        rounds = state.get("rounds") or []
        dev_values = []
        for item in rounds:
            evidence = item.get("decision_evidence") or {}
            value = (evidence.get("after") or evidence.get("value")
                     if isinstance(evidence, dict) else None)
            if value is not None:
                dev_values.append(float(value))
        stage_rows = []
        evidence_root = pathlib.Path(entry["run_dir"]) / "evidence"
        for item in rounds:
            reports = sorted(evidence_root.glob(
                f"round-{int(item['round']):02d}/attempt-*/leval-report.json"))
            if reports:
                report = read(reports[-1])
                stage_rows.append(report.get("stage_completion"))
            else:
                stage_rows.append(None)
        shared = state.get("shared_init") if isinstance(state.get("shared_init"), dict) else {}
        row.update({
            "status": "complete" if state.get("complete") else "incomplete",
            "attempts": len(state.get("attempts") or []),
            "rounds": len(rounds),
            "selection_rules": sorted({str(item.get("selection_rule"))
                                       for item in rounds if item.get("selection_rule")}),
            "best_scores": [item.get("best_score") for item in rounds],
            "dev_values": dev_values,
            "dev_macro_mean": (sum(dev_values) / len(dev_values)
                               if dev_values else None),
            "stage_completion": stage_rows,
            "trace_enabled": bool(entry["trace_enabled"]),
            "shared_m0": (shared.get("m0") or {}).get("fingerprint"),
            "shared_s0": (shared.get("s0") or {}).get("s0_hash"),
            "cost_receipts": [item.get("cost_receipt_hash") for item in rounds
                              if item.get("cost_receipt_hash")],
            "cost": _cost_totals(rounds),
            "benchmark": benchmark_by_key.get(entry["key"], {}),
        })
        rows.append(row)
    benchmark_macro = None
    if benchmark["status"] == "complete":
        values = []
        for row in benchmark["rows"]:
            initial = row.get("initial") or {}
            final = row.get("final") or {}
            row["delta"] = {key: float(final[key]) - float(initial[key])
                            for key in set(initial) & set(final)}
            values.extend(float(final[key]) for key in final)
        if values:
            benchmark_macro = sum(values) / len(values)
    groups = {}
    for row in rows:
        if row.get("dev_macro_mean") is not None:
            groups.setdefault(row["variant"], []).append(row["dev_macro_mean"])
    macro = {variant: sum(values) / len(values)
             for variant, values in groups.items() if values}
    comparisons = {}
    for left, right in (("v1", "v0"), ("v3", "v3_no_trace"),
                        ("v3_no_trace", "v1")):
        if left in macro and right in macro:
            comparisons[left + "-" + right] = macro[left] - macro[right]
    report = {"schema": "exp002-ablation-summary-v2",
              "plan_hash": plan["plan_hash"], "rows": rows,
              "dev_macro": macro, "dev_comparisons": comparisons,
              "benchmark_macro": benchmark_macro,
              "benchmark_status": benchmark["status"],
              "benchmark_missing": benchmark["missing"],
              "shared_cost": "unavailable",
              "branch_cost_scope": "per-branch training cost receipts only",
              "independent_reproduction_cost": "unavailable",
              "benchmark_invalid": benchmark["invalid"],
              "note": "Development macro means only; final benchmark data is not available locally."}
    write(Path(output) / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--models", action="append", choices=MODELS)
    p.add_argument("--variants", action="append", choices=tuple(VARIANTS))
    p.add_argument("--root", default="runs/exp002-ablation")
    p.add_argument("--profile", choices=("full", "lora"), default="full")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("validate")
    p.add_argument("--plan", required=True)
    p = sub.add_parser("shared-init")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--program")
    p.add_argument("--bootstrap-bundle")
    p.add_argument("--bootstrap-output")
    p.add_argument("--site-module")
    p.add_argument("--skills", action="append", required=True)
    p.add_argument("--dev-per-skill", type=int, default=20)
    p.add_argument("--models-json")
    p.add_argument("--tokenizer")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-refresh-records", type=int, help="Optional S0 row cap; defaults to the training pool")
    p.add_argument("--max-context-tokens", type=int, help="Optional S0 total token cap across the training pool")
    p.add_argument("--test-profile", action="store_true")
    p.add_argument("--variants", action="append", choices=tuple(VARIANTS))
    p = sub.add_parser("preflight")
    p.add_argument("--plan", required=True)
    p.add_argument("--bundle-root", required=True)
    p.add_argument("--shared-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", action="append", choices=MODELS)
    p.add_argument("--variants", action="append", choices=tuple(VARIANTS))
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--bundle-root", required=True)
    p.add_argument("--shared-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", action="append", choices=MODELS)
    p.add_argument("--variants", action="append", choices=tuple(VARIANTS))
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("resume")
    p.add_argument("--plan", required=True)
    p.add_argument("--bundle-root", required=True)
    p.add_argument("--shared-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", action="append", choices=MODELS)
    p.add_argument("--variants", action="append", choices=tuple(VARIANTS))
    p = sub.add_parser("summary")
    p.add_argument("--plan", required=True)
    p.add_argument("--bundle-root", required=True)
    p.add_argument("--shared-root", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        value = expand(models=args.models, variants=args.variants, root=args.root,
                       profile=args.profile, seed=args.seed)
        print(json.dumps({"entries": [e["key"] for e in value["entries"]],
                          "plan": str(Path(args.root) / "plan.json")}))
    elif args.command == "validate":
        value = load_plan(args.plan)
        print(json.dumps({"entries": [e["key"] for e in value["entries"]]}))
    elif args.command == "shared-init":
        value = shared_init(args.plan, root=args.root, records_path=args.records,
                            skills=args.skills, program_path=args.program,
                            test_profile=args.test_profile,
                            dev_per_skill=args.dev_per_skill,
                            models_json=args.models_json,
                            variants=args.variants,
                            tokenizer=args.tokenizer, device=args.device,
                            max_refresh_records=args.max_refresh_records,
                            max_context_tokens=args.max_context_tokens,
                            bootstrap_bundle=args.bootstrap_bundle,
                            bootstrap_output=args.bootstrap_output,
                            site_module=args.site_module)
        print(json.dumps({"packages": value["packages"]}))
    elif args.command == "preflight":
        value = preflight(args.plan, bundle_root=args.bundle_root,
                          shared_root=args.shared_root, output=args.out,
                          models=args.models, variants=args.variants)
        print(json.dumps({"status": value["status"],
                          "checks": len(value["checks"])}))
    elif args.command == "summary":
        value = summarize(args.plan, bundle_root=args.bundle_root,
                          shared_root=args.shared_root, output=args.out)
        print(json.dumps({"dev_macro": value["dev_macro"],
                          "dev_comparisons": value["dev_comparisons"],
                          "benchmark_status": value["benchmark_status"]}))
    else:
        value = execute(args.plan, bundle_root=args.bundle_root,
                        shared_root=args.shared_root, output=args.out,
                        resume=(args.command == "resume" or args.resume),
                        models=args.models, variants=args.variants)
        print(json.dumps({"completed": value["completed"],
                          "blocked": value["blocked"],
                          "results": value["results"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
