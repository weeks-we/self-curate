"""Command line for the baseline subsystem.

    python -m self_curate.baselines status
    python -m self_curate.baselines audit   --pool DIR
    python -m self_curate.baselines plan    --config FILE --pool DIR --out DIR
    python -m self_curate.baselines select  --config FILE --pool DIR --method NAME --out DIR
    python -m self_curate.baselines simulate-online --config FILE --pool DIR --method uds --out DIR
    python -m self_curate.baselines matrix  --config FILE --out DIR

``select`` only runs CPU-side work.  Formal training/evaluation jobs are emitted
as JSON for the existing server backend; this CLI never starts a GPU itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import config as config_module
from . import registry
from .budget import Ledger, StepStopper, TokenStopper
from .common import digest, read_json, sha256_file, summarize_numbers, write_json, write_jsonl
from .contracts import Counts, SelectionReceipt
from .data import PoolView, development_split
from .errors import BaselineError, Codes
from .interfaces import Context
from .reporting import publish_selection, write_matrix_csv


# ---------------------------------------------------------------- helpers
def _emit(value, *, as_json=False):
    if as_json or not isinstance(value, str):
        print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(value)


def _context(config, pool, method, *, quota=None, devices=0):
    pool.require_token_lengths() if method == "length" else None
    quota = config_module.quotas(config, len(pool))["k"] if quota is None else quota
    return Context(
        method=method,
        profile=config["experiment"]["profile"],
        domain=pool.domain,
        model=config["experiment"].get("primary_model"),
        seed=int(config["experiment"]["seeds"][0]),
        quota=quota,
        pool_fingerprint=pool.fingerprint(),
        pool_rows=len(pool),
        config_hash=digest(config),
        budget=config["budget"],
        devices=devices,
        synthetic=None,
    )


def _synthetic_features(pool):
    """Deterministic stand-ins for precomputed features.  Marked synthetic."""

    def value(name, sample_id):
        raw = int(digest({"feature": name, "id": sample_id})[:12], 16)
        return raw / float(16**12)

    return {
        "ifd": {i: 0.4 + 1.2 * value("ifd", i) for i in pool.ids},
        "varentropy": {i: value("varentropy", i) for i in pool.ids},
        "ngram_entropy": {i: value("ngram_entropy", i) for i in pool.ids},
        "action_object_branching": {i: value("aob", i) for i in pool.ids},
        "_synthetic": True,
    }


def _load_features(path, pool):
    payload = read_json(path)
    if payload.get("synthetic") is True:
        raise BaselineError(Codes.INVALID_CONFIG, "Synthetic feature files are not accepted as real features", path=str(path))
    features = {}
    for name, value in (payload.get("features") or {}).items():
        if isinstance(value, dict):
            features[name] = {k: float(v) for k, v in value.items() if k in pool}
        elif isinstance(value, str):
            rows = [json.loads(line) for line in Path(value).read_text(encoding="utf-8").splitlines() if line.strip()]
            features[name] = {row["sample_id"]: float(row["value"]) for row in rows}
        else:
            raise BaselineError(Codes.INVALID_CONFIG, "Unsupported feature block", feature=name)
    if not features:
        raise BaselineError(Codes.INVALID_CONFIG, "Feature file has no features", path=str(path))
    return features


def _load_feature_manifest(path, pool, *, method, config, expected_model_hash=None):
    from . import feature_manifest

    pool_tokenizer = pool.manifest.get("tokenizer_hash")
    expected = {
        "method": method,
        "pool_fingerprint": pool.fingerprint(),
    }
    first = pool.example(pool.ids[0])
    if isinstance(pool_tokenizer, str):
        expected["tokenizer_hash"] = pool_tokenizer
    elif isinstance(first.tokenizer_hash, str):
        expected["tokenizer_hash"] = first.tokenizer_hash
    if isinstance(first.length_tokenization, dict) and isinstance(first.length_tokenization.get("template_hash"), str):
        expected["template_hash"] = first.length_tokenization["template_hash"]
    if (config.get("approvals") or {}).get("approved") and ("tokenizer_hash" not in expected or "template_hash" not in expected):
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Approved feature selection needs system-held tokenizer/template identities from the frozen pool",
        )
    block = (config.get("methods") or {}).get(method) or {}
    projection = block.get("projection") or {}
    if projection.get("dimension") is not None or projection.get("seed") is not None:
        expected["projection"] = {
            "dimension": projection.get("dimension", block.get("projection_dim")),
            "seed": projection.get("seed", block.get("projection_seed")),
        }
    if config.get("training", {}).get("max_seq_length") is not None:
        expected["max_length"] = config["training"]["max_seq_length"]
    expected["feature_dtype"] = "float32"
    expected["projection_dtype"] = "float32"
    if method == "less":
        expected["mask"] = "assistant_only"
        expected["reduction"] = "token_mean"
        expected["gradient_type"] = block.get("train_gradient_type", "adam")
    else:
        expected["mask"] = "generated_answer_only"
        expected["reduction"] = "token_sum"
        expected["gradient_type"] = "policy_reward"
        expected["mc"] = 20
        expected["do_normalize"] = bool(block.get("do_normalize", False))
        expected["policy"] = block.get("policy_variant", "vanilla")
    primary = config.get("experiment", {}).get("primary_model")
    model = (config.get("models") or {}).get(primary) or {}
    expected_hash = expected_model_hash or model.get("model_hash")
    if expected_hash:
        expected["model_hash"] = expected_hash
    elif (config.get("approvals") or {}).get("approved"):
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Approved feature selection needs the system-held expected model hash",
        )
    return feature_manifest.load(path, pool, method=method, expected=expected)


# ---------------------------------------------------------------- commands
def cmd_status(args):
    table = registry.table()
    if args.json:
        _emit({"methods": table, "upstream": {k: {"repo": v[0], "commit": v[1]} for k, v in registry.UPSTREAM.items()}}, as_json=True)
        return 0
    width = max(len(row["name"]) for row in table)
    print(f"{'method'.ljust(width)}  {'family':8} {'track':5} {'status':16} table")
    for row in table:
        print(f"{row['name'].ljust(width)}  {row['family']:8} {row['track']:5} {row['status']:16} {row['table']}")
    blocked = registry.blocked()
    if blocked:
        print("\nblocked until their assets exist:")
        for name, requires in blocked.items():
            print(f"  {name}: {', '.join(requires)}")
    print("\nupstream pins:")
    for name, (repo, commit) in registry.UPSTREAM.items():
        print(f"  {name}: {repo} @ {commit or 'CLI version pinned at run time'}")
    return 0


def cmd_audit(args):
    pool = PoolView.load(args.pool)
    report = {
        "pool": str(pool.root),
        "domain": pool.domain,
        "rows": len(pool),
        "fingerprint": pool.fingerprint(),
        "length_audit": pool.length_audit(),
        "skills": sorted({skill for example in pool.examples() for skill in example.skills}),
        "manifest": {k: pool.manifest.get(k) for k in ("domain", "count", "coverage", "tokenized", "max_length", "preview", "pool_sha256")},
    }
    if args.dev_per_skill:
        report["selection_dev"] = development_split(pool, args.dev_per_skill, args.dev_seed or 20261121)
    if args.config:
        config = config_module.load(args.config)
        report["config"] = {
            "hash": digest(config),
            "pending": config_module.pending(config),
            "quotas": config_module.quotas(config, len(pool)),
            "blocking": config_module.blocking_nulls(config, method=args.method),
        }
    if args.out:
        write_json(Path(args.out) / "pool_audit.json", report)
    _emit(report, as_json=args.json)
    return 0


def cmd_plan(args):
    pool = PoolView.load(args.pool)
    config = config_module.load(args.config)
    out = Path(args.out)
    resolved = config_module.resolve(config, out, method=args.method)
    quotas = config_module.quotas(config, len(pool))
    methods = args.methods.split(",") if args.methods else config["methods"]["enabled"]
    plan = {
        "schema": "baseline-plan-v1",
        "pool": {"path": str(pool.root), "rows": len(pool), "fingerprint": pool.fingerprint(), "domain": pool.domain},
        "quotas": quotas,
        "profile": config["experiment"]["profile"],
        "seeds": config["experiment"]["seeds"],
        "models": config["models"],
        "methods": [
            {
                "name": name,
                "track": registry.get(name).track,
                "status": registry.get(name).status,
                "adapter": registry.get(name).adapter,
                "upstream_commit": registry.get(name).commit,
                "requires": list(registry.get(name).requires),
                "configured": config["methods"].get(name),
            }
            for name in methods
        ],
        "reused_results": config["experiment"].get("reused_results") or [],
        "training_reference": {
            "epochs_static": config["training"].get("epochs_static"),
            "response_only_loss": config["training"].get("response_only_loss"),
            "packing": config["training"].get("packing"),
        },
        "resolved": resolved,
        "approvals": config["approvals"],
    }
    write_json(out / "plan.json", plan)
    _emit(plan, as_json=True)
    return 0


def _selector(method, config, pool, args):
    block = config_module.method_config(config, method)
    if method == "full":
        return registry.build("full")
    if method == "random_static":
        return registry.build("random_static", seed=config["experiment"]["seeds"][0])
    if method == "length":
        return registry.build("length")
    if method == "ppl_static":
        if not args.nll_cache:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "ppl_static needs --nll-cache")
        return registry.build("ppl_static", nll_path=args.nll_cache, expected_producer=block.get("expected_producer") or {})
    if method == "superfiltering":
        kind = (block.get("scorer") or {}).get("kind")
        if kind == "synthetic":
            if config["approvals"]["approved"]:
                raise BaselineError(Codes.INVALID_CONFIG, "Synthetic IFD scorer is not allowed in an approved config")
            from .superfiltering.scorer import SyntheticScorer

            spec = block.get("scorer") or {}
            scorer = SyntheticScorer(
                difficulty_gain=float(spec.get("difficulty_gain", 0.0)),
                mismatch=bool(spec.get("token_count_mismatch_demo", False)),
            )
        elif kind == "torch":
            from .superfiltering.scorer import TorchCausalLMScorer

            spec = block["scorer"]
            scorer = TorchCausalLMScorer(
                spec["model_path"],
                revision=spec.get("revision"),
                max_length=spec.get("max_length") or 1024,
                dtype=spec.get("dtype") or "bfloat16",
                device=spec.get("device") or "cpu",
                over_length_policy=spec.get("over_length_policy") or "reject",
            )
        else:
            raise BaselineError(Codes.INVALID_CONFIG, "superfiltering.scorer.kind must be torch or synthetic")
        return registry.build(
            "superfiltering",
            scorer=scorer,
            threshold=block.get("ifd_threshold", 1.0),
            prompt_template=block.get("prompt_template", "pool_user"),
            direct_span_policy=block.get("direct_span_policy", "full_answer"),
            max_token_count_delta=int(block.get("max_token_count_delta", 1)),
        )
    if method in ("less", "nice"):
        if not args.features_manifest:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                f"{method} needs cached gradient features (--features-manifest); this CLI does not compute them",
            )
        payload = _load_feature_manifest(args.features_manifest, pool, method=method, config=config,
                                         expected_model_hash=getattr(args, "expected_model_hash", None))
        if method == "less":
            return registry.build(
                "less",
                training_features=payload["training"],
                dev_features=payload["dev"],
                checkpoints=payload["checkpoints"],
                checkpoint_weights=payload["manifest"].get("weights"),
                average_learning_rates=payload["manifest"].get("average_learning_rates"),
                weight_rule=payload["weight_rule"],
                gradient_type=payload["gradient_type"],
                feature_normalization=payload["normalization"],
                feature_meta=payload["meta"],
                aggregation=block.get("aggregation", "mean_then_max"),
            )
        return registry.build(
            "nice",
            training_features=payload["training"],
            dev_features=payload["dev"],
            checkpoints=payload["checkpoints"],
            checkpoint_weights=payload["weights"],
            reward_diagnostics=payload["reward_diagnostics"] or {},
            policy_variant=payload["policy_variant"],
            do_normalize=payload["do_normalize"],
            mc_samples=payload["mc_samples"],
            sign_check=payload["sign_check"],
        )
    if method == "autoselection_k":
        if not getattr(args, "mock", False):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Formal AutoSelection needs the candidate-SFT broker and a controller-backed proposer; "
                "the CLI mock path is explicit only (--mock) and is not an experiment",
            )
        if config["approvals"]["approved"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Mock AutoSelection is forbidden in an approved config")
        features = _load_features(args.features, pool) if args.features else _synthetic_features(pool)
        if features.pop("_synthetic", False) and config["approvals"]["approved"]:
            raise BaselineError(Codes.INVALID_CONFIG, "Synthetic features are not allowed in an approved config")
        from .autoselection.evaluator_bridge import MockEvaluator
        from .autoselection.search import LocalEditProposer

        evaluator = MockEvaluator(seed=config["experiment"]["seeds"][0])
        evaluations = int(block.get("max_evaluations") or config["budget"].get("search_full_evaluations") or 3)
        return registry.build(
            "autoselection_k",
            pool=pool,
            features=features,
            evaluator=evaluator,
            k=config_module.quotas(config, len(pool))["k"],
            seed=config["experiment"]["seeds"][0],
            max_evaluations=evaluations,
            proposer=LocalEditProposer(seed=config["experiment"]["seeds"][0]),
            controller_model_id=None,
            sae_path=block.get("sae_path"),
            allow_local_edit_mock=True,
        )
    raise BaselineError(Codes.NOT_RUN, "Method has no static selection entry point", method=method)


def guard_formal_autoselection(config, *, deterministic=False, features=None, evaluator=None, agents=None):
    """Reject declared test doubles before the formal entry can publish or spend."""
    if not config["approvals"]["approved"]:
        return
    if deterministic:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Deterministic AutoSelection agents are forbidden in the formal entry")
    if isinstance(features, dict) and (features.get("synthetic") is True or features.get("_synthetic") is True):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Synthetic AutoSelection features are forbidden in the formal entry")
    if evaluator is not None and getattr(evaluator, "synthetic", False):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Synthetic AutoSelection evaluator is forbidden in the formal entry")
    if agents is not None:
        for name in ("action", "feedback", "selection"):
            agent = agents.get(name)
            if (agent is None or getattr(agent, "synthetic", False)
                or type(agent).__name__ in ("DeterministicAction", "DeterministicFeedback", "DeterministicSelection")):
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal AutoSelection needs non-test agents", agent=name)


def cmd_api_preflight(args):
    """Validate non-secret API configuration; never print or read a secret value."""
    from . import api_config

    dotenv = api_config.load_dotenv(args.env_file)
    config = config_module.load(args.config)
    report = api_config.preflight(config, require_keys=args.require_keys, check_cli=args.check_cli)
    report["dotenv"] = dotenv
    report["secrets_printed"] = False
    _emit(report, as_json=True)
    return 0 if report["ready"] else 2


def _load_autoselection_features(config, pool, *, features_manifest=None, features_path=None):
    """Load the versioned AutoSelection manifest or the explicit test-only dict."""
    from .autoselection import features as autoselection_features

    if features_manifest:
        first = pool.example(pool.ids[0])
        tokenizer_hash = pool.manifest.get("tokenizer_hash") or getattr(first, "tokenizer_hash", None)
        template_hash = None
        if isinstance(first.length_tokenization, dict):
            template_hash = first.length_tokenization.get("template_hash")
        primary = config["experiment"].get("primary_model")
        model_hash = ((config.get("models") or {}).get(primary) or {}).get("model_hash")
        approved = bool((config.get("approvals") or {}).get("approved"))
        if approved and not (tokenizer_hash and template_hash):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Approved AutoSelection needs system-held tokenizer/template identities",
            )
        payload = autoselection_features.load_manifest(
            features_manifest, pool, formal=approved,
            expected_model=model_hash, expected_tokenizer=tokenizer_hash,
            expected_template=template_hash,
        )
        if approved:
            dependent = [name for name, block in payload["features"].items()
                         if block.get("model_dependent")]
            if dependent and not model_hash:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Approved model-dependent features need the system-held model hash",
                    features=dependent,
                )
        return payload
    if features_path:
        if (config.get("approvals") or {}).get("approved"):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Approved AutoSelection accepts only the versioned feature manifest",
            )
        return read_json(features_path)
    raise BaselineError(
        Codes.BLOCKED_RESOURCE,
        "AutoSelection needs --features-manifest; a bare feature dictionary is test-only",
    )


def cmd_autoselection_run(args):
    """Formal AutoSelection entry: official agents + budget + candidate-SFT broker."""
    import importlib

    from . import api_config
    from .autoselection.controller import ControllerProposer
    from .autoselection.recipe import ENABLED
    from .autoselection.runner import AutoSelectionRunner

    api_config.load_dotenv(args.env_file)
    config = config_module.load(args.config)
    guard_formal_autoselection(config, deterministic=args.allow_deterministic_agents)
    config_module.require_resolved(config, method="autoselection_k")
    if not config["approvals"]["approved"]:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Formal AutoSelection needs an approved config")
    if config["approvals"]["approved"] and os.environ.get("SELF_CURATE_OFFLINE_OPENAI") == "1":
        raise BaselineError(Codes.BLOCKED_RESOURCE, "The offline OpenAI shim is test-only and cannot enter the formal AutoSelection entry")
    pool = PoolView.load(args.pool)
    features = _load_autoselection_features(
        config, pool, features_manifest=args.features_manifest, features_path=args.features,
    )
    guard_formal_autoselection(config, features=features)
    if not isinstance(features, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Features must be a JSON object keyed by feature name")
    from . import opencode_go
    if opencode_go.enabled(config):
        if args.controller_model or args.controller_base_url:
            raise BaselineError(Codes.INVALID_CONFIG, "Go short-test model/endpoint overrides are disabled")
        config = opencode_go.resolve_catalog(config, args.out)
    api = api_config.autoselection_config(
        config,
        model_id=args.controller_model,
        base_url=args.controller_base_url,
    )
    model_id = api["model_id"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from .autoselection.llm_budget import ApiBudget, BudgetedController

    budget = ApiBudget.from_config(config, model_id=model_id, ledger_path=out / "api-ledger.jsonl")
    if opencode_go.enabled(config):
        budget.default_headers = opencode_go.headers(opencode_go.session_id(out))
        budget.provider = "opencode_go"
    ledger = budget.ledger
    broker_module = importlib.import_module(args.broker_module)
    if not hasattr(broker_module, "build_evaluator"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Broker module exposes no build_evaluator()")
    evaluator = broker_module.build_evaluator(config=config, pool=pool, ledger=ledger, resume=bool(args.resume))
    guard_formal_autoselection(config, evaluator=evaluator)
    max_evaluations = int(args.max_evaluations if args.max_evaluations is not None else api["max_evaluations"])
    n_lhs_seeds = int(args.n_lhs_seeds if args.n_lhs_seeds is not None else api["n_lhs_seeds"])
    stagnation = int(args.stagnation_patience if args.stagnation_patience is not None else api["stagnation_patience"])
    if max_evaluations < 1 or n_lhs_seeds < 1 or stagnation < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "AutoSelection search parameters must be positive")
    if args.engine == "upstream":
        if args.allow_deterministic_agents:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Deterministic AutoSelection agents are forbidden in the formal entry")
        from .autoselection.upstream_mcts import BrokerBackedEvaluator, UpstreamMCTSRunner, load_upstream

        upstream = load_upstream()
        records = []
        for line in (Path(pool.root) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        agents = importlib.import_module(args.agents_module or "self_curate.baselines.autoselection.agents_factory")
        built = agents.build_agents(
            config=config,
            model_id=model_id,
            base_url=api["base_url"],
            api_key=os.environ.get(api["api_key_env"]),
            budget=budget,
        )
        guard_formal_autoselection(config, agents=built)
        runner = UpstreamMCTSRunner(
            records=records,
            pool_ids=list(pool.ids),
            pool_fingerprint=pool.fingerprint(),
            output=out,
            features=features,
            evaluator=BrokerBackedEvaluator(broker=evaluator, EvalResult=upstream["EvalResult"]),
            action_generator=built.get("action"),
            feedback_llm=built.get("feedback"),
            selection_llm=built.get("selection"),
            max_evaluations=max_evaluations,
            quota=config_module.quotas(config, len(pool))["k"],
            n_lhs_seeds=n_lhs_seeds,
            stagnation_patience=stagnation,
            k_exploration=float(args.k_exploration),
            seed=args.seed,
            resume=bool(args.resume),
        )
        result = runner.run()
        _emit(
            {
                "status": "completed",
                "engine": "upstream_mcts",
                "evaluated": result["engine"].completed_evaluations,
                "selection": result["selection"],
                "synthetic": result["selection"]["metadata"].get("synthetic", False),
                "api_ledger": str((out / "api-ledger.jsonl").resolve()),
                "api_spent": budget.spent(),
            },
            as_json=True,
        )
        return 0
    controller_module = importlib.import_module(args.controller_module or "self_curate.baselines.autoselection.openai_controller")
    complete = getattr(controller_module, "complete", None)
    if complete is None and hasattr(controller_module, "build_controller"):
        complete = controller_module.build_controller(model_id, base_url=api["base_url"])
    if not callable(complete):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Controller module exposes no complete() callable")
    complete = BudgetedController(complete, budget=budget, model_id=model_id)
    proposer = ControllerProposer(complete, model_id=model_id, catalog=list(ENABLED))
    runner = AutoSelectionRunner(
        pool=pool,
        features=features,
        evaluator=evaluator,
        proposer=proposer,
        k=config_module.quotas(config, len(pool))["k"],
        seed=args.seed,
        max_evaluations=max_evaluations,
        output=out,
        ledger=ledger,
        resume=bool(args.resume),
    )
    result = runner.run()
    _emit(
        {
            "status": "completed",
            "evaluated": result["search"]["evaluated"],
            "selection": result["selection"],
            "synthetic": result["search"]["best"].get("synthetic", False),
            "api_ledger": str((out / "api-ledger.jsonl").resolve()),
            "api_spent": budget.spent(),
        },
        as_json=True,
    )
    return 0


def cmd_claude_selection(args):
    """One-time Claude Code fixed-pool selection through the real CLI."""
    from . import api_config
    from .claude_code.launcher import ClaudeCodeAgent
    from .claude_code.prompt_template import render_task
    from .claude_code.workspace import materialize
    from .reuse import selection_identity
    from .selection_artifact import publish_selection_artifact

    api_config.load_dotenv(args.env_file)
    config = config_module.load(args.config)
    config_module.production_gate(config, method="claude_code_fixed_pool", action="select")
    pool = PoolView.load(args.pool)
    k = config_module.quotas(config, len(pool))["k"]
    from . import opencode_go
    if opencode_go.enabled(config):
        config = opencode_go.resolve_catalog(config, args.out)
    api = api_config.claude_config(config)
    if int(api["max_evaluations"] or 0) == 0 and not args.include_answers:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "File-only Claude selection needs --include-answers on a bounded pool; no sample broker is connected")
    out = Path(args.out)
    workspace = Path(args.workspace or (out / "workspace"))
    features = read_json(args.features) if args.features else {}
    task_text = render_task(
        domain=pool.domain,
        student_id=config["experiment"].get("primary_model") or "student",
        pool_rows=len(pool),
        k=k,
        max_evaluations=int(api["max_evaluations"] or 0),
        max_reads=int(api["max_reads"]),
        dev_metric=args.dev_metric,
        output_file="output/selection.json",
        max_cost_usd=api["max_cost_usd"],
    )
    materialize(workspace, pool, k=k, features=features, task_text=task_text,
                include_answers=bool(args.include_answers),
                forbidden_paths=args.forbidden or ())
    agent = ClaudeCodeAgent(
        workspace=workspace, model_id=api["model_id"], cli_path=api["cli_path"],
        max_turns=int(api["max_turns"]), max_cost_usd=api["max_cost_usd"],
        max_searches=int(api["max_searches_per_dataset"] or 1),
        max_input_tokens=api["max_input_tokens"], max_output_tokens=api["max_output_tokens"],
        forbidden_paths=args.forbidden or (),
        env_keys=(api["api_key_env"],),
        process_env=opencode_go.claude_environment(config, out),
        provider="opencode_go" if opencode_go.enabled(config) else "anthropic",
    )
    record = agent.run(task_text, run_dir=out / "run")
    selection_path = workspace / "output" / "selection.json"
    if not selection_path.is_file():
        raise BaselineError(Codes.NOT_RUN, "Claude CLI produced no selection.json", path=str(selection_path))
    value = read_json(selection_path)
    ids = value.get("ids")
    if not isinstance(ids, list) or len(ids) != k or len(set(ids)) != k or set(ids) - set(pool.ids):
        raise BaselineError(Codes.INFEASIBLE_QUOTA, "Claude selection is not an exact-K pool subset", expected=k,
                            actual=len(ids) if isinstance(ids, list) else None)
    identity = selection_identity(
        pool_sha256=pool.fingerprint(), selected_ids=ids, quota=k,
        method="claude_code_fixed_pool", algorithm="claude_code_agent",
        scorer={"model_id": api["model_id"], "cli_version": record.get("cli", {}).get("version")},
        tokenizer_hashes=tuple(pool.manifest.get("tokenizer_hashes") or ()),
        template_hash=pool.manifest.get("template_hash"),
        extra={"selection_scope": "per_dataset_once", "model_dependence": "none"},
    )
    published = publish_selection_artifact(out / "selection", ids=ids, identity=identity,
                                           method="claude_code_fixed_pool",
                                           metadata={"synthetic": False, "model_id": api["model_id"]})
    write_json(out / "claude-receipt.json", {
        "schema": "claude-selection-receipt-v1",
        "status": "completed",
        "synthetic": False,
        "model_id": api["model_id"],
        "cli": record.get("cli"),
        "run": record,
        "identity_hash": identity["identity_hash"],
        "selection": published,
        "budget": {"max_turns": api["max_turns"], "max_cost_usd": api["max_cost_usd"],
                   "max_reads": api["max_reads"], "max_input_tokens": api["max_input_tokens"],
                   "max_output_tokens": api["max_output_tokens"]},
    })
    _emit({"selection": published, "receipt": str((out / "claude-receipt.json").resolve())}, as_json=True)
    return 0


def cmd_select(args):
    pool = PoolView.load(args.pool)
    config = config_module.load(args.config)
    method = args.method
    spec = registry.get(method)
    if method in ("base", "uds", "random_dynamic", "fixed_policy_refresh", "frozen_controller"):
        raise BaselineError(Codes.NOT_RUN, "Method does not produce a static subset", method=method)
    if method == "full":
        quota = len(pool)
    else:
        quota = config_module.quotas(config, len(pool))["k"]
    ctx = _context(config, pool, method, quota=quota)
    if config["approvals"]["approved"]:
        config_module.require_resolved(config, method=method)
    else:
        blocking = config_module.blocking_nulls(config, method=method)
        print(f"[dry-run] {len(blocking)} blocking unresolved field(s) for {method}", file=sys.stderr)

    out = Path(args.out)
    ledger = Ledger(out / "budget_ledger.jsonl", run_id=f"{method}-{ctx.seed}", require_lock=True)
    selector = _selector(method, config, pool, args)
    with ledger.exclusive():
        with ledger.stage("proxy_scoring", gpu_count=0):
            selector.prepare(ctx)
            scores = selector.score(pool, ctx)
        with ledger.stage("matching", candidate_unique_ids=len(pool)):
            selection = selector.select(scores, pool, ctx)
        ids = tuple(selection.ids)
        if set(ids) - set(pool.ids):
            raise BaselineError(Codes.INTEGRITY, "Selector returned IDs outside the pool")
        if len(set(ids)) != len(ids):
            raise BaselineError(Codes.INTEGRITY, "Selector returned duplicate IDs")
        if method != "full" and len(ids) != quota:
            raise BaselineError(Codes.INFEASIBLE_QUOTA, "Selection does not fill the quota", got=len(ids), quota=quota)
        from .costs import cost_report

        report = cost_report(ledger.rows())

    counts = selection.counts
    response_tokens = sum((pool.answer_tokens(i) or 0) for i in ids)
    search_metrics = None
    if getattr(selector, "result", None):
        result = selector.result
        search_metrics = {
            "evaluations": result["evaluated"],
            "max_evaluations": result["max_evaluations"],
            "invalid_candidates": result["invalid_candidates"],
            "invalid_rate": (result["invalid_candidates"] / max(1, result["invalid_candidates"] + result["evaluated"])),
            "reseeds": result["reseeds"],
            "search_hash": result["search_hash"],
            "best_recipe": result["best"]["recipe"],
            "synthetic_evaluator": bool(result["best"].get("synthetic")),
        }
    receipt = SelectionReceipt(
        method=method,
        profile=config["experiment"]["profile"],
        domain=pool.domain,
        model=config["experiment"]["primary_model"],
        seed=ctx.seed,
        quota=quota,
        pool_hash=pool.fingerprint(),
        pool_rows=len(pool),
        scores_hash=scores.checksum(),
        selection_mode=getattr(selector, "selection_mode", spec.track),
        upstream_commit=spec.commit,
        config_hash=ctx.config_hash,
        ids=ids,
        counts=Counts(
            candidate_unique_ids=max(counts.candidate_unique_ids, len(pool)),
            selected_unique_ids=len(ids),
            trained_unique_ids=0,
            trained_example_presentations=0,
            trained_response_tokens=0,
            trained_total_tokens=0,
            scored_tokens=counts.scored_tokens,
            optimizer_steps=0,
        ),
        costs={
            # Wall-clock fields stay in metrics.json; the receipt hash must be
            # replayable, so only deterministic counters enter it.
            "selection": {k: v for k, v in report["cold_end_to_end"].items() if k != "wall_seconds"},
            "selected_response_tokens_if_one_epoch": response_tokens,
            "cache_hit_rows": sum(1 for row in ledger.rows() if row.get("cache_hit") is True),
        },
        deviations=selection.deviations,
        artifacts={**selection.artifacts, "receipt_scope": "selection_only_not_training"},
    ).to_dict()
    metrics = {
        "selection": {
            "ids": len(ids),
            "pool": len(pool),
            "ratio": len(ids) / len(pool),
            "selected_answer_tokens": response_tokens,
            "score_summary": summarize_numbers([scores.score(i) for i in ids]),
            "invalid": scores.invalid_counts(pool.ids),
        },
        "search": search_metrics,
        "costs": report,
        "training_executed": False,
        "note": "Selection receipt only; no training or benchmark result is implied.",
    }
    body = publish_selection(
        out,
        ctx=ctx,
        receipt=receipt,
        scores=scores,
        deviations=selection.deviations,
        metrics=metrics,
        extra={"synthetic_features": bool(args.features is None and method == "autoselection_k")},
    )
    from .reuse import selection_identity
    from .selection_artifact import publish_selection_artifact

    identity = selection_identity(
        pool_sha256=pool.fingerprint(),
        selected_ids=ids,
        quota=quota,
        method=method,
        algorithm=getattr(selector, "selection_mode", spec.track),
        scorer=spec.name,
        tokenizer_hashes=pool.manifest.get("tokenizer_hashes") or (),
        template_hash=pool.manifest.get("template_hash"),
        extra={"profile": config["experiment"]["profile"]},
    )
    artifact = publish_selection_artifact(
        Path(out) / "selection",
        ids=ids,
        identity=identity,
        method=method,
        metadata={"receipt_hash": body.get("complete_hash"), "synthetic": bool(args.features is None and method == "autoselection_k")},
    )
    _emit({"status": "completed", "output": str(out), "selected": len(ids), "complete_hash": body["complete_hash"]}, as_json=True)
    return 0


def cmd_simulate_online(args):
    """Exercise an online selector against synthetic logits.  Never an experiment."""

    pool = PoolView.load(args.pool)
    config = config_module.load(args.config)
    method = args.method
    if config["approvals"]["approved"]:
        raise BaselineError(Codes.INVALID_CONFIG, "Synthetic online simulation is forbidden in an approved config")
    seed = int(config["experiment"]["seeds"][0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(pool.ids)
    rng = np.random.Generator(np.random.PCG64(seed))
    batch = int(args.batch)
    steps = int(args.steps)
    vocab, seq_len = int(args.vocab), int(args.seq_len)
    ledger = Ledger(out / "budget_ledger.jsonl", run_id=f"{method}-sim")
    trace = []
    if method == "uds":
        from .uds.trainer_adapter import UDSSelector

        selector = UDSSelector(
            max_seq_len=seq_len,
            vocab_size=vocab,
            queue_size=min(1024, 8 * batch),
            k_base=max(1, int(round(batch * config["data"]["selection_ratio"]))),
            seed=seed,
            start_sampling_step=0,
        )
        stopper = TokenStopper(int(args.token_budget)) if args.token_budget else None
        for step in range(steps):
            if stopper is not None and stopper.closed:
                break
            candidate_ids = [ids[(step * batch + offset) % len(ids)] for offset in range(batch)]
            logits = rng.normal(size=(batch, seq_len, vocab)).astype(np.float32)
            with ledger.stage("proxy_scoring", gpu_count=0, candidate_unique_ids=batch):
                selected, meta = selector.select_indices(logits, sample_ids=candidate_ids, step=step)
            selected_ids = [candidate_ids[i] for i in selected]
            # Budget counts *selected* answer tokens, not the candidate forward.
            tokens = sum(pool.answer_tokens(i) or 1 for i in selected_ids)
            decision = "run" if stopper is None else stopper.admit(tokens)
            if decision == "stop":
                meta = {**meta, "stopped_before_update": True}
                trace.append({"step": step, "selected": selected_ids, "trained": False, "meta": meta})
                break
            if stopper is not None:
                stopper.commit(tokens)
            with ledger.stage(
                "candidate_sft",
                trained_example_presentations=len(selected_ids),
                selected_unique_ids=len(set(selected_ids)),
                response_tokens=tokens,
                optimizer_steps=1,
            ):
                trace.append({"step": step, "selected": selected_ids, "trained": True, "meta": meta})
        state = selector.state_dict()
        write_json(out / "selector_state.json", {**state, "queue": {**state["queue"], "storage": "omitted_synthetic"}})
        counts = selector.counts()
    elif method == "random_dynamic":
        from .controls.random_dynamic import RandomDynamicSelector

        k = max(1, int(round(batch * config["data"]["selection_ratio"])))
        selector = RandomDynamicSelector(k_per_batch=k, seed=seed)
        stopper = TokenStopper(int(args.token_budget)) if args.token_budget else None
        for step in range(steps):
            if stopper is not None and stopper.closed:
                break
            candidate_ids = [ids[(step * batch + offset) % len(ids)] for offset in range(batch)]
            selected, meta = selector.select(candidate_ids, step=step)
            if not selected:
                trace.append({"step": step, "selected": [], "trained": False, "meta": meta})
                break
            tokens = sum(pool.answer_tokens(i) or 1 for i in selected)
            decision = "run" if stopper is None else stopper.admit(tokens)
            if decision == "stop":
                trace.append({"step": step, "selected": selected, "trained": False, "meta": meta})
                break
            if stopper is not None:
                stopper.commit(tokens)
            with ledger.stage(
                "candidate_sft",
                trained_example_presentations=len(selected),
                selected_unique_ids=len(set(selected)),
                response_tokens=tokens,
                optimizer_steps=1,
            ):
                trace.append({"step": step, "selected": selected, "trained": True, "meta": meta})
        counts = Counts(
            candidate_unique_ids=len(selector.seen),
            selected_unique_ids=len(selector.seen),
            trained_unique_ids=len(selector.seen),
            trained_example_presentations=selector.presentations,
        )
    else:
        raise BaselineError(Codes.NOT_RUN, "simulate-online supports uds and random_dynamic only", method=method)
    write_jsonl(out / "selection_trace.jsonl", trace)
    write_json(
        out / "metrics.json",
        {
            "synthetic": True,
            "method": method,
            "steps": len(trace),
            "counts": counts.to_dict(),
            "note": "Synthetic logits/IDs. Engineering check only; not a method result.",
        },
    )
    _emit({"status": "synthetic_only", "steps": len(trace), "output": str(out)}, as_json=True)
    return 0


def cmd_lock(args):
    from . import offline
    from .upstream import refresh

    offline.require_network_allowed("refresh_upstream_lock")
    try:
        lock = refresh(args.out, timeout=args.timeout)
    except BaselineError as exc:
        _emit({"status": "incomplete", **exc.to_dict()}, as_json=True)
        return 2
    _emit(
        {
            "status": "updated",
            "out": str(args.out),
            "repositories": list(lock["repositories"]),
            "sha256_persisted": lock["verification"]["sha256_persisted"],
        },
        as_json=True,
    )
    return 0


def cmd_canonicalize(args):
    from .canonical import export, verify

    manifest = export(args.pool, args.out, verifier_root=args.verifier_root)
    verified = verify(args.out)
    _emit(
        {
            "status": "completed",
            "out": str(args.out),
            "rows": verified["rows"],
            "problem_groups": verified["problem_groups"],
            "verifier_coverage": verified["verifier_coverage"],
            "canonical_id": manifest["canonical_id"],
        },
        as_json=True,
    )
    return 0


def cmd_costs(args):
    from .costs import cost_report

    ledger = Ledger(args.ledger)
    shared = [s for s in (args.shared or "").split(",") if s]
    report = cost_report(ledger.rows(), shared_stages=shared, amortization=args.amortization)
    if args.out:
        write_json(Path(args.out) / "cost_report.json", report)
    _emit(report, as_json=True)
    return 0


def cmd_doctor(args):
    """One screen of what is available here and what is still blocked."""
    import importlib.util
    import shutil

    from . import evaluation, offline

    def module_state(name):
        try:
            return "present" if importlib.util.find_spec(name) is not None else "missing"
        except (ImportError, ValueError):
            return "missing"

    report = {
        "python": sys.version.split()[0],
        "numpy": module_state("numpy"),
        "torch": module_state("torch"),
        "transformers": module_state("transformers"),
        "claude_cli": shutil.which("claude") or None,
        "docker": shutil.which("docker") or None,
        "offline": offline.describe(),
        "evaluation": evaluation.availability(),
        "upstream_lock": None,
        "deployment": None,
        "config": None,
        "pool": None,
    }
    lock_path = Path(os.environ.get("SELF_CURATE_BASELINES_LOCK", "docs/baselines/upstream.lock.json"))
    if lock_path.exists():
        lock = read_json(lock_path)
        rows = [
            row
            for record in (lock.get("repositories") or {}).values()
            for row in (record.get("files") or {}).values()
        ]
        report["upstream_lock"] = {
            "schema": lock.get("schema"),
            "files": len(rows),
            "git_blob_pinned": sum(1 for row in rows if row.get("git_blob_sha")),
            "sha256_pinned": sum(1 for row in rows if row.get("sha256")),
        }
    if args.config:
        config = config_module.load(args.config)
        report["config"] = {
            "hash": digest(config),
            "approved": config["approvals"]["approved"],
            "benchmarks_locked": config["approvals"]["benchmarks_locked"],
            "pending_total": len(config_module.pending(config)),
            "blocking_by_method": {
                name: [row["path"] for row in config_module.blocking_nulls(config, method=name)]
                for name in config["methods"]["enabled"]
            },
        }
    if args.pool:
        pool = PoolView.load(args.pool)
        report["pool"] = {
            "rows": len(pool),
            "domain": pool.domain,
            "fingerprint": pool.fingerprint(),
            "length_audit": pool.length_audit(),
        }
    if args.bundle:
        from . import deployment

        try:
            report["deployment"] = deployment.verify(Path(args.bundle), require_offline=False)
        except BaselineError as exc:
            report["deployment"] = exc.to_dict()
    _emit(report, as_json=True)
    return 0


def cmd_deploy(args):
    from . import deployment, offline

    root = Path(args.root)
    if args.init:
        repo = Path(args.repo).resolve()
        files = []
        pyproject = repo / "pyproject.toml"
        if pyproject.exists():
            files.append(("pyproject", pyproject))
        for role, relative in (
            ("source", "src/self_curate"),
            ("configs", "configs/baselines"),
            ("scripts", "scripts/baselines"),
            ("docs", "docs/baselines"),
        ):
            path = repo / relative
            if path.exists():
                files.append((role, path, "dir"))
        images = []
        if args.images_json:
            payload = read_json(args.images_json)
            images = payload.get("images", payload) if isinstance(payload, dict) else payload
        assets = []
        if args.assets_json:
            payload = read_json(args.assets_json)
            for row in payload.get("assets", []):
                assets.append(
                    {
                        "role": row["role"],
                        "path": row["path"],
                        "kind": "dir",
                        "revision": row.get("revision"),
                        "hash_mode": "tree",
                    }
                )
        manifest = deployment.init(
            root,
            files=files,
            images=images,
            assets=assets,
            metadata={
                "note": "offline cluster bundle; assets and images live outside git",
                "profile": args.profile,
            },
        )
        _emit(
            {
                "status": "initialized",
                "root": str(root),
                "bundle_id": manifest["bundle_id"],
                "files": len(manifest["files"]),
                "images": len(manifest["images"]),
                "assets": len(manifest["assets"]),
            },
            as_json=True,
        )
        return 0
    if args.apply_offline_env:
        offline.apply()
    result = deployment.verify(
        root,
        require_offline=not args.skip_offline_check,
        allow_unhashed=args.allow_unhashed,
    )
    _emit(result, as_json=True)
    return 0


def cmd_assets(args):
    from . import assets

    if args.prepare:
        entries = assets.entries_from_pairs(args.entry or [])
        if not entries:
            entries = list(assets.DEFAULT_ASSETS)
        manifest = assets.prepare(entries, args.root, manifest_path=args.manifest)
        _emit(
            {
                "status": "prepared",
                "asset_id": manifest["asset_id"],
                "assets": [(row["role"], row["repo_id"], row["revision"]) for row in manifest["assets"]],
            },
            as_json=True,
        )
        return 0
    _emit(assets.verify(args.manifest), as_json=True)
    return 0


def cmd_gpu_preflight(args):
    import importlib.util
    import shutil

    report = {"cuda": None, "torch": None, "transformers": None, "peft": None, "vllm": None, "models": {}, "disk_free_gb": None}
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda"] = {
            "available": torch.cuda.is_available(),
            "devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "bf16": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
        }
    except ImportError:
        report["torch"] = "missing"
    for name in ("transformers", "peft", "vllm"):
        try:
            module = __import__(name)
            report[name] = getattr(module, "__version__", "present")
        except ImportError:
            report[name] = "missing"
    for model_spec in args.model or []:
        name, _, path = model_spec.partition("=")
        if not name or not path:
            raise BaselineError(Codes.INVALID_CONFIG, "--model must be name=/path", value=model_spec)
        report["models"][name] = {
            "path": path,
            "exists": Path(path).is_dir(),
            "config": (Path(path) / "config.json").is_file(),
        }
    if args.path:
        target = Path(args.path)
        usage = shutil.disk_usage(target if target.exists() else target.parent)
        report["disk_free_gb"] = round(usage.free / 2**30, 1)
    problems = []
    if not report["cuda"] or not report["cuda"]["available"]:
        problems.append("cuda_unavailable")
    if report["transformers"] == "missing":
        problems.append("transformers_missing")
    if args.require_peft and report["peft"] == "missing":
        problems.append("peft_missing")
    for model, row in report["models"].items():
        if not row["exists"] or not row["config"]:
            problems.append(f"model_missing:{model}")
    if args.min_disk_gb and (report["disk_free_gb"] or 0) < args.min_disk_gb:
        problems.append("disk_below_minimum")
    report["passed"] = not problems
    report["problems"] = problems
    _emit(report, as_json=True)
    return 0 if not problems else 2


def cmd_features(args):
    from .autoselection.features import build_features

    pool = PoolView.load(args.pool)
    ifd = read_json(args.ifd) if args.ifd else None
    varentropy = read_json(args.varentropy) if args.varentropy else None
    manifest = build_features(
        pool,
        ifd_scores=ifd,
        varentropy_scores=varentropy,
        quality_scores=read_json(args.quality) if args.quality else None,
        mona_scores=read_json(args.mona) if args.mona else None,
        sae_topk=read_json(args.sae) if args.sae else None,
        output=args.out,
        ngram_size=args.ngram_size,
        producer={"ifd": args.ifd, "varentropy": args.varentropy},
        ifd_identity=read_json(args.ifd_identity) if args.ifd_identity else None,
        varentropy_identity=read_json(args.varentropy_identity) if args.varentropy_identity else None,
        quality_identity=read_json(args.quality_identity) if args.quality_identity else None,
        mona_identity=read_json(args.mona_identity) if args.mona_identity else None,
        sae_identity=read_json(args.sae_identity) if args.sae_identity else None,
    )
    _emit(
        {
            "features": args.out,
            "counts": manifest["counts"],
            "features_id": manifest["features_id"],
            "note": "MONA/SAE features are not produced here; those operators stay blocked",
        },
        as_json=True,
    )
    return 0


def cmd_make_plan(args):
    from . import integration

    config = config_module.load(args.config)
    selections = []
    for value in args.selection:
        parts = value.split("=", 2)
        if len(parts) != 3:
            raise BaselineError(Codes.INVALID_CONFIG, "Selection must be method=pool=selection_dir (empty dir for online)", value=value)
        method, pool, selection = parts
        selections.append({"method": method, "pool": pool, "selection": selection or None, "online": not bool(selection)})
    benchmarks = read_json(args.benchmarks_json) if args.benchmarks_json else None
    uds = None
    if args.uds:
        uds = dict(config["methods"].get("uds") or {})
        if not uds:
            raise BaselineError(Codes.INVALID_CONFIG, "Config has no methods.uds block")
    plan = integration.build_plan(
        config,
        model=args.model,
        selections=selections,
        output=args.out,
        gpu_uuids=[value for value in args.gpu_uuids.split(",") if value],
        epochs=args.epochs,
        learning_rates=[float(value) for value in args.lrs.split(",")] if args.lrs else None,
        seed=args.seed,
        benchmarks_by_domain=benchmarks,
        uds=uds,
        evaluation_epochs=[int(value) for value in args.eval_epochs.split(",")] if args.eval_epochs else None,
        trainer_config=args.trainer_config,
    )
    _emit(
        {
            "plan": str(Path(args.out) / "plan.json"),
            "jobs": len(plan["jobs"]),
            "model": args.model,
            "epochs": args.epochs,
        },
        as_json=True,
    )
    return 0


def cmd_collect_less(args):
    import json

    from . import gpu
    from .less.collector import collect_train_features, feature_identity
    from .less.gradient_store import GradientCache
    from .less.projection import make_projector
    from ..preparation.ordinary_tokenization import renderer
    from .less.collector import checkpoint_digest
    from .less.warmup import read_warmup_metadata

    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover
        raise BaselineError(Codes.BLOCKED_RESOURCE, "LESS feature collection needs peft") from exc

    pool = PoolView.load(args.pool)
    records = {}
    for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            records[row["id"]] = row
    tokenizer = gpu.load_tokenizer(args.model_path)
    device = gpu.device_of(args.device)
    identity_info = renderer(tokenizer).identity.to_dict()
    warmup_metadata = None
    metadata_path = Path(args.warmup) / "warmup-complete.json"
    if metadata_path.is_file():
        warmup_metadata = read_warmup_metadata(args.warmup)
        if warmup_metadata.get("pool_fingerprint") and warmup_metadata["pool_fingerprint"] != pool.fingerprint():
            raise BaselineError(Codes.STALE_CACHE, "Warmup pool differs from the collection pool")
        if warmup_metadata.get("model_path") and Path(warmup_metadata["model_path"]).resolve() != Path(args.model_path).resolve():
            raise BaselineError(Codes.STALE_CACHE, "Warmup base model path differs")
        checkpoints = [Path(args.warmup) / name for name in warmup_metadata["checkpoint_names"]]
    else:
        checkpoints = sorted(Path(args.warmup).glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    if not checkpoints:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup directory has no checkpoints", path=args.warmup)
    sketch = make_projector(args.projector, args.projection_dim, args.seed, block_size=128, device=device)
    dev_tasks = None
    dev_task_rows = []
    if args.dev_file:
        dev_rows = [json.loads(line) for line in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        dev_task_rows = dev_rows
        from .splits import assert_dev_isolated

        assert_dev_isolated(pool, dev_rows)
        dev_tasks = []
        for row in dev_rows:
            record = {key: value for key, value in row.items() if key not in ("sample_id", "groups", "group")}
            record["id"] = record.pop("id", row["sample_id"])
            groups = row.get("groups") or [row.get("group") or "all"]
            for group in groups:
                dev_tasks.append({"sample_id": row["sample_id"], "group": group, "record": record})
    if dev_tasks is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "LESS needs --dev-file from make-splits; do not derive dev from the candidate pool")
    layout_hash = None
    outputs = {}
    dev_outputs = {}
    cache_roots = {}
    dev_roots = {}
    for checkpoint in checkpoints:
        model, device = gpu.load_model(args.model_path, dtype="bfloat16", device=args.device)
        wrapped = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=True)
        wrapped.eval()
        for name, parameter in wrapped.named_parameters():
            parameter.requires_grad_(("lora_" in name) or ("lora" in name.lower()))
        parameters = [(name, parameter) for name, parameter in wrapped.named_parameters() if parameter.requires_grad]
        if not parameters:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Warmup adapter exposes no LoRA parameters", checkpoint=str(checkpoint))
        if layout_hash is None:
            layout_hash = digest([(name, list(parameter.shape)) for name, parameter in parameters])
        cache_identity = feature_identity(
            model_path=args.model_path,
            model_hash=args.model_hash,
            tokenizer_hash=identity_info.get("tokenizer_hash"),
            template_hash=identity_info.get("template_hash"),
            max_length=args.max_length,
            mask="assistant_only",
            reduction="token_mean",
            adam=not args.sgd,
            layout_hash=layout_hash,
            sketch=sketch,
            dtype="bfloat16",
        )
        cache_identity["pool_fingerprint"] = pool.fingerprint()
        cache = GradientCache(args.out, cache_identity)
        result = collect_train_features(
            pool=pool,
            records=records,
            encode=lambda record: gpu.encode_record(record, tokenizer, args.max_length),
            model=wrapped,
            parameters=parameters,
            sketch=sketch,
            cache=cache,
            checkpoints=[checkpoint],
            device=device,
            adam=not args.sgd,
        )
        outputs[checkpoint.name] = result[str(checkpoint)][0]
        if dev_tasks:
            from .less.collector import collect_dev_features

            dev = collect_dev_features(
                tasks=dev_tasks,
                encode=lambda record: gpu.encode_record(record, tokenizer, args.max_length),
                model_for=lambda _: wrapped,
                parameters_for=lambda _: parameters,
                sketch=sketch,
                cache=cache,
                checkpoints=[checkpoint],
                device=device,
                adam=args.dev_gradient_type == "adam",
            )
            dev_outputs[checkpoint.name] = dev[str(checkpoint)]
            for group, key in dev[str(checkpoint)].items():
                dev_roots[(checkpoint.name, group)] = str(cache.directory(key))
        cache_roots[checkpoint.name] = str(cache.directory(result[str(checkpoint)][0]))
        del wrapped, model, parameters
    write_json(
        Path(args.out) / "less-features.json",
        {
            "schema": "baseline-less-features-v1",
            "pool": str(pool.root),
            "pool_fingerprint": pool.fingerprint(),
            "model_path": args.model_path,
            "model_hash": args.model_hash,
            "warmup": args.warmup,
            "checkpoints": [path.name for path in checkpoints],
            "checkpoint_hashes": {path.name: checkpoint_digest(path) for path in checkpoints},
            "keys": outputs,
            "dev_keys": dev_outputs,
            "dev_per_skill": args.dev_per_skill,
            "projection_dim": args.projection_dim,
            "projection_seed": args.seed,
            "projector": sketch.identity(),
            "train_gradient_type": "sgd" if args.sgd else "adam",
            "dev_gradient_type": args.dev_gradient_type,
            "feature_normalization": "normalized",
        },
    )
    from . import feature_manifest

    rates = [float(value) for value in args.epoch_average_lrs.split(",")] if args.epoch_average_lrs else None
    if rates is None and warmup_metadata is not None:
        rates = [float(value) for value in warmup_metadata["average_learning_rates"]]
    if rates is not None and len(rates) != len(checkpoints):
        raise BaselineError(Codes.INVALID_CONFIG, "Epoch-average LR count differs from the checkpoint list", rates=len(rates), checkpoints=len(checkpoints))
    explicit = [float(value) for value in args.checkpoint_weights.split(",")] if args.checkpoint_weights else None
    if rates is not None:
        weight_rule, weights = "epoch_average_lr", None
    elif explicit is not None:
        weight_rule, weights = "explicit", explicit
    else:
        weight_rule, weights = "missing", None
    checkpoint_hashes = {path.name: checkpoint_digest(path) for path in checkpoints}
    manifest = feature_manifest.build_manifest(
        cache_root=cache.root,
        method="less",
        pool=pool,
        identity=cache.identity,
        training={name: (key, None) for name, key in outputs.items()},
        dev=dev_outputs,
        checkpoints=[path.name for path in checkpoints],
        checkpoint_hashes=checkpoint_hashes,
        checkpoint_paths={path.name: str(path.resolve()) for path in checkpoints},
        weight_rule=weight_rule,
        weights=weights,
        average_learning_rates=rates,
        dev_tasks={"rows": dev_task_rows},
        extra={
            "projection_dim": args.projection_dim,
            "projection_seed": args.seed,
            "projector": sketch.identity(),
            "train_gradient_type": "sgd" if args.sgd else "adam",
            "dev_gradient_type": args.dev_gradient_type,
            "feature_normalization": "normalized",
            "pool_path": str(pool.root.resolve()),
            "warmup": str(Path(args.warmup).resolve()),
            "warmup_metadata": ({ "path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path) }
                                 if warmup_metadata is not None else None),
            "model_path": str(Path(args.model_path).resolve()),
            "model_hash": args.model_hash,
            "dev_per_skill": args.dev_per_skill,
            "dev_groups": sorted({task["group"] for task in (dev_tasks or [])}),
            "source": "packaged_less_collector",
            "weight_variant": args.weight_variant,
        },
    )
    write_json(Path(args.out) / "features-manifest.json", manifest)
    features = read_json(Path(args.out) / "less-features.json")
    features["manifest_sha256"] = sha256_file(Path(args.out) / "features-manifest.json")
    features["features_id"] = manifest["features_id"]
    write_json(Path(args.out) / "less-features.json", features)
    _emit({"out": args.out, "checkpoints": list(outputs), "keys": outputs, "features_id": manifest["features_id"]}, as_json=True)
    return 0


def cmd_warmup_less(args):
    import json

    from . import gpu
    from .less.warmup import run_warmup

    pool = PoolView.load(args.pool)
    records = {}
    for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            records[row["id"]] = row
    tokenizer = gpu.load_tokenizer(args.model_path)
    result = run_warmup(
        pool=pool,
        records=records,
        model_path=args.model_path,
        output=args.out,
        tokenizer=tokenizer,
        epochs=args.epochs,
        learning_rate=args.lr,
        fraction=args.fraction,
        checkpoints=args.checkpoints,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_length=args.max_length,
        micro_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.accumulation,
        seed=args.seed,
        device=args.device,
    )
    _emit({"out": args.out, "rows": result["rows"], "checkpoints": result["checkpoints"],
           "average_learning_rates": result["average_learning_rates"]}, as_json=True)
    return 0


def cmd_nice_sign_check(args):
    """Recompute NICE development gradients and produce the receipt."""
    from . import gpu
    from .nice.sign_check import build_sketch, read_tasks, run_sign_check

    try:
        from peft import PeftModel
    except ImportError as exc:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "NICE sign check needs peft") from exc
    import torch

    manifest = read_json(args.manifest)
    if manifest.get("schema") != "baseline-features-manifest-v2" or manifest.get("method") != "nice":
        raise BaselineError(Codes.INVALID_CONFIG, "Sign check needs a NICE v2 features manifest")
    names = list(manifest.get("checkpoints") or [])
    hashes = dict(manifest.get("checkpoint_hashes") or {})
    paths = dict(manifest.get("checkpoint_paths") or {})
    if not names or set(paths) != set(names) or set(hashes) != set(names):
        raise BaselineError(Codes.INTEGRITY, "Manifest checkpoint paths/hashes are incomplete")
    checkpoints = [Path(paths[name]) for name in names]
    missing = [str(path) for path in checkpoints if not path.is_dir()]
    if missing:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "NICE checkpoint is missing", paths=missing)
    tokenizer = gpu.load_tokenizer(args.model_path)
    base, device = gpu.load_model(args.model_path, dtype="bfloat16", device=args.device)
    cache = {}
    def model_for(checkpoint):
        if str(checkpoint) not in cache:
            model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for name, parameter in model.named_parameters():
                parameter.requires_grad_("lora" in name.lower())
            cache[str(checkpoint)] = (model, tuple((n, p) for n, p in model.named_parameters() if p.requires_grad))
        return cache[str(checkpoint)][0]
    def parameters_for(checkpoint):
        model_for(checkpoint)
        return cache[str(checkpoint)][1]
    tasks = read_tasks(args.tasks) if args.tasks else (manifest.get("dev_tasks_by_checkpoint") or {}).get(names[0], {}).get("rows")
    if args.tasks:
        tasks_by_checkpoint = None
    else:
        files = manifest.get("dev_task_files") or {}
        tasks_by_checkpoint = {}
        for name in names:
            entry = files.get(name)
            if not entry or not Path(entry.get("path", "")).is_file():
                raise BaselineError(Codes.BLOCKED_RESOURCE, "Per-checkpoint development task file is missing", checkpoint=name)
            if __import__("hashlib").sha256(Path(entry["path"]).read_bytes()).hexdigest() != entry.get("sha256"):
                raise BaselineError(Codes.STALE_CACHE, "Per-checkpoint development task file changed", checkpoint=name)
            tasks_by_checkpoint[name] = read_tasks(entry["path"])
        tasks = tasks_by_checkpoint[names[0]]
    sketch = build_sketch(manifest, device=args.device, block_size=args.block_size)
    receipt = run_sign_check(
        manifest_path=args.manifest,
        tasks=tasks,
        checkpoints=names,
        checkpoint_hashes=hashes,
        model_for=model_for,
        parameters_for=parameters_for,
        sketch=sketch,
        output=args.out or (Path(args.manifest).parent / "sign-check-receipt.json"),
        backend=args.backend,
        policy=args.policy,
        do_normalize=bool(manifest.get("do_normalize")),
        worst_case_protect=True,
        device=args.device,
        task_file=args.tasks,
        tasks_by_checkpoint=tasks_by_checkpoint,
    )
    _emit({"receipt": str(Path(args.out or (Path(args.manifest).parent / "sign-check-receipt.json")).resolve()),
           "passed": receipt["passed"], "synthetic": receipt["synthetic"],
           "tasks_checked": receipt["numeric"]["tasks_checked"]}, as_json=True)
    return 0


def cmd_make_subpool(args):
    from .integration import make_subpool

    result = make_subpool(args.pool, args.ids, args.out)
    _emit(result, as_json=True)
    return 0


def cmd_make_splits(args):
    from .splits import write_split

    manifest = write_split(
        args.pool,
        args.out,
        dev_per_skill=args.dev_per_skill,
        warmup_fraction=args.warmup_fraction,
        seed=args.seed,
        allow_family_relaxation=args.allow_family_relaxation,
    )
    _emit(
        {
            "split": str(Path(args.out) / "split.json"),
            "dev": len(manifest["dev"]["ids"]),
            "warmup": len(manifest["warmup"]["ids"]),
            "candidate": len(manifest["candidate"]["ids"]),
            "shortages": manifest["dev"]["shortages"],
            "family_reuse": manifest["dev"]["family_reuse"],
        },
        as_json=True,
    )
    return 0


def cmd_check_reuse(args):
    from .reuse import verify

    config = config_module.load(args.config)
    _emit(verify(config), as_json=True)
    return 0


def cmd_matrix(args):
    config = config_module.load(args.config)
    out = Path(args.out)
    methods = args.methods.split(",") if args.methods else config["methods"]["enabled"]
    rows = []
    for method in methods:
        spec = registry.get(method)
        block = config["methods"].get(method) or {}
        for model in config["models"]:
            if args.model and model != args.model:
                continue
            for domain in config["data"]["domains"]:
                for seed in config["experiment"]["seeds"]:
                    rows.append(
                        {
                            "method": method,
                            "profile": config["experiment"]["profile"],
                            "model": model,
                            "domain": domain,
                            "seed": seed,
                            "track": spec.track,
                            "status": "pending",
                            "source": "this_run",
                            "planned_evaluations": block.get("max_evaluations") or "",
                            "upstream_commit": spec.commit or "",
                        }
                    )
    for reused in config["experiment"].get("reused_results") or []:
        spec = registry.get(reused["method"])
        for model in reused["models"]:
            if args.model and model != args.model:
                continue
            for domain in reused["domains"]:
                for seed in reused["seeds"]:
                    rows.append(
                        {
                            "method": reused["method"],
                            "profile": config["experiment"]["profile"],
                            "model": model,
                            "domain": domain,
                            "seed": seed,
                            "track": spec.track,
                            "status": "reused",
                            "source": reused.get("source") or "existing",
                            "planned_evaluations": "",
                            "upstream_commit": spec.commit or "",
                        }
                    )
    write_matrix_csv(out / "experiment_matrix.csv", rows)
    write_json(
        out / "matrix.json",
        {
            "rows": rows,
            "reused": config["experiment"].get("reused_results") or [],
            "approvals": config["approvals"],
            "launch": "manual",
        },
    )
    _emit(
        {
            "matrix": str(out / "experiment_matrix.csv"),
            "rows": len(rows),
            "reused_rows": sum(1 for row in rows if row["status"] == "reused"),
            "launch": "manual only",
        },
        as_json=True,
    )
    return 0


def cmd_emit_job(args):
    from .training import build_job, write_job

    config = config_module.load(args.config)
    config_module.production_gate(config, action="train")
    job = build_job(
        config,
        selection_dir=args.selection,
        trainer_job=args.trainer_job,
        initial_model_hash=args.initial_model_hash,
        initial_checkpoint=args.checkpoint,
        initial_revision=args.revision,
        epochs=args.epochs,
        output_dir=args.output_dir,
    )
    write_job(job, args.out)
    _emit(
        {
            "job": str(args.out),
            "method": job["baseline"]["method"],
            "job_hash": job["baseline"]["job_hash"],
            "trainer": job["training"]["world_size"],
        },
        as_json=True,
    )
    return 0


def cmd_emit_eval_job(args):
    config = config_module.load(args.config)
    config_module.production_gate(config, method=args.method or None, action="final_test")
    benchmarks = config["data"].get("final_benchmarks") or []
    if not benchmarks:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "No final benchmarks are locked")
    selection = Path(args.selection)
    receipt_path = selection / "selection_receipt.json"
    if not receipt_path.exists():
        raise BaselineError(Codes.INTEGRITY, "Selection directory has no receipt", path=str(receipt_path))
    receipt = read_json(receipt_path)
    job = {
        "schema": "baseline-eval-job-v1",
        "method": receipt["method"],
        "domain": receipt["domain"],
        "seed": receipt["seed"],
        "selection": str(selection),
        "receipt_hash": receipt["receipt_hash"],
        "benchmarks": benchmarks,
        "exploration": "final_test",
        "config_hash": digest(config),
        "note": "Emitted only; execution belongs to the existing official grader runners.",
    }
    write_json(args.out, job)
    _emit({"job": str(args.out), "benchmarks": benchmarks, "method": job["method"]}, as_json=True)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="self_curate.baselines", description="Frozen-pool data-selection baselines")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="method registry and upstream pins")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    audit = sub.add_parser("audit", help="pool/checksum/length audit")
    audit.add_argument("--pool", required=True)
    audit.add_argument("--config")
    audit.add_argument("--method")
    audit.add_argument("--dev-per-skill", type=int, default=0)
    audit.add_argument("--dev-seed", type=int)
    audit.add_argument("--out")
    audit.add_argument("--json", action="store_true")
    audit.set_defaults(func=cmd_audit)

    plan = sub.add_parser("plan", help="resolve config and write a frozen plan")
    plan.add_argument("--config", required=True)
    plan.add_argument("--pool", required=True)
    plan.add_argument("--out", required=True)
    plan.add_argument("--method")
    plan.add_argument("--methods")
    plan.set_defaults(func=cmd_plan)

    select = sub.add_parser("select", help="run a static selector on CPU")
    select.add_argument("--config", required=True)
    select.add_argument("--pool", required=True)
    select.add_argument("--method", required=True)
    select.add_argument("--out", required=True)
    select.add_argument("--features-manifest")
    select.add_argument("--expected-model-hash", help="system-held checkpoint/content hash for formal feature consumption")
    select.add_argument("--features")
    select.add_argument("--nll-cache")
    select.add_argument("--mock", action="store_true", help="explicit mock-only path for AutoSelection; never an experiment")
    select.set_defaults(func=cmd_select)

    claude = sub.add_parser("run-claude-selection", help="one-time Claude Code fixed-pool selection")
    claude.add_argument("--config", required=True)
    claude.add_argument("--pool", required=True)
    claude.add_argument("--out", required=True)
    claude.add_argument("--workspace")
    claude.add_argument("--features")
    claude.add_argument("--env-file", default=".env")
    claude.add_argument("--dev-metric", default="selection_dev")
    claude.add_argument("--include-answers", action="store_true", help="explicit local workspace variant; never paid labeling")
    claude.add_argument("--forbidden", nargs="*", default=(), help="final-test paths that must not be visible")
    claude.set_defaults(func=cmd_claude_selection)

    preflight = sub.add_parser("api-preflight", help="check non-secret API configuration and key presence")
    preflight.add_argument("--config", required=True)
    preflight.add_argument("--env-file", default=".env")
    preflight.add_argument("--require-keys", action="store_true")
    preflight.add_argument("--check-cli", action="store_true")
    preflight.set_defaults(func=cmd_api_preflight)

    auto = sub.add_parser("run-autoselection", help="formal AutoSelection: official agents + budget + candidate-SFT broker")
    auto.add_argument("--config", required=True)
    auto.add_argument("--pool", required=True)
    auto.add_argument("--features-manifest", help="versioned AutoSelection feature manifest (required for approved runs)")
    auto.add_argument("--features", help="test-only flat feature dictionary; never accepted by an approved run")
    auto.add_argument("--controller-module", help="simplified-engine controller module; default OpenAI controller")
    auto.add_argument("--controller-model", help="explicit exact model ID; default is the project config")
    auto.add_argument("--controller-base-url", help="explicit endpoint; default is the project config")
    auto.add_argument("--broker-module", required=True)
    auto.add_argument("--out", required=True)
    auto.add_argument("--env-file", default=".env")
    auto.add_argument("--seed", type=int, default=42)
    auto.add_argument("--max-evaluations", type=int, help="override config MAX_EVALUATIONS=15")
    auto.add_argument("--engine", choices=("upstream", "simplified"), default="upstream")
    auto.add_argument("--n-lhs-seeds", type=int, help="override config N_LHS_SEEDS=3")
    auto.add_argument("--stagnation-patience", type=int, help="override config STAGNATION_PATIENCE=4")
    auto.add_argument("--k-exploration", type=float, default=1.5)
    auto.add_argument("--agents-module", help="module exposing build_agents(config, model_id)")
    auto.add_argument("--allow-deterministic-agents", action="store_true", help="local behavior test only")
    auto.add_argument("--resume", action="store_true")
    auto.set_defaults(func=cmd_autoselection_run)

    online = sub.add_parser("simulate-online", help="synthetic online-selection check")
    online.add_argument("--config", required=True)
    online.add_argument("--pool", required=True)
    online.add_argument("--method", required=True, choices=["uds", "random_dynamic"])
    online.add_argument("--out", required=True)
    online.add_argument("--steps", type=int, default=4)
    online.add_argument("--batch", type=int, default=10)
    online.add_argument("--vocab", type=int, default=64)
    online.add_argument("--seq-len", type=int, default=16)
    online.add_argument("--token-budget", type=int)
    online.set_defaults(func=cmd_simulate_online)

    matrix = sub.add_parser("matrix", help="write the experiment matrix (all pending)")
    matrix.add_argument("--config", required=True)
    matrix.add_argument("--out", required=True)
    matrix.add_argument("--methods")
    matrix.add_argument("--model")
    matrix.set_defaults(func=cmd_matrix)

    job = sub.add_parser("emit-train-job", help="bind a selection to an approved common-SFT trainer job")
    job.add_argument("--config", required=True)
    job.add_argument("--selection", required=True)
    job.add_argument("--trainer-job", required=True, help="approved job JSON produced by the existing ordinary flow")
    job.add_argument("--out", required=True)
    job.add_argument("--initial-model-hash", required=True, help="M0 weights/checkpoint hash (64 hex)")
    job.add_argument("--revision", required=True)
    job.add_argument("--checkpoint")
    job.add_argument("--epochs", type=int)
    job.add_argument("--output-dir")
    job.set_defaults(func=cmd_emit_job)

    canonical = sub.add_parser("canonicalize", help="export canonical JSONL + manifest from a frozen pool")
    canonical.add_argument("--pool", required=True)
    canonical.add_argument("--out", required=True)
    canonical.add_argument("--verifier-root")
    canonical.set_defaults(func=cmd_canonicalize)

    costs = sub.add_parser("costs", help="cold/warm/final cost views from a ledger")
    costs.add_argument("--ledger", required=True)
    costs.add_argument("--shared", help="comma-separated stages amortized only in the warm view")
    costs.add_argument("--amortization", type=int, default=1)
    costs.add_argument("--out")
    costs.set_defaults(func=cmd_costs)

    doctor = sub.add_parser("doctor", help="availability and blocker report")
    doctor.add_argument("--config")
    doctor.add_argument("--pool")
    doctor.add_argument("--bundle")
    doctor.set_defaults(func=cmd_doctor)

    deploy = sub.add_parser("deploy", help="build/verify the offline deployment bundle")
    deploy.add_argument("--root", required=True)
    mode = deploy.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init", action="store_true")
    mode.add_argument("--verify", action="store_true")
    deploy.add_argument("--repo", default=".")
    deploy.add_argument("--images-json")
    deploy.add_argument("--assets-json")
    deploy.add_argument("--profile")
    deploy.add_argument("--allow-unhashed", action="store_true")
    deploy.add_argument("--skip-offline-check", action="store_true")
    deploy.add_argument("--apply-offline-env", action="store_true")
    deploy.set_defaults(func=cmd_deploy)

    asset_parser = sub.add_parser("assets", help="prepare/verify model asset snapshots (network at prep time)")
    asset_mode = asset_parser.add_mutually_exclusive_group(required=True)
    asset_mode.add_argument("--prepare", action="store_true")
    asset_mode.add_argument("--verify", action="store_true")
    asset_parser.add_argument("--root", default="assets")
    asset_parser.add_argument("--manifest", required=True)
    asset_parser.add_argument("--entry", action="append", help="role=repo_id[@revision][:dataset]")
    asset_parser.set_defaults(func=cmd_assets)

    preflight = sub.add_parser("gpu-preflight", help="check CUDA/transformers/peft/model paths")
    preflight.add_argument("--model", action="append", help="name=/local/path")
    preflight.add_argument("--path", help="directory to report free space for")
    preflight.add_argument("--min-disk-gb", type=float, default=0)
    preflight.add_argument("--require-peft", action="store_true")
    preflight.set_defaults(func=cmd_gpu_preflight)

    features = sub.add_parser("features", help="build AutoSelection features (no SAE)")
    features.add_argument("--pool", required=True)
    features.add_argument("--out", required=True)
    features.add_argument("--ifd", help="JSON id->IFD from Superfiltering")
    features.add_argument("--varentropy", help="JSON id->varentropy")
    features.add_argument("--quality", help="JSON id->quality score")
    features.add_argument("--mona", help="JSON id->{task: similarity}")
    features.add_argument("--sae", help="JSON id->{indices:[...], values:[...]}")
    features.add_argument("--ifd-identity", help="JSON identity of the IFD producer model/tokenizer/template")
    features.add_argument("--varentropy-identity", help="JSON identity of the varentropy producer")
    features.add_argument("--quality-identity", help="JSON identity of the quality producer")
    features.add_argument("--mona-identity", help="JSON identity of the MONA producer")
    features.add_argument("--sae-identity", help="JSON identity of the SAE producer")
    features.add_argument("--ngram-size", type=int, default=3)
    features.set_defaults(func=cmd_features)

    plan = sub.add_parser("make-plan", help="bind selections to the ordinary train/eval plan")
    plan.add_argument("--config", required=True)
    plan.add_argument("--model", required=True)
    plan.add_argument("--selection", action="append", required=True, help="method=pool_dir=selection_dir")
    plan.add_argument("--out", required=True)
    plan.add_argument("--gpu-uuids", required=True, help="comma-separated UUIDs")
    plan.add_argument("--epochs", type=int, default=3)
    plan.add_argument("--lrs")
    plan.add_argument("--seed", type=int)
    plan.add_argument("--benchmarks-json", help="domain -> [benchmarks]")
    plan.add_argument("--uds", action="store_true", help="enable the UDS online trainer for this plan (full-pool jobs)")
    plan.add_argument("--eval-epochs", help="comma-separated epochs to evaluate; default all saved epochs")
    plan.add_argument("--trainer-config", help="approved ordinary config whose training/runtime/evaluation contract is reused")
    plan.set_defaults(func=cmd_make_plan)

    subpool = sub.add_parser("make-subpool", help="restrict a frozen pool to a candidate ID list")
    subpool.add_argument("--pool", required=True)
    subpool.add_argument("--ids", required=True)
    subpool.add_argument("--out", required=True)
    subpool.set_defaults(func=cmd_make_subpool)

    splits = sub.add_parser("make-splits", help="isolated selection_dev / warmup / candidate split")
    splits.add_argument("--pool", required=True)
    splits.add_argument("--out", required=True)
    splits.add_argument("--dev-per-skill", type=int, default=50)
    splits.add_argument("--warmup-fraction", type=float, default=0.05)
    splits.add_argument("--seed", type=int, default=42)
    splits.add_argument("--allow-family-relaxation", action="store_true")
    splits.set_defaults(func=cmd_make_splits)

    reuse = sub.add_parser("check-reuse", help="verify EXP001 Full/Random receipts before reuse")
    reuse.add_argument("--config", required=True)
    reuse.set_defaults(func=cmd_check_reuse)

    less = sub.add_parser("collect-less", help="GPU: LESS Adam-direction features from warmup checkpoints")
    less.add_argument("--pool", required=True)
    less.add_argument("--warmup", required=True)
    less.add_argument("--model-path", required=True)
    less.add_argument("--model-hash", required=True)
    less.add_argument("--out", required=True)
    less.add_argument("--max-length", type=int, default=8192)
    less.add_argument("--projection-dim", type=int, default=8192)
    less.add_argument("--projector", choices=("trak", "torch_rademacher", "countsketch"), default="trak",
                      help="official trak projector by default; torch_rademacher/countsketch are explicitly named variants")
    less.add_argument("--seed", type=int, default=0)
    less.add_argument("--device", default="cuda")
    less.add_argument("--sgd", action="store_true", help="train-side gradients without Adam moments")
    less.add_argument("--dev-gradient-type", choices=("adam", "sgd"), default="sgd",
                      help="upstream README: train adam, validation sgd")
    less.add_argument("--dev-per-skill", type=int, default=0)
    less.add_argument("--dev-seed", type=int, default=20261121)
    less.add_argument("--dev-file", help="selection_dev.jsonl from make-splits (must not overlap the candidate pool)")
    less.add_argument("--epoch-average-lrs", help="comma-separated epoch-average learning rates (official weight rule)")
    less.add_argument("--checkpoint-weights", help="explicit comma-separated checkpoint weights; do not use equal weights without --weight-variant equal_explicit")
    less.add_argument("--weight-variant", choices=("equal_explicit",), help="explicitly name the only allowed equal-weight variant")
    less.set_defaults(func=cmd_collect_less)

    sign = sub.add_parser("nice-sign-check", help="GPU: recompute NICE dev gradients and publish the sign receipt")
    sign.add_argument("--manifest", required=True)
    sign.add_argument("--tasks", help="single JSONL task set; default: per-checkpoint files from the manifest")
    sign.add_argument("--model-path", required=True)
    sign.add_argument("--out")
    sign.add_argument("--backend", choices=("real", "mock"), default="real")
    sign.add_argument("--policy", default="vanilla")
    sign.add_argument("--device", default="cuda")
    sign.add_argument("--block-size", type=int, default=128)
    sign.set_defaults(func=cmd_nice_sign_check)

    warmup = sub.add_parser("warmup-less", help="GPU: LoRA warmup for LESS with optimizer state")
    warmup.add_argument("--pool", required=True)
    warmup.add_argument("--model-path", required=True)
    warmup.add_argument("--out", required=True)
    warmup.add_argument("--epochs", type=int, default=4)
    warmup.add_argument("--fraction", type=float, default=0.05)
    warmup.add_argument("--lr", type=float, default=5e-6)
    warmup.add_argument("--checkpoints", type=int, default=4)
    warmup.add_argument("--lora-r", type=int, default=128)
    warmup.add_argument("--lora-alpha", type=int, default=512)
    warmup.add_argument("--max-length", type=int, default=8192)
    warmup.add_argument("--micro-batch", type=int, default=1)
    warmup.add_argument("--accumulation", type=int, default=8)
    warmup.add_argument("--seed", type=int, default=42)
    warmup.add_argument("--device", default="cuda")
    warmup.set_defaults(func=cmd_warmup_less)

    lock = sub.add_parser("lock", help="refresh the upstream lock (network)")
    lock.add_argument("--out", required=True)
    lock.add_argument("--timeout", type=int, default=20)
    lock.set_defaults(func=cmd_lock)

    evaluation = sub.add_parser("emit-eval-job", help="emit a final-evaluation job (benchmarks must be locked)")
    evaluation.add_argument("--config", required=True)
    evaluation.add_argument("--selection", required=True)
    evaluation.add_argument("--out", required=True)
    evaluation.add_argument("--method")
    evaluation.set_defaults(func=cmd_emit_eval_job)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except BaselineError as exc:
        print(json.dumps({"status": "refused", **exc.to_dict()}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
