"""Production EXP002 bundle entry for V0/V1.

The bundle is a frozen JSON description of the assets and protocols; no caller
has to write a Python factory.  V3 uses ``v3_experiment.V3Runner`` with the
explicit Lopt/inner-search adapters supplied by the executing site.
"""
from __future__ import annotations

import json
from pathlib import Path

from self_curate.contracts import ArtifactRef, ModelRef, digest
from self_curate.contracts.program import parse_program
from self_curate.data import MetricView
from self_curate.data.outer_usage import OuterExposureHistory
from self_curate.experiments.ordinary.backend import ServerBackend
from self_curate.experiments.ordinary.common import read, sha, write
from self_curate.experiments.ordinary.v1_factory import V1ContextBuilder, build_v0_runner, build_v1_runner
from self_curate.operators import BudgetPolicy, QualityPolicy, SignalContext
from self_curate.preparation.ordinary_tokenization import renderer
from self_curate.preparation.pool_m1 import frozen_pool_to_records
from self_curate.signals.metric_snapshot import build_snapshot
from self_curate.signals.refresh import FocusedRefreshService
from self_curate.signals.service import SignalService
from self_curate.signals.torch_backend import TorchSignalBackend
from self_curate.training.torch_backend import LoadedModel

SCHEMA = "exp002-bundle-v1"


class HFModelStore:
    """Load a full HF checkpoint from an explicit local path; no downloads."""

    checkpoint_kind = "full"

    def __init__(self, paths, *, device="cpu", dtype="bfloat16"):
        self.paths = dict(paths)
        self.device = device
        self.dtype = dtype

    def _load(self, model_ref):
        from transformers import AutoModelForCausalLM
        import torch

        path = self.paths.get(model_ref.model_hash)
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"No local model path for {model_ref.model_hash}")
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                      dtype=getattr(torch, self.dtype))
        model.to(self.device)
        model.eval()
        return LoadedModel(model, model_ref)

    def load_branch(self, model_ref):
        return self._load(model_ref)

    def register(self, identity, path):
        self.paths[str(identity)] = str(Path(path).resolve())

    def load_checkpoint(self, model_ref, checkpoint):
        original = self.paths.get(model_ref.model_hash)
        self.paths[model_ref.model_hash] = str(checkpoint)
        try:
            return self._load(model_ref)
        finally:
            if original is not None:
                self.paths[model_ref.model_hash] = original


def _artifact(value):
    if value is None:
        return None
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    return ArtifactRef(path.resolve().as_uri(), sha(path))


def build_bundle(bundle_path, *, mode=None, output, resume=False):
    bundle = read(bundle_path)
    mode = mode or bundle.get("mode")
    if mode == "v3" or bundle.get("schema") == "exp002-v3-bundle-v1":
        from .v3_production import build_v3_bundle

        return build_v3_bundle(bundle_path, output=output, resume=resume)
    if bundle.get("schema") != SCHEMA:
        raise ValueError("Unsupported EXP002 bundle schema")
    if mode not in ("v0", "v1"):
        raise ValueError("Bundle mode must be explicit v0, v1 or v3")
    execution = bundle.get("execution", "server")
    if execution not in ("server", "local_tiny"):
        raise ValueError("Bundle execution must be explicit server or local_tiny")
    pool = Path(bundle["pool"])
    rows = [json.loads(line) for line in (pool / "pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if execution == "local_tiny":
        from .local_runtime import LocalModelStore, LocalTinyBackend
        from self_curate.preparation.pool_m1 import FixtureTokenizationBackend

        tokenization_backend = FixtureTokenizationBackend(name=bundle.get("tokenizer_name", "exp002-local-fixture"))
        records = frozen_pool_to_records(rows, domain=bundle["domain"], tokenization_backend=tokenization_backend)
        tokenizer_identity = tokenization_backend.identity
        backend = LocalTinyBackend(
            initial_path=bundle["model_path"],
            tokenization_backend=tokenization_backend,
            steps=int(bundle.get("local_steps", 2)),
            learning_rate=float(bundle.get("local_learning_rate", 1e-2)),
        )
        signal_domain = "mock"
        store_cls = LocalModelStore
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(bundle.get("tokenizer") or bundle["model_path"], local_files_only=True)
        records = frozen_pool_to_records(rows, domain=bundle["domain"], tokenizer=tokenizer)
        tokenizer_identity = renderer(tokenizer).identity
        backend = ServerBackend(bundle["bindings"])
        signal_domain = "real"
        store_cls = HFModelStore
    program = parse_program(read(bundle["program"]))
    config = read(bundle["config"]) if isinstance(bundle["config"], str) else dict(bundle["config"])
    initial = backend.initial(config)
    paths = {initial["identity"]: initial["base_path"]}
    base_model_id = bundle.get("model_id") or config.get("model")
    revision = bundle.get("revision") or "local"
    store = None
    def model_ref_for(value):
        if isinstance(value.get("model_ref"), dict):
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            ref = parse_model_ref(value["model_ref"])
            path = value.get("adapter") or value.get("base_path")
            if path:
                paths[ref.model_hash] = path
                if store is not None:
                    store.register(ref.model_hash, path)
            return ref
        ref = ModelRef(base_model_id=base_model_id, revision=revision,
                       weights_hash=value["identity"], tokenizer=tokenizer_identity,
                       parameterization="full")
        path = value.get("adapter") or value.get("base_path")
        if path:
            paths[ref.model_hash] = path
            if store is not None:
                store.register(ref.model_hash, path)
        return ref
    initial_ref = model_ref_for(initial)
    initial_model_ref = {"model_ref": initial_ref.to_dict(), "identity": initial_ref.model_hash,
                         "base_path": initial["base_path"], "loader": initial["loader"], "adapter": None}
    if store_cls is HFModelStore:
        store = store_cls(paths, device=bundle.get("device", "cpu"), dtype=bundle.get("dtype", "bfloat16"))
    else:
        store = store_cls(paths)
        store.register(initial_ref.model_hash, initial["base_path"])
    services = {}
    current_models = {}
    def service_for(model_ref):
        if model_ref.model_hash not in services:
            scorer = SignalService(model=model_ref,
                backend=TorchSignalBackend(store, backend=signal_domain, device=bundle.get("device", "cpu")),
                output=Path(output) / "signals" / model_ref.model_hash,
                max_input_tokens=bundle.get("max_input_tokens"))
            services[model_ref.model_hash] = FocusedRefreshService(
                scorer, branch_id=bundle.get("branch_id", mode),
                known_skills=tuple(bundle["known_skills"]),
                output=Path(output) / "refresh" / model_ref.model_hash,
                max_refresh_records=bundle.get("max_refresh_records"),
                max_context_tokens=bundle.get("max_context_tokens"))
        return services[model_ref.model_hash]
    initial_service = service_for(initial_ref)
    initialized = initial_service.initialize(records, history=OuterExposureHistory(
        branch_id=bundle.get("branch_id", mode), backend=signal_domain))
    records = initialized.records
    snapshot = build_snapshot(records, round_index=1, model_hash=model_ref_for(initial_model_ref).model_hash,
                              program_hash=program.recipe_hash, exposure_hash=digest({"excluded": []}))
    budget = BudgetPolicy(**bundle["budget"])
    builder = V1ContextBuilder(view=MetricView(records), quality=QualityPolicy(), budget=budget,
        model_ref_for=model_ref_for, signals_for_round=lambda round_index: (
            SignalContext(service_for(current_models[round_index]).scorer.spec()),),
        signal_versions={}, snapshot=snapshot, max_nodes=int(bundle.get("max_nodes", 128)),
        training_seed=int(bundle.get("seed", config.get("seed", 42))),
        allow_snapshot_round_mismatch=(mode == "v0"))
    def context_for_round(**kwargs):
        current_models[kwargs["round_index"]] = model_ref_for(kwargs["model_ref"])
        return builder(**kwargs)
    kwargs = dict(program=program, skill_catalog=tuple(bundle["known_skills"]),
        pool_ids=[r.data_id for r in records], total_budget=int(bundle["total_budget"]),
        config=config, backend=backend, records=rows, refresh_records=records,
        initial_metric_snapshot=snapshot, context_for_round=context_for_round,
        refresh_service=service_for, model_ref_for=model_ref_for,
        history=OuterExposureHistory(branch_id=bundle.get("branch_id", mode), backend=signal_domain),
        feedback_ref=lambda ref, round_index: _artifact(bundle["feedback"]),
        output=output, initial_model_ref=initial_model_ref,
        initial_model_hash=initial_ref.model_hash, resume=resume)
    runner = build_v0_runner(**kwargs) if mode == "v0" else build_v1_runner(**kwargs)
    return runner.run()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="exp002-entry")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--mode", choices=("v0", "v1", "v3"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", "--preflight-only", dest="preflight",
                        action="store_true",
                        help="validate a server V3 bundle without executing it")
    args = parser.parse_args(argv)
    if args.preflight:
        from .v3_production import preflight_server_v3_bundle

        report = preflight_server_v3_bundle(args.bundle, output=args.output)
        print(json.dumps(report, indent=2))
        return 0 if not report["missing"] else 1
    print(build_bundle(args.bundle, mode=args.mode, output=args.output, resume=args.resume))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
