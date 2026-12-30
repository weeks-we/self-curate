"""One shared M0/S0/P0 initialization package per model comparison group.

The four EXP002 ablations differ only after this package is frozen.  Each model
publishes exactly one package under an exclusive lock; the package is written to
a temporary directory and atomically renamed.  Every consumer validates the
manifest hash, completion marker, content hashes and logical identities before
it may train.  A second initialization never overwrites an existing package and
a tampered or partially published package is rejected.
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from self_curate.contracts import ModelRef, digest
from self_curate.contracts.program import parse_program
from self_curate.data.outer_usage import OuterExposureHistory
from self_curate.experiments.ordinary.common import read, sha, write
from self_curate.experiments.ordinary.framework_skill_protocol import (
    DEV_PER_SKILL, select_skill_dev,
)
from self_curate.preparation.pool_m1 import (
    FixtureTokenizationBackend, frozen_pool_to_records,
)
from self_curate.signals.metric_snapshot import build_snapshot
from self_curate.signals.refresh import FocusedRefreshService
from self_curate.signals.service import SignalService
from self_curate.signals.torch_backend import TorchSignalBackend
from self_curate.training.artifacts import checkpoint_fingerprint

SCHEMA = "exp002-ablation-shared-init-v1"
COMPLETE = "COMPLETE"


class _TinyFixtureTokenization(FixtureTokenizationBackend):
    def _ids(self, text):
        return [value % 128 for value in super()._ids(text)]


def _tiny_config(family):
    from transformers import (
        LlamaConfig, MistralConfig, Qwen3Config,
    )
    cls = {"qwen3": Qwen3Config, "llama": LlamaConfig, "mistral": MistralConfig}[family]
    return cls(vocab_size=128, hidden_size=16, intermediate_size=32,
               num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
               max_position_embeddings=256,
               **({"sliding_window": None} if family == "mistral" else {}))


def _tiny_model_class(family):
    from transformers import (
        LlamaForCausalLM, MistralForCausalLM, Qwen3ForCausalLM,
    )
    return {"qwen3": Qwen3ForCausalLM, "llama": LlamaForCausalLM,
            "mistral": MistralForCausalLM}[family]


class _FullStore:
    checkpoint_kind = "full"

    def __init__(self, path, reference, family, dtype=None):
        self.path = str(Path(path).resolve())
        self.reference = reference
        self.family = family
        self.dtype = dtype

    def _load(self, path, reference):
        from self_curate.training.torch_backend import LoadedModel
        cls = _tiny_model_class(self.family)
        model = cls.from_pretrained(str(path), local_files_only=True,
                                    **({"dtype": self.dtype} if self.dtype else {}))
        model.eval()
        return LoadedModel(model, reference)

    def load_branch(self, reference):
        return self._load(self.path, reference)

    def load_checkpoint(self, reference, checkpoint):
        return self._load(checkpoint, reference)

    def register(self, identity, path):
        return None


def _compute_s0(*, model_path, family, rows, program, skills, output,
                test_profile, seed, tokenizer=None, device="cpu",
                max_refresh_records=None, max_context_tokens=None):
    if test_profile:
        backend = _TinyFixtureTokenization(name="tiny-" + family + "-fixture")
        records = frozen_pool_to_records(rows, domain="if",
                                         tokenization_backend=backend)
        tokenizer_identity = backend.identity
    else:
        from transformers import AutoTokenizer
        loaded = AutoTokenizer.from_pretrained(
            str(tokenizer or model_path), local_files_only=True)
        records = frozen_pool_to_records(rows, domain="if", tokenizer=loaded)
        from self_curate.preparation.ordinary_tokenization import renderer
        tokenizer_identity = renderer(loaded).identity
    ref = ModelRef("shared-" + family, "shared-v1",
                   checkpoint_fingerprint(model_path)[0], tokenizer_identity, "full")
    import torch
    store = _FullStore(model_path, ref, family, dtype=torch.bfloat16)
    from .framework_production_site import _refresh_limits
    limits = {"protocol": "skill_conditioned_v1"}
    if max_refresh_records is not None:
        limits["max_refresh_records"] = max_refresh_records
    if max_context_tokens is not None:
        limits["max_refresh_context_tokens"] = max_context_tokens
    max_refresh_records, max_context_tokens = _refresh_limits(limits, records)
    scorer = SignalService(
        model=ref, backend=TorchSignalBackend(
            store, backend="mock" if test_profile else "real", device=device,
            reuse_frozen_batch=True),
        output=Path(output) / "signals")
    service = FocusedRefreshService(
        scorer, branch_id="shared-" + family, known_skills=tuple(skills),
        output=Path(output) / "refresh",
        max_refresh_records=int(max_refresh_records),
        max_context_tokens=int(max_context_tokens))
    history = OuterExposureHistory(branch_id="shared-" + family,
                                   backend="mock" if test_profile else "real")
    initialized = service.initialize(records, history=history)
    spec = scorer.spec()
    snapshot = build_snapshot(
        initialized.records, round_index=1, model_hash=ref.model_hash,
        program_hash=program.recipe_hash, exposure_hash=digest({"excluded": []}))
    value = {
        "schema": "exp002-ablation-s0-v1",
        "synthetic": bool(test_profile),
        "model_hash": ref.model_hash,
        "model_ref": ref.to_dict(),
        "tokenizer": (tokenizer_identity.to_dict()
                      if hasattr(tokenizer_identity, "to_dict")
                      else str(tokenizer_identity)),
        "spec": spec.to_dict(),
        "round": 1,
        "seed": int(seed),
        "skills": list(skills),
        "records_hash": digest(initialized.records[0].content_hash
                               if initialized.records else None),
        "snapshot": snapshot.to_dict(),
        "summary": snapshot.summary(),
        "metrics_available": sum(1 for row in snapshot.mapping.values() if row),
    }
    write(Path(output) / "s0.json", value)
    return value


def _manifest_body(*, model, family, profile, seed, test_profile, m0, s0, p0,
                   dev, pool, all_rows, source, model_path_kind):
    body = {
        "schema": SCHEMA, "model": model, "family": family, "profile": profile,
        "seed": int(seed), "synthetic": bool(test_profile),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "logical_identity": "shared:" + model + ":" + profile,
        "request_identity": None,
        "base_request_identity": None,
        "focus": None,
        "randomness": {"seed": int(seed), "dev_seed": int(dev["seed"]),
                       "program_seed": int(p0["seed"])},
        "model_path_kind": model_path_kind,
        "m0": m0, "s0": s0, "p0": p0, "dev": dev, "pool": pool,
        "all_rows_hash": all_rows, "source": source,
    }
    body["manifest_hash"] = digest(body)
    return body


def _resolve_focus(program, skills):
    selected = []
    for node in program.nodes:
        if getattr(node, "op", None) == "SkillSelect":
            selected.extend(str(skill) for skill in
                            (node.params.get("skills") or ()))
    selected = list(dict.fromkeys(selected))
    unknown = [skill for skill in selected if skill not in set(skills)]
    if unknown:
        raise ValueError("Program selects skills outside the frozen catalog: "
                         + str(unknown))
    return selected or list(skills)


def _tokenizer_identity(family, tokenizer, test_profile):
    if test_profile:
        backend = _TinyFixtureTokenization(name="tiny-" + family + "-fixture")
        identity = backend.identity
        template = digest({"template": "tiny-fixture-v1",
                           "tokenizer": str(identity)})
    else:
        if not tokenizer:
            raise ValueError("Formal shared initialization needs a real tokenizer path")
        from transformers import AutoTokenizer
        from self_curate.preparation.ordinary_tokenization import renderer
        loaded = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
        identity = renderer(loaded).identity
        tokenizer_root = Path(tokenizer)
        if tokenizer_root.is_dir():
            tokenizer_files = {
                str(path.relative_to(tokenizer_root)): sha(path)
                for path in sorted(tokenizer_root.rglob("*")) if path.is_file()}
        elif tokenizer_root.is_file():
            tokenizer_files = {"file": sha(tokenizer_root)}
        else:
            raise ValueError("Tokenizer asset path is missing: " + str(tokenizer))
        template = digest({"chat_template": getattr(loaded, "chat_template", None) or "",
                           "tokenizer_files": tokenizer_files})
    if hasattr(identity, "to_dict"):
        identity_value = identity.to_dict()
    else:
        identity_value = identity
    return identity_value, digest(identity_value), template


def prepare_shared(*, model, family, profile, rows, skills, program=None, seed=42,
                   root, output, test_profile=True, dev_per_skill=DEV_PER_SKILL,
                   model_path=None, tokenizer=None, force_new=False,
                   device="cpu", max_refresh_records=None,
                   max_context_tokens=None, program_factory=None,
                   policy_record=None, focus=None,
                   protocol="skill_conditioned_v1", extra_identity=None):
    """Publish or validate one package; never overwrite a valid package."""
    root = Path(root)
    final = root / model
    lock_dir = root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_dir / (model + "-" + profile + ".lock")
    dev = select_skill_dev(rows, skills=tuple(skills),
                           per_skill=int(dev_per_skill))
    if dev["gaps"]:
        raise ValueError("Shared dev selection has gaps: " + str(dev["gaps"]))
    dev_ids = set(dev["unique_ids"])
    train_rows = [row for row in rows if row["id"] not in dev_ids]
    dev_rows = [row for row in rows if row["id"] in dev_ids]
    dev_hash = digest(sorted(dev["unique_ids"]))
    dev_rows_hash = digest(sorted(dev_rows, key=lambda row: row["id"]))
    tokenizer_value, tokenizer_hash, template_hash = _tokenizer_identity(
        family, tokenizer, test_profile)
    staging = None
    if model_path is not None:
        source_path = Path(model_path)
        model_path_kind = "reference"
    elif final.exists() and (final / "manifest.json").is_file():
        existing_manifest = read(final / "manifest.json")
        source_path = Path(existing_manifest["m0"]["path"])
        if not source_path.is_absolute():
            source_path = final / source_path
        model_path_kind = "owned_copy"
    else:
        if not test_profile:
            raise ValueError("Real shared initialization needs an explicit model path")
        import torch
        torch.manual_seed(int(seed))
        staging = root / (".m0-stage-" + uuid4().hex + ".tmp")
        staging.mkdir(parents=True)
        _tiny_model_class(family)(_tiny_config(family)).save_pretrained(
            staging, safe_serialization=True)
        source_path = staging
        model_path_kind = "owned_copy"
    m0_fp = checkpoint_fingerprint(source_path)[0]
    base_request_identity = digest({
        "model": model, "family": family, "profile": profile,
        "protocol": protocol,
        "seed": int(seed), "skills": list(skills),
        "rows_hash": digest(rows), "rows_content_hash": digest(
            {row["id"]: digest(row) for row in rows}),
        "dev_per_skill": int(dev_per_skill),
        "max_refresh_records": int(max_refresh_records) if max_refresh_records is not None else None,
        "max_context_tokens": int(max_context_tokens) if max_context_tokens is not None else None,
        "signal_policy": "pool_bound_bf16_v2",
        "dev_ids_hash": dev_hash, "dev_rows_hash": dev_rows_hash,
        "train_ids_hash": digest([row["id"] for row in train_rows]),
        "m0_fingerprint": m0_fp,
        "tokenizer": tokenizer_value,
        "tokenizer_hash": tokenizer_hash,
        "template_hash": template_hash,
        "bootstrap": digest(extra_identity) if extra_identity else None,
        "synthetic": bool(test_profile)})

    def _existing_check():
        existing = load_shared(root, model, profile=profile, family=family,
                               model_identity=model, ignore_lock=True)
        if existing.get("base_request_identity") != base_request_identity:
            raise ValueError("Shared package exists for a different initialization request")
        if program is not None:
            expected_program = parse_program(dict(program)).recipe_hash
            if existing["p0"]["program_hash"] != expected_program:
                raise ValueError("Shared package exists for a different program")
        return existing

    if final.exists() and not force_new:
        return _existing_check()
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if final.exists():
            return _existing_check()
        raise RuntimeError("Shared initialization is in progress or incomplete: "
                           + str(final))
    try:
        if final.exists() and not force_new:
            return _existing_check()
        if program is None:
            if not callable(program_factory):
                raise ValueError("Production shared init needs one Lopt policy -> initial_program factory")
            generated = program_factory(
                skills=tuple(skills), seed=int(seed),
                expected_m0_fingerprint=m0_fp,
                expected_train_ids=[row["id"] for row in train_rows],
                expected_dev_ids=[row["id"] for row in dev_rows],
                expected_pool_rows_hash=digest(
                    {row["id"]: digest(row) for row in rows}),
                extra_identity=extra_identity)
            if isinstance(generated, dict) and "program" in generated:
                program = generated["program"]
                policy_record = generated.get("policy_record", policy_record)
                focus = generated.get("focus", focus)
            else:
                program = generated
        program_input = parse_program(dict(program))
        if not test_profile:
            from self_curate.search.skill_direction import skill_branches
            skill_branches(program_input, focus or _resolve_focus(program_input, skills))
        request_identity = digest({
            "base_request_identity": base_request_identity,
            "program_hash": program_input.recipe_hash,
            "policy_record": digest(policy_record) if policy_record else None})
        temp = root / ("." + model + "." + uuid4().hex + ".tmp")
        temp.mkdir(parents=True)
        (temp / "pool").mkdir()
        (temp / "pool" / "pool.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n"
                    for row in rows), encoding="utf-8")
        (temp / "pool" / "train.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n"
                    for row in train_rows), encoding="utf-8")
        (temp / "rows.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8")
        (temp / "dev").mkdir()
        (temp / "dev" / "dev.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n"
                    for row in sorted(dev_rows, key=lambda row: row["id"])),
            encoding="utf-8")
        program_spec = program_input
        write(temp / "p0" / "program.json", program_spec.to_dict())
        program_focus = _resolve_focus(program_spec, skills)
        focus = list(focus or program_focus)
        policy = {"schema": "exp002-ablation-p0-policy-v1", "synthetic": bool(test_profile),
                  "focus": focus, "program_focus": program_focus,
                  "program_hash": program_spec.recipe_hash,
                  "selection_rule": "fixed_program", "final_benchmark_visible": False,
                  "seed": int(seed),
                  "focus_source": ("lopt_policy" if policy_record else "program"),
                  "policy_record": policy_record}
        write(temp / "p0" / "policy.json", policy)
        model_dir = temp / "model"
        if model_path_kind == "owned_copy" and model_path is None:
            import shutil
            shutil.copytree(source_path, model_dir)
            source_path = model_dir
        elif model_path is not None:
            source_path = Path(model_path)
        m0 = {"path": (str(source_path.resolve()) if model_path is not None else "model"),
              "fingerprint": m0_fp, "parameterization": profile,
              "tokenizer": tokenizer or "fixture-tokenizer-v1",
              "tokenizer_hash": tokenizer_hash, "template_hash": template_hash}
        s0 = _compute_s0(model_path=source_path, family=family, rows=train_rows,
                         program=program_spec, skills=tuple(skills),
                         output=temp / "s0", test_profile=test_profile, seed=seed,
                         tokenizer=tokenizer, device=device,
                         max_refresh_records=max_refresh_records,
                         max_context_tokens=max_context_tokens)
        p0 = {"program_path": "p0/program.json",
              "program_hash": program_spec.recipe_hash,
              "policy_path": "p0/policy.json",
              "policy_hash": digest(policy), "seed": int(seed),
              "focus": focus, "program_focus": program_focus,
              "focus_source": policy["focus_source"],
              "policy_record": policy_record,
              "selection_rule": "fixed_program"}
        dev_value = {"path": "dev/dev.jsonl",
                     "file_hash": sha(temp / "dev" / "dev.jsonl"),
                     "identity": dev["identity"],
                     "unique_ids_hash": digest(sorted(dev["unique_ids"])),
                     "seed": int(seed),
                     "skills": list(skills), "per_skill": int(dev_per_skill)}
        pool_value = {"path": "pool",
                      "pool_hash": sha(temp / "pool" / "pool.jsonl"),
                      "train_hash": sha(temp / "pool" / "train.jsonl"),
                      "train_size": len(train_rows)}
        source = {"module": str(Path(__file__).resolve()),
                  "module_sha": sha(Path(__file__).resolve())}
        body = _manifest_body(
            model=model, family=family, profile=profile, seed=seed,
            test_profile=test_profile, m0=m0, s0={"path": "s0/s0.json",
                                                 "s0_hash": sha(temp / "s0" / "s0.json"),
                                                 "snapshot_hash": s0["snapshot"]["snapshot_hash"],
                                                 "records_hash": s0["records_hash"],
                                                 "metrics_available": s0["metrics_available"]},
            p0=p0, dev=dev_value, pool=pool_value,
            all_rows=sha(temp / "rows.jsonl"), source=source,
            model_path_kind=model_path_kind)
        body["request_identity"] = request_identity
        body["base_request_identity"] = base_request_identity
        body["focus"] = list(focus)
        body["manifest_hash"] = digest({k: v for k, v in body.items()
                                        if k != "manifest_hash"})
        write(temp / "manifest.json", body)
        (temp / COMPLETE).write_text(body["manifest_hash"], encoding="utf-8")
        if final.exists():
            raise FileExistsError("Shared package appeared concurrently: " + str(final))
        from self_curate.experiments.ordinary.common import atomic_replace
        atomic_replace(temp, final)
        return load_shared(root, model, profile=profile, family=family,
                           model_identity=model, ignore_lock=True)
    finally:
        try:
            os.close(descriptor)
        finally:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
        if staging is not None and staging.exists():
            import shutil
            shutil.rmtree(staging, ignore_errors=True)


def load_shared(root, model, *, profile=None, family=None, model_identity=None,
                verify_contents=True, ignore_lock=False):
    final = Path(root) / model
    lock = Path(root) / ".locks" / (model + "-" + str(profile) + ".lock")
    if lock.exists() and not ignore_lock:
        raise RuntimeError("Shared initialization lock is still present: " + str(lock))
    manifest_path = final / "manifest.json"
    complete = final / COMPLETE
    if not manifest_path.is_file() or not complete.is_file():
        raise FileNotFoundError("Shared package is incomplete: " + str(final))
    manifest = read(manifest_path)
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported shared initialization schema")
    body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if manifest.get("manifest_hash") != digest(body):
        raise ValueError("Shared initialization manifest changed")
    if complete.read_text(encoding="utf-8").strip() != manifest["manifest_hash"]:
        raise ValueError("Shared initialization completion marker changed")
    if profile is not None and manifest.get("profile") != profile:
        raise ValueError("Shared package profile mismatch")
    if family is not None and manifest.get("family") != family:
        raise ValueError("Shared package family mismatch")
    if model_identity is not None and manifest.get("model") != model_identity:
        raise ValueError("Shared package model mismatch")
    if verify_contents:
        m0_path = Path(manifest["m0"]["path"])
        if not m0_path.is_absolute():
            m0_path = final / m0_path
        if not m0_path.exists():
            raise FileNotFoundError("Shared M0 is missing: " + str(m0_path))
        if checkpoint_fingerprint(m0_path)[0] != manifest["m0"]["fingerprint"]:
            raise ValueError("Shared M0 content changed")
        s0_path = Path(manifest["s0"]["path"])
        if not s0_path.is_absolute():
            s0_path = final / s0_path
        if not s0_path.is_file() or sha(s0_path) != manifest["s0"]["s0_hash"]:
            raise ValueError("Shared S0 content changed")
        s0_value = read(s0_path)
        if s0_value.get("snapshot", {}).get("snapshot_hash") != manifest["s0"]["snapshot_hash"]:
            raise ValueError("Shared S0 snapshot identity changed")
        program_path = Path(manifest["p0"]["program_path"])
        if not program_path.is_absolute():
            program_path = final / program_path
        program = parse_program(read(program_path))
        if program.recipe_hash != manifest["p0"]["program_hash"]:
            raise ValueError("Shared P0 program changed")
        policy_path = Path(manifest["p0"]["policy_path"])
        if not policy_path.is_absolute():
            policy_path = final / policy_path
        if digest(read(policy_path)) != manifest["p0"]["policy_hash"]:
            raise ValueError("Shared P0 policy changed")
        dev_path = Path(manifest["dev"]["path"])
        if not dev_path.is_absolute():
            dev_path = final / dev_path
        if not dev_path.is_file():
            raise FileNotFoundError("Shared dev set is missing")
        if manifest["dev"].get("file_hash") and sha(dev_path) != manifest["dev"]["file_hash"]:
            raise ValueError("Shared dev content changed")
        dev_rows = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        if digest(sorted(row["id"] for row in dev_rows)) != manifest["dev"]["unique_ids_hash"]:
            raise ValueError("Shared dev selection changed")
        pool_path = Path(manifest["pool"]["path"])
        if not pool_path.is_absolute():
            pool_path = final / pool_path
        pool_path = pool_path / "pool.jsonl"
        if sha(pool_path) != manifest["pool"]["pool_hash"]:
            raise ValueError("Shared pool changed")
        train_path = pool_path.with_name("train.jsonl")
        if (manifest["pool"].get("train_hash")
                and sha(train_path) != manifest["pool"]["train_hash"]):
            raise ValueError("Shared training pool changed")
    manifest["_root"] = str(final)
    return manifest


def load_s0_values(shared, metric="nll"):
    """Load the actual S0 metric values, never only the hash."""
    root = Path(shared.get("_root") or shared["root"])
    path = Path(shared["s0"]["path"])
    if not path.is_absolute():
        path = root / path
    value = read(path)
    mapping = (value.get("snapshot") or {}).get("mapping") or {}
    rows = {}
    for data_id, cells in mapping.items():
        cell = cells.get(metric)
        if isinstance(cell, dict) and cell.get("value") is not None:
            rows[data_id] = float(cell["value"])
    return rows


def load_s0_snapshot(shared):
    from self_curate.signals.metric_snapshot import MetricSnapshot
    root = Path(shared.get("_root") or shared["root"])
    path = Path(shared["s0"]["path"])
    if not path.is_absolute():
        path = root / path
    value = read(path)
    snapshot = MetricSnapshot.from_dict(value["snapshot"])
    if snapshot.snapshot_hash != shared["s0"]["snapshot_hash"]:
        raise ValueError("S0 snapshot identity differs from the shared manifest")
    return snapshot


def load_s0_spec(shared):
    root = Path(shared.get("_root") or shared["root"])
    path = Path(shared["s0"]["path"])
    if not path.is_absolute():
        path = root / path
    value = read(path)
    if not isinstance(value.get("spec"), dict):
        raise ValueError("S0 package has no signal specification")
    from self_curate.contracts.signals import SignalSpec
    return SignalSpec(**value["spec"])


def rank_ids_by_s0(shared, metric="nll", descending=False):
    values = load_s0_values(shared, metric=metric)
    return [data_id for data_id, _ in sorted(
        values.items(), key=lambda item: ((-item[1]) if descending else item[1],
                                          item[0]))]


def bundle_block(shared, *, root):
    return {
        "schema": "exp002-ablation-shared-consumer-v1",
        "root": str(Path(root).resolve()),
        "manifest": str((Path(root) / shared["model"] / "manifest.json").resolve()),
        "manifest_hash": shared["manifest_hash"],
        "logical_identity": shared["logical_identity"],
        "model": shared["model"], "family": shared["family"],
        "profile": shared["profile"], "seed": shared["seed"],
        "m0_fingerprint": shared["m0"]["fingerprint"],
        "s0_hash": shared["s0"]["s0_hash"],
        "s0_snapshot_hash": shared["s0"]["snapshot_hash"],
        "p0_program_hash": shared["p0"]["program_hash"],
        "p0_policy_hash": shared["p0"]["policy_hash"],
        "dev_identity": shared["dev"]["identity"],
        "dev_unique_ids_hash": shared["dev"]["unique_ids_hash"],
        "pool_hash": shared["pool"]["pool_hash"],
    }


def validate_bundle_shared(bundle):
    block = bundle.get("shared_init")
    if not isinstance(block, dict):
        raise ValueError("Ablation bundle has no shared initialization block")
    shared = load_shared(block["root"], block["model"],
                         profile=block.get("profile"), family=block.get("family"),
                         model_identity=block.get("model"))
    expected = bundle_block(shared, root=block["root"])
    for key in ("manifest_hash", "logical_identity", "model", "family", "profile",
                "seed", "m0_fingerprint", "s0_hash", "s0_snapshot_hash",
                "p0_program_hash", "p0_policy_hash", "dev_identity",
                "dev_unique_ids_hash", "pool_hash"):
        if block.get(key) != expected.get(key):
            raise ValueError("Bundle shared initialization consumer changed: " + key)
    if bundle.get("test_profile") is False and shared.get("synthetic"):
        raise ValueError("Formal bundle cannot consume a synthetic shared package")
    if not bundle.get("test_profile") and not shared.get("synthetic"):
        train = Path(bundle["pool"]) / "pool.jsonl"
        if sha(train) != shared["pool"]["train_hash"]:
            raise ValueError("Production pool must contain only the frozen training split")
        if not shared["dev"].get("file_hash") or sha(Path(bundle["if_dev_rows"])) != shared["dev"]["file_hash"]:
            raise ValueError("Production dev file differs from the frozen shared split")
    return shared
