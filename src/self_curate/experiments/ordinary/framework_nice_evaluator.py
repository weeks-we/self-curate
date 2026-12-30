"""Project-owned real NICE evaluator for the framework LoRA short test.

The evaluator consumes the exact selected BatchManifest only.  For each target
task it generates the frozen number of M rollouts with the current accepted
LoRA model, scores them with the project IF checker, and computes the
reward-weighted SUM-NLL direction.  Candidate directions are the supervised
answer-token MEAN-NLL gradient transformed by the immutable named Adam asset.
Both sides are streamed through the existing 8192/seed-42 CountSketch so full
raw LoRA gradients are never accumulated for every task or sample.  No
optimizer step is called and model/Adam state is verified read-only.

Cache identities bind model/base/adapter bytes, tokenizer/template, task
content, rollout configuration, checker, loss/supervision, parameter
coordinates, Adam asset, projection and dtype.  Only actually selected rows
are differentiated; cached target/sample work is not re-charged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import MethodType, SimpleNamespace

from self_curate.contracts import ModelRef, digest
from self_curate.contracts.parsing import model_ref as parse_model_ref

from .common import read, sha, write
from .framework_adapters import (
    NICEProductionProvider, scoring_framework_asset, validate_scoring_asset,
)
from .framework_if_checker import CHECKER_IDENTITY, check as if_check
from .framework_nice import (
    FrameworkNICEConfig, FrameworkNICESample, FrameworkNICETarget,
)

CACHE_SCHEMA = "framework-nice-cache-v1"
DEFAULT_ROLLOUT = {
    "temperature": 1.2, "top_p": 0.95, "top_k": 50,
    "max_new_tokens": 4096, "max_model_len": 16384, "thinking": False,
    "engine": "local_huggingface_exact_token_ids",
}


class NICETask:
    __slots__ = ("task_id", "skill", "row", "source_data_id")

    def __init__(self, task_id, skill, row):
        source_data_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(source_data_id, str) or not source_data_id.strip():
            raise ValueError("NICE development task lacks a frozen source_data_id")
        self.task_id = task_id
        self.skill = skill
        self.row = row
        self.source_data_id = source_data_id


def _batch_view(batch):
    if isinstance(batch, dict):
        batch_id = batch.get("batch_id")
        order = batch.get("training_order")
    else:
        batch_id = getattr(batch, "batch_id", None)
        order = getattr(batch, "training_order", None)
    if not isinstance(batch_id, str) or not batch_id:
        raise ValueError("NICE needs batch_id")
    if not isinstance(order, (list, tuple)) or not order:
        raise ValueError("NICE needs nonempty training_order")
    if any(not isinstance(v, str) or not v for v in order):
        raise ValueError("NICE training_order must contain sample IDs")
    if len(set(order)) != len(order):
        raise ValueError("NICE training_order contains duplicates")
    return SimpleNamespace(batch_id=batch_id, training_order=list(order))


def _request_view(request, batch):
    req_batch = None
    if isinstance(request, dict):
        req_batch = request.get("batch")
    else:
        req_batch = getattr(request, "batch", None)
    if req_batch is not None:
        other = _batch_view(req_batch)
        if other.training_order != batch.training_order:
            raise ValueError("NICE request batch differs from supplied batch")
    return SimpleNamespace(batch=batch)


class NICEProductionEvaluator:
    """Buildable project evaluator; model weights are loaded only for misses."""

    def __init__(self, *, bundle, output):
        if not isinstance(bundle, dict):
            raise ValueError("NICE evaluator needs a bundle object")
        if bundle.get("inner_mode", "nice") != "nice":
            raise ValueError("NICE evaluator only supports inner_mode=nice")
        self.bundle = bundle
        self.config = (read(bundle["config"]) if isinstance(bundle.get("config"), str)
                       else dict(bundle.get("config") or {}))
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.test_profile = bool(bundle.get("test_profile"))
        self.skills = tuple(bundle.get("skill_catalog") or ())
        if not self.skills or len(set(self.skills)) != len(self.skills):
            raise ValueError("NICE needs a frozen nonempty unique skill catalog")
        self.seed = int(self.config.get("seed",
                         self.config.get("training", {}).get("seed", 42)))
        self.rollout = self._rollout_config()
        self.adapter_records = None
        self._dev_rows = self._load_dev_rows()
        self._pool_rows = self._load_pool_rows()
        self._dev_by_id = {row["id"]: row for row in self._dev_rows}
        self._pool_by_id = {row["id"]: row for row in self._pool_rows}
        if set(self._dev_by_id) & set(self._pool_by_id):
            raise ValueError("Development rows leaked into the frozen training pool")
        self._tasks_by_row = {}
        self._model = None
        self._model_key = None
        self._tokenizer = None
        self._tokenizer_identity = None
        self._model_baseline_hash = None
        self._call = None
        self.cache_root = self.output / "cache"

    # ---- bundle inputs -------------------------------------------------
    @staticmethod
    def _load_rows(path):
        path = Path(path)
        if not path.is_file():
            raise ValueError("Missing NICE data file: " + str(path))
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _load_dev_rows(self):
        path = self.bundle.get("if_dev_rows")
        if not path:
            raise ValueError("NICE needs frozen if_dev_rows")
        rows = self._load_rows(path)
        if not rows:
            raise ValueError("NICE development rows are empty")
        ids = [row.get("id") for row in rows]
        if any(not isinstance(v, str) or not v for v in ids) or len(set(ids)) != len(ids):
            raise ValueError("NICE development rows need unique IDs")
        return rows

    def _load_pool_rows(self):
        pool = self.bundle.get("pool")
        if not pool:
            raise ValueError("NICE needs the frozen training pool")
        rows = self._load_rows(Path(pool) / "pool.jsonl")
        if not rows:
            raise ValueError("NICE frozen training pool is empty")
        ids = [row.get("id") for row in rows]
        if any(not isinstance(v, str) or not v for v in ids) or len(set(ids)) != len(ids):
            raise ValueError("NICE pool rows need unique IDs")
        return rows

    def _rollout_config(self):
        supplied = dict(self.bundle.get("nice_rollout") or {})
        if self.test_profile:
            settings = dict(DEFAULT_ROLLOUT)
            settings["max_new_tokens"] = 4
            settings.update(supplied)
        else:
            settings = dict(DEFAULT_ROLLOUT)
            if supplied and supplied != settings:
                raise ValueError(
                    "Formal NICE rollout configuration differs from the frozen "
                    "EXP001-compatible settings")
        settings["thinking"] = False
        if not (0 < float(settings["max_new_tokens"]) < int(settings["max_model_len"])):
            raise ValueError("Invalid NICE rollout token budget")
        return settings

    # ---- scoring asset / reference resolution --------------------------
    def _resolve_scoring_asset(self, ref):
        scoring = self.bundle.get("scoring_assets")
        errors = []
        candidates = []
        if isinstance(scoring, dict) and scoring:
            candidates.append(("bundle", scoring))
        if isinstance(scoring, str) and scoring:
            p = Path(scoring)
            if not p.is_file():
                raise ValueError("Scoring asset path is missing: " + str(p))
            loaded_scoring = read(p)
            candidates.append(("path", loaded_scoring))
            if isinstance(loaded_scoring, dict) and loaded_scoring.get("adam_receipt"):
                asset_dirs_extra = [Path(loaded_scoring["adam_receipt"]).resolve().parent / "by-model"]
            else:
                asset_dirs_extra = []
        else:
            asset_dirs_extra = []
        asset_dirs = list(asset_dirs_extra)
        env_dir = os.environ.get("FRAMEWORK_SCORING_ASSET_DIR")
        if env_dir:
            asset_dirs.append(Path(env_dir))
        if isinstance(scoring, dict) and scoring.get("adam_receipt"):
            receipt = Path(scoring["adam_receipt"])
            asset_dirs.append(receipt.parent / "by-model")
        if self.bundle.get("scoring_assets_dir"):
            asset_dirs.append(Path(self.bundle["scoring_assets_dir"]))
        for folder in asset_dirs:
            for name in (ref.model_hash + ".json", str(ref.adapter_hash) + ".json"):
                path = folder / name
                if path.is_file():
                    candidates.append((str(path), read(path)))
        for label, manifest in candidates:
            try:
                validate_scoring_asset(
                    manifest, expected_model_ref=ref,
                    expected_adapter_hash=ref.adapter_hash)
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                continue
            asset = scoring_framework_asset(manifest)
            from .framework_nice import load_readonly_adam
            receipt = manifest.get("receipt") or read(manifest["adam_receipt"])
            state, coordinates = load_readonly_adam(
                receipt, manifest["scoring_model_ref"]["adam_model_identity"])
            if coordinates != manifest["coordinates"]:
                raise ValueError("Scoring Adam coordinates changed")
            asset.adam_state = state
            asset.receipt = receipt
            return manifest, asset
        if not candidates:
            raise ValueError("Missing scoring Adam asset for the current accepted model")
        raise ValueError(
            "No scoring Adam asset matches accepted model/adapter: "
            + "; ".join(errors[:3])
            + f" (model_hash={ref.model_hash}, adapter_hash={ref.adapter_hash})")

    @staticmethod
    def _as_ref(value):
        if isinstance(value, ModelRef):
            ref = value
        elif isinstance(value, dict):
            if isinstance(value.get("model_ref"), dict):
                value = value["model_ref"]
            ref = parse_model_ref(value)
        else:
            raise ValueError("NICE model_ref must be a canonical ModelRef")
        if ref.parameterization != "lora":
            raise ValueError("Framework NICE short test requires a LoRA ModelRef")
        if not ref.adapter_hash:
            raise ValueError("LoRA ModelRef lacks adapter_hash")
        return ref

    def _initial_adapter_hash(self):
        raw = self.bundle.get("initial_adapter_hash")
        if not raw:
            from self_curate.training.artifacts import checkpoint_fingerprint
            raw = checkpoint_fingerprint(Path(self.bundle["initial_adapter"]))[0]
        return raw

    def _adapter_path_for(self, ref):
        if ref.adapter_hash == self._initial_adapter_hash():
            return Path(self.bundle["initial_adapter"])
        records = list(self.adapter_records or ())
        records += list(self.bundle.get("adapter_records") or ())
        for record in records:
            if not isinstance(record, dict):
                continue
            nested = (record.get("model_ref")
                      if isinstance(record.get("model_ref"), dict) else {})
            hashes = {record.get("adapter_hash"), record.get("adapter_fingerprint"),
                      record.get("identity"), record.get("model_hash"),
                      nested.get("adapter_hash")}
            if ref.adapter_hash in hashes or ref.model_hash in hashes:
                adapter = record.get("adapter") or record.get("path")
                if adapter and Path(adapter).is_dir():
                    from self_curate.training.artifacts import checkpoint_fingerprint
                    fingerprint = checkpoint_fingerprint(Path(adapter))[0]
                    if fingerprint != ref.adapter_hash:
                        raise ValueError(
                            "Registered adapter bytes differ from NICE model_ref: " + str(adapter))
                    return Path(adapter)
        raise ValueError(
            "No verified local adapter path for NICE model_ref "
            f"(model_hash={ref.model_hash}, adapter_hash={ref.adapter_hash}); "
            "register the accepted adapter before scoring")

    def register_adapter_record(self, record):
        """Remember one verified accepted adapter path for later NICE calls."""
        if not isinstance(record, dict):
            raise ValueError("Adapter record must be an object")
        nested = record.get("model_ref") if isinstance(record.get("model_ref"), dict) else {}
        adapter = record.get("adapter") or record.get("path") or nested.get("adapter")
        adapter_hash = (record.get("adapter_hash") or record.get("adapter_fingerprint")
                        or record.get("identity") or nested.get("adapter_hash"))
        if not adapter or not Path(adapter).is_dir():
            raise ValueError("Accepted adapter record lacks an existing adapter directory")
        from self_curate.training.artifacts import checkpoint_fingerprint
        if adapter_hash and checkpoint_fingerprint(Path(adapter))[0] != adapter_hash:
            raise ValueError("Accepted adapter record bytes differ from adapter_hash")
        stored = dict(record)
        stored["adapter"] = str(Path(adapter).resolve())
        stored["adapter_hash"] = adapter_hash
        records = list(self.adapter_records or ())
        key = stored.get("adapter_hash") or stored.get("identity")
        if not any((item.get("adapter_hash") or item.get("identity")) == key
                   for item in records if isinstance(item, dict)):
            records.append(stored)
        self.adapter_records = records
        return stored

    # ---- model loading (current accepted adapter only) -----------------
    def _ensure_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        from transformers import AutoTokenizer
        from self_curate.preparation.ordinary_tokenization import renderer
        tokenizer = AutoTokenizer.from_pretrained(
            self.bundle["tokenizer"], local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        self._tokenizer = tokenizer
        self._tokenizer_identity = renderer(tokenizer).identity
        return tokenizer

    def _load_model(self, ref):
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        from self_curate.training.artifacts import checkpoint_fingerprint
        from self_curate.training.peft_store import LoRASettings
        from self_curate.training.chunked_loss import causal_loss_sum

        if self._model is not None and self._model_key == (ref.model_hash, ref.adapter_hash):
            return self._model
        use_cuda = torch.cuda.is_available()
        if not use_cuda and not self.test_profile:
            raise RuntimeError("Production NICE needs the compute-card CUDA GPU")
        if use_cuda:
            device = "cuda:0"
            dtype = torch.bfloat16
            dtype_name = "bfloat16"
        else:
            device = "cpu"
            dtype = torch.float32
            dtype_name = "float32"
        tokenizer = self._ensure_tokenizer()
        if self._tokenizer_identity != ref.tokenizer:
            raise ValueError("Tokenizer/template identity differs from ModelRef")
        base_path = Path(self.bundle["model_path"])
        base_fp = checkpoint_fingerprint(base_path)[0]
        if base_fp != ref.weights_hash:
            raise ValueError("Frozen base fingerprint differs from ModelRef")
        settings = LoRASettings.from_dict(self.bundle["lora"])
        adapter_path = self._adapter_path_for(ref)
        adapter_fp = checkpoint_fingerprint(adapter_path)[0]
        if adapter_fp != ref.adapter_hash:
            raise ValueError("Adapter fingerprint differs from ModelRef")
        metadata_path = adapter_path / "self-curate-lora.json"
        if metadata_path.is_file():
            metadata = read(metadata_path)
            if metadata.get("config_hash") != settings.config_hash:
                raise ValueError("Adapter LoRA hyperparameters differ from bundle settings")
        adapter_config_path = adapter_path / "adapter_config.json"
        if not adapter_config_path.is_file():
            raise ValueError("Adapter config is missing: " + str(adapter_path))
        adapter_config = read(adapter_config_path)
        if (int(adapter_config.get("r", -1)) != settings.rank
                or int(adapter_config.get("lora_alpha", -1)) != settings.alpha
                or float(adapter_config.get("lora_dropout", -1)) != settings.dropout
                or adapter_config.get("bias") != settings.bias
                or adapter_config.get("use_dora", False) is not False
                or adapter_config.get("modules_to_save")
                or adapter_config.get("task_type") != "CAUSAL_LM"):
            raise ValueError("Adapter PEFT configuration differs from frozen LoRA profile")
        base = AutoModelForCausalLM.from_pretrained(
            str(base_path), local_files_only=True, trust_remote_code=False,
            dtype=dtype)
        target_modules = adapter_config.get("target_modules")
        resolved = set(settings.resolve(base))
        if isinstance(target_modules, str):
            import re
            matched = {name for name, module in base.named_modules()
                       if isinstance(module, torch.nn.Linear)
                       and re.fullmatch(target_modules, name)
                       and not any(part in name.split(".") for part in
                                   ("visual", "vision", "lm_head", "embed_tokens",
                                    "wte", "wpe"))}
            if matched != resolved:
                raise ValueError("Saved PEFT target_modules differ from frozen targets")
        elif isinstance(target_modules, (list, tuple, set)):
            normalized = set()
            for name, module in base.named_modules():
                if (isinstance(module, torch.nn.Linear)
                        and name.rsplit(".", 1)[-1] in set(target_modules)
                        and not any(part in name.split(".") for part in
                                    ("visual", "vision", "lm_head", "embed_tokens",
                                     "wte", "wpe"))):
                    normalized.add(name)
            if normalized != resolved:
                raise ValueError("Saved PEFT target_modules differ from frozen targets")
        else:
            raise ValueError("Adapter config has no target_modules")
        model = PeftModel.from_pretrained(
            base, str(adapter_path), is_trainable=True, local_files_only=True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("lora_" in name)
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("Loaded adapter has no trainable LoRA parameters")
        model.config.use_cache = False
        base_model = model.get_base_model()
        try:
            language = base_model.get_submodule(settings.language_path)
        except AttributeError:
            language = getattr(base_model, "model", base_model)
        head = base_model.get_output_embeddings()

        def loss_sum(this, input_ids, attention_mask, labels):
            hidden = language(
                input_ids=input_ids, attention_mask=attention_mask,
                use_cache=False).last_hidden_state
            return causal_loss_sum(hidden, labels, head,
                                   chunk_size=settings.loss_chunk_tokens)

        model.self_curate_loss_sum = MethodType(loss_sum, model)
        model.to(device)
        self._model = SimpleNamespace(
            model=model, ref=ref, adapter_path=adapter_path, adapter_fp=adapter_fp,
            base_path=base_path, base_fp=base_fp, settings=settings,
            device=device, dtype_name=dtype_name, tokenizer=tokenizer,
        )
        self._model_key = (ref.model_hash, ref.adapter_hash)
        names = sorted(name for name, p in model.named_parameters() if p.requires_grad)
        self._model_baseline_hash = self._parameter_hash(model, names)
        return self._model

    @staticmethod
    def _parameter_hash(model, names):
        import torch
        h = hashlib.sha256()
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name in names:
                value = params[name].detach().float().cpu().contiguous().numpy()
                h.update(name.encode("utf-8"))
                h.update(str(tuple(value.shape)).encode("utf-8"))
                h.update(value.tobytes())
        return h.hexdigest()

    # ---- dev tasks and cache keys --------------------------------------
    def _checker_task(self, row):
        if row["id"] not in self._tasks_by_row:
            from .framework_adapters import if_development_tasks
            self._tasks_by_row[row["id"]] = if_development_tasks([row])[0]
        return self._tasks_by_row[row["id"]]

    def _tasks_for_skills(self, main_skills):
        if not main_skills:
            raise ValueError("Skill-conditioned NICE needs main_skills")
        if len(set(main_skills)) != len(main_skills):
            raise ValueError("main_skills contains duplicates")
        if any(skill not in self.skills for skill in main_skills):
            raise ValueError("main_skills contains skills outside the frozen catalog")
        tasks = []
        for skill in main_skills:
            candidates = [row for row in self._dev_rows
                          if skill in (row.get("skills") or ())]
            candidates.sort(key=lambda row: digest({
                "seed": self.seed, "skill": skill, "id": row["id"],
                "content": row.get("content_hash")
                or digest(row.get("messages") or row)}))
            if len(candidates) < 20:
                raise ValueError(
                    f"Skill {skill} has only {len(candidates)} development tasks; "
                    "20 required")
            for row in candidates[:20]:
                tasks.append(NICETask(f"{skill}:{row['id']}", skill, row))
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("Duplicate NICE target task IDs")
        return tasks

    def _model_info_for_key(self, ctx):
        if ctx.get("model_info") is not None:
            return ctx["model_info"]
        adapter_path = self._adapter_path_for(ctx["ref"])
        from self_curate.training.artifacts import checkpoint_fingerprint
        adapter_fp = checkpoint_fingerprint(adapter_path)[0]
        if adapter_fp != ctx["ref"].adapter_hash:
            raise ValueError("Adapter fingerprint differs from ModelRef")
        base_fp = ctx["ref"].weights_hash
        tokenizer_identity = (ctx["ref"].tokenizer.to_dict()
                              if hasattr(ctx["ref"].tokenizer, "to_dict")
                              else str(ctx["ref"].tokenizer))
        try:
            import torch
            if torch.cuda.is_available():
                dtype_name = "bfloat16"
            else:
                if not self.test_profile:
                    raise RuntimeError("Production NICE needs the compute-card CUDA GPU")
                dtype_name = "float32"
        except ImportError:
            dtype_name = "float32" if self.test_profile else "bfloat16"
        info = (None, tokenizer_identity, base_fp, adapter_fp, dtype_name)
        ctx["model_info"] = info
        return info

    def _target_cache_key(self, row, rollout_index, ctx):
        info = self._model_info_for_key(ctx)
        return digest({
            "schema": CACHE_SCHEMA, "kind": "target",
            "model_ref": ctx["ref"].to_dict(),
            "model_hash": ctx["ref"].model_hash,
            "adapter_hash": ctx["ref"].adapter_hash,
            "base_fingerprint": info[2],
            "adapter_fingerprint": info[3],
            "tokenizer": info[1], "dtype": info[4],
            "lora": self.bundle.get("lora"),
            "row": row, "rollout_index": int(rollout_index),
            "rollouts_per_task": int(ctx["config"].rollouts_per_task),
            "rollout": self.rollout, "checker": CHECKER_IDENTITY,
            "projection": [ctx["config"].projection_dimension,
                           ctx["config"].projection_seed],
            "adam_identity": ctx["asset"].adam_identity,
            "coordinates": ctx["asset"].coordinates, "seed": self.seed,
        })

    def _sample_cache_key(self, sample_id, row, ctx):
        config = self.config
        lora_cfg = self.bundle.get("lora") or {}
        max_length = int(lora_cfg.get("max_length")
                         or config.get("training", {}).get("max_length", 2048))
        info = self._model_info_for_key(ctx)
        return digest({
            "schema": CACHE_SCHEMA, "kind": "sample",
            "model_ref": ctx["ref"].to_dict(),
            "model_hash": ctx["ref"].model_hash,
            "adapter_hash": ctx["ref"].adapter_hash,
            "base_fingerprint": ctx["ref"].weights_hash,
            "adapter_fingerprint": info[3], "tokenizer": info[1],
            "dtype": info[4], "lora": self.bundle.get("lora"),
            "sample_id": sample_id, "row": row,
            "loss": "assistant_token_mean_nll_v1",
            "supervision_policy": config.get("training", {}).get(
                "supervision_policy", "last_assistant_only_v1"),
            "max_length": max_length,
            "projection": [ctx["config"].projection_dimension,
                           ctx["config"].projection_seed],
            "adam_identity": ctx["asset"].adam_identity,
            "coordinates": ctx["asset"].coordinates,
            "adam_epsilon": ctx["config"].adam_epsilon,
            "betas": [ctx["config"].beta1, ctx["config"].beta2],
            "seed": self.seed,
        })

    def _cache_paths(self, kind, key):
        folder = self.cache_root / kind / key[:2]
        return folder / (key + ".npy"), folder / (key + ".json")

    def _read_cache(self, kind, key):
        vec_path, meta_path = self._cache_paths(kind, key)
        if not meta_path.is_file() or not vec_path.is_file():
            return None
        meta = read(meta_path)
        if (meta.get("schema") != CACHE_SCHEMA or meta.get("kind") != kind
                or meta.get("cache_key") != key
                or sha(vec_path) != meta.get("vector_sha256")):
            raise ValueError("NICE cache metadata/vector changed: " + str(meta_path))
        import numpy as np
        vector = np.load(vec_path, allow_pickle=False)
        if (vector.ndim != 1 or len(vector) != int(meta.get("dimension", -1))
                or not np.isfinite(vector).all()):
            raise ValueError("NICE cached vector is invalid: " + str(vec_path))
        return {"vector": vector.astype(np.float64), "meta": meta}

    def _write_cache(self, kind, key, vector, meta):
        import numpy as np
        vec_path, meta_path = self._cache_paths(kind, key)
        vec_path.parent.mkdir(parents=True, exist_ok=True)
        temp = vec_path.with_name(vec_path.name + "." + str(os.getpid()) + ".tmp.npy")
        np.save(str(temp), np.asarray(vector, dtype=np.float64))
        os.replace(temp, vec_path)
        record = {**meta, "schema": CACHE_SCHEMA, "kind": kind,
                  "cache_key": key, "dimension": int(len(vector)),
                  "vector_sha256": sha(vec_path), "synthetic": False}
        write(meta_path, record)
        return record

    def _rollout_seed(self, row, rollout_index):
        return (self.seed + int(digest({
            "task": row["id"], "rollout": int(rollout_index),
            "seed": self.seed})[:8], 16)) % (2 ** 31)

    def _ensure_loaded_model(self, ctx):
        if ctx.get("loaded") is None:
            model_info = self._load_model(ctx["ref"])
            model = model_info.model
            names = [name for name, p in model.named_parameters() if p.requires_grad]
            receipt_meta = ctx["asset"].receipt.get("parameters") or {}
            if set(names) != set(receipt_meta):
                raise ValueError(
                    "NICE Adam receipt parameter set differs from current LoRA model")
            for name, parameter in model.named_parameters():
                if (name in receipt_meta
                        and list(parameter.shape) != list(receipt_meta[name]["shape"])):
                    raise ValueError("NICE Adam receipt parameter shape differs: " + name)
            if (ctx["asset"].parameter_order
                    and tuple(ctx["asset"].parameter_order) != tuple(sorted(names))):
                raise ValueError("NICE Adam parameter_order differs from current LoRA model")
            ctx["loaded"] = model_info
            ctx["ordered_names"] = sorted(names)
        return ctx["loaded"]

    def _generate_answer(self, ctx, row, rollout_index):
        import torch
        info = self._ensure_loaded_model(ctx)
        model = info.model
        tokenizer = self._ensure_tokenizer()
        instruction = row.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            messages = list(row.get("messages") or ())
            users = [m["content"] for m in messages if m.get("role") == "user"]
            if not users:
                raise ValueError("NICE dev task has no user instruction: " + row["id"])
            instruction = users[-1]
        history = list(row.get("history") or ())
        messages = history + [{"role": "user", "content": instruction}]
        from self_curate.preparation.ordinary_tokenization import NonThinkingTokenizer
        prompt = NonThinkingTokenizer(tokenizer).apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True)
        if hasattr(prompt, "keys"):
            prompt = prompt["input_ids"]
        prompt = list(prompt)
        settings = self.rollout
        if (len(prompt) + int(settings["max_new_tokens"])
                > int(settings["max_model_len"])):
            raise ValueError("NICE rollout context exceeds frozen max_model_len")
        if len(prompt) >= int(settings["max_model_len"]):
            raise ValueError("NICE rollout prompt exceeds frozen max_model_len")
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        seed = self._rollout_seed(row, rollout_index)
        generation_model = model
        generation_model.eval()
        try:
            generation_model.gradient_checkpointing_disable()
        except Exception:
            pass
        generation_model.config.use_cache = True
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        input_ids = torch.tensor([prompt], dtype=torch.long, device=info.device)
        attention = torch.ones_like(input_ids)
        kwargs = {"max_new_tokens": int(settings["max_new_tokens"]),
                  "pad_token_id": pad_id,
                  "do_sample": float(settings["temperature"]) > 0}
        if kwargs["do_sample"]:
            kwargs.update(temperature=float(settings["temperature"]),
                          top_p=float(settings["top_p"]),
                          top_k=int(settings["top_k"]))
        started = time.monotonic()
        with torch.inference_mode():
            sequence = generation_model.generate(
                input_ids=input_ids, attention_mask=attention,
                repetition_penalty=1.0, typical_p=1.0, **kwargs)
        generated = sequence[0, len(prompt):].tolist()
        if not generated:
            raise ValueError("Empty NICE rollout for task " + row["id"])
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        return (prompt, generated, answer, len(prompt), len(generated),
                time.monotonic() - started)

    def _target_entry(self, ctx, row, rollout_index):
        key = self._target_cache_key(row, rollout_index, ctx)
        cached = self._read_cache("target", key)
        if cached is not None:
            return (cached["vector"], float(cached["meta"]["reward"]),
                    cached["meta"], True)
        if ctx.get("cache_only"):
            raise ValueError("Missing target in paired NICE reduction")
        (prompt, generated, answer, prompt_tokens, generated_tokens, gen_wall
         ) = self._generate_answer(ctx, row, rollout_index)
        checker_task = self._checker_task(row)
        verdict = if_check(checker_task, answer)
        reward = 1.0 if verdict.get("passed") is True else 0.0
        import numpy as np
        dim = ctx["config"].projection_dimension
        projection_seed = ctx["config"].projection_seed
        epsilon = ctx["config"].adam_epsilon
        betas = (ctx["config"].beta1, ctx["config"].beta2)
        grad_wall = 0.0
        norm = 0.0
        if reward != 0.0:
            import torch
            info = ctx["loaded"]
            model = info.model
            model.train()
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            except Exception:
                pass
            model.config.use_cache = False
            model.zero_grad(set_to_none=True)
            full = prompt + generated
            labels = [-100] * len(prompt) + generated
            ids_t = torch.tensor([full], dtype=torch.long, device=info.device)
            labels_t = torch.tensor([labels], dtype=torch.long, device=info.device)
            mask = torch.ones_like(ids_t)
            grad_started = time.monotonic()
            try:
                loss = model.self_curate_loss_sum(ids_t, mask, labels_t)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite NICE target loss")
                loss.backward()
                from .nice_projection import project
                params_map = dict(model.named_parameters())
                params = [(name, params_map[name]) for name in ctx["ordered_names"]]
                raw, _, norm = project(params, dim, projection_seed, epsilon,
                                       moments=None, betas=betas)
            finally:
                model.zero_grad(set_to_none=True)
                del ids_t, labels_t, mask
            grad_wall = time.monotonic() - grad_started
            vector = np.asarray(raw, dtype=np.float64)
            if not math.isfinite(reward):
                raise ValueError("Invalid NICE reward")
        else:
            vector = np.zeros(dim, dtype=np.float64)
        meta = {
            "task_id": row["id"], "rollout_index": int(rollout_index),
            "reward": float(reward), "passed": bool(verdict.get("passed")),
            "checker": verdict.get("checker"),
            "checker_scope": verdict.get("scope"),
            "answer_sha256": digest(answer), "answer_chars": len(answer),
            "prompt_tokens": int(prompt_tokens),
            "generated_tokens": int(generated_tokens),
            "gradient_norm": float(norm),
            "wall_seconds": float(gen_wall + grad_wall),
            "generated_seconds": float(gen_wall),
            "gradient_seconds": float(grad_wall),
            "rollout_seed": int(self._rollout_seed(row, rollout_index)),
            "projection": [dim, projection_seed],
            "synthetic": bool(self.test_profile),
        }
        self._write_cache("target", key, vector, meta)
        return vector, float(reward), meta, False

    def _sample_entry(self, ctx, sample_id):
        row = self._pool_by_id.get(sample_id)
        if row is None:
            raise ValueError(
                "Selected sample ID is missing from frozen pool: " + sample_id)
        key = self._sample_cache_key(sample_id, row, ctx)
        cached = self._read_cache("sample", key)
        if cached is not None:
            return cached["vector"], cached["meta"], True
        if ctx.get("cache_only"):
            raise ValueError("Missing sample in paired NICE reduction")
        import numpy as np
        import torch
        info = self._ensure_loaded_model(ctx)
        model = info.model
        tokenizer = self._ensure_tokenizer()
        lora_cfg = self.bundle.get("lora") or {}
        max_length = int(lora_cfg.get("max_length")
                         or self.config.get("training", {}).get("max_length", 2048))
        from self_curate.training.ordinary import encode_example
        encoded = encode_example(row, tokenizer, max_length,
                                 last_assistant_only=True)
        ids = list(encoded["input_ids"])
        labels = list(encoded["labels"])
        if len(ids) > max_length:
            raise ValueError("Selected sample exceeds training max_length: " + sample_id)
        supervised = sum(1 for value in labels[1:] if value != -100)
        if supervised < 1:
            raise ValueError("Selected sample has no supervised answer tokens")
        model.train()
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        except Exception:
            pass
        model.config.use_cache = False
        model.zero_grad(set_to_none=True)
        ids_t = torch.tensor([ids], dtype=torch.long, device=info.device)
        labels_t = torch.tensor([labels], dtype=torch.long, device=info.device)
        mask = torch.ones_like(ids_t)
        started = time.monotonic()
        try:
            loss_sum = model.self_curate_loss_sum(ids_t, mask, labels_t)
            loss = loss_sum / float(supervised)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite NICE candidate loss")
            loss.backward()
            from .nice_projection import project
            params_map = dict(model.named_parameters())
            params = [(name, params_map[name]) for name in ctx["ordered_names"]]
            _, adam, norm = project(
                params, ctx["config"].projection_dimension,
                ctx["config"].projection_seed, ctx["config"].adam_epsilon,
                moments=ctx["asset"].adam_state,
                betas=(ctx["config"].beta1, ctx["config"].beta2))
        finally:
            model.zero_grad(set_to_none=True)
            del ids_t, labels_t, mask
        wall = time.monotonic() - started
        vector = np.asarray(adam, dtype=np.float64)
        meta = {
            "sample_id": sample_id, "input_tokens": len(ids),
            "supervised_tokens": int(supervised), "loss": float(loss.detach()),
            "raw_norm": float(norm), "wall_seconds": float(wall),
            "projection": [ctx["config"].projection_dimension,
                           ctx["config"].projection_seed],
            "synthetic": bool(self.test_profile),
        }
        self._write_cache("sample", key, vector, meta)
        return vector, meta, False

    # ---- provider-facing callables -------------------------------------
    def _rollout_gradients(self, tasks, progress=None):
        ctx = self._call
        result = []
        for task in tasks:
            gradients = []
            rewards = []
            for index in range(int(ctx["config"].rollouts_per_task)):
                vector, reward, meta, cached = self._target_entry(ctx, task.row, index)
                gradients.append(vector)
                rewards.append(reward)
                ctx["usage"]["cache_hits"] += int(cached)
                if not cached:
                    prompt_tokens = int(meta.get("prompt_tokens", 0))
                    generated_tokens = int(meta.get("generated_tokens", 0))
                    ctx["usage"]["input_tokens"] += prompt_tokens
                    ctx["usage"]["output_tokens"] += generated_tokens
                    ctx["usage"]["processed_tokens"] += prompt_tokens + generated_tokens
                    ctx["usage"]["wall_seconds"] += float(meta.get("wall_seconds", 0.0))
                    ctx["usage"]["gpu_seconds"] += float(meta.get("wall_seconds", 0.0))
                    if reward != 0:
                        ctx["usage"]["new_gradient_samples"] += 1
                        ctx["usage"]["new_gradient_tokens"] += generated_tokens
                if progress is not None:
                    progress(1)
            result.append(FrameworkNICETarget(task.task_id, rewards, gradients,
                                              task.skill,
                                              source_data_id=task.source_data_id))
        return result

    def _sample_gradients(self, order, progress=None):
        ctx = self._call
        result = []
        for sample_id in order:
            vector, meta, cached = self._sample_entry(ctx, sample_id)
            result.append(FrameworkNICESample(sample_id, [vector]))
            ctx["usage"]["cache_hits"] += int(cached)
            if not cached:
                tokens = int(meta.get("input_tokens", 0))
                ctx["usage"]["input_tokens"] += tokens
                ctx["usage"]["processed_tokens"] += tokens
                ctx["usage"]["new_gradient_samples"] += 1
                ctx["usage"]["new_gradient_tokens"] += tokens
                ctx["usage"]["wall_seconds"] += float(meta.get("wall_seconds", 0.0))
                ctx["usage"]["gpu_seconds"] += float(meta.get("wall_seconds", 0.0))
            if progress is not None:
                progress(1)
        return result

    def _skill_by_sample(self, order):
        mapping = {}
        for sample_id in order:
            row = self._pool_by_id[sample_id]
            mapping[sample_id] = [
                skill for skill in (row.get("skills") or ())
                if skill in self.skills]
        return mapping

    def _paired_work(self, tasks, order, shard, receipts):
        ctx = self._call
        if ctx["config"].rollouts_per_task != 1:
            raise ValueError("Paired LoRA NICE requires M=1")
        task_keys = [self._target_cache_key(t.row, 0, ctx) for t in tasks]
        sample_keys = [self._sample_cache_key(i, self._pool_by_id[i], ctx) for i in order]
        # Repeated tasks across skills share a single writer, even on cache miss.
        owners = {k: i % 2 for i, k in enumerate(dict.fromkeys(task_keys))}
        def identity(rank):
            return dict(rank=rank, targets=digest([k for k in task_keys if owners[k] == rank]),
                        samples=digest(sample_keys[rank::2]))
        if shard is not None:
            if shard not in (0, 1) or receipts is not None:
                raise ValueError("Invalid NICE partition")
            local_tasks = [t for t, k in zip(tasks, task_keys) if owners[k] == shard]
            for label, items, fn in (("target", local_tasks, self._rollout_gradients),
                                     ("sample", order[shard::2], self._sample_gradients)):
                for n, item in enumerate(items, 1):
                    fn([item])
                    if n == 1 or n % 10 == 0 or n == len(items):
                        print(f"[NICE] shard={shard} {label} {n}/{len(items)} "
                              f"hits={ctx['usage']['cache_hits']}", flush=True)
            if ctx.get("loaded") is not None:
                model = ctx["loaded"].model
                names = ctx.get("ordered_names") or [n for n,p in model.named_parameters()
                                                     if p.requires_grad]
                if self._parameter_hash(model, names) != self._model_baseline_hash:
                    raise ValueError("NICE shard changed model weights")
            return dict(identity=identity(shard), usage=dict(ctx["usage"]))
        if [r["identity"] for r in receipts] != [identity(0), identity(1)]:
            raise ValueError("NICE shard cache identities differ")
        ctx["cache_only"] = True
        return None

    def __call__(self, *, request, batch, model_ref, main_skills=None,
                 nice_shard=None, nice_shards=None, **kwargs):
        ref = self._as_ref(model_ref)
        manifest, asset = self._resolve_scoring_asset(ref)
        batch_view = _batch_view(batch)
        request_view = _request_view(request, batch_view)
        order = list(batch_view.training_order)
        missing = [sample_id for sample_id in order if sample_id not in self._pool_by_id]
        if missing:
            raise ValueError(
                "NICE batch contains IDs outside frozen pool: " + str(missing[:5]))
        skills = tuple(main_skills or ())
        if not skills:
            raise ValueError("NICE needs frozen main_skills for this round")
        tasks = self._tasks_for_skills(skills)
        m = int(self.bundle.get("nice_rollouts", 1))
        if m != 1 and not self.test_profile:
            raise ValueError("Formal LoRA framework NICE requires M=1")
        config = FrameworkNICEConfig(
            tasks=20 * len(skills), rollouts_per_task=m,
            projection_dimension=8192, projection_seed=42,
            aggregation="skill_conditioned_v1",
            batch_reduction="skill_conditioned_macro_v1",
            main_skills=tuple(skills),
        )
        self._call = {
            "ref": ref, "asset": asset, "config": config,
            "usage": {"wall_seconds": 0.0, "gpu_seconds": 0.0,
                      "cache_hits": 0, "input_tokens": 0, "output_tokens": 0,
                      "processed_tokens": 0, "new_gradient_samples": 0,
                      "new_gradient_tokens": 0},
            "model_info": None, "loaded": None, "ordered_names": None,
        }
        ctx = self._call
        try:
            if nice_shard is not None or nice_shards is not None:
                partial = self._paired_work(tasks, order, nice_shard, nice_shards)
                if partial is not None:
                    return partial
            provider = NICEProductionProvider(
                reference_identity=ref.model_hash, tasks=tasks, asset=asset,
                rollout_gradients=self._rollout_gradients,
                sample_gradients=self._sample_gradients,
                skill_by_sample=self._skill_by_sample(order),
                config=config, usage=None,
                reward_identity=CHECKER_IDENTITY,
                checker_identity=CHECKER_IDENTITY,
                projected=True,
            )
            report = provider(
                request=request_view, batch=batch_view, model_ref=ref.to_dict())
            usage = ctx["usage"]
            if nice_shards is not None:
                # Final reads reconstruct the matrix; they are not additional cache hits.
                usage = {k: (max if k == "wall_seconds" else sum)(
                    r["usage"][k] for r in nice_shards) for k in usage}
                report["paired_workers"] = nice_shards
            report = {
                **report,
                "usage": {
                    "compute": {
                        "wall_seconds": float(usage["wall_seconds"]),
                        "gpu_seconds": float(usage["gpu_seconds"]),
                        "processed_tokens": int(usage["processed_tokens"]),
                    },
                    "scoring_tokens": int(usage["processed_tokens"]),
                    "new_gradient_samples": int(usage["new_gradient_samples"]),
                    "new_gradient_tokens": int(usage["new_gradient_tokens"]),
                    "cache_hits": int(usage["cache_hits"]),
                },
                "cache_hits": int(usage["cache_hits"]),
                "new_gradient_samples": int(usage["new_gradient_samples"]),
                "new_gradient_tokens": int(usage["new_gradient_tokens"]),
                "projected_coordinates": True,
                "scoring_asset_identity": manifest.get("asset_identity"),
                "synthetic": bool(self.test_profile),
            }
            if ctx.get("loaded") is not None:
                names = ctx.get("ordered_names") or [
                    name for name, p in ctx["loaded"].model.named_parameters()
                    if p.requires_grad]
                after = self._parameter_hash(ctx["loaded"].model, names)
                if after != self._model_baseline_hash:
                    raise ValueError("NICE evaluator changed LoRA model weights")
                report["weights_unchanged"] = True
                report["model_parameter_hash"] = after
            else:
                report["weights_unchanged"] = None
            if report.get("optimizer_step_called") is not False:
                raise ValueError("NICE provider reported an optimizer step")
            output_path = self.output / "reports" / (
                "report-" + digest({"batch": batch_view.batch_id,
                                    "model": ref.model_hash,
                                    "adapter_hash": ref.adapter_hash,
                                    "scoring_asset_identity": manifest.get("asset_identity"),
                                    "config": config.identity(),
                                    "skills": list(skills)})[:20] + ".json")
            write(output_path, report)
            report["report_path"] = str(output_path.resolve())
            return report
        finally:
            self._call = None


def build_nice_evaluator(*, bundle, output):
    """Entrypoint imported by the bundle's ``nice_evaluator_module``."""
    return NICEProductionEvaluator(bundle=bundle, output=output)
