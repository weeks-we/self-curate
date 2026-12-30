"""Local Transformers/PEFT LoRA store; no implicit model download or base update."""

from dataclasses import dataclass, asdict, fields
from pathlib import Path
import re
from self_curate.contracts import digest
from self_curate.contracts.parsing import model_ref
from self_curate.contracts.types import require
from self_curate.data.pool import file_sha256
from self_curate.training.recovery import read_json, atomic_json
from .artifacts import checkpoint_fingerprint
from .torch_backend import LoadedModel


@dataclass(frozen=True)
class LoRASettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    language_path: str = "model.language_model"
    bias: str = "none"
    seed: int = 42
    gradient_checkpointing: bool = True
    use_rslora: bool = False
    cpu_activation_offload: bool = False
    offload_min_tokens: int = 65536
    loss_chunk_tokens: int = 32

    def __post_init__(self):
        require(type(self.loss_chunk_tokens) is int and self.loss_chunk_tokens>0,"Positive loss chunk tokens required")
        require(
            type(self.rank) is int
            and self.rank > 0
            and type(self.alpha) is int
            and self.alpha > 0,
            "Invalid LoRA rank/alpha",
        )
        require(
            type(self.dropout) in (int, float) and 0 <= self.dropout < 1,
            "Invalid LoRA dropout",
        )
        require(
            self.bias == "none"
            and type(self.target_modules) is tuple
            and bool(self.target_modules),
            "Use explicit text LoRA modules with bias=none",
        )
        require(
            all(type(x) is str and x for x in self.target_modules),
            "Invalid target modules",
        )
        require(
            type(self.gradient_checkpointing) is bool
            and type(self.use_rslora) is bool
            and type(self.seed) is int
            and self.seed >= 0,
            "Invalid LoRA controls",
        )
        require(
            type(self.language_path) is str and self.language_path,
            "Explicit text model path required",
        )
        require(
            type(self.cpu_activation_offload) is bool
            and type(self.offload_min_tokens) is int
            and self.offload_min_tokens > 0,
            "Invalid activation offload policy",
        )

    @classmethod
    def from_dict(cls, value):
        """Strictly split algorithm fields from orchestration fields."""
        algorithm = {field.name for field in fields(cls)}
        orchestration = {
            "parameterization", "base_frozen", "world_size", "micro_batch_size",
            "gradient_accumulation_steps", "global_batch_size", "max_length",
            "max_len", "context_tokens", "agent_context_tokens",
            "agent_context_tokens_max", "rounds", "inner_attempts_per_round",
            "round_budgets", "pool_fraction", "learning_rate", "epochs", "seed", "engineering_only",
        }
        unknown = sorted(set(value) - algorithm - orchestration)
        if unknown:
            raise ValueError("Unknown LoRA profile fields: " + str(unknown))
        row = {key: value[key] for key in value if key in algorithm}
        if "target_modules" in row:
            row["target_modules"] = tuple(row["target_modules"])
        return cls(**row)

    @property
    def config_hash(self):
        return digest(asdict(self))

    def resolve(self, model):
        import torch

        forbidden = ("visual", "vision", "lm_head", "embed_tokens", "wte", "wpe")
        scoped, fallback = [], []
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if name.rsplit(".", 1)[-1] not in self.target_modules:
                continue
            if any(part in name.split(".") for part in forbidden):
                continue
            fallback.append(name)
            if (name == self.language_path
                    or name.startswith(self.language_path + ".")
                    or name.startswith("model.")):
                scoped.append(name)
        found = scoped or fallback
        require(
            bool(found),
            "No configured text linear modules matched; inspect the pinned model architecture",
        )
        # Qwen3-4B CausalLM uses model.layers.*; Qwen3.5 multimodal uses
        # model.language_model.*. Both are accepted only through real module names.
        require(
            all("lora" not in name.lower() for name in found),
            "LoRA target matched an existing adapter parameter",
        )
        return tuple(sorted(found))


class PeftModelStore:
    checkpoint_kind = "adapter"

    def __init__(
        self,
        *,
        base_path,
        initial_model,
        initial_adapter,
        settings,
        dtype="bfloat16",
        loader="AutoModelForImageTextToText",
        base_fingerprint=None,
    ):
        self.base_path, self.initial_adapter = (
            Path(base_path).resolve(),
            Path(initial_adapter).resolve(),
        )
        self.model_ref, self.settings, self.dtype, self.loader = (
            initial_model,
            settings,
            dtype,
            loader,
        )
        require(
            isinstance(settings, LoRASettings)
            and initial_model.adapter_hash is not None,
            "LoRA identity required",
        )
        require(
            base_fingerprint is not None
            and checkpoint_fingerprint(self.base_path)[0]
            == base_fingerprint
            == initial_model.weights_hash,
            "Verify downloaded base bytes before creating the model store",
        )
        require(
            checkpoint_fingerprint(self.initial_adapter)[0]
            == initial_model.adapter_hash,
            "Initial adapter bytes changed",
        )
        self._registered = {}
        require(
            read_json(self.initial_adapter / "self-curate-lora.json")["config_hash"]
            == settings.config_hash,
            "Initial LoRA hyperparameters differ from configuration",
        )
        self.resolved_targets = tuple(
            read_json(self.initial_adapter / "self-curate-lora.json")[
                "resolved_targets"
            ]
        )
        require(
            bool(self.resolved_targets)
            and all(
                (n.startswith(settings.language_path + ".") or n.startswith("model."))
                and n.rsplit(".", 1)[-1] in settings.target_modules
                for n in self.resolved_targets
            ),
            "Initial adapter targets differ from the configured text scope",
        )
        self._verify_adapter_config(self.initial_adapter)

    def _verify_adapter_config(self, path):
        actual = read_json(Path(path) / "adapter_config.json")
        expected = "^(?:" + "|".join(re.escape(n) for n in self.resolved_targets) + ")$"
        require(
            actual.get("r") == self.settings.rank
            and actual.get("lora_alpha") == self.settings.alpha
            and actual.get("lora_dropout") == self.settings.dropout
            and actual.get("bias") == self.settings.bias
            and actual.get("use_rslora", False) == self.settings.use_rslora
            and actual.get("task_type") == "CAUSAL_LM"
            and not actual.get("modules_to_save")
            and not actual.get("use_dora", False)
            and actual.get("target_modules") == expected,
            "PEFT adapter config disagrees with frozen LoRA settings",
        )

    @property
    def implementation_hash(self):
        return digest(
            {
                "code": file_sha256(Path(__file__)),
                "loss_code": file_sha256(Path(__file__).with_name("chunked_loss.py")),
                "model": self.model_ref.to_dict(),
                "lora": asdict(self.settings),
                "dtype": self.dtype,
                "loader": self.loader,
            }
        )

    def _base(self):
        import torch, transformers

        require(self.dtype in ("bfloat16", "float32"), "Unsupported model precision")
        require(
            self.loader in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM",
                            "AutoModelForCausalLM"),
            "Use a compatible text/multimodal auto loader for the pinned model",
        )
        model = getattr(transformers, self.loader).from_pretrained(
            str(self.base_path),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=getattr(torch, self.dtype),
        )
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def register_reference(self, value):
        """Register a verified trainer output path keyed by its identities."""
        if not isinstance(value, dict) or not value.get("adapter"):
            return
        path = Path(value["adapter"]).resolve()
        if not path.is_dir():
            raise ValueError("Registered adapter path is missing")
        fingerprint = checkpoint_fingerprint(path)[0]
        keys = {str(value[key]) for key in
                ("identity", "adapter_hash", "model_hash") if value.get(key)}
        nested = value.get("model_ref")
        if isinstance(nested, dict):
            keys.update(str(nested[key]) for key in
                        ("identity", "adapter_hash", "model_hash") if nested.get(key))
        for key in keys:
            self._registered[key] = {"path": path, "fingerprint": fingerprint}

    def load_reference(self, reference):
        """Load the initial adapter or a registered, trainer-verified adapter."""
        if reference == self.model_ref:
            return self.load_branch(reference)
        record = (self._registered.get(str(reference.model_hash)) or
                  self._registered.get(str(reference.adapter_hash)))
        if not record:
            raise ValueError("No verified local adapter path for model reference")
        return self._load(reference, record["path"],
                          expected_fingerprint=record["fingerprint"])

    def _load(self, reference, path, *, expected_fingerprint=None):
        actual_fingerprint = checkpoint_fingerprint(path)[0]
        require(actual_fingerprint == reference.adapter_hash,
                'Adapter bytes differ from the requested pinned ModelRef')
        if expected_fingerprint is not None:
            require(actual_fingerprint == expected_fingerprint,
                    "Registered adapter bytes changed")
        else:
            require(actual_fingerprint == reference.adapter_hash,
                    "Adapter bytes changed")
        self._verify_reference_metadata(reference,path,
                                        registered=expected_fingerprint is not None)
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            self._base(), str(path), is_trainable=True, local_files_only=True
        )
        return self._configure_loaded_reference(model, reference)

    def _verify_reference_metadata(self, reference, path, *, registered=False):
        """Read native Trainer publications without adding files to checkpoints."""
        path=Path(path)
        self._verify_adapter_config(path)
        metadata_path=path/'self-curate-lora.json'
        if metadata_path.is_file():
            metadata=read_json(metadata_path)
            require(metadata['config_hash']==self.settings.config_hash,
                    'Saved adapter hyperparameters changed')
            return
        require(registered,'Native adapter needs an explicitly verified registered reference')
        job=read_json(path.parent/'job.json');complete=read_json(path.parent/'complete.json')
        require(job.get('execution')=='server' and job.get('approved') is True,
                'Native adapter was not published by an approved server job')
        require(complete.get('job_hash')==digest(job),
                'Native adapter completion differs from frozen training job')
        require(job.get('training',{}).get('parameterization')=='lora',
                'Native adapter was not trained by a LoRA job')
        require(Path(job['model_path']).resolve()==self.base_path.resolve(),
                'Native adapter base path differs from configured model store')
        require(file_sha256(Path(job['data']))==job['data_sha256'],
                'Native adapter training input changed')
        parent=model_ref(job['parent_model_ref'])
        wanted=dict(parent.to_dict(),adapter_hash=reference.adapter_hash)
        require(model_ref(wanted)==reference,
                'Native adapter ModelRef differs from its frozen training parent')
        cost=read_json(path/'training-cost.json')
        matches=[row for row in complete.get('epoch_checkpoints',[])
                 if Path(row.get('path','')).resolve()==path.resolve()]
        require(len(matches)==1 and matches[0].get('global_step')==cost.get('global_step'),
                'Native adapter is not a published checkpoint in this completed training')
        from self_curate.experiments.ordinary.training_consumption import validate_training_consumption
        validate_training_consumption(complete,expected_order=complete.get('training_order'))

    def _configure_loaded_reference(self, model, reference):
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        require(
            names
            and all(
                "lora_" in n and "visual" not in n and "vision" not in n for n in names
            ),
            "Only configured LoRA parameters may train",
        )
        if self.settings.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        model.config.use_cache = False
        from types import MethodType
        from .chunked_loss import causal_loss_sum

        base_model = model.get_base_model()
        try:
            language = base_model.get_submodule(self.settings.language_path)
        except AttributeError:
            language = getattr(base_model, "model", base_model)
        head = base_model.get_output_embeddings()

        def loss_sum(this, input_ids, attention_mask, labels):
            from .chunked_loss import activation_context

            enabled = (
                self.settings.cpu_activation_offload
                and input_ids.shape[-1] >= self.settings.offload_min_tokens
            )
            with activation_context(enabled, input_ids.device):
                hidden = language(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                ).last_hidden_state
                return causal_loss_sum(hidden, labels, head, chunk_size=self.settings.loss_chunk_tokens)

        model.self_curate_loss_sum = MethodType(loss_sum, model)

        def signal_logits(this, input_ids, attention_mask, positions, chunk_size=32):
            import torch

            hidden = language(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).last_hidden_state
            for offset in range(0, len(positions), chunk_size):
                selected = positions[offset : offset + chunk_size]
                indices = torch.tensor([p - 1 for p in selected], device=hidden.device)
                yield selected, head(hidden[0, indices])

        model.self_curate_signal_logits = MethodType(signal_logits, model)
        return LoadedModel(model, reference)

    def load_branch(self, reference):
        require(
            reference == self.model_ref,
            "Training branches must share the exact initial adapter",
        )
        return self._load(reference, self.initial_adapter)

    def load_adapter(self, reference, path):
        return self._load(reference, path)

    def load_checkpoint(self, reference, checkpoint):
        folder = Path(checkpoint)
        require(
            model_ref(read_json(folder / "model.json")) == reference
            and reference.weights_hash == self.model_ref.weights_hash,
            "Wrong model/base in checkpoint",
        )
        return self._load(reference, folder / "weights")

    def save_branch(self, model, output):
        path = Path(output)
        path.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(path, safe_serialization=True)
        atomic_json(
            path / "self-curate-lora.json",
            {
                "config_hash": self.settings.config_hash,
                "settings": asdict(self.settings),
                "base_model": self.model_ref.base_model_id,
                "revision": self.model_ref.revision,
                "resolved_targets": list(self.resolved_targets),
            },
        )


def initialize_adapter(base_model, output, settings, *, base_model_id, revision):
    """Call once on the server; publish one common deterministic initial adapter."""
    import torch
    from peft import LoraConfig, get_peft_model

    path = Path(output)
    require(not path.exists(), "Do not replace an initial adapter")
    targets = settings.resolve(base_model)
    for p in base_model.parameters():
        p.requires_grad_(False)
    with torch.random.fork_rng():
        torch.manual_seed(settings.seed)
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=settings.rank,
                lora_alpha=settings.alpha,
                lora_dropout=settings.dropout,
                bias=settings.bias,
                use_rslora=settings.use_rslora,
                target_modules="^(?:" + "|".join(re.escape(n) for n in targets) + ")$",
                task_type="CAUSAL_LM",
            ),
        )
    path.mkdir(parents=True)
    model.save_pretrained(path, safe_serialization=True)
    atomic_json(
        path / "self-curate-lora.json",
        {
            "config_hash": settings.config_hash,
            "settings": asdict(settings),
            "base_model": base_model_id,
            "revision": revision,
            "resolved_targets": list(targets),
        },
    )
    return checkpoint_fingerprint(path)[0]
