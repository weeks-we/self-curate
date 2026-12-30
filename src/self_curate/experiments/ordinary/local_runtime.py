"""Explicit local-CPU runtime for versioned EXP002 V0/V1 bundle acceptance.

This is not a research backend and never claims real weights.  It implements the
same ``OrdinaryBackend``/``ModelStore`` contracts as the server path with a tiny
PyTorch causal model and the declared fixture tokenizer, so the production
bundle assembly, checkpoint registration, model-store reload, and resume paths
can be exercised on one CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .common import digest, read, sha, write

VOCAB_SIZE = 65536


def _torch():
    import torch

    return torch


class TinyCausalLM:
    """Small causal language model with the full-vocabulary logits contract."""

    def __new__(cls, *, dimension=16, vocab_size=VOCAB_SIZE):
        import torch

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab_size, dimension)
                self.head = torch.nn.Linear(dimension, vocab_size)

            def forward(self, input_ids, attention_mask=None):
                return SimpleNamespace(logits=self.head(self.embed(input_ids)))

        return _Model()


def initial_state(path, *, dimension=16):
    import torch

    path = Path(path)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "embed.weight" not in state or "head.weight" not in state:
            raise ValueError("Local initial state is not a TinyCausalLM state")
        return state
    torch.manual_seed(42)
    state = TinyCausalLM(dimension=dimension).state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return state


class LocalModelStore:
    """Content-addressed full-state store used by the local bundle only."""

    checkpoint_kind = "full"

    def __init__(self, paths):
        self.paths = dict(paths)

    def register(self, identity, path):
        self.paths[str(identity)] = str(Path(path).resolve())

    def _state_path(self, path):
        path = Path(path)
        return path / "state.pt" if path.is_dir() else path

    def _load(self, model_ref, path):
        import torch
        from self_curate.training.torch_backend import LoadedModel

        state = torch.load(self._state_path(path), map_location="cpu", weights_only=True)
        model = TinyCausalLM()
        model.load_state_dict(state, strict=True)
        model.eval()
        return LoadedModel(model, model_ref)

    def load_branch(self, model_ref):
        path = self.paths.get(model_ref.model_hash)
        if not path:
            raise FileNotFoundError(f"No local state for {model_ref.model_hash}")
        return self._load(model_ref, path)

    def load_checkpoint(self, model_ref, checkpoint):
        return self._load(model_ref, checkpoint)


class LocalTinyBackend:
    """Tiny full-parameter CPU SFT with real checkpoint and cost receipts."""

    kind = "local"

    def __init__(self, *, initial_path, tokenization_backend, steps=2, learning_rate=1e-2):
        self.initial_path = Path(initial_path)
        self.tokenization_backend = tokenization_backend
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)

    def initial(self, config):
        state = initial_state(self.initial_path)
        return {
            "identity": sha(self.initial_path),
            "base_path": str(self.initial_path.resolve()),
            "loader": "local_tiny_state",
            "adapter": None,
            "synthetic": True,
            "parameterization": "full",
        }

    def _rows(self, path):
        return [__import__("json").loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    def _encode(self, row):
        messages = tuple(
            SimpleNamespace(role=item["role"], content=item["content"], tool_calls=(), tool_call_id=None)
            for item in row["messages"]
        )
        encoded = self.tokenization_backend.encode(messages)
        return list(encoded.input_ids), list(encoded.assistant_mask)

    def train(self, job, config, output, *, resume=False):
        import torch

        output = Path(output) / "training"
        checkpoint = output / f"checkpoint-{self.steps}"
        initial = job.get("init_model") or self.initial(config)
        job_hash = digest({"data": job.get("data_sha256"), "init": initial.get("identity"),
                           "steps": self.steps, "learning_rate": self.learning_rate})
        if checkpoint.is_dir() and (checkpoint / "training-cost.json").is_file():
            saved = __import__("json").loads((checkpoint / "training-cost.json").read_text(encoding="utf-8"))
            if saved.get("job_hash") == job_hash:
                consumption_path = checkpoint / "training-consumption.json"
                if not consumption_path.is_file():
                    raise ValueError(
                        "Local resume checkpoint lacks independent training-consumption evidence")
                consumption = __import__("json").loads(
                    consumption_path.read_text(encoding="utf-8"))
                model_dict = {
                    "identity": saved["model_identity"], "base_path": str(checkpoint.resolve()),
                    "loader": "local_tiny_state", "adapter": None, "synthetic": True,
                    "parameterization": "full",
                }
                return {**model_dict, "training_order": list(consumption.get("training_order") or ()),
                        "training_consumption": consumption,
                        "epoch_checkpoints": [{"epoch": 1, "global_step": self.steps,
                         "progress": 1.0, "model": model_dict}]}
            raise ValueError("Local resume output belongs to another training invocation")
        if resume and checkpoint.is_dir():
            state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
        else:
            initial_path = Path(initial["base_path"])
            if initial_path.is_dir():
                initial_path = initial_path / "state.pt"
            state = torch.load(initial_path, map_location="cpu", weights_only=True)
        model = TinyCausalLM()
        model.load_state_dict(state, strict=True)
        model.train()
        rows = self._rows(job["data"])
        order = [row.get("id") for row in rows]
        if not rows or any(not isinstance(item, str) or not item for item in order):
            raise ValueError("Local training rows lack explicit IDs")
        if len(set(order)) != len(order):
            raise ValueError("Local training rows contain duplicate IDs")
        encoded = [self._encode(row) for row in rows]
        if not encoded:
            raise ValueError("Local training received no rows")
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
        supervised = 0
        accesses = []
        for epoch in range(1, self.steps + 1):
            optimizer.zero_grad()
            losses = []
            visited = []
            for position, (ids, mask) in enumerate(encoded):
                visited.append(position)
                if len(ids) < 2:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long)
                target = torch.tensor([ids[1:]], dtype=torch.long)
                logits = model(input_ids=input_ids).logits[:, :-1, :]
                labels = target.clone()
                labels[0, [not value for value in mask[1:]]] = -100
                if int((labels != -100).sum()) == 0:
                    continue
                supervised += int((labels != -100).sum())
                losses.append(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100))
            if not losses:
                raise ValueError("Local training rows have no supervised tokens")
            accesses.append({"epoch": epoch, "rank": 0,
                             "manifest_indices": visited, "padding_indices": []})
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
        checkpoint.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint / "state.pt")
        identity = digest({"base": job.get("init_model", {}).get("identity"), "state": sha(checkpoint / "state.pt"), "steps": self.steps})
        from .training_consumption import make_consumption_evidence
        consumption = make_consumption_evidence(
            order, accesses, epochs=self.steps, world_size=1,
            padding={"enabled": False})
        write(checkpoint / "training-consumption.json", consumption)
        write(checkpoint / "training-cost.json", {
            "schema": "training-cost-v1",
            "synthetic": True,
            "gpu_hours": 0.0,
            "gpu_hours_basis": "cpu_only_no_gpu_allocated",
            "monetary_cost": 0.0,
            "global_step": self.steps,
            "supervised_tokens": supervised,
            "model_identity": identity,
            "job_hash": job_hash,
            "rows": len(encoded),
        })
        model_dict = {
            "identity": identity,
            "base_path": str(checkpoint.resolve()),
            "loader": "local_tiny_state",
            "adapter": None,
            "synthetic": True,
            "parameterization": "full",
        }
        return {
            **model_dict,
            "training_order": order,
            "training_consumption": consumption,
            "epoch_checkpoints": [{
                "epoch": 1,
                "global_step": self.steps,
                "progress": 1.0,
                "model": model_dict,
            }],
        }

    def prepare_training_resume(self, job, config, output):
        checkpoint = Path(output) / "training" / f"checkpoint-{self.steps}"
        return {"status": "resumable" if checkpoint.is_dir() else "fresh", "checkpoint": str(checkpoint)}

    def evaluate(self, job, config, model, benchmark, output, *, resume):
        output = Path(output) / benchmark
        output.mkdir(parents=True, exist_ok=True)
        path = output / "local-score.json"
        write(path, {"benchmark": benchmark, "model": model, "score": 0.0, "synthetic": True})
        return {"path": str(path.resolve()), "sha256": sha(path)}

    @staticmethod
    def verify_result(value):
        if value.get("cost_path") and sha(value["cost_path"]) != value["sha256"]:
            raise ValueError("Saved local evaluation changed")


@dataclass(frozen=True)
class LocalBundle:
    initial_path: Path
    dimension: int = 16
    steps: int = 2
