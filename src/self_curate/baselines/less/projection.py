"""Gradient feature projections.

Upstream LESS and NICE use trak's Rademacher projector: a block-wise dense
Rademacher matrix (``BasicProjector``) or the CUDA ``fast_jl`` kernel
(``CudaProjector``).  ``TorchRademacher`` implements the dense fallback in
PyTorch so the baselines keep the original projection family without building
``fast_jl``.  It is slower than the CUDA kernel and is recorded as a migration
difference, not as "the same kernel".

``TorchCountSketch`` remains available only as an explicitly named approximation
(the project previously used it for NICE); it is not the default and must be
declared in the receipt when used.

Both projections are linear and fixed by ``(dimension, seed)``, so training and
development features share exactly the same map.
"""

from __future__ import annotations

import math

from ..errors import BaselineError, Codes


class TorchCountSketch:
    def __init__(self, dimension, seed, *, device="cuda", dtype="float32"):
        import torch

        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "Projection dimension must be a positive int", value=dimension)
        self.dimension = int(dimension)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self._size = None
        self._bucket = None
        self._sign = None
        self._torch = torch

    def identity(self):
        return {
            "projector": "torch_countsketch_v1",
            "dimension": self.dimension,
            "seed": self.seed,
            "stand_in_for": "trak rademacher (dense or fast_jl)",
        }

    def _build(self, size):
        tor = self._torch
        if self._size == size:
            return
        index = tor.arange(size, dtype=tor.int64, device=self.device)
        # Deterministic universal hash: multiply/xor in 64-bit, take low bits.
        h = index * 2654435761 + (self.seed & 0xFFFFFFFF)
        h = h ^ (h >> 33)
        # 0x9E3779B97F4A7C15 as a signed int64; int64 multiplication wraps.
        h = h * -7046029254386353131
        h = h ^ (h >> 29)
        self._bucket = (h % self.dimension).to(tor.int64)
        self._sign = tor.where((h >> 62) & 1 == 0, 1.0, -1.0).to(self.dtype)
        self._size = size

    def project(self, vector):
        tor = self._torch
        flat = tor.as_tensor(vector, device=self.device)
        if flat.ndim != 1:
            flat = flat.reshape(-1)
        self._build(flat.numel())
        out = tor.zeros(self.dimension, dtype=flat.dtype, device=self.device)
        out.index_add_(0, self._bucket, flat * self._sign.to(flat.dtype))
        return out

    def project_rows(self, matrix):
        tor = self._torch
        rows = matrix.to(self.device)
        if rows.ndim != 2:
            raise BaselineError(Codes.INVALID_SCORE, "Expected a 2D feature matrix", shape=list(rows.shape))
        self._build(rows.shape[1])
        out = tor.zeros((rows.shape[0], self.dimension), dtype=rows.dtype, device=self.device)
        for row in range(rows.shape[0]):
            out[row].index_add_(0, self._bucket, rows[row] * self._sign.to(rows.dtype))
        return out

    def state_dict(self):
        return {"dimension": self.dimension, "seed": self.seed, "size": self._size}

    @classmethod
    def from_state(cls, state):
        return cls(state["dimension"], state["seed"])


class TorchRademacher:
    """Dense block-wise Rademacher projection (trak ``BasicProjector`` family).

    For every block of ``block_size`` coordinates, an independent ``{+1,-1}``
    matrix of shape ``(block_size, dimension)`` is multiplied into the block and
    accumulated.  The matrix for a block is derived deterministically from
    ``(seed, block_index)`` so a resumed run reproduces the same features.
    """

    def __init__(self, dimension, seed, *, block_size=128, device="cuda", dtype="float32"):
        import torch

        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "Projection dimension must be a positive int", value=dimension)
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "block_size must be a positive int", value=block_size)
        self.dimension = int(dimension)
        self.seed = int(seed)
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self._torch = torch

    def identity(self):
        return {
            "projector": "trak_rademacher_dense_v1",
            "dimension": self.dimension,
            "seed": self.seed,
            "block_size": self.block_size,
            "upstream": "trak BasicProjector / ProjectionType.rademacher",
            "migration_difference": "PyTorch dense block matmul; fast_jl CudaProjector not built",
            "equivalence_to_trak": "not claimed; named fallback variant",
        }

    def _matrix(self, block_index, block_length):
        tor = self._torch
        generator = tor.Generator(device="cpu")
        generator.manual_seed((self.seed * 1000003 + int(block_index)) % (2**31 - 1))
        signs = tor.randint(
            0,
            2,
            (int(block_length), self.dimension),
            generator=generator,
            dtype=tor.int8,
        )
        return (signs.to(self.dtype) * 2 - 1).to(self.device)

    def _project_flat(self, flat):
        tor = self._torch
        out = tor.zeros(self.dimension, dtype=self.dtype, device=self.device)
        blocks = math.ceil(flat.numel() / self.block_size)
        for index in range(blocks):
            block = flat[index * self.block_size : (index + 1) * self.block_size].to(self.dtype)
            out = out + block @ self._matrix(index, block.numel())
        return out

    def project(self, vector):
        tor = self._torch
        flat = tor.as_tensor(vector, device=self.device).reshape(-1)
        return self._project_flat(flat)

    def project_rows(self, matrix):
        tor = self._torch
        rows = matrix.to(self.device)
        if rows.ndim != 2:
            raise BaselineError(Codes.INVALID_SCORE, "Expected a 2D feature matrix", shape=list(rows.shape))
        return tor.stack([self._project_flat(row) for row in rows])

    def state_dict(self):
        return {
            "dimension": self.dimension,
            "seed": self.seed,
            "block_size": self.block_size,
        }

    @classmethod
    def from_state(cls, state):
        return cls(state["dimension"], state["seed"], block_size=state.get("block_size", 128))


def make_projector(kind, dimension, seed, *, block_size=128, device="cuda", dtype="float32"):
    if kind == "trak":
        return TrakRademacher(dimension, seed, block_size=block_size, device=device, dtype=dtype)
    if kind in ("torch_rademacher", "rademacher"):
        return TorchRademacher(dimension, seed, block_size=block_size, device=device, dtype=dtype)
    if kind == "countsketch":
        return TorchCountSketch(dimension, seed, device=device, dtype=dtype)
    raise BaselineError(Codes.INVALID_CONFIG, "Unknown projector", value=kind)


class TrakRademacher:
    """Thin adapter over the official ``trak`` projector.

    The projector needs ``grad_dim`` at construction, so it is built lazily from
    the first feature vector.  ``CudaProjector`` is used only when ``fast_jl``
    imports and works; otherwise trak's own supported ``BasicProjector`` fallback
    runs.  This module never substitutes the self-written dense variant silently.
    """

    def __init__(self, dimension, seed, *, block_size=128, device="cuda", dtype="float32"):
        try:
            from trak.projectors import BasicProjector, CudaProjector, ProjectionType
        except ImportError as exc:  # pragma: no cover - depends on the server env
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "trak is not installed; install the locked official projector or pass "
                "--projector torch_rademacher as an explicitly named variant",
            ) from exc
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "Projection dimension must be a positive int", value=dimension)
        self.dimension = int(dimension)
        self.seed = int(seed)
        self.block_size = int(block_size)
        self.device = device
        self.dtype = dtype
        self._classes = (BasicProjector, CudaProjector, ProjectionType)
        self._projector = None
        self._grad_dim = None
        self._implementation = None

    def _build(self, grad_dim):
        import torch

        if self._projector is not None and self._grad_dim == grad_dim:
            return
        BasicProjector, CudaProjector, ProjectionType = self._classes
        implementation = BasicProjector
        try:
            import fast_jl  # noqa: F401

            implementation = CudaProjector
        except ImportError:
            implementation = BasicProjector
        self._projector = implementation(
            grad_dim=int(grad_dim),
            proj_dim=self.dimension,
            seed=self.seed,
            proj_type=ProjectionType.rademacher,
            device=torch.device(self.device),
            dtype=getattr(torch, self.dtype),
            block_size=self.block_size,
            max_batch_size=16,
        )
        self._grad_dim = int(grad_dim)
        self._implementation = implementation.__name__

    def identity(self):
        return {
            "projector": "trak_rademacher_v1",
            "dimension": self.dimension,
            "seed": self.seed,
            "block_size": self.block_size,
            "implementation": self._implementation or "lazy",
            "upstream": "trak BasicProjector/CudaProjector, ProjectionType.rademacher",
        }

    def project(self, vector):
        import torch

        flat = torch.as_tensor(vector).reshape(1, -1)
        return self.project_rows(flat)[0]

    def project_rows(self, matrix):
        import torch

        rows = torch.as_tensor(matrix)
        if rows.ndim != 2:
            raise BaselineError(Codes.INVALID_SCORE, "Expected a 2D feature matrix", shape=list(rows.shape))
        self._build(rows.shape[1])
        projected = self._projector.project(rows.to(torch.float32), model_id=0)
        return projected.reshape(rows.shape[0], self.dimension)

    def state_dict(self):
        return {
            "dimension": self.dimension,
            "seed": self.seed,
            "block_size": self.block_size,
            "grad_dim": self._grad_dim,
        }

    @classmethod
    def from_state(cls, state):
        return cls(state["dimension"], state["seed"], block_size=state.get("block_size", 128))


def flatten_direction(grads, params, *, beta1=0.9, beta2=0.999, eps=1e-8, moments=None):
    """Adam direction for each parameter, concatenated in parameter order.

    ``moments`` maps parameter name -> (exp_avg, exp_avg_sq), from the warmup
    optimizer state.  Missing moments are a refusal; the upstream code asserts
    them for ``gradient_type=adam``.
    """
    import torch

    if not params:
        raise BaselineError(Codes.INVALID_SCORE, "No trainable parameters")
    chunks = []
    for (name, parameter), gradient in zip(params, grads):
        if gradient is None:
            gradient = torch.zeros_like(parameter)
        if moments is not None:
            if name not in moments:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "Optimizer state is missing this parameter; refusing to fall back to SGD",
                    parameter=name,
                )
            mean, variance = moments[name]
            new_mean = beta1 * mean + (1 - beta1) * gradient
            new_var = beta2 * variance + (1 - beta2) * gradient * gradient
            direction = new_mean / torch.sqrt(new_var + eps)
        else:
            direction = gradient
        chunks.append(direction.reshape(-1).to(torch.float32))
    return torch.cat(chunks)


def load_optimizer_moments(checkpoint_dir, parameters, *, device="cuda"):
    """Read Adam moments from a HF/PEFT checkpoint and bind them by name.

    Accepts, in order:
      * ``optimizer-state.json`` + ``lora-parameter-names.json`` written by this package;
      * HF ``optimizer.pt`` with index-keyed state and a saved name list;
      * upstream ``optimizer.bin`` keyed by parameter name.
    """
    import torch
    from pathlib import Path

    root = Path(checkpoint_dir)
    names_path = root / "lora-parameter-names.json"
    if not names_path.exists():
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Warmup checkpoint has no parameter-name map; run the packaged warmup",
            path=str(root),
        )
    import json

    names = json.loads(names_path.read_text(encoding="utf-8"))["names"]
    expected = [name for name, _ in parameters]
    if names != expected:
        raise BaselineError(
            Codes.STALE_CACHE,
            "Optimizer state parameter order differs from the current model",
            expected_prefix=expected[:3],
            saved_prefix=names[:3],
        )
    moments = {}
    state_file = root / "optimizer-state.json"
    if state_file.exists():
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        for name in names:
            entry = payload["state"].get(name)
            if entry is None:
                raise BaselineError(Codes.STALE_CACHE, "Optimizer state misses a parameter", parameter=name)
            moments[name] = (
                torch.tensor(entry["exp_avg"], dtype=torch.float32, device=device),
                torch.tensor(entry["exp_avg_sq"], dtype=torch.float32, device=device),
            )
        return moments
    for filename, keyed_by_name in (("optimizer.pt", False), ("optimizer.bin", True)):
        path = root / filename
        if not path.exists():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("state", payload)
        if keyed_by_name:
            for name in names:
                entry = state[name] if name in state else None
                if entry is None:
                    raise BaselineError(Codes.STALE_CACHE, "Optimizer state misses a parameter", parameter=name)
                moments[name] = (
                    entry["exp_avg"].float().to(device),
                    entry["exp_avg_sq"].float().to(device),
                )
        else:
            ordered = [state[index] for index in sorted(state)]
            if len(ordered) != len(names):
                raise BaselineError(
                    Codes.STALE_CACHE,
                    "Optimizer state length differs from the parameter list",
                    state=len(ordered),
                    parameters=len(names),
                )
            for name, entry in zip(names, ordered):
                moments[name] = (
                    entry["exp_avg"].float().to(device),
                    entry["exp_avg_sq"].float().to(device),
                )
        return moments
    raise BaselineError(
        Codes.BLOCKED_RESOURCE,
        "Warmup checkpoint has no optimizer state; LESS adam features cannot be built",
        path=str(root),
    )
