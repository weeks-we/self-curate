"""Real architecture-aware SAE weight loaders and sparse-feature drivers.

Supported explicit architectures:
- topk: encoder/decoder weight matrices + positive top_k (e.g. Qwen candidate).
- jumprelu: encoder/decoder + threshold vector (e.g. Mistral candidate);
  expected_average_only_in requires explicit normalization stats, never guessed.
- relu: threshold-free ReLU sparse encoding (explicit architecture only).

Goodfire .pth checkpoints have no architecture config in the published
config.yaml (wandb metadata); the caller must pass an explicit architecture
and key role/loader inspection result.  L0≈91 is never treated as top_k.
Different models/dictionaries are never substituted.  Synthetic fixtures are
explicitly marked and rejected by formal validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from self_curate.baselines.autoselection import sae
from self_curate.baselines.common import digest, read_json, write_json
from self_curate.baselines.errors import BaselineError, Codes


class SAELoaderError(BaselineError):
    pass


def _torch():
    import torch
    return torch


def _load_state_dict(path):
    path = Path(path)
    if not path.is_file():
        raise SAELoaderError(Codes.BLOCKED_RESOURCE, "SAE weight file is missing", path=str(path))
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return dict(load_file(str(path), device="cpu"))
    torch = _torch()
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "sae", "weights"):
            if isinstance(obj.get(key), dict):
                return dict(obj[key])
        return dict(obj)
    raise SAELoaderError(Codes.INVALID_CONFIG, "SAE checkpoint is not a state dict", path=str(path))


def inspect_checkpoint(path):
    state = _load_state_dict(path)
    return [{"key": k, "shape": list(v.shape) if hasattr(v, "shape") else None,
             "dtype": str(getattr(v, "dtype", None))}
            for k, v in sorted(state.items())]


def _find_matrix(state, candidates, rows, cols, label):
    for key in candidates:
        if key not in state:
            continue
        shape = tuple(state[key].shape)
        if shape == (rows, cols):
            return key, state[key].float(), "as_is"
        if shape == (cols, rows):
            return key, state[key].float().t().contiguous(), "transposed"
    shapes = {k: list(v.shape) for k, v in state.items()}
    raise SAELoaderError(
        Codes.INVALID_CONFIG,
        f"SAE {label} matrix keys/shape not found for expected ({rows},{cols})",
        candidates=list(candidates), available_shapes=shapes)


def _find_vector(state, candidates, length, label, required=False):
    for key in candidates:
        if key in state:
            vec = state[key]
            if vec.ndim != 1 or int(vec.shape[0]) != int(length):
                raise SAELoaderError(
                    Codes.INVALID_CONFIG, f"SAE {label} vector shape differs",
                    key=key, shape=list(vec.shape), expected=[length])
            return key, vec.float()
    if required:
        raise SAELoaderError(Codes.INVALID_CONFIG, f"SAE {label} vector missing",
                             candidates=list(candidates))
    return None, None


class SAELoader:
    def __init__(self, *, identity, state, keys, architecture, top_k, normalization_stats=None):
        self.identity = identity
        self.state = state
        self.keys = keys
        self.architecture = architecture
        self.top_k = top_k
        self.normalization_stats = normalization_stats or {}
        self._torch = _torch()

    def _normalize(self, hidden):
        torch = self._torch
        x = hidden.float()
        norm = self.identity["normalization"]
        if norm == "expected_average_only_in":
            mean = self.normalization_stats.get("mean_activation")
            if mean is None:
                raise SAELoaderError(
                    Codes.BLOCKED_RESOURCE,
                    "expected_average_only_in requires explicit mean_activation normalization stats; refusing to guess")
            mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
            x = x - mean
        elif norm in ("none", "identity", "no_normalization", "raw"):
            pass
        else:
            raise SAELoaderError(Codes.BLOCKED_RESOURCE,
                                 "Unsupported/ unverified SAE normalization; site must implement exact release normalization",
                                 normalization=norm)
        return x

    def decode_dense(self, sparse):
        torch = self._torch
        if self.architecture not in ("topk", "jumprelu", "relu"):
            raise SAELoaderError(Codes.INVALID_CONFIG, "SAE decode not defined for architecture",
                                 architecture=self.architecture)
        x = torch.zeros((1, self.identity["dict_size"]), dtype=torch.float32)
        idx = sparse["indices"]; val = sparse["values"]
        if idx:
            x[0, torch.tensor(idx, dtype=torch.long)] = torch.tensor(val, dtype=torch.float32)
        out = x @ self.keys["decoder"]
        if self.keys.get("b_dec") is not None:
            out = out + self.keys["b_dec"]
        return out[0]

    def encode_sparse(self, hidden):
        """hidden: tensor of shape (d_in,) or (tokens,d_in); returns last token sparse dict."""
        torch = self._torch
        x = hidden if hasattr(hidden, "shape") else torch.as_tensor(hidden, dtype=torch.float32)
        if x.ndim == 2:
            # Caller must provide explicit token mask selection; default last token only.
            x = x[-1]
        if x.ndim != 1 or int(x.shape[0]) != self.identity["activation_dim"]:
            raise SAELoaderError(Codes.INVALID_CONFIG, "SAE activation dimension differs",
                                 shape=list(x.shape), expected=[self.identity["activation_dim"]])
        x = self._normalize(x)
        pre = x @ self.keys["encoder"] + (self.keys["b_enc"] if self.keys.get("b_enc") is not None else 0.0)
        if self.architecture == "topk":
            k = int(self.top_k)
            values, indices = torch.topk(pre, k=k)
            values = torch.relu(values)
            mask = values > 0
            indices = indices[mask]; values = values[mask]
        elif self.architecture == "jumprelu":
            thresh = self.keys["threshold"]
            if self.keys.get("threshold_space") == "log":
                thresh = torch.exp(thresh)
            values = torch.relu(pre - thresh)
            indices = torch.nonzero(values > 0, as_tuple=False).flatten()
            values = values[indices]
        elif self.architecture == "relu":
            values = torch.relu(pre)
            indices = torch.nonzero(values > 0, as_tuple=False).flatten()
            values = values[indices]
        else:
            raise SAELoaderError(Codes.INVALID_CONFIG, "Unsupported SAE architecture",
                                 architecture=self.architecture)
        if indices.numel() == 0:
            raise SAELoaderError(Codes.INVALID_SCORE, "SAE produced empty sparse feature")
        if not bool(torch.isfinite(values).all()):
            raise SAELoaderError(Codes.INVALID_SCORE, "SAE produced non-finite sparse values")
        order = torch.argsort(indices)
        return {"indices": [int(v) for v in indices[order].tolist()],
                "values": [float(v) for v in values[order].tolist()]}


def load_sae_driver(identity, *, target_model_id, target_revision, allow_synthetic=False,
                    top_k=None, threshold_space="raw", normalization_stats=None,
                    require_release=True):
    """Validate identity + weights and construct an explicit architecture driver."""
    if not isinstance(identity, sae.SAEIdentity):
        raw = dict(identity)
        identity = sae.SAEIdentity(**raw)
    validated = sae.validate(identity, target_model_id=target_model_id,
                             target_revision=target_revision, require_local=True,
                             require_release=require_release, allow_synthetic=allow_synthetic)
    ident = identity.to_dict()
    arch = str(ident.get("architecture") or "").lower()
    if arch not in ("topk", "jumprelu", "relu"):
        raise SAELoaderError(
            Codes.BLOCKED_RESOURCE,
            "SAE architecture must be explicitly topk/jumprelu/relu; Goodfire config.yaml is not an architecture config",
            architecture=arch)
    if arch == "topk":
        k_use = top_k if top_k is not None else ident.get("top_k")
        if isinstance(k_use, bool) or not isinstance(k_use, int) or k_use < 1 or k_use > ident["dict_size"]:
            raise SAELoaderError(Codes.INVALID_CONFIG, "TopK SAE requires explicit valid top_k", top_k=k_use)
    else:
        k_use = None
    state = _load_state_dict(ident["path"])
    enc_key, enc, orientation = _find_matrix(
        state, ("W_enc", "encoder.weight", "encoder.W", "ae.encoder.weight", "encoder.weight_enc", "W_E"),
        ident["activation_dim"], ident["dict_size"], "encoder")
    dec_key, dec, _ = _find_matrix(
        state, ("W_dec", "decoder.weight", "decoder.W", "ae.decoder.weight", "decoder.weight_dec", "W_D"),
        ident["dict_size"], ident["activation_dim"], "decoder")
    b_enc_key, b_enc = _find_vector(state, ("b_enc", "encoder.bias", "ae.encoder.bias"), ident["dict_size"], "encoder bias")
    b_dec_key, b_dec = _find_vector(state, ("b_dec", "decoder.bias", "ae.decoder.bias"), ident["activation_dim"], "decoder bias")
    keys = {"encoder": enc, "decoder": dec, "encoder_orientation": orientation,
            "b_enc": b_enc, "b_dec": b_dec,
            "encoder_key": enc_key, "decoder_key": dec_key,
            "b_enc_key": b_enc_key, "b_dec_key": b_dec_key}
    if arch == "jumprelu":
        thresh_key, thresh = _find_vector(
            state, ("threshold", "thresholds", "W_threshold", "log_threshold", "ae.threshold"),
            ident["dict_size"], "threshold", required=True)
        keys.update({"threshold": thresh, "threshold_key": thresh_key,
                     "threshold_space": threshold_space})
    driver = SAELoader(identity=ident, state=state, keys=keys, architecture=arch,
                       top_k=k_use, normalization_stats=normalization_stats)
    return {"driver": driver, "validation": validated, "identity": ident,
            "architecture": arch, "top_k": k_use,
            "keys": {k: v for k, v in keys.items() if k in (
                "encoder_key", "decoder_key", "encoder_orientation", "b_enc_key",
                "b_dec_key", "threshold_key", "threshold_space")},
            "decode_reconstruction": "available via driver.decode_dense"}


def produce_features(samples, *, hidden_fn, driver, target_model_id, target_revision,
                     allow_synthetic=False, receipt_path=None):
    """ID-ordered SAE feature producer compatible with formal feature manifest."""
    from self_curate.baselines.autoselection import sae as sae_module

    def encode_fn(sample):
        hidden = hidden_fn(sample)
        return driver.encode_sparse(hidden)

    return sae_module.produce_sae_topk(
        samples, encode_fn=encode_fn, identity=sae.SAEIdentity(**driver.identity),
        target_model_id=target_model_id, target_revision=target_revision,
        top_k=driver.top_k, allow_synthetic=allow_synthetic, receipt_path=receipt_path)


def attach_capture_hook(model, module_path):
    """Attach a forward hook to one named module; returns (handle, capture list)."""
    target = model
    for part in module_path.split("."):
        if part.isdigit() and isinstance(target, (list, tuple)):
            target = target[int(part)]
        else:
            target = getattr(target, part)
    captured = []

    def _hook(_module, _inputs, output):
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        captured.append(tensor.detach())
    handle = target.register_forward_hook(_hook)
    return handle, captured


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sae-loader")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--path", required=True)
    p.add_argument("--out")
    p = sub.add_parser("load-check")
    p.add_argument("--identity-json", required=True)
    p.add_argument("--top-k", type=int)
    p.add_argument("--threshold-space", default="raw")
    p.add_argument("--normalization-stats")
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "inspect":
        result = {"path": args.path, "state_dict": inspect_checkpoint(args.path)}
    else:
        raw = read_json(args.identity_json)
        stats = read_json(args.normalization_stats) if args.normalization_stats else None
        loaded = load_sae_driver(
            sae.SAEIdentity(**raw), target_model_id=raw["base_model_id"],
            target_revision=raw["revision"], allow_synthetic=bool(args.allow_synthetic),
            top_k=args.top_k, threshold_space=args.threshold_space,
            normalization_stats=stats, require_release=True)
        result = {"architecture": loaded["architecture"], "top_k": loaded["top_k"],
                  "identity_hash": loaded["driver"].identity["identity_hash"],
                  "keys": loaded["keys"], "validation": loaded["validation"]}
    if getattr(args, "out", None):
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
