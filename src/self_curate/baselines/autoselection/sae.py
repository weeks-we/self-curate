"""SAE identity contract for AutoSelection's MONA-style operators.

Upstream relies on a model-specific sparse autoencoder.  A public SAE for
Qwen2.5/Llama3.2 is *not* the same object as an SAE for the target checkpoint, so
this module only accepts an explicitly declared, self-trained or explicitly
external SAE and refuses to substitute hidden-state cosine similarity.

Nothing here trains an SAE.  ``validate`` is the gate; ``record_cost`` writes the
cold-start charge so an external SAE is never recorded as free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..common import sha256_file
from ..errors import BaselineError, Codes

HASH = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class SAEIdentity:
    base_model_id: str
    revision: str
    layer: int
    hook_module: str
    activation_dim: int
    dict_size: int
    normalization: str
    path: str
    sha256: str
    training_data: str | None = None
    external: bool = False
    external_source: str | None = None

    def to_dict(self):
        return {
            "base_model_id": self.base_model_id,
            "revision": self.revision,
            "layer": self.layer,
            "hook_module": self.hook_module,
            "activation_dim": self.activation_dim,
            "dict_size": self.dict_size,
            "normalization": self.normalization,
            "path": self.path,
            "sha256": self.sha256,
            "training_data": self.training_data,
            "external": self.external,
            "external_source": self.external_source,
        }


def validate(identity, *, target_model_id, target_revision, require_local=True):
    if identity is None:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "MONA/SAE operators need a model-specific SAE; none is configured. "
            "Do not replace it with hidden-state cosine and still call it the original method.",
        )
    if identity.base_model_id != target_model_id or identity.revision != target_revision:
        raise BaselineError(
            Codes.STALE_CACHE,
            "SAE was trained for another model/revision",
            sae_model=identity.base_model_id,
            sae_revision=identity.revision,
            target_model=target_model_id,
            target_revision=target_revision,
        )
    if isinstance(identity.layer, bool) or not isinstance(identity.layer, int) or identity.layer < 0:
        raise BaselineError(Codes.INVALID_CONFIG, "SAE layer must be a non-negative integer", value=identity.layer)
    if not identity.hook_module or not identity.normalization:
        raise BaselineError(Codes.INVALID_CONFIG, "SAE hook/normalization must be declared")
    for name in ("activation_dim", "dict_size"):
        value = getattr(identity, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, f"SAE {name} must be a positive integer", value=value)
    if not HASH.match(identity.sha256 or ""):
        raise BaselineError(Codes.INVALID_CONFIG, "SAE sha256 must be a 64-hex digest")
    path = Path(identity.path)
    if require_local:
        if not path.is_file():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "SAE checkpoint is not present on this host", path=str(path))
        if sha256_file(path) != identity.sha256:
            raise BaselineError(Codes.INTEGRITY, "SAE checkpoint checksum mismatch", path=str(path))
    if identity.external and not identity.external_source:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "An external SAE must name its source and must not be reported as self-trained",
        )
    return {
        "status": "validated",
        "identity": identity.to_dict(),
        "cold_start_owner": "external" if identity.external else "self_trained",
    }


def record_cost(ledger, *, identity, gpu_hours=0.0, wall_seconds=None, cache_hit=False):
    """Charge SAE production.  ``cache_hit`` makes the warm view explicit."""
    if identity is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "No SAE identity to charge")
    return ledger.append(
        "sae_training",
        gpu_hours=float(gpu_hours),
        cache_hit=bool(cache_hit),
        sae_sha256=identity.sha256,
        sae_external=bool(identity.external),
        wall_seconds=wall_seconds,
    )
