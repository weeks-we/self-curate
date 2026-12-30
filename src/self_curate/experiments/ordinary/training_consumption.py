"""Independent training-consumption evidence binding for outer training.

The canonical ``BatchManifest.training_order`` is the system-selected order.
A trainer returns that canonical order AND independent evidence of the rows it
actually consumed during each epoch on each rank.  Legal sampler shuffles,
length grouping, distributed rank partitions and inert padding slots are
accepted.  Missing/empty/duplicate/foreign/substituted row consumption, wrong
canonical order (including same-set-different-order), and batches from another
manifest are rejected.  Rewriting trainer code and all emitted evidence
together is outside this local integrity boundary.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha

CONSUMPTION_SCHEMA = "training-consumption-v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def manifest_hash_for(batch):
    """Return the canonical content digest of a batch manifest."""
    if isinstance(batch, dict):
        return digest(batch)
    if hasattr(batch, "to_dict"):
        return digest(batch.to_dict())
    raise ValueError("Batch manifest has no canonical JSON representation")


def model_ref_identity(value):
    """Return the identity of a flattened receipt model_ref or ModelRef dict."""
    if not isinstance(value, dict):
        return None
    for key in ("identity", "model_hash"):
        item = value.get(key)
        if isinstance(item, str) and item:
            return item
    nested = value.get("model_ref")
    if isinstance(nested, dict):
        found = model_ref_identity(nested)
        if found:
            return found
    if all(key in value for key in ("base_model_id", "weights_hash", "revision", "tokenizer")):
        try:
            from self_curate.contracts.parsing import model_ref as parse_model_ref
            return parse_model_ref(value).model_hash
        except Exception:
            return None
    for key in ("weights_hash", "adapter_hash"):
        item = value.get(key)
        if isinstance(item, str) and item:
            return item
    return None


def batch_order(batch):
    if isinstance(batch, dict):
        value = batch.get("training_order")
        batch_id = batch.get("batch_id")
    else:
        value = getattr(batch, "training_order", None)
        batch_id = getattr(batch, "batch_id", None)
    if value is None or isinstance(value, (str, bytes)):
        raise ValueError("Pinned batch lacks a training_order list")
    return list(value), batch_id


def make_consumption_evidence(training_order, accesses, *, epochs,
                              world_size=1, batch_id=None,
                              batch_manifest_hash=None, padding=None,
                              total_exposures=None):
    """Build a canonical evidence object from actual observed accesses.

    ``accesses`` is an iterable of ``(epoch, rank, manifest_indices, padding)``
    tuples/lists (or dicts).  ``manifest_indices`` are positions in
    ``training_order``; ``padding`` values are inert slot markers (never real
    positions).
    """
    order = list(training_order)
    rows = []
    for item in accesses:
        if isinstance(item, dict):
            epoch = item.get("epoch")
            rank = item.get("rank", 0)
            indices = item.get("manifest_indices")
            pad = item.get("padding_indices", [])
        else:
            epoch, rank, indices, *rest = item
            pad = rest[0] if rest else []
        rows.append({
            "epoch": int(epoch),
            "rank": int(rank),
            "manifest_indices": [int(i) for i in (indices or [])],
            "padding_indices": [int(i) for i in (pad or [])],
        })
    if total_exposures is None:
        total_exposures = sum(len(item["manifest_indices"]) for item in rows)
    body = {
        "schema": CONSUMPTION_SCHEMA,
        "training_order": order,
        "manifest_order_hash": digest(order),
        "batch_id": batch_id,
        "batch_manifest_hash": batch_manifest_hash,
        "epochs": int(epochs),
        "world_size": int(world_size),
        "total_exposures": int(total_exposures),
        "accesses": rows,
    }
    if padding is not None:
        body["padding"] = deepcopy(padding)
    return body


def _validate_order_value(value, label):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} lacks an explicit training_order list")
    rows = list(value)
    if not rows:
        raise ValueError(f"{label} returned an empty training_order")
    if any(not isinstance(item, str) or not item for item in rows):
        raise ValueError(f"{label} training_order contains an invalid ID")
    if len(set(rows)) != len(rows):
        raise ValueError(f"{label} training_order contains duplicate IDs")
    return rows


def validate_training_consumption(trained, *, batch=None, expected_order=None,
                                  expected_batch_id=None,
                                  expected_manifest_hash=None,
                                  expected_epochs=None):
    """Validate trainer output + independent consumption against a pinned batch."""
    if not isinstance(trained, dict):
        raise ValueError("Trainer result must be an object")
    if batch is not None:
        order_from_batch, batch_id_from_batch = batch_order(batch)
        if expected_order is None:
            expected_order = list(order_from_batch)
        elif list(expected_order) != list(order_from_batch):
            raise ValueError("Pinned batch provisions disagree on training_order")
        if expected_batch_id is None:
            expected_batch_id = batch_id_from_batch
        if expected_manifest_hash is None:
            expected_manifest_hash = manifest_hash_for(batch)
    if not isinstance(expected_order, (list, tuple)) or not expected_order:
        raise ValueError("Pinned batch training_order must be nonempty and unique")
    order = list(expected_order)
    if any(not isinstance(item, str) or not item for item in order) or len(set(order)) != len(order):
        raise ValueError("Pinned batch training_order must be nonempty and unique")
    claimed = _validate_order_value(trained.get("training_order"), "Trainer result")
    if claimed != order:
        if set(claimed) == set(order):
            raise ValueError(
                "Trainer result training_order order differs from the best BatchManifest")
        missing = [item for item in order if item not in set(claimed)]
        extra = [item for item in claimed if item not in set(order)]
        raise ValueError(
            "Trainer result training_order IDs differ from the best BatchManifest; "
            f"missing={missing[:5]}, foreign={extra[:5]}")
    consumption = trained.get("training_consumption")
    if not isinstance(consumption, dict):
        raise ValueError(
            "Trainer result lacks independent training_consumption evidence")
    if consumption.get("schema") != CONSUMPTION_SCHEMA:
        raise ValueError("Unsupported training_consumption schema")
    consumed_order = _validate_order_value(
        consumption.get("training_order"), "training_consumption")
    if consumed_order != order:
        raise ValueError(
            "training_consumption order differs from the best BatchManifest")
    order_hash = digest(order)
    if consumption.get("manifest_order_hash") != order_hash:
        raise ValueError(
            "training_consumption manifest_order_hash differs from manifest")
    if expected_batch_id is not None:
        if consumption.get("batch_id") != expected_batch_id:
            raise ValueError(
                "training_consumption batch_id differs from the best manifest")
    if expected_manifest_hash is not None:
        if consumption.get("batch_manifest_hash") is None:
            raise ValueError(
                "training_consumption lacks batch_manifest_hash binding")
        if consumption.get("batch_manifest_hash") != expected_manifest_hash:
            raise ValueError(
                "training_consumption batch_manifest_hash differs from best manifest")
    if "manifest_size" in consumption and consumption.get("manifest_size") != len(order):
        raise ValueError("training_consumption manifest_size differs from manifest length")
    epochs = consumption.get("epochs")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("training_consumption epochs must be a positive integer")
    if expected_epochs is not None and epochs != int(expected_epochs):
        raise ValueError("training_consumption epochs differs from configured epochs")
    world = consumption.get("world_size", 1)
    if type(world) is not int or world < 1:
        raise ValueError("training_consumption world_size must be a positive integer")
    accesses = consumption.get("accesses")
    if not isinstance(accesses, list) or not accesses:
        raise ValueError("training_consumption lacks independent epoch/rank accesses")
    slot_map = {}
    padding_slots = []
    for item in accesses:
        if not isinstance(item, dict):
            raise ValueError("training_consumption access entry is not an object")
        epoch, rank = item.get("epoch"), item.get("rank")
        if type(epoch) is not int or not 1 <= epoch <= epochs:
            raise ValueError("training_consumption access has invalid epoch")
        if type(rank) is not int or not 0 <= rank < world:
            raise ValueError("training_consumption access has invalid rank")
        if (epoch, rank) in slot_map:
            raise ValueError("training_consumption duplicates an epoch/rank access")
        indices = item.get("manifest_indices")
        if not isinstance(indices, list) or any(type(i) is not int for i in indices):
            raise ValueError("training_consumption manifest_indices must be integers")
        padding = item.get("padding_indices", [])
        if not isinstance(padding, list) or any(type(i) is not int for i in padding):
            raise ValueError("training_consumption padding_indices must be integers")
        for index in indices:
            if not 0 <= index < len(order):
                raise ValueError(
                    "training_consumption references a manifest index outside the batch")
        for index in padding:
            if 0 <= index < len(order):
                raise ValueError(
                    "training_consumption marks a real manifest row as padding")
        slot_map[(epoch, rank)] = list(indices)
        padding_slots.extend(padding)
    expected_slots = {(epoch, rank) for epoch in range(1, epochs + 1)
                      for rank in range(world)}
    if set(slot_map) != expected_slots:
        raise ValueError(
            "training_consumption epoch/rank access matrix is incomplete")
    for epoch in range(1, epochs + 1):
        combined = []
        for rank in range(world):
            combined.extend(slot_map[(epoch, rank)])
        if sorted(combined) != list(range(len(order))):
            missing = sorted(set(range(len(order))) - set(combined))
            repeated = sorted(i for i in set(combined) if combined.count(i) > 1)
            raise ValueError(
                "training_consumption epoch rows differ from the best manifest; "
                f"missing={missing[:5]}, repeated={repeated[:5]}, "
                f"foreign={sorted(set(combined) - set(range(len(order))))[:5]}")
    total_exposures = sum(len(item) for item in slot_map.values())
    if total_exposures != len(order) * epochs:
        raise ValueError("training_consumption total_exposures differs from rows*epochs")
    if ("total_exposures" in consumption
            and consumption.get("total_exposures") != total_exposures):
        raise ValueError("training_consumption total_exposures is inconsistent")
    padding = consumption.get("padding")
    if padding is not None and not isinstance(padding, dict):
        raise ValueError("training_consumption padding must be an object")
    if padding_slots and not isinstance(padding, dict):
        raise ValueError("training_consumption has padding slots without padding metadata")
    if padding and padding.get("enabled") is False and padding_slots:
        raise ValueError("training_consumption declares padding disabled but records padding")
    # Optional manifest-file binding must be real when supplied; tiny backends
    # without a file are not forced to fabricate one.
    path_value = trained.get("batch_manifest_path")
    hash_value = trained.get("batch_manifest_hash")
    if path_value is not None or hash_value is not None:
        if (not isinstance(path_value, str) or not path_value
                or not isinstance(hash_value, str)
                or not _HEX64.fullmatch(hash_value)):
            raise ValueError("Trainer batch_manifest_path/hash must be an explicit pair")
        manifest_path = Path(path_value)
        if not manifest_path.is_file() or sha(manifest_path) != hash_value:
            raise ValueError("Trainer batch_manifest file is missing or checksum changed")
        manifest_body = read(manifest_path)
        if (not isinstance(manifest_body, dict)
                or list(manifest_body.get("training_order") or []) != order
                or (expected_batch_id is not None
                    and manifest_body.get("batch_id") != expected_batch_id)):
            raise ValueError("Trainer batch_manifest file differs from the best manifest")
        if expected_manifest_hash is not None and digest(manifest_body) != expected_manifest_hash:
            raise ValueError("Trainer batch_manifest content differs from the best manifest")
    return {
        "training_order": list(order),
        "manifest_order_hash": order_hash,
        "batch_id": expected_batch_id,
        "epochs": epochs,
        "world_size": world,
        "total_exposures": total_exposures,
        "padding_slots": padding_slots,
        "accesses": deepcopy(accesses),
        "evidence_hash": digest(consumption),
    }
