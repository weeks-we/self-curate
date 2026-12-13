"""Byte-level local checkpoint checks; remote object verification is adapter-owned."""

import hashlib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from self_curate.contracts import ArtifactRef, digest
from self_curate.contracts.types import require
from self_curate.data.pool import file_sha256


def checkpoint_fingerprint(root):
    root = Path(root)
    require(not root.is_symlink(), "Checkpoint root cannot be a symlink")
    root = root.resolve()
    require(root.is_dir(), "Checkpoint directory is missing")
    files = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), "Checkpoint cannot contain symlinks")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = file_sha256(p)
    require(bool(files), "Checkpoint contains no saved files")
    return digest(files), files


def materialize_private_snapshot(source, destination, *, allowed_root=None,
                                 expected_fingerprint=None, chunk_size=2 ** 20):
    """Stream-copy an authorized snapshot into a private tree without symlinks.

    HF snapshots are usually symlinks into sibling ``blobs``.  Every resolved
    file target must remain inside the explicitly authorized cache root; the
    original cache is never modified.  A deterministic ``.staging`` directory
    makes an interrupted copy resumable; the final directory is published only
    after a complete manifest is written.
    """
    import os
    import shutil
    source = Path(source)
    require(source.is_dir() and not source.is_symlink(), "Snapshot source is missing")
    resolved_source = source.resolve()
    root = Path(allowed_root).resolve() if allowed_root is not None else resolved_source.parent
    require(resolved_source.is_relative_to(root), "Snapshot escapes the authorized asset root")
    destination = Path(destination)
    staging = destination.with_name(destination.name + ".staging")
    if destination.exists():
        marker = destination / "SNAPSHOT_COMPLETE.json"
        if marker.is_file():
            saved = __import__("json").loads(marker.read_text(encoding="utf-8"))
            if expected_fingerprint is not None and saved.get("fingerprint") == expected_fingerprint:
                return destination, saved["fingerprint"]
        # An interrupted/incomplete destination is resumed from its own prefix.
        if not staging.exists():
            destination.rename(staging)
    staging.mkdir(parents=True, exist_ok=True)
    files = {}
    seen = set()
    for path in sorted(resolved_source.rglob("*")):
        relative = path.relative_to(resolved_source)
        if path.is_symlink():
            target = path.resolve(strict=True)
            require(target.is_relative_to(root), "Snapshot link escapes the authorized root")
            require(target.is_file(), "Snapshot link must resolve to a regular file")
        else:
            target = path
        if target.is_dir():
            require(not path.is_symlink(), "Directory links are not supported")
            (staging / relative).mkdir(parents=True, exist_ok=True)
            continue
        require(target.is_file(), "Unsupported snapshot entry")
        resolved_target = target.resolve(strict=True)
        require(resolved_target.is_relative_to(root), "Snapshot file escapes the authorized root")
        if resolved_target in seen:
            raise ValueError("Snapshot contains a link cycle or duplicate target")
        seen.add(resolved_target)
        output = staging / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        digest_value = hashlib.sha256()
        with resolved_target.open("rb") as source_stream, output.open("wb") as output_stream:
            for block in iter(lambda: source_stream.read(chunk_size), b""):
                digest_value.update(block)
                output_stream.write(block)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        files[relative.as_posix()] = digest_value.hexdigest()
    require(bool(files), "Private snapshot contains no files")
    fingerprint = digest(files)
    if expected_fingerprint is not None:
        require(fingerprint == expected_fingerprint, "Private snapshot fingerprint changed")
    manifest = {
        "schema": "private-asset-snapshot-v1",
        "source": str(resolved_source),
        "authorized_root": str(root),
        "files": files,
        "fingerprint": fingerprint,
    }
    (staging / "SNAPSHOT_COMPLETE.json").write_text(
        __import__("json").dumps(manifest, sort_keys=True), encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    os.replace(staging, destination)
    return destination, fingerprint


def verify_local_checkpoint(reference):
    require(isinstance(reference, ArtifactRef), "Expected checkpoint reference")
    uri = urlsplit(reference.uri)
    if uri.scheme.lower() != "file":
        return False  # Never claim verification of remote or synthetic objects.
    require(
        uri.netloc in ("", "localhost") and not uri.query and not uri.fragment,
        "Checkpoint file URI must refer to a local artifact",
    )
    path = Path(url2pathname(uri.path))
    require(
        path.is_dir() and checkpoint_fingerprint(path)[0] == reference.sha256,
        "Local candidate checkpoint changed or is incomplete",
    )
    return True
