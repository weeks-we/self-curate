"""Append only to private files.

A shared hardlink (``st_nlink > 1``) or symlink must never be appended through:
the shared inode/prefix would change for another run.  Existing bytes are
copied into a private inode first, then the original hash/prefix is checked.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from uuid import uuid4


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def open_private_append(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to append through a symlink: " + str(path))
    if path.exists():
        if not path.is_file():
            raise ValueError("Append target is not a regular file: " + str(path))
        before = path.read_bytes()
        prefix = _digest(before)
        links = path.stat().st_nlink
        if links > 1:
            temporary = path.with_name(path.name + "." + uuid4().hex + ".private")
            with temporary.open("wb") as stream:
                stream.write(before)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            after = path.read_bytes()
            if _digest(after) != prefix or not after.startswith(before) or path.stat().st_nlink != 1:
                raise ValueError("Failed to privatize a shared append target: " + str(path))
    return path.open("a", encoding="utf-8", newline="\n")
