"""Write a file whole or not at all."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path
from uuid import uuid4


def write_atomic(path: Path, data: bytes) -> None:
    """Write beside ``path``, then swap, so a crash or a full disk keeps the previous file.

    The partial file has a name of its own, so two writers cannot mix their
    bytes, and a short one: added to a long target name it could pass the file
    system's limit. It is removed when the write fails, and the error is raised.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{uuid4().hex}.part")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    except BaseException:
        with suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


__all__ = ["write_atomic"]
