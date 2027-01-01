from __future__ import annotations

from pathlib import Path

import pytest

from omniocr.infrastructure.atomic_write import write_atomic


def test_the_partial_file_name_does_not_grow_with_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Greek name near the 255-byte limit failed only after hours of recognition."""
    partials: list[str] = []
    write = Path.write_bytes

    def record(self: Path, data: bytes) -> int:
        partials.append(self.name)
        return write(self, data)

    monkeypatch.setattr(Path, "write_bytes", record)
    target = tmp_path / ("α" * 125 + ".txt")

    write_atomic(target, b"text")

    assert target.read_bytes() == b"text"
    assert [len(name.encode("utf-8")) < 50 for name in partials] == [True]
    assert list(tmp_path.iterdir()) == [target]
