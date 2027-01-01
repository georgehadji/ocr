"""Tests for infrastructure/corrections_store.py — SQLite append-only store."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from omniocr.domain.corrections import Correction
from omniocr.domain.errors import CorrectionStoreError
from omniocr.domain.models import BBox, Script
from omniocr.domain.result import Ok
from omniocr.infrastructure.corrections_store import (
    SqliteCorrectionStore,
    default_corrections_path,
)


@pytest.fixture
def store(tmp_path: Path) -> SqliteCorrectionStore:
    return SqliteCorrectionStore(str(tmp_path / "test_corrections.db"))


def _correction(line_id: str = "line-1", document_id: str = "") -> Correction:
    return Correction(
        line_id=line_id,
        page_number=1,
        original_text="original",
        corrected_text="corrected",
        corrected_by="tester",
        corrected_at="2026-07-28T12:00:00",
        bbox=BBox(0, 0, 100, 20),
        script=Script.BYZANTINE,
        accepted=True,
        document_id=document_id,
    )


class TestSqliteCorrectionStore:
    def test_append_and_retrieve(self, store: SqliteCorrectionStore) -> None:
        c = _correction()
        result = store.append(c)
        assert isinstance(result, Ok)

        all_c = store.all_accepted().value
        assert len(all_c) == 1
        assert all_c[0].corrected_text == "corrected"
        assert all_c[0].line_id == "line-1"

    def test_for_document(self, store: SqliteCorrectionStore) -> None:
        """An exact match: one document's id can begin with another's."""
        for book in ("ab", "ab", "abc", ""):
            store.append(_correction(document_id=book))

        results = store.for_document("ab").value

        assert [c.document_id for c in results] == ["ab", "ab"]

    def test_all_accepted_excludes_rejected(self, store: SqliteCorrectionStore) -> None:
        rejected = Correction(
            line_id="rejected",
            page_number=1,
            original_text="orig",
            corrected_text="rejected text",
            corrected_by="tester",
            corrected_at="2026-07-28T12:00:00",
            bbox=BBox(0, 0, 10, 10),
            script=Script.MODERN,
            accepted=False,
        )
        store.append(_correction())
        store.append(rejected)
        all_c = store.all_accepted().value
        assert len(all_c) == 1
        assert all_c[0].line_id == "line-1"

    def test_empty_store(self, store: SqliteCorrectionStore) -> None:
        assert store.all_accepted().value == []
        assert store.for_document("nonexistent").value == []

    def test_append_multiple_same_line(self, store: SqliteCorrectionStore) -> None:
        """Append-only: same line can have multiple corrections (audit trail)."""
        for i in range(3):
            store.append(
                Correction(
                    line_id="line-1",
                    page_number=1,
                    original_text="orig",
                    corrected_text=f"v{i}",
                    corrected_by="tester",
                    corrected_at=f"2026-07-28T12:0{i}:00",
                    bbox=BBox(0, 0, 10, 10),
                    script=Script.MODERN,
                    document_id="book",
                )
            )
        all_c = store.for_document("book").value
        assert len(all_c) == 3
        assert all_c[0].corrected_text == "v0"
        assert all_c[2].corrected_text == "v2"

    def test_preserves_script(self, store: SqliteCorrectionStore) -> None:
        store.append(_correction())
        all_c = store.all_accepted().value
        assert all_c[0].script == Script.BYZANTINE


# --- which book, and which revision ----------------------------------------


def _said(text: str, at: str, *, book: str = "book", accepted: bool = True) -> Correction:
    return replace(
        _correction(document_id=book), corrected_text=text, corrected_at=at, accepted=accepted
    )


def test_a_line_corrected_twice_is_one_line_with_the_newer_text(
    store: SqliteCorrectionStore,
) -> None:
    store.append_many([_said("second", "2026-02-01"), _said("first", "2026-01-01")])

    assert [c.corrected_text for c in store.all_accepted().value] == ["second"]
    assert len(store.for_document("book").value) == 2  # the audit trail stays


def test_a_later_rejection_withdraws_an_earlier_acceptance(store: SqliteCorrectionStore) -> None:
    store.append_many([_said("yes", "2026-01-01"), _said("no", "2026-02-01", accepted=False)])

    assert store.all_accepted().value == []


def test_the_same_line_of_two_books_is_two_lines(store: SqliteCorrectionStore) -> None:
    store.append_many([_said("one", "2026-01-01"), _said("two", "2026-02-01", book="other")])

    assert [c.corrected_text for c in store.all_accepted().value] == ["one", "two"]


def test_lines_of_an_unknown_book_are_never_taken_for_revisions(
    store: SqliteCorrectionStore,
) -> None:
    store.append_many([_said("one", "2026-01-01", book=""), _said("two", "2026-02-01", book="")])

    assert len(store.all_accepted().value) == 2


# --- opening a store --------------------------------------------------------


def _version_0(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE corrections (line_id TEXT NOT NULL, page_number INTEGER NOT NULL, "
            "original_text TEXT NOT NULL, corrected_text TEXT NOT NULL, "
            "corrected_by TEXT NOT NULL, corrected_at TEXT NOT NULL, bbox_json TEXT NOT NULL, "
            "script TEXT NOT NULL, accepted INTEGER NOT NULL DEFAULT 1)"
        )
        conn.execute(
            "INSERT INTO corrections VALUES ('p1-l1', 1, 'a', 'b', 'me', '2026-01-01', "
            """'{"x": 0, "y": 0, "w": 9, "h": 9}', 'polytonic', 1)"""
        )
        conn.commit()


def test_a_version_0_store_keeps_its_rows_and_gains_the_document(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    _version_0(path)

    store = SqliteCorrectionStore(path)
    store.append(_said("new", "2026-02-01"))
    store.close()
    again = SqliteCorrectionStore(path)

    assert [(c.corrected_text, c.document_id) for c in again.all_accepted().value] == [
        ("b", ""),
        ("new", "book"),
    ]
    again.close()


def test_two_openings_at_once_upgrade_the_store_once(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    _version_0(path)

    def read(_: int) -> int:
        store = SqliteCorrectionStore(path)
        try:
            return len(store.all_accepted().value)
        finally:
            store.close()

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(read, range(8))) == [1] * 8


def test_a_file_that_is_no_store_is_refused_and_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "corrections.db"
    path.write_bytes(b"not a database, but somebody's file" * 40)
    before = path.read_bytes()

    with pytest.raises(CorrectionStoreError, match="corrections.db"):
        SqliteCorrectionStore(path)

    assert path.read_bytes() == before


def test_a_store_that_cannot_be_read_is_an_error_and_not_empty(tmp_path: Path) -> None:
    path = tmp_path / "corrections.db"
    store = SqliteCorrectionStore(path)
    store.append(_correction(document_id="book"))
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE corrections SET bbox_json = 'damaged'")
        conn.commit()

    assert isinstance(store.all_accepted().error, CorrectionStoreError)
    assert isinstance(store.for_document("book").error, CorrectionStoreError)


def test_the_default_store_is_the_one_in_the_home_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    SqliteCorrectionStore().close()

    assert default_corrections_path() == tmp_path / ".omniocr" / "corrections.db"
    assert default_corrections_path().is_file()
