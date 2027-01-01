"""Corrections store — an append-only repository for human-verified transcriptions.

Corrections are never updated in place; a revised transcription is a new
``Correction`` with a later timestamp. This preserves the audit trail
scholarship requires and mirrors v1's suggest-only stance.

Uses SQLite as the persistence backend.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import Any, Sequence

from omniocr.domain.corrections import Correction, latest_revisions
from omniocr.domain.errors import CorrectionStoreError, TrainingError
from omniocr.domain.models import BBox, Script
from omniocr.domain.result import Err, Ok, Result
from omniocr.ports.interfaces import ICorrectionStore


_COLUMNS = (
    "line_id, page_number, original_text, corrected_text, corrected_by, corrected_at, "
    "bbox_json, script, accepted, document_id"
)
_SCHEMA_VERSION = 1  # 0 is every store from before ``document_id``


def default_corrections_path() -> Path:
    """Where the review UI commits corrections and training reads them."""
    return Path.home() / ".omniocr" / "corrections.db"


class SqliteCorrectionStore(ICorrectionStore):
    """Append-only SQLite-backed corrections repository.

    Opening a store brings its table up to date and raises ``CorrectionStoreError``
    when the file cannot be used.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = default_corrections_path() if db_path is None else Path(db_path)
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path))
        except (sqlite3.Error, OSError) as exc:
            raise CorrectionStoreError(f"cannot open {self._db_path}: {exc}") from exc
        try:
            if self._version() < _SCHEMA_VERSION:
                self._upgrade()
            # The mode only makes reading during a write smoother, and SQLite does not
            # wait for its turn to set it: another process may be doing so just now.
            with suppress(sqlite3.OperationalError):
                self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error as exc:
            self._conn.close()
            raise CorrectionStoreError(f"cannot use {self._db_path}: {exc}") from exc

    def _version(self) -> int:
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def _upgrade(self) -> None:
        """Create the table, or add the column that a version 0 store lacks."""
        with self._conn:
            # Takes the write lock first, so that a second process waits and then
            # finds the work done.
            self._conn.execute("BEGIN IMMEDIATE")
            if self._version() >= _SCHEMA_VERSION:
                return
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS corrections (
                    line_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    original_text TEXT NOT NULL,
                    corrected_text TEXT NOT NULL,
                    corrected_by TEXT NOT NULL,
                    corrected_at TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    script TEXT NOT NULL,
                    accepted INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            self._conn.execute(
                "ALTER TABLE corrections ADD COLUMN document_id TEXT NOT NULL DEFAULT ''"
            )
            self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    _INSERT = f"INSERT INTO corrections ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"  # nosec B608 - constant names

    @staticmethod
    def _row(correction: Correction) -> tuple[Any, ...]:
        return (
            correction.line_id,
            correction.page_number,
            correction.original_text,
            correction.corrected_text,
            correction.corrected_by,
            correction.corrected_at,
            json.dumps(
                {
                    "x": correction.bbox.x,
                    "y": correction.bbox.y,
                    "w": correction.bbox.w,
                    "h": correction.bbox.h,
                }
            ),
            correction.script.value,
            1 if correction.accepted else 0,
            correction.document_id,
        )

    def append(self, correction: Correction) -> Result[None, TrainingError]:
        """Persist a single correction to the store."""
        result = self.append_many([correction])
        return Err(result.error) if isinstance(result, Err) else Ok(None)

    def append_many(self, corrections: Sequence[Correction]) -> Result[int, TrainingError]:
        """Persist every correction in one transaction, or none of them.

        A failure partway rolls back, so a retry does not stack a second copy
        on top of the rows the first attempt managed to write.
        """
        try:
            with self._conn:
                self._conn.executemany(self._INSERT, [self._row(c) for c in corrections])
            return Ok(len(corrections))
        except sqlite3.Error as exc:
            return Err(CorrectionStoreError(f"SQLite append failed: {exc}"))

    def for_document(self, document_id: str) -> Result[Sequence[Correction], TrainingError]:
        """Every correction of one document, oldest first, earlier revisions included."""
        return self._select("WHERE document_id = ?", document_id)

    def all_accepted(self) -> Result[Sequence[Correction], TrainingError]:
        """The newest correction of each line, without the lines it rejects."""
        rows = self._select("")
        if isinstance(rows, Err):
            return rows
        return Ok([c for c in latest_revisions(rows.value) if c.accepted])

    def _select(self, where: str, *values: str) -> Result[Sequence[Correction], TrainingError]:
        try:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM corrections {where} ORDER BY corrected_at, rowid",  # nosec B608 - constant text
                values,
            ).fetchall()
            return Ok([self._row_to_correction(row) for row in rows])
        # A damaged row fails as a value that no correction can hold.
        except (sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            return Err(CorrectionStoreError(f"cannot read {self._db_path}: {exc}"))

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    @staticmethod
    def _row_to_correction(row: tuple[Any, ...]) -> Correction:
        """Convert a SQLite row to a ``Correction`` value object."""
        bbox_data = json.loads(row[6])
        return Correction(
            line_id=row[0],
            page_number=row[1],
            original_text=row[2],
            corrected_text=row[3],
            corrected_by=row[4],
            corrected_at=row[5],
            bbox=BBox(x=bbox_data["x"], y=bbox_data["y"], w=bbox_data["w"], h=bbox_data["h"]),
            script=Script(row[7]),
            accepted=bool(row[8]),
            document_id=row[9],
        )


__all__ = ["SqliteCorrectionStore", "default_corrections_path"]
