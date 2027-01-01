"""Saved review sessions: one JSON file per document, named by ``document_id``.

A missing file means that nothing was saved. A file that cannot be read is an
error, never an empty session: it is renamed, so the next save cannot write
over work that a person may still recover from it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from omniocr.domain.errors import SessionStoreError
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.atomic_write import write_atomic
from omniocr.infrastructure.review import SessionData, read_session, session_record


class SessionStore:
    """Review sessions as plain files under ``directory``."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def load(self, document_id: str) -> Result[SessionData | None, SessionStoreError]:
        """The saved session, or None when there is none."""
        path = self._path(document_id)
        try:
            record: object = json.loads(path.read_bytes())
        except FileNotFoundError:
            return Ok(None)
        except (OSError, ValueError, RecursionError) as exc:
            return Err(_set_aside(path, type(exc).__name__))
        if not isinstance(record, dict):
            return Err(_set_aside(path, "not a session"))
        session = read_session(record)
        if not _is_complete(record, session):
            return Err(_set_aside(path, "some entries are not readable"))
        return Ok(session)

    def save(
        self, document_id: str, file_name: str, session: SessionData
    ) -> Result[None, SessionStoreError]:
        record = {"file_hash": document_id, "file_name": file_name, **session_record(session)}
        try:
            write_atomic(
                self._path(document_id),
                json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"),
            )
        except OSError as exc:
            return Err(SessionStoreError(f"the session could not be saved: {exc}"))
        return Ok(None)

    def _path(self, document_id: str) -> Path:
        return self._directory / f"{document_id}.json"


def _is_complete(record: Mapping[str, object], session: SessionData) -> bool:
    """Whether ``read_session`` kept every entry of the reviewer's work."""
    maps = {
        "ground_truth_lines": session.ground_truth_lines,
        "edited_lines": session.edited_lines,
        "committed_lines": session.committed_lines,
    }
    for key, kept in maps.items():
        value = record.get(key, {})
        if not isinstance(value, dict) or len(value) != len(kept):
            return False
    unmatched = record.get("unmatched", [])
    return isinstance(unmatched, list) and len(unmatched) == len(session.unmatched)


def _set_aside(path: Path, reason: str) -> SessionStoreError:
    """Rename an unreadable session file and say where it went."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    target = path.with_name(f"{path.name}.damaged-{stamp}")
    try:
        path.rename(target)
    except OSError as exc:
        return SessionStoreError(
            f"the saved session {path} cannot be read ({reason}) or set aside ({exc})"
        )
    return SessionStoreError(
        f"The saved session could not be read ({reason}). It was not deleted: {target}",
        set_aside=target.name,
    )


__all__ = ["SessionStore"]
