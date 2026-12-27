"""Proofreading answers kept on disk, so that no page is sent or billed twice.

A caching decorator over ``VLMProofreader`` (docs/PROOFREAD_PLAN.md §4.7). A run
that stopped halfway asks only for the rest, and a run over a finished book asks
for nothing. The files hold text of the book, as the review sessions beside them do.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from omniocr.domain.errors import EngineError
from omniocr.domain.models import OCRLine, TenantContext
from omniocr.domain.proofreading import PageReading
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.vlm_proofreader import VLMProofreader, parse_reading
from omniocr.ports.interfaces import IProofreader, RawPage

_LOG = logging.getLogger(__name__)

PROOFREAD_DIR = Path.home() / ".omniocr" / "proofread"


class StoredProofreader(IProofreader):
    """Answers from ``directory`` when it can, and asks ``reader`` when it cannot.

    Only good answers are stored: a failed page is asked for again next time.
    With ``ask`` off, a missing answer is an ``Err`` and nothing is ever sent.
    """

    def __init__(self, reader: VLMProofreader, directory: Path, *, ask: bool = True) -> None:
        self.name = reader.name
        self._reader = reader
        self._directory = directory
        self._ask = ask

    def read(
        self, page: RawPage, lines: Sequence[OCRLine], context: TenantContext
    ) -> Result[PageReading, EngineError]:
        path = self._directory / f"{self._key(page, lines)}.json"
        stored = _load(path, lines)
        if stored is not None:
            return Ok(stored)
        if not self._ask:
            return Err(EngineError("no stored answer"))
        answer = self._reader.read(page, lines, context)
        if isinstance(answer, Ok):
            _save(path, answer.value, lines)
        return answer

    def _key(self, page: RawPage, lines: Sequence[OCRLine]) -> str:
        # The tenant is left out on purpose: the CLI and the review UI use
        # different ones and must find each other's answers.
        parts = [
            self._reader.identity,
            hashlib.sha256(page.content).hexdigest(),
            [line.text for line in lines],
        ]
        return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def _load(path: Path, lines: Sequence[OCRLine]) -> PageReading | None:
    """The stored reading, or None when there is none or the file is damaged."""
    try:
        content = path.read_text(encoding="utf-8")
        return parse_reading({"choices": [{"message": {"content": content}}]}, lines)
    except (OSError, ValueError, RecursionError):
        return None


def _save(path: Path, reading: PageReading, lines: Sequence[OCRLine]) -> None:
    """Write the reading in the form a model answers in, so one parser checks both.

    Lines are stored by number. Their ids are not part of the key.
    """
    number = {line.id: index for index, line in enumerate(lines, start=1)}
    content = json.dumps(
        {
            "fixes": [{"line": number[fix.line_id], "text": fix.text} for fix in reading.fixes],
            "missing": [
                {"after": number.get(item.line_id, 0), "text": item.text}
                for item in reading.missing
            ],
            "not_text": [number[line_id] for line_id in reading.not_text],
            "unsure": [number[line_id] for line_id in reading.unsure],
            "order_doubtful": reading.order_doubtful,
        },
        ensure_ascii=False,
    )
    # Pages are read in parallel, and two blank ones share a key.
    partial = path.with_name(f"{path.name}.{uuid4().hex}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(content, encoding="utf-8")
        os.replace(partial, path)
    except OSError as exc:
        # The answer is paid for and in hand: a full disk must not lose it.
        _LOG.warning("proofread_answer_not_stored", extra={"error": type(exc).__name__})
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass


__all__ = ["PROOFREAD_DIR", "StoredProofreader"]
