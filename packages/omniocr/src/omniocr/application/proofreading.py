"""Two independent readings of a page, compared line by line (docs/PROOFREAD_PLAN.md).

``arbitration.py`` asks about lines the engines read differently and cannot see a
line they misread the same way. Proofreading covers every line. Everything here
but ``Proofreader`` is a pure function of its arguments.

**Faithfulness (CLAUDE.md rule 1).** The recognized text never changes. A
correction is a ``Suggestion``, a doubt is a flag, and text with no safe place in
the page goes into the report for a person to look at.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from omniocr.application.arbitration import DIVERGENCE_CEILING, flag
from omniocr.application.metrics import character_error_rate, edit_distance
from omniocr.domain.models import DocumentPage, OCRLine, Suggestion, TenantContext
from omniocr.domain.proofreading import LineText, PageReading, ProofreadReport
from omniocr.domain.result import Ok
from omniocr.ports.interfaces import IProofreader, RawPage

PROOFREAD_AGREED = "proofread_agreed"
PROOFREAD_DISPUTED = "proofread_disputed"
PROOFREAD_DIVERGENT = "proofread_divergent"
PROOFREAD_NOT_TEXT = "proofread_not_text"
PROOFREAD_REASONS = frozenset(
    {PROOFREAD_AGREED, PROOFREAD_DISPUTED, PROOFREAD_DIVERGENT, PROOFREAD_NOT_TEXT}
)

# Typing variants of one printed sign. Accents, breathings and the iota
# subscript carry meaning and are deliberately absent.
_STYLE = (
    (re.compile("[«»“”„‟\"]|‘‘|’’|''|,,"), '"'),
    (re.compile("[‘’'᾽ʼ᾿`´′]"), "'"),
    (re.compile(r"\s*[—–―]\s*|\s+-\s+|--"), " — "),
    (re.compile(r"\s+([.,;:·!)\]\"])"), r"\1"),
    (re.compile(r"([(\[])\s+"), r"\1"),
)
_SIGNS = str.maketrans({"•": "·", "…": "...", **dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789", strict=True))})


def style_key(text: str) -> str:
    """``text`` with typing variants mapped to one form, for comparison only.

    Never shown, offered or stored: the text a person sees keeps its own signs.
    """
    key = unicodedata.normalize("NFC", text)
    for pattern, form in _STYLE:
        key = pattern.sub(form, key)
    return " ".join(key.translate(_SIGNS).split())


@dataclass(frozen=True, slots=True)
class _Verdict:
    """What one reading says about one line."""

    text: str | None = None  # its correction; None when it proposes none
    unsure: bool = False
    not_text: bool = False


def _verdicts(lines: Sequence[OCRLine], reading: PageReading | None) -> list[_Verdict]:
    """One verdict per line. A failed reading doubts nothing and corrects nothing."""
    if reading is None:
        return [_Verdict()] * len(lines)
    fixes = {fix.line_id: fix.text for fix in reading.fixes}
    unsure, not_text = set(reading.unsure), set(reading.not_text)
    verdicts = []
    for line in lines:
        text = fixes.get(line.id)
        if text is not None and style_key(text) == style_key(line.text):
            text = None  # a change of typing style is not a correction
        verdicts.append(_Verdict(text, line.id in unsure, line.id in not_text))
    return verdicts


def _is_far(line: OCRLine, text: str) -> bool:
    return character_error_rate(line.text, text) > DIVERGENCE_CEILING


def _suggest(line: OCRLine, text: str, reason: str) -> Suggestion:
    return Suggestion(line_id=line.id, source_text=line.text, suggestion_text=text, reason=reason)


def _agreed_text(line: OCRLine, first: _Verdict, second: _Verdict) -> str | None:
    """The correction both readings make, or None."""
    if first.text is None or second.text is None:
        return None
    if style_key(first.text) != style_key(second.text):
        return None
    # The two may still differ in typing style: offer the one that changes less.
    # The text breaks a tie, so the order of the readings does not.
    return min(first.text, second.text, key=lambda text: (edit_distance(line.text, text), text))


def _compare_line(line: OCRLine, first: _Verdict, second: _Verdict) -> tuple[Suggestion, ...]:
    """The decision table of docs/PROOFREAD_PLAN.md §4.3; the first row that fits decides."""
    unsure = first.unsure or second.unsure
    agreed = _agreed_text(line, first, second)
    if agreed is not None:
        doubtful = unsure or _is_far(line, agreed)
        return (_suggest(line, agreed, PROOFREAD_DISPUTED if doubtful else PROOFREAD_AGREED),)
    texts = [verdict.text for verdict in (first, second) if verdict.text is not None]
    near = [text for text in texts if not _is_far(line, text)]
    if len(near) < len(texts):
        disputed = (_suggest(line, text, PROOFREAD_DISPUTED) for text in near)
        return (flag(line, PROOFREAD_DIVERGENT), *disputed)
    if first.not_text and second.not_text:
        return (flag(line, PROOFREAD_NOT_TEXT),)
    if near:
        return tuple(_suggest(line, text, PROOFREAD_DISPUTED) for text in near)
    if unsure or first.not_text or second.not_text:
        return (flag(line, PROOFREAD_DISPUTED),)
    return ()


def compare_readings(
    lines: Sequence[OCRLine], first: PageReading | None, second: PageReading | None
) -> tuple[tuple[Suggestion, ...], tuple[LineText, ...]]:
    """Combine two readings of a page into suggestions and text without a place.

    ``None`` is a reading that failed. It agrees with nothing, so every
    correction of the other reading is disputed.
    """
    suggestions: list[Suggestion] = []
    unplaced: dict[tuple[str, str], LineText] = {}

    def set_aside(item: LineText) -> None:
        # Both readings often find the same missed line: list it once.
        unplaced.setdefault((item.line_id, style_key(item.text)), item)

    verdicts = zip(lines, _verdicts(lines, first), _verdicts(lines, second), strict=True)
    for line, one, other in verdicts:
        suggestions.extend(_compare_line(line, one, other))
        if _agreed_text(line, one, other) is not None:
            continue  # offered on its line, however far it is
        for text in (one.text, other.text):
            if text is not None and _is_far(line, text):
                set_aside(LineText(line.id, text))
    for reading in (first, second):
        for item in reading.missing if reading else ():
            set_aside(item)
    return tuple(suggestions), tuple(unplaced.values())


class Proofreader:
    """Has a page read twice and adds what the readings say to it.

    The readings must be independent. The same request sent twice gives nearly
    the same answer, and its agreement would prove nothing.
    """

    def __init__(self, first: IProofreader, second: IProofreader) -> None:
        self._readers = (first, second)

    def review(self, raw_page: RawPage, page: DocumentPage, context: TenantContext) -> DocumentPage:
        """A copy of ``page`` with suggestions and a report; its lines stay as they are."""
        # Threads, because a reading is all waiting for a server.
        with ThreadPoolExecutor(max_workers=len(self._readers)) as pool:
            answers = tuple(
                pool.map(lambda reader: reader.read(raw_page, page.lines, context), self._readers)
            )
        first, second = (answer.value if isinstance(answer, Ok) else None for answer in answers)
        suggestions, unplaced = compare_readings(page.lines, first, second)
        return replace(
            page,
            suggestions=page.suggestions + suggestions,
            proofread=ProofreadReport(
                errors=tuple(
                    f"{reader.name}: {answer.error}"
                    for reader, answer in zip(self._readers, answers, strict=True)
                    if not isinstance(answer, Ok)
                ),
                unplaced=unplaced,
                order_doubtful=any(r is not None and r.order_doubtful for r in (first, second)),
            ),
        )


__all__ = [
    "PROOFREAD_AGREED",
    "PROOFREAD_DISPUTED",
    "PROOFREAD_DIVERGENT",
    "PROOFREAD_NOT_TEXT",
    "PROOFREAD_REASONS",
    "Proofreader",
    "compare_readings",
    "style_key",
]
