"""What a proofreader says about one page, as plain values (docs/PROOFREAD_PLAN.md).

Lines are referred to by id, so this module does not import ``domain.models``,
which imports it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LineText:
    """A text and the line it belongs to."""

    line_id: str
    text: str


@dataclass(frozen=True, slots=True)
class PageReading:
    """One reading of one page. An empty one means "every line is correct"."""

    fixes: tuple[LineText, ...] = ()
    # Printed text the OCR missed, after the named line; "" is before the first.
    missing: tuple[LineText, ...] = ()
    not_text: tuple[str, ...] = ()  # specks and duplicates
    unsure: tuple[str, ...] = ()
    order_doubtful: bool = False


@dataclass(frozen=True, slots=True)
class ProofreadReport:
    """What two readings of a page leave for a person, besides the suggestions."""

    errors: tuple[str, ...] = ()  # one per failed reading: none, one or both
    # Text with no safe place in the page: missed lines, and corrections too far
    # from the OCR line to be offered as a replacement for it.
    unplaced: tuple[LineText, ...] = ()
    order_doubtful: bool = False


__all__ = ["LineText", "PageReading", "ProofreadReport"]
