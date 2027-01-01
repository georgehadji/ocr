"""Review helpers and data models for the human-correction UI.

Per BUILD_PLAN §4.15 and ARCHITECTURE.md §3.8: the review UI displays
image lines alongside recognized text, highlights low-confidence regions,
shows disagreements between engines, and lets the scholar accept or reject
suggestions. All editor operations emit ``Suggestion`` objects — the
source text is never mutated in place.

v2 addition: review actions (accept/edit) also emit ``Correction`` objects
as the durable ground-truth record for training.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Callable, Container, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Tuple

from omniocr.application.arbitration import VLM_READING
from omniocr.application.proofreading import PROOFREAD_AGREED, PROOFREAD_REASONS
from omniocr.domain.corrections import Correction
from omniocr.domain.errors import IngestError, TrainingError
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRBlock,
    PageFailure,
    Script,
    Suggestion,
    SuggestionKind,
    WarningKind,
    apply_suggestions,
)
from omniocr.domain.proofreading import ProofreadReport
from omniocr.domain.result import Result
from omniocr.infrastructure.ingest import ImagePage, image_page, is_pdf, page_dpi
from omniocr.ports.interfaces import ICorrectionStore

# Suggestions from a vision model. Each is accepted by a person who looks at the
# image: accepted in bulk, an unread guess would become "ground truth".
VISION_REASONS: Final = PROOFREAD_REASONS | {VLM_READING}


@dataclass(frozen=True, slots=True)
class ReviewLine:
    """A single line displayed in the review pane with its metadata."""

    line_id: str
    text: str
    confidence: float
    bbox: BBox
    script: str
    region_type: str
    reading_order: int
    suggestions: Tuple[Suggestion, ...] = field(default_factory=tuple)
    is_low_confidence: bool = False
    # Per-engine blocks, carried through so the UI can show engine disagreement
    # (ARCHITECTURE.md §3.8). Empty when a single engine produced the line.
    blocks: Tuple[OCRBlock, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ReviewPage:
    """A page with its recognized lines, suggestions, and failures for review."""

    number: int
    width: int
    height: int
    source: DocumentPage  # as the pipeline gave it; an export is built from it
    lines: Tuple[ReviewLine, ...] = field(default_factory=tuple)
    failures: Tuple[PageFailure, ...] = field(default_factory=tuple)
    unverified_text: str = ""
    proofread: ProofreadReport | None = None


@dataclass(frozen=True, slots=True)
class ReviewDocument:
    """Full document assembled for the review UI."""

    pages: Tuple[ReviewPage, ...] = field(default_factory=tuple)


_LOW_CONFIDENCE_THRESHOLD = 50.0


def _is_low_confidence(confidence: Confidence) -> bool:
    return confidence.value < _LOW_CONFIDENCE_THRESHOLD


def build_review_page(
    page: DocumentPage,
    line_suggestions: Mapping[str, Sequence[Suggestion]] | None = None,
) -> ReviewPage:
    """Assemble a ``ReviewPage`` from pipeline output.

    ``line_suggestions`` maps line ids to the suggestions that apply to that
    line so the UI can group suggestions by line rather than displaying a
    flat list.
    """
    mapped = line_suggestions or {}
    review_lines = tuple(
        ReviewLine(
            line_id=line.id,
            text=line.text,
            confidence=line.confidence.value,
            bbox=line.bbox,
            script=line.script.value,
            region_type=line.region_type.value,
            reading_order=line.reading_order,
            suggestions=tuple(mapped.get(line.id, ())),
            is_low_confidence=_is_low_confidence(line.confidence),
            blocks=line.blocks,
        )
        for line in page.lines
    )
    return ReviewPage(
        number=page.number,
        width=page.width,
        height=page.height,
        source=page,
        lines=review_lines,
        failures=page.failures,
        unverified_text=page.unverified_text,
        proofread=page.proofread,
    )


def build_review_document(document: DocumentStructure) -> ReviewDocument:
    """Assemble a ``ReviewDocument`` from pipeline output."""
    suggestions_by_line: dict[str, list[Suggestion]] = {}
    for page in document.pages:
        for suggestion in page.suggestions:
            suggestions_by_line.setdefault(suggestion.line_id, []).append(suggestion)

    return ReviewDocument(
        pages=tuple(build_review_page(page, suggestions_by_line) for page in document.pages)
    )


def reviewed_document(
    review: ReviewDocument, final_text: Callable[[ReviewLine], str]
) -> DocumentStructure:
    """The reviewed pages as a document to export, with ``final_text`` for each line.

    All else the pipeline recorded is kept, such as the note on a failed page. A
    line with other text loses its engine, which did not read that text, and
    paragraphs go because they hold the text from before the review.
    """

    def reviewed_page(page: ReviewPage) -> DocumentPage:
        texts = {line.line_id: final_text(line) for line in page.lines}
        return replace(
            page.source,
            lines=tuple(
                line
                if texts[line.id] == line.text
                else replace(line, text=texts[line.id], blocks=(), provenance=None)
                for line in page.source.lines
            ),
            paragraphs=(),
        )

    return DocumentStructure(pages=tuple(reviewed_page(page) for page in review.pages))


def unplaced_by_line(page: ReviewPage) -> list[tuple[int, str]]:
    """The words read outside every line, by the number of the line each is nearest to.

    Lines count from 1, as the page picture numbers them; 0 on a page without lines.
    """

    def distance(word: BBox, line: BBox) -> int:
        across = max(line.x - word.right, word.x - line.right, 0)
        down = max(line.y - word.bottom, word.y - line.bottom, 0)
        return across**2 + down**2

    words: dict[int, list[str]] = {}
    for warning in page.source.warnings:
        if warning.kind is WarningKind.UNPLACED_TEXT and warning.bbox is not None:
            box = warning.bbox
            nearest = min(
                enumerate(page.lines, start=1),
                key=lambda item: distance(box, item[1].bbox),
                default=(0, None),
            )[0]
            words.setdefault(nearest, []).append(warning.text)
    return [(number, " ".join(texts)) for number, texts in sorted(words.items())]


def group_suggestions_by_reason(
    document: ReviewDocument,
) -> dict[str, int]:
    """Count suggestions grouped by reason across the full document."""
    counts: dict[str, int] = {}
    for page in document.pages:
        for line in page.lines:
            for suggestion in line.suggestions:
                reason = suggestion.reason
                counts[reason] = counts.get(reason, 0) + 1
    return counts


def agreed_changes(page: ReviewPage, reviewed: Container[str]) -> list[tuple[ReviewLine, str]]:
    """The corrections both readings make on ``page``, without the ``reviewed`` lines.

    An agreed correction replaces the whole line, so it would erase what the
    reviewer already typed or accepted there.
    """
    return [
        (line, suggestion.suggestion_text)
        for line in page.lines
        if line.line_id not in reviewed
        for suggestion in line.suggestions
        if suggestion.reason == PROOFREAD_AGREED and suggestion.reversible
    ]


def bulk_changes(page: ReviewPage, reviewed: Container[str]) -> list[tuple[ReviewLine, str]]:
    """What "Accept all reversible" changes on ``page``, without the ``reviewed`` lines.

    Only words with one proposal. A choice between proposals, a replacement of
    the whole line and a vision model's reading are left for a person.
    """
    changes: list[tuple[ReviewLine, str]] = []
    for line in page.lines:
        if line.line_id in reviewed:
            continue
        spans = [
            s
            for s in line.suggestions
            if s.kind is SuggestionKind.REPLACE and s.reason not in VISION_REASONS
        ]
        proposals: dict[tuple[int | None, int | None], set[str]] = {}
        for s in spans:
            proposals.setdefault((s.start, s.end), set()).add(s.suggestion_text)
        text = apply_suggestions(
            line.text, [s for s in spans if len(proposals[s.start, s.end]) == 1]
        )
        if text != line.text:
            changes.append((line, text))
    return changes


def pages_without_answers(document: ReviewDocument) -> list[int]:
    """Pages that should have been proofread but lack a stored reading."""
    return [page.number for page in document.pages if page.proofread and page.proofread.errors]


def review_line_to_correction(
    review_line: ReviewLine,
    page_number: int,
    corrected_text: str,
    corrected_by: str,
    accepted: bool = True,
    *,
    document_id: str,
) -> Correction:
    """Create a ``Correction`` from a review line and user's final text.

    This is the function that review UI controllers call when a user accepts
    or edits a line. It converts the review action into a durable
    ``Correction`` value object that feeds the training pipeline.

    Args:
        review_line: The line as displayed in the review UI.
        page_number: The page this line belongs to.
        corrected_text: The text after human review (may equal original).
        corrected_by: Identifier for the reviewer.
        accepted: Whether the correction is accepted for training.
        document_id: The book the line is in (``models.document_id``).

    Returns:
        A ``Correction`` ready for persistence via ``ICorrectionStore``.
    """
    script = Script(review_line.script) if review_line.script else Script.UNKNOWN
    return Correction(
        line_id=review_line.line_id,
        page_number=page_number,
        original_text=review_line.text,
        corrected_text=corrected_text,
        corrected_by=corrected_by,
        corrected_at=datetime.now(timezone.utc).isoformat(),
        bbox=review_line.bbox,
        script=script,
        accepted=accepted,
        document_id=document_id,
    )


def persist_reviewed_lines(
    store: ICorrectionStore,
    document: ReviewDocument,
    reviewed_text: Mapping[str, str],
    corrected_by: str,
    *,
    document_id: str,
) -> Result[int, TrainingError]:
    """Append the human-reviewed lines to the corrections store.

    This is the link that gives the training pipeline anything to train on.
    ``review_line_to_correction`` and ``SqliteCorrectionStore`` both existed;
    nothing called them together, so accepted corrections lived only in
    Streamlit session state and a JSON session file and never reached the
    store that ``TrainingOrchestrator.all_accepted()`` reads.

    Args:
        store: Append-only corrections repository.
        document: The reviewed document, used to resolve each line's page
            number, bbox and script from its id.
        reviewed_text: line_id → final human text. Lines absent from this map
            were not touched by the reviewer and are not persisted — an
            untouched OCR line is not ground truth (CLAUDE.md rule 1).
        corrected_by: Reviewer identifier.
        document_id: The book the lines are in (``models.document_id``). Training
            leaves out a correction without one.

    Returns:
        The number of corrections appended, or the store error. The batch is
        one transaction: on an error nothing was saved, so retrying does not
        duplicate the rows a half-finished first attempt wrote.

    Note:
        The store is append-only by design, so calling this twice after a
        success appends a second generation of rows rather than updating the
        first. That is the intended audit trail: a revised transcription is a
        new ``Correction`` with a later timestamp, and training takes the
        newest one of each line (``latest_revisions``).
    """
    corrections = [
        review_line_to_correction(
            review_line=line,
            page_number=page.number,
            corrected_text=reviewed_text[line.line_id],
            corrected_by=corrected_by,
            document_id=document_id,
        )
        for page in document.pages
        for line in page.lines
        if line.line_id in reviewed_text
    ]
    return store.append_many(corrections)


def confidence_style(confidence: float) -> tuple[str, str]:
    """The (badge, bar colour) a line is drawn with at ``confidence``."""
    if confidence < 40:
        return "🔴", "#ff4444"
    if confidence < 60:
        return "🟡", "#ffaa00"
    if confidence < 80:
        return "🟢", "#44aa44"
    return "✅", "#228822"


def changed_words_html(current: str, proposed: str) -> str:
    """``proposed`` with every word it changes marked beside the word it replaces.

    A wrong accent is easy to miss in a whole line. Escaped here, as in
    ``line_view_html``.
    """
    before, after = (re.findall(r"\s+|\S+", text) for text in (current, proposed))
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        old, new = (html.escape("".join(words)) for words in (before[i1:i2], after[j1:j2]))
        if tag == "equal":
            parts.append(new)
            continue
        if old:
            parts.append(f"<del style='background:#ff444422;margin-right:3px'>{old}</del>")
        if new:
            parts.append(f"<ins style='background:#22882233'>{new}</ins>")
    return "".join(parts)


def scaled_box(
    page: ReviewPage, box: BBox, image_width: int, padding: int = 0
) -> tuple[int, int, int, int]:
    """``box`` as left, top, right, bottom in a page image ``image_width`` pixels wide.

    Boxes are in the pipeline's pixel space (PDFs are read at 300 dpi); the
    image in the review pane is smaller.
    """
    scale = image_width / page.width if page.width else 1.0
    edges = (
        max(box.x - padding, 0),
        max(box.y - padding, 0),
        min(box.right + padding, page.width),
        min(box.bottom + padding, page.height),
    )
    left, top, right, bottom = (round(edge * scale) for edge in edges)
    return left, top, right, bottom


def line_view_html(display: str, confidence: float, changed: bool) -> str:
    """The read-only line block. The OCR text is escaped here, once.

    The block is rendered with ``unsafe_allow_html``, so text such as
    ``καὶ <τὸν> λόγον`` would otherwise be parsed as a tag and vanish from the
    page the scholar is checking against the image.
    """
    badge, bar = confidence_style(confidence)
    text = html.escape(display)
    if changed:
        text = (
            "<span style='background:#22882222;text-decoration:underline;"
            f"text-decoration-color:#228822'>{text}</span>"
        )
    return (
        f'<div style="border-left:4px solid {bar};padding:4px 8px 0;margin:2px 0;'
        f'background:linear-gradient(90deg,{bar}08,transparent)">'
        f'<span style="color:{bar};font-weight:bold">{badge} {confidence:.0f}%</span> {text}</div>'
    )


@dataclass(frozen=True, slots=True)
class UndoEntry:
    """One reversible write: ``previous`` is None when the key was absent."""

    store: str
    key: str
    previous: str | None


class UndoLog:
    """Undo for the review stores, in the order the writes happened.

    Undoing by "last key in the dict" is wrong once a key is written twice:
    the dict keeps the key's first position, so the true last action is not
    the last key, and removing it throws away the earlier value as well.
    """

    def __init__(self) -> None:
        self._entries: list[UndoEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def set(
        self,
        stores: Mapping[str, MutableMapping[str, str]],
        store: str,
        key: str,
        value: str | None,
    ) -> None:
        """Write ``value`` to ``stores[store][key]`` (None removes it) and log it."""
        target = stores[store]
        previous = target.get(key)
        if value == previous:
            return
        self._entries.append(UndoEntry(store, key, previous))
        if value is None:
            del target[key]
        else:
            target[key] = value

    def undo(self, stores: Mapping[str, MutableMapping[str, str]]) -> UndoEntry | None:
        """Reverse the most recent write and return it; None when there is none."""
        if not self._entries:
            return None
        entry = self._entries.pop()
        if entry.previous is None:
            stores[entry.store].pop(entry.key, None)
        else:
            stores[entry.store][entry.key] = entry.previous
        return entry

    def clear(self) -> None:
        self._entries.clear()


class ReviewPhase(StrEnum):
    """Where a review session is, derived from what the session holds."""

    EMPTY = "empty"  # nothing uploaded
    OCR_RUNNING = "ocr_running"  # an upload with no document and no error yet
    OCR_FAILED = "ocr_failed"  # recognition raised; the reviewer can retry
    REVIEWING = "reviewing"  # a document is loaded


REVIEW_TRANSITIONS: Final[Mapping[ReviewPhase, frozenset[ReviewPhase]]] = MappingProxyType(
    {
        ReviewPhase.EMPTY: frozenset({ReviewPhase.OCR_RUNNING}),
        ReviewPhase.OCR_RUNNING: frozenset({ReviewPhase.REVIEWING, ReviewPhase.OCR_FAILED}),
        ReviewPhase.OCR_FAILED: frozenset({ReviewPhase.OCR_RUNNING, ReviewPhase.EMPTY}),
        ReviewPhase.REVIEWING: frozenset({ReviewPhase.EMPTY}),
    }
)


def review_phase(
    *,
    document_loaded: bool,
    upload_present: bool,
    ocr_error: str | None,
    failed_upload: str | None = None,
    upload_id: str | None = None,
) -> ReviewPhase:
    """The phase a session is in. A stale error is no failure.

    An error is stale when the upload is gone, or when ``failed_upload`` (the
    upload that raised it) is not the current ``upload_id``: a file dropped
    over a failed one replaces it with no empty rerun in between.
    """
    if document_loaded:
        return ReviewPhase.REVIEWING
    if not upload_present:
        return ReviewPhase.EMPTY
    stale = failed_upload is not None and failed_upload != upload_id
    return ReviewPhase.OCR_FAILED if ocr_error and not stale else ReviewPhase.OCR_RUNNING


@dataclass(frozen=True, slots=True)
class LineAnchor:
    """What a reviewed line looked like when it was saved.

    A line id is a position, and it shifts when line cutting changes. The OCR
    text and the box say which line the reviewer meant.
    """

    page: int
    text: str
    bbox: BBox
    repeated: bool  # the page had this OCR text on more than one line
    # The page the box was measured on; None in files from before it was saved. A photo
    # that is now turned upright has other boxes, so an old one says nothing about it.
    page_size: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class SavedLine:
    """Everything saved for one line. ``anchor`` is None in files from before anchors."""

    line_id: str
    accepted: str | None = None
    edited: str | None = None
    committed: str | None = None
    anchor: LineAnchor | None = None

    @property
    def text(self) -> str | None:
        """The reviewer's text; None when only an earlier commit is on record."""
        return self.accepted if self.accepted is not None else self.edited

    @property
    def page(self) -> int | None:
        """The page it was saved on, from the id in older files."""
        if self.anchor is not None:
            return self.anchor.page
        scoped = re.match(r"p(\d+)-", self.line_id)
        return int(scoped[1]) if scoped else None


@dataclass(frozen=True, slots=True)
class SessionData:
    """What a saved session file holds. Every field has a safe default."""

    ground_truth_lines: dict[str, str] = field(default_factory=dict)
    edited_lines: dict[str, str] = field(default_factory=dict)
    committed_lines: dict[str, str] = field(default_factory=dict)
    current_page: int = 0
    anchors: dict[str, LineAnchor] = field(default_factory=dict)
    # Saved work that fits no line of the document. Shown, never applied.
    unmatched: Tuple[SavedLine, ...] = ()


def _text_map(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}


def _read_anchor(value: object) -> LineAnchor | None:
    """The anchor, or None: without one a line is unmatched, never misplaced."""
    if not isinstance(value, dict):
        return None
    page, text, box = value.get("page"), value.get("text"), value.get("box")
    if not isinstance(page, int) or not isinstance(text, str) or not isinstance(box, list):
        return None
    if len(box) != 4 or not all(isinstance(edge, int) for edge in box):
        return None
    repeated = value.get("repeated") is not False
    size: tuple[int, int] | None = None
    match value.get("page_size"):
        case [int(width), int(height)]:
            size = (width, height)
    try:
        return LineAnchor(page, text, BBox(*box), repeated, size)
    except ValueError:
        return None


def _anchor_record(anchor: LineAnchor) -> dict[str, object]:
    box = anchor.bbox
    return {
        "page": anchor.page,
        "text": anchor.text,
        "box": [box.x, box.y, box.w, box.h],
        "repeated": anchor.repeated,
        "page_size": list(anchor.page_size) if anchor.page_size is not None else None,
    }


def _read_saved_line(value: object) -> SavedLine | None:
    if not isinstance(value, dict) or not isinstance(value.get("line_id"), str):
        return None
    texts = _text_map(value)
    return SavedLine(
        line_id=texts["line_id"],
        accepted=texts.get("accepted"),
        edited=texts.get("edited"),
        committed=texts.get("committed"),
        anchor=_read_anchor(value.get("anchor")),
    )


def _saved_line_record(line: SavedLine) -> dict[str, object]:
    return {
        "line_id": line.line_id,
        "accepted": line.accepted,
        "edited": line.edited,
        "committed": line.committed,
        "anchor": _anchor_record(line.anchor) if line.anchor is not None else None,
    }


def session_record(session: SessionData) -> dict[str, object]:
    """``session`` as the JSON object ``read_session`` reads back. Keys are only ever added."""
    return {
        "version": 2,
        "current_page": session.current_page,
        "ground_truth_lines": session.ground_truth_lines,
        "edited_lines": session.edited_lines,
        "committed_lines": session.committed_lines,
        "lines": {line_id: _anchor_record(a) for line_id, a in session.anchors.items()},
        "unmatched": [_saved_line_record(line) for line in session.unmatched],
    }


def line_anchors(document: ReviewDocument, line_ids: Container[str]) -> dict[str, LineAnchor]:
    """The anchor of each line of ``document`` in ``line_ids``."""
    anchors: dict[str, LineAnchor] = {}
    for page in document.pages:
        count = Counter(line.text for line in page.lines)
        for line in page.lines:
            if line.line_id in line_ids:
                anchors[line.line_id] = LineAnchor(
                    page.number,
                    line.text,
                    line.bbox,
                    repeated=count[line.text] > 1,
                    page_size=(page.width, page.height),
                )
    return anchors


def _same_place(first: BBox, second: BBox) -> bool:
    """Whether two boxes share a column and over half the height of the flatter one.

    Stacked lines graze each other over accents and descenders, so touching is
    not enough.
    """
    wide = min(first.right, second.right) - max(first.x, second.x)
    high = min(first.bottom, second.bottom) - max(first.y, second.y)
    return wide > 0 and high > 0.5 * min(first.h, second.h)


def _find_line(saved: SavedLine, page: ReviewPage | None) -> ReviewLine | None:
    """The one line of ``page`` that ``saved`` belongs to, or None when that is not certain."""
    anchor = saved.anchor
    if anchor is None or page is None:
        return None
    found = [line for line in page.lines if line.text == anchor.text]
    if anchor.repeated or len(found) > 1:
        # The text does not tell these lines apart; only the place on the page does,
        # and only when it was measured on the same picture of the page.
        if anchor.page_size != (page.width, page.height):
            return None
        found = [line for line in found if _same_place(line.bbox, anchor.bbox)]
    if len(found) > 1:
        found = [line for line in found if line.line_id == saved.line_id]
    return found[0] if found else None


def match_session(saved: SessionData, document: ReviewDocument) -> SessionData:
    """``saved`` with each entry on the line it was made for, whatever its id is now.

    An entry whose line cannot be found for certain goes to ``unmatched``, for
    the reviewer to place. Entries unmatched before are tried again: a page that
    failed once may be read this time.
    """
    entries = [
        SavedLine(
            line_id,
            accepted=saved.ground_truth_lines.get(line_id),
            edited=saved.edited_lines.get(line_id),
            committed=saved.committed_lines.get(line_id),
            anchor=saved.anchors.get(line_id),
        )
        for line_id in {**saved.ground_truth_lines, **saved.edited_lines, **saved.committed_lines}
    ]
    pages = {page.number: page for page in document.pages}
    placed: dict[str, SavedLine] = {}
    unmatched: list[SavedLine] = []
    for entry in (*entries, *saved.unmatched):
        line = _find_line(entry, pages.get(entry.page or 0))
        if line is None or line.line_id in placed:
            unmatched.append(entry)
        else:
            placed[line.line_id] = entry
    return SessionData(
        ground_truth_lines={k: e.accepted for k, e in placed.items() if e.accepted is not None},
        edited_lines={k: e.edited for k, e in placed.items() if e.edited is not None},
        committed_lines={k: e.committed for k, e in placed.items() if e.committed is not None},
        # A restored page may no longer exist.
        current_page=min(saved.current_page, max(len(document.pages) - 1, 0)),
        anchors=line_anchors(document, placed),
        unmatched=tuple(unmatched),
    )


def read_session(session: Mapping[str, object]) -> SessionData:
    """Read a session file's contents, tolerating a missing or malformed key.

    Older files lack ``committed_lines``, ``lines`` and ``unmatched``; a
    hand-edited one may lack any key.
    """
    anchors = session.get("lines")
    unmatched = session.get("unmatched")
    page = session.get("current_page")
    return SessionData(
        ground_truth_lines=_text_map(session.get("ground_truth_lines")),
        edited_lines=_text_map(session.get("edited_lines")),
        committed_lines=_text_map(session.get("committed_lines")),
        current_page=page
        if isinstance(page, int) and not isinstance(page, bool) and page >= 0
        else 0,
        anchors={
            line_id: anchor
            for line_id, value in (anchors.items() if isinstance(anchors, dict) else ())
            if (anchor := _read_anchor(value)) is not None
        },
        unmatched=tuple(
            line
            for value in (unmatched if isinstance(unmatched, list) else ())
            if (line := _read_saved_line(value)) is not None
        ),
    )


def pending_commit(reviewed: Mapping[str, str], committed: Mapping[str, str]) -> dict[str, str]:
    """The reviewed lines not yet committed with this exact text.

    The store is append-only, so committing a line again would add a duplicate
    training row. A line whose text changed since it was committed is pending:
    that is a revision and belongs in the audit trail.
    """
    return {line_id: text for line_id, text in reviewed.items() if committed.get(line_id) != text}


def page_image(document: bytes, number: int, dpi: int = 150) -> bytes:
    """The image of page ``number`` for the review pane; ``b""`` when there is none.

    A PDF page is rendered with PyMuPDF. Anything else is an image, read with
    the frame handling the pipeline uses, so a multi-page TIFF has the same
    pages here. There is none when the document or the page cannot be read, or
    PyMuPDF is missing for a PDF; the pane then shows its "no page image" notice.
    """
    if is_pdf(document):
        try:
            import fitz

            with fitz.open(stream=document, filetype="pdf") as pdf:
                page = pdf[number - 1]
                image: bytes = page.get_pixmap(dpi=page_dpi(page, dpi)).tobytes("png")
                return image
        except Exception:
            return b""
    try:
        frame = image_page(document, number)
    except IngestError:
        return b""
    return frame.content if isinstance(frame, ImagePage) else b""


__all__ = [
    "LineAnchor",
    "REVIEW_TRANSITIONS",
    "ReviewDocument",
    "ReviewLine",
    "ReviewPage",
    "ReviewPhase",
    "SavedLine",
    "SessionData",
    "UndoEntry",
    "UndoLog",
    "VISION_REASONS",
    "agreed_changes",
    "build_review_document",
    "build_review_page",
    "bulk_changes",
    "changed_words_html",
    "confidence_style",
    "group_suggestions_by_reason",
    "line_anchors",
    "line_view_html",
    "match_session",
    "page_image",
    "pages_without_answers",
    "pending_commit",
    "persist_reviewed_lines",
    "read_session",
    "review_line_to_correction",
    "review_phase",
    "scaled_box",
    "session_record",
]
