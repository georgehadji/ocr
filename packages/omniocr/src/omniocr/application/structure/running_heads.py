from __future__ import annotations

import dataclasses
import difflib
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

from omniocr.domain.models import (
    DocumentPage,
    DocumentStructure,
    OCRLine,
    ParagraphRole,
    RegionType,
)

# A folio such as "— 6 —" keeps its dash-wrapped shape even when OCR misreads
# the number ("- ΛΦ -"), and a misread number repeats on no other page.
_FOLIO = re.compile(r"^[-‐–—－]+\s*\S{1,4}\s*[-‐–—－]+$")
# The same with one of its dashes lost in the scan. A table can hold "-15" too.
_HALF_FOLIO = re.compile(r"^[-‐–—－]|[-‐–—－]$")
# Latin capitals OCR substitutes for their Greek look-alikes, after lowercasing.
_LATIN_TO_GREEK = str.maketrans("abehikmnoptxyz", "αβεηικμνορτχυζ")
_GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
# A footnote opens with its number and reads as running (lower-case) text, so
# a citation it repeats ("22 Όπ.π., σ. 269.") is not a head. shortcut: a head
# in lower case after a folio number ("12 Ιλιάδος") is missed; use layout
# position instead if books like that turn up.
_FOOTNOTE = re.compile(r"^\d{1,3}\s+\S")
_ROMAN = re.compile(r"m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
# Two pages can share a line by chance (a speaker's name, a refrain); a head goes on.
_MIN_PAGES = 3

LineKey = tuple[int, str]  # page number, line id


def normalize_candidate(text: str) -> str:
    """Normalize text by lowercasing and replacing numbers and Roman numerals with '@'.

    This allows variable page numbers (arabic and roman) to match across pages.
    Accents are dropped and, on a line with Greek in it, Latin look-alikes are
    read as Greek, so an OCR misreading of a head still matches the head. This
    key is only compared, never shown: the recognized text is untouched.
    """
    t = "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn"
    ).strip()
    if _GREEK.search(t):
        t = t.translate(_LATIN_TO_GREEK)
    # Replace arabic digit runs with '@'
    t = re.sub(r"\b\d+\b", "@", t)
    # Replace standalone Roman numerals with '@'
    t = re.sub(r"\b[ivxlcdm]+\b", "@", t)
    return t


def check_similarity(s1: str, s2: str) -> float:
    """Compute SequenceMatcher ratio with a quick length-tolerance filter."""
    if abs(len(s1) - len(s2)) > 4:
        return 0.0
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def _edge_candidates(page: DocumentPage) -> list[OCRLine]:
    """Text lines in top-to-bottom position, without scan-edge slivers.

    Engines do not list lines in page order (a scan's gutter shadow, read as
    a tall, narrow "line" such as ``μμ``, can come first), so slots are taken
    by position. A sliver is more than twice as tall as it is wide; a
    one-digit folio is not.
    """
    lines = [line for line in page.lines if line.text.strip() and line.bbox.h <= 2 * line.bbox.w]
    return sorted(lines, key=lambda line: line.bbox.y)


def _same_size(a: OCRLine, b: OCRLine) -> bool:
    low, high = sorted((a.bbox.h, b.bbox.h))
    return high <= 1.5 * max(low, 1)


@dataclasses.dataclass(frozen=True, slots=True)
class DroppedLine:
    """A line left out of an export, for the person who checks the result."""

    page: int
    line: OCRLine


@dataclasses.dataclass(frozen=True, slots=True)
class _Edge:
    """The lines at the top or the bottom of one page that can be a folio or a head."""

    folio: OCRLine | None  # the outermost line with the shape of a folio
    numbers: tuple[tuple[OCRLine, int], ...]
    head: OCRLine | None  # the outermost text: what follows it belongs to the page
    key: str


def page_number(text: str) -> int | None:
    """The value of a line that holds one arabic or Roman number and nothing else."""
    number = text.strip(" .,·()[]-‐–—－").lower()
    if re.fullmatch(r"[0-9]{1,4}", number):
        return int(number)
    if not number or not _ROMAN.fullmatch(number):
        return None
    values = [_ROMAN_VALUES[c] for c in number]
    return sum(-v if v < after else v for v, after in zip(values, [*values[1:], 0]))


def _edge(outermost_first: Sequence[OCRLine]) -> _Edge:
    folio = head = None
    numbers: list[tuple[OCRLine, int]] = []
    for line in outermost_first:
        text = line.text.strip()
        if _FOLIO.match(text):
            folio = folio or line
        elif (value := page_number(text)) is not None:
            numbers.append((line, value))
        elif head is None and any(c.isalpha() for c in text):
            head = line
    return _Edge(folio, tuple(numbers), head, normalize_candidate(head.text) if head else "")


def _folio(edge: _Edge, page: int, offsets: Mapping[int, int]) -> OCRLine | None:
    """The edge's folio: known by its shape, or a number that goes up with the pages.

    ``offsets`` counts the nearby pages by the difference between a number at their
    edges and their own place in the document, which is the same for every folio. A
    table's numbers or a repeated "1" do not go up by one with each page. Where such
    folios are known, a number with one dash is a folio even if it was misread.
    """
    if edge.folio is not None:
        return edge.folio
    numbered = max(offsets.values(), default=0) >= _MIN_PAGES
    for line, value in edge.numbers:
        if offsets.get(value - page, 0) >= _MIN_PAGES or (
            numbered and _HALF_FOLIO.search(line.text.strip())
        ):
            return line
    return None


def _repeated_heads(edges: Sequence[_Edge], window: int, threshold: float) -> set[int]:
    """The pages whose outermost text is a head, from the same edge of every page.

    A head comes back within ``window`` pages, because books often alternate heads
    between facing pages (author on the verso, title on the recto). It does so on
    three pages, or on two when the pages between and beside them alternate too.
    """

    def same(p: int, q: int) -> bool:
        a, b = edges[p], edges[q]
        # A head repeats in the same type size; an article title that shares its
        # words is set much larger.
        return (
            a.head is not None
            and b.head is not None
            and _same_size(a.head, b.head)
            and check_similarity(a.key, b.key) >= threshold
        )

    run = list(range(len(edges)))  # the first page of the run that each page is in
    alternating: set[int] = set()  # p, where p and p + 2 match and p + 1 differs
    for q in range(len(edges)):
        for p in range(max(0, q - window), q):
            if same(p, q):
                run = [run[p] if first == run[q] else first for first in run]
                if q == p + 2 and not same(p, p + 1):
                    alternating.add(p)
    heads = {p for p in range(len(edges)) if run.count(run[p]) >= _MIN_PAGES}
    for p in alternating:
        if p + 1 in alternating or p - 1 in alternating:
            heads |= {p, p + 2}
    return heads


def detect(
    document: DocumentStructure,
    *,
    top_k: int = 2,
    bottom_k: int = 2,
    window: int = 2,
    threshold: float = 0.9,
) -> Mapping[LineKey, RegionType]:
    """Identify the running heads and folios at the top and bottom of the pages.

    Keys are ``(page number, line id)``: engines number lines per page, so a
    line id alone (``line-3-kraken``) names a line on every page.

    Each edge of a page gives at most one head (``_repeated_heads``) and one folio
    (``_folio``), so a speaker's name under a head stays. Folios are also
    recognized by shape alone, so a single page can lose its folio but never its
    head, which nothing there shows to repeat.
    """
    tops: list[_Edge] = []
    bottoms: list[_Edge] = []
    for page in document.pages:
        lines = _edge_candidates(page)
        tops.append(_edge(lines[:top_k]))
        bottoms.append(_edge(lines[::-1][:bottom_k]))
    offsets = [
        {value - page.number for edge in both for _, value in edge.numbers}
        for page, *both in zip(document.pages, tops, bottoms, strict=True)
    ]

    results: dict[LineKey, RegionType] = {}
    for edges in (tops, bottoms):
        heads = _repeated_heads(edges, window, threshold)
        for p, (page, edge) in enumerate(zip(document.pages, edges, strict=True)):
            near = offsets[max(0, p - 2 * window) : p + 2 * window + 1]
            found = [_folio(edge, page.number, Counter(o for each in near for o in each))]
            if p in heads and edge.head is not None and not _is_footnote(edge.head.text):
                found.append(edge.head)
            for line in found:
                if line is not None:
                    results[(page.number, line.id)] = RegionType.RUNNING_HEAD
    return results


def _is_footnote(text: str) -> bool:
    return bool(_FOOTNOTE.match(text.strip())) and any(c.islower() for c in text)


def without_running_heads(
    document: DocumentStructure, keep: AbstractSet[LineKey] = frozenset()
) -> tuple[DocumentStructure, tuple[DroppedLine, ...]]:
    """The document as it is exported, and the running heads and folios it left out.

    They belong to the printed page, not to the text. Call it last, on the
    document about to be exported: recognition and review keep every line. It
    finds the heads itself, so it does not need an assembled document. The heads
    go from ``lines`` too, so no exporter falls back to them on a page left with
    no paragraphs. A line in ``keep``, one that a person accepted or changed, is
    never left out. Nothing proves that a repeated line is a head, so the caller
    must show the dropped lines.
    """
    found = detect(document)
    dropped = tuple(
        DroppedLine(page.number, line)
        for page in document.pages
        for line in page.lines
        if (line.region_type == RegionType.RUNNING_HEAD or (page.number, line.id) in found)
        and (page.number, line.id) not in keep
    )
    gone = {(entry.page, entry.line.id) for entry in dropped}
    pages = tuple(
        dataclasses.replace(
            page,
            lines=tuple(line for line in page.lines if (page.number, line.id) not in gone),
            # The assembler gives each head a paragraph of its own.
            paragraphs=tuple(
                para
                for para in page.paragraphs
                if para.role not in (ParagraphRole.RUNNING_HEAD, ParagraphRole.PAGE_NUMBER)
                or any((page.number, line.id) in keep for line in para.lines)
            ),
        )
        for page in document.pages
    )
    return dataclasses.replace(document, pages=pages), dropped
