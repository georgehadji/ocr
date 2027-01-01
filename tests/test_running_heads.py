from __future__ import annotations

import pytest

from omniocr.application.structure.assembler import DocumentAssembler
from omniocr.application.structure.running_heads import (
    detect,
    normalize_candidate,
    page_number,
    without_running_heads,
)
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRLine,
    ParagraphRole,
    RegionType,
    TenantContext,
)
from omniocr.domain.result import Ok

_CONTEXT = TenantContext(organization_id="t", user_id="t", subscription_tier="desktop")


def test_normalize_candidate_converts_digits_and_roman_numerals() -> None:
    assert normalize_candidate("12") == "@"
    assert normalize_candidate("xiv") == "@"
    assert normalize_candidate("page 45") == "page @"
    assert normalize_candidate("book iii") == "book @"
    assert normalize_candidate("normal text") == "normal text"


def test_detect_running_heads_and_page_numbers() -> None:
    # Arrange: Build a document of 4 pages where the first line of each page
    # is a running head or a page number (e.g., changing), and the other lines
    # are unique body text.
    conf = Confidence(100.0)
    bbox = BBox(0, 0, 100, 20)

    p1_lines = (
        OCRLine(id="p1-l1", text="ΙΛΙΑΔΟΣ Α", confidence=conf, bbox=bbox),  # Running head
        OCRLine(id="p1-l2", text="1", confidence=conf, bbox=bbox),  # Page number
        OCRLine(id="p1-l3", text="Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", confidence=conf, bbox=bbox),
    )
    p2_lines = (
        OCRLine(id="p2-l1", text="ΙΛΙΑΔΟΣ Α", confidence=conf, bbox=bbox),  # Running head
        OCRLine(id="p2-l2", text="2", confidence=conf, bbox=bbox),  # Page number
        OCRLine(
            id="p2-l3", text="οὐλομένην, ἣ μυρί’ Ἀχαιοῖς ἄλγε’ ἔθηκεν", confidence=conf, bbox=bbox
        ),
    )
    p3_lines = (
        OCRLine(id="p3-l1", text="ΙΛΙΑΔΟΣ Α", confidence=conf, bbox=bbox),  # Running head
        OCRLine(id="p3-l2", text="3", confidence=conf, bbox=bbox),  # Page number
        OCRLine(
            id="p3-l3", text="πολλὰς δ’ ἰφθίμους ψυχὰς Ἄϊδι προΐαψεν", confidence=conf, bbox=bbox
        ),
    )
    p4_lines = (
        OCRLine(id="p4-l1", text="ΙΛΙΑΔΟΣ Α", confidence=conf, bbox=bbox),  # Running head
        OCRLine(id="p4-l2", text="4", confidence=conf, bbox=bbox),  # Page number
        OCRLine(
            id="p4-l3", text="ἡρώων, αὐτοὺς δὲ ἑλώρια τεῦχε κύνεσσιν", confidence=conf, bbox=bbox
        ),
    )

    doc = DocumentStructure(
        pages=(
            DocumentPage(number=1, width=100, height=100, lines=p1_lines),
            DocumentPage(number=2, width=100, height=100, lines=p2_lines),
            DocumentPage(number=3, width=100, height=100, lines=p3_lines),
            DocumentPage(number=4, width=100, height=100, lines=p4_lines),
        )
    )

    # Act: detect with window=2
    decisions = detect(doc, window=2, top_k=2, bottom_k=0, threshold=0.8)

    # Assert
    # The running heads "ΙΛΙΑΔΟΣ Α" on top-0 should be detected
    assert decisions.get((1, "p1-l1")) == RegionType.RUNNING_HEAD
    assert decisions.get((2, "p2-l1")) == RegionType.RUNNING_HEAD
    assert decisions.get((3, "p3-l1")) == RegionType.RUNNING_HEAD
    assert decisions.get((4, "p4-l1")) == RegionType.RUNNING_HEAD

    # The page numbers (1, 2, 3, 4) on top-1 normalize to @, so they match and are detected
    assert decisions.get((1, "p1-l2")) == RegionType.RUNNING_HEAD
    assert decisions.get((2, "p2-l2")) == RegionType.RUNNING_HEAD
    assert decisions.get((3, "p3-l2")) == RegionType.RUNNING_HEAD
    assert decisions.get((4, "p4-l2")) == RegionType.RUNNING_HEAD

    # Body lines should NOT be marked as running heads
    assert (1, "p1-l3") not in decisions
    assert (2, "p2-l3") not in decisions
    assert (3, "p3-l3") not in decisions
    assert (4, "p4-l3") not in decisions


# Distinct per page: body text that differed only by a number would normalize
# to the same key and, on a three-line page, sit inside the edge slots.
_BODIES = (
    "Κάνοντας στροφὴ πρὸς τὰ δυτικὰ βρισκόμαστε μπροστὰ σὲ μιὰ γωνιά",
    "Στὴν ἄλλη μεριὰ παρατηροῦμε ἕνα σπίτι ὅμοιο μὲ ἐλαιοτριβεῖο",
    "Τώρα ἔχουμε μπροστά μας τὴν Πορτάρα τοῦ κάστρου ποὺ βλέπει",
    "Ἕνας ἀπὸ τοὺς πολλοὺς κι ὁ πύργος μὲ τὴ σειρήνα στὴν κορυφή",
    "Πρὶν κατεβοῦμε στὴν πύλη τοῦ μοναστηριοῦ ρίχνουμε μιὰ ματιά",
    "Τοποθεσία ἐξαίρετη, περίοπτη, ἂν καὶ ὄχι ἡ ὑψηλότερη τοῦ λόφου",
    "Ἐδῶ ἦταν ἡ ἀρχαία δεξαμενὴ τῆς Θεσσαλονίκης κατὰ τὴν παράδοση",
)


def _book(heads_and_folios: list[tuple[str, str]]) -> DocumentStructure:
    """Pages laid out as printed: head on top, body, folio at the bottom."""
    conf = Confidence(100.0)
    bbox = BBox(0, 0, 100, 20)
    pages = []
    for number, (head, folio) in enumerate(heads_and_folios, start=1):
        lines = (
            OCRLine(id=f"p{number}-head", text=head, confidence=conf, bbox=bbox),
            OCRLine(
                id=f"p{number}-body",
                text=_BODIES[number % len(_BODIES)],
                confidence=conf,
                bbox=bbox,
            ),
            OCRLine(id=f"p{number}-folio", text=folio, confidence=conf, bbox=bbox),
        )
        pages.append(DocumentPage(number=number, width=100, height=100, lines=lines))
    return DocumentStructure(pages=tuple(pages))


VERSO = "ΒΑΣΙΛΕΙΟΣ ΔΕΔΟΥΣΗΣ"
RECTO = "ΤΑ ΒΥΖΑΝΤΙΝΑ ΜΝΗΜΕΙΑ ΤΗΣ ΘΕΣΣΑΛΟΝΙΚΗΣ"


def test_alternating_verso_recto_heads_are_detected() -> None:
    """Heads that alternate between facing pages repeat every second page.

    Averaging similarity over p±1 and p±2 scored these about 0.5, so a book
    with a different head on each side of the spread had none detected.
    """
    doc = _book([(VERSO if n % 2 == 0 else RECTO, f"— {n} —") for n in range(6, 12)])

    decisions = detect(doc)

    for page in doc.pages:
        assert decisions.get((page.number, f"p{page.number}-head")) == RegionType.RUNNING_HEAD
        assert decisions.get((page.number, f"p{page.number}-folio")) == RegionType.RUNNING_HEAD
        assert (page.number, f"p{page.number}-body") not in decisions


def test_heads_with_ocr_noise_still_match() -> None:
    """Latin look-alikes and stray accents are how OCR misreads a Greek head."""
    heads = [RECTO, VERSO, "ΤΑ BYZANTINA ΜΝΗΜΕΙΑ ΤΗΣ ΘΕΣΣΑΛΟΝΙΚΗΣ", "ΒΑΣΙΛΕΊΟΣ ΔΕΔΟΥΣΗΣ", RECTO]
    doc = _book([(head, "— 1 —") for head in heads])

    decisions = detect(doc)

    assert decisions.get((3, "p3-head")) == RegionType.RUNNING_HEAD
    assert decisions.get((4, "p4-head")) == RegionType.RUNNING_HEAD


def test_garbled_folio_is_detected_by_its_shape() -> None:
    """A misread folio such as "- ΛΦ -" repeats nothing, but keeps its shape."""
    folios = ["- 40 -", "- Δ1 -", "- ΛΦ -", "－ 7 -", "- 44 -"]
    openings = [
        "Μῆνιν ἄειδε θεὰ",
        "οὐλομένην, ἣ μυρί’",
        "πολλὰς δ’ ἰφθίμους",
        "ἡρώων, αὐτοὺς δὲ",
        "οἰωνοῖσί τε πᾶσι",
    ]
    doc = _book(list(zip(openings, folios)))

    decisions = detect(doc)

    for number in range(1, 6):
        assert decisions.get((number, f"p{number}-folio")) == RegionType.RUNNING_HEAD
        assert (number, f"p{number}-head") not in decisions


def test_a_detection_marks_only_its_own_page() -> None:
    """Engines number lines per page, so ``line-3-kraken`` exists on every page.

    Keyed by line id alone, one page's detected folio marked line 3 of every
    other page as a running head too, hiding body text from the export.
    """
    conf = Confidence(100.0)
    bbox = BBox(0, 0, 100, 20)
    # Every text appears once in the book; only page 2's last line is a folio.
    texts = {
        1: (_BODIES[0], _BODIES[3], _BODIES[6]),
        2: (_BODIES[1], _BODIES[4], "— 2 —"),
        3: (_BODIES[2], _BODIES[5], "Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος οὐλομένην"),
    }
    folio_on_page_two_only = []
    for number, page_texts in texts.items():
        lines = tuple(
            OCRLine(id=f"line-{i}-kraken", text=text, confidence=conf, bbox=bbox)
            for i, text in enumerate(page_texts, start=1)
        )
        folio_on_page_two_only.append(
            DocumentPage(number=number, width=100, height=100, lines=lines)
        )

    decisions = detect(DocumentStructure(pages=tuple(folio_on_page_two_only)))

    assert decisions == {(2, "line-3-kraken"): RegionType.RUNNING_HEAD}


def test_repeated_footnote_citations_are_not_running_heads() -> None:
    """ "22 Όπ.π., σ. 269." and "23 Όπ.π., σ. 271." match once numbers become '@'.

    A footnote starts with its number and reads as running text, so it is not
    a head however often a citation repeats.
    """
    doc = _book([(_BODIES[n], f"{20 + n}  Όπ.π., σ. {260 + n}.") for n in range(5)])

    decisions = detect(doc)

    assert all(not line_id.endswith("-folio") for _, line_id in decisions)


def test_without_running_heads_keeps_only_body() -> None:
    """A page whose paragraphs were all heads must not fall back to its head lines."""
    doc = DocumentAssembler().assemble(
        _book([(VERSO if n % 2 == 0 else RECTO, f"— {n} —") for n in range(6, 10)]), _CONTEXT
    )
    assert isinstance(doc, Ok)

    reading_copy, _ = without_running_heads(doc.value)

    for page in reading_copy.pages:
        assert [line.id for line in page.lines] == [f"p{page.number}-body"]
        assert [para.role for para in page.paragraphs] == [ParagraphRole.BODY]
        assert page.paragraphs[0].text == _BODIES[page.number % len(_BODIES)]


def _scanned_page(number: int, lines: list[tuple[str, str, BBox]]) -> DocumentPage:
    conf = Confidence(100.0)
    return DocumentPage(
        number=number,
        width=2000,
        height=2800,
        lines=tuple(
            OCRLine(id=f"p{number}-{name}", text=text, confidence=conf, bbox=bbox)
            for name, text, bbox in lines
        ),
    )


HEAD_BOX = BBox(800, 150, 460, 25)
FOLIO_BOX = BBox(950, 2577, 150, 28)


_ORDINALS = ("πρῶτος", "δεύτερος", "τρίτος")


def _body(number: int, top: int) -> list[tuple[str, str, BBox]]:
    """Three body lines, each text used on no other page within the window."""
    return [
        (
            f"body{i}",
            f"{_BODIES[number % len(_BODIES)]} {ordinal}",
            BBox(320, top + 50 * i, 1380, 48),
        )
        for i, ordinal in enumerate(_ORDINALS)
    ]


def test_slots_follow_position_not_engine_order() -> None:
    """A scan's gutter shadow ("μμ", tall and narrow) came first in line order.

    Taking slots by list index, it and a stray line pushed the head out of
    the top slots and the folio out of the bottom ones.
    """
    pages = []
    for number in range(1, 5):
        sliver = ("sliver", "μμ", BBox(12, 2273, 20, 285))
        head = ("head", VERSO, HEAD_BOX)
        folio = ("folio", f"—{number}—", FOLIO_BOX)
        pages.append(_scanned_page(number, [sliver, *_body(number, 320), folio, head]))

    decisions = detect(DocumentStructure(pages=tuple(pages)))

    for number in range(1, 5):
        assert decisions.get((number, f"p{number}-head")) == RegionType.RUNNING_HEAD
        assert decisions.get((number, f"p{number}-folio")) == RegionType.RUNNING_HEAD
    assert all(
        not line_id.endswith(("sliver", "body0", "body1", "body2")) for _, line_id in decisions
    )


def test_an_article_title_in_larger_type_is_not_a_head() -> None:
    """The opening page's title repeats the recto head's words, set much larger."""
    title_page = _scanned_page(
        1,
        [
            ("byline", "ΒΑΣ. ΔΕΔΟΥΣΗ", BBox(800, 733, 300, 32)),
            ("title", RECTO, BBox(500, 811, 1000, 93)),
            *_body(1, 1021),
        ],
    )
    pages = [title_page] + [
        _scanned_page(n, [("head", VERSO if n % 2 == 0 else RECTO, HEAD_BOX), *_body(n, 320)])
        for n in range(2, 6)
    ]

    decisions = detect(DocumentStructure(pages=tuple(pages)))

    assert (1, "p1-title") not in decisions
    assert decisions.get((3, "p3-head")) == RegionType.RUNNING_HEAD


def test_heads_are_marked_on_a_multi_column_page() -> None:
    """Columns are left unassembled, but the head above them is still a head."""
    columns = [
        (f"{side}{i}", f"{side} {_BODIES[(i + 4) % len(_BODIES)]}", BBox(x, 400 + 60 * i, 800, 48))
        for side, x in (("left", 100), ("right", 1100))
        for i in range(4)
    ]
    pages = [
        _scanned_page(n, [("head", VERSO, HEAD_BOX), *(columns if n == 2 else _body(n, 320))])
        for n in range(1, 4)
    ]

    res = DocumentAssembler().assemble(DocumentStructure(pages=tuple(pages)), _CONTEXT)

    assert isinstance(res, Ok)
    two_column = res.value.pages[1]
    assert two_column.paragraphs == ()
    marked = {line.id for line in two_column.lines if line.region_type == RegionType.RUNNING_HEAD}
    assert marked == {"p2-head"}


def test_heads_go_from_a_document_no_assembler_marked() -> None:
    """The default export has no paragraphs and no marks, only lines."""
    doc = _book([(VERSO if n % 2 == 0 else RECTO, f"— {n} —") for n in range(6, 10)])

    exported, _ = without_running_heads(doc)

    for page in exported.pages:
        assert [line.id for line in page.lines] == [f"p{page.number}-body"]


def test_a_single_page_loses_its_folio_but_keeps_its_head() -> None:
    """Nothing on one page shows that its first line repeats: it may be a title."""
    exported, _ = without_running_heads(_book([(RECTO, "— 7 —")]))

    assert [line.id for line in exported.pages[0].lines] == ["p1-head", "p1-body"]


def _dropped(pages: list[list[str]], keep: frozenset[tuple[int, str]] = frozenset()) -> list[str]:
    """What an export of these pages, given as lines from top to bottom, leaves out."""
    document = DocumentStructure(
        tuple(
            _scanned_page(
                number,
                [(str(i), text, BBox(300, 200 + 60 * i, 900, 40)) for i, text in enumerate(lines)],
            )
            for number, lines in enumerate(pages, start=1)
        )
    )
    exported, dropped = without_running_heads(document, keep)
    left = [(page.number, line.id) for page in exported.pages for line in page.lines]
    gone = [(entry.page, entry.line.id) for entry in dropped]
    everything = [(page.number, line.id) for page in document.pages for line in page.lines]
    assert sorted(left + gone) == everything, "a line that is not exported must be listed"
    return [entry.line.text for entry in dropped]


def _verses(number: int) -> list[str]:
    return [f"{_BODIES[number % len(_BODIES)]} {ordinal}" for ordinal in _ORDINALS]


def test_a_speaker_name_that_opens_two_pages_stays() -> None:
    assert _dropped([["ΟΙΔΙΠΟΥΣ", *_verses(1)], ["ΟΙΔΙΠΟΥΣ", *_verses(2)], _verses(3)]) == []


def test_a_speaker_name_under_a_head_stays() -> None:
    """The name repeats as often as the head, but an edge has only one head."""
    pages = [[VERSO, "ΟΙΔΙΠΟΥΣ", *_verses(n)] for n in range(4)]

    assert _dropped(pages) == [VERSO] * 4


def test_a_refrain_that_closes_two_pages_stays() -> None:
    refrain = "Κύριε ἐλέησον, Κύριε ἐλέησον"

    assert _dropped([[*_verses(1), refrain], [*_verses(2), refrain], _verses(3)]) == []


def test_numbers_at_the_edge_of_a_table_stay() -> None:
    """Any two bare numbers used to match each other."""
    assert _dropped([[*_verses(n), value] for n, value in enumerate(["12", "7", "35", "7"])]) == []
    assert _dropped([["1", *_verses(n)] for n in range(4)]) == []


def test_a_bare_folio_goes_up_with_the_pages() -> None:
    pages = [[*_verses(n), str(40 + n)] for n in range(4)]
    assert _dropped(pages) == ["40", "41", "42", "43"]
    # A misread folio stays, and does not hide the others.
    pages[1][-1] = "4l"
    assert _dropped(pages) == ["40", "42", "43"]
    assert _dropped(pages[2:]) == [], "two pages prove nothing"


def test_a_folio_that_lost_a_dash_is_one_beside_other_folios() -> None:
    """Page 43 was read as "—48": the dash and the pages around it say what it is."""
    folios = ["—40", "—41", "42—", "—48"]
    assert _dropped([[*_verses(n), folio] for n, folio in enumerate(folios)]) == folios
    values = ["-15", "-7", "-3", "-9"]
    assert _dropped([[*_verses(n), value] for n, value in enumerate(values)]) == []


def test_a_bare_folio_may_change_edge() -> None:
    """A chapter's first page prints its folio at the foot, the others at the top."""
    assert _dropped([["8", *_verses(1)], [*_verses(2), "9"], ["10", *_verses(3)]]) == [
        "8",
        "9",
        "10",
    ]


def test_a_line_on_two_alternate_pages_needs_a_head_on_the_facing_pages() -> None:
    assert _dropped([[VERSO, *_verses(1)], _verses(2), [VERSO, *_verses(3)], _verses(4)]) == []
    facing = [[RECTO if n % 2 else VERSO, *_verses(n)] for n in range(4)]
    assert _dropped(facing) == [VERSO, RECTO, VERSO, RECTO]


def test_a_line_that_a_person_checked_stays() -> None:
    pages = [[VERSO, *_verses(n)] for n in range(4)]

    assert _dropped(pages, frozenset({(2, "p2-0")})) == [VERSO] * 3


def test_a_checked_line_keeps_its_paragraph() -> None:
    document = DocumentAssembler().assemble(
        _book([(VERSO, f"— {n} —") for n in range(1, 5)]), _CONTEXT
    )
    assert isinstance(document, Ok)

    exported, _ = without_running_heads(document.value, frozenset({(1, "p1-head")}))

    assert [p.text for p in exported.pages[0].paragraphs][0] == VERSO
    assert VERSO not in [p.text for p in exported.pages[1].paragraphs]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("12", 12),
        ("[12]", 12),
        ("xiv", 14),
        ("XL.", 40),
        ("iiii", None),
        ("", None),
        ("12 α", None),
    ],
)
def test_page_number(text: str, value: int | None) -> None:
    assert page_number(text) == value
