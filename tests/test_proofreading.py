"""Two readings of a page compared line by line: every row of the decision table."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from omniocr.application.proofreading import (
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
    PROOFREAD_DIVERGENT,
    PROOFREAD_NOT_TEXT,
    Proofreader,
    compare_readings,
    style_key,
)
from omniocr.domain.errors import EngineError
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    OCRLine,
    SuggestionKind,
    TenantContext,
)
from omniocr.domain.proofreading import LineText, PageReading
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.ingest import ImagePage
from omniocr.ports.interfaces import RawPage

CONTEXT = TenantContext("org", "user", "desktop")
OCR = "μὴν ἀντισχύξη τὴ Θεσσαλονίκη"
FIX = "μὴν ἀντικρύζη τὴ Θεσσαλονίκη"
OTHER_FIX = "μὴν ἀντικρύζῃ τὴ Θεσσαλονίκη"
FAR = "ἐντελῶς ἄλλο κείμενο ἐδῶ, ὄχι αὐτό"
OTHER_FAR = "κάτι τρίτο, ποὺ δὲν ἔχει σχέση"


def _line(text: str = OCR, line_id: str = "p1-a") -> OCRLine:
    return OCRLine(line_id, text, Confidence(90.0), BBox(0, 0, 100, 20))


def _fix(text: str, *, unsure: bool = False) -> PageReading:
    return PageReading(fixes=(LineText("p1-a", text),), unsure=("p1-a",) if unsure else ())


NOTHING = PageReading()
NOT_TEXT = PageReading(not_text=("p1-a",))
UNSURE = PageReading(unsure=("p1-a",))


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        # One reading far from the OCR line: a flag, and the near one survives it.
        (_fix(FAR), NOTHING, [(PROOFREAD_DIVERGENT, "")]),
        # Both read the same far text: offered, but never as agreed.
        (_fix(FAR), _fix(FAR), [(PROOFREAD_DISPUTED, FAR)]),
        (_fix(FAR), _fix(OTHER_FAR), [(PROOFREAD_DIVERGENT, "")]),
        (_fix(FAR), None, [(PROOFREAD_DIVERGENT, "")]),
        (_fix(FAR), _fix(FIX), [(PROOFREAD_DIVERGENT, ""), (PROOFREAD_DISPUTED, FIX)]),
        (NOT_TEXT, NOT_TEXT, [(PROOFREAD_NOT_TEXT, "")]),
        (_fix(FIX), _fix(FIX), [(PROOFREAD_AGREED, FIX)]),
        # The same correction is only disputed when a reading is unsure of it.
        (_fix(FIX), _fix(FIX, unsure=True), [(PROOFREAD_DISPUTED, FIX)]),
        (_fix(FIX), _fix(OTHER_FIX), [(PROOFREAD_DISPUTED, FIX), (PROOFREAD_DISPUTED, OTHER_FIX)]),
        (_fix(FIX), NOTHING, [(PROOFREAD_DISPUTED, FIX)]),
        (_fix(FIX), NOT_TEXT, [(PROOFREAD_DISPUTED, FIX)]),
        (_fix(FIX), UNSURE, [(PROOFREAD_DISPUTED, FIX)]),
        (_fix(FIX), None, [(PROOFREAD_DISPUTED, FIX)]),
        # A line that any reading doubts is never passed over in silence.
        (NOT_TEXT, NOTHING, [(PROOFREAD_DISPUTED, "")]),
        (NOT_TEXT, UNSURE, [(PROOFREAD_DISPUTED, "")]),
        (NOT_TEXT, None, [(PROOFREAD_DISPUTED, "")]),
        (UNSURE, UNSURE, [(PROOFREAD_DISPUTED, "")]),
        (UNSURE, NOTHING, [(PROOFREAD_DISPUTED, "")]),
        (UNSURE, None, [(PROOFREAD_DISPUTED, "")]),
        (NOTHING, NOTHING, []),
        (NOTHING, None, []),
        (None, None, []),
    ],
)
def test_the_decision_table_in_both_orders(
    first: PageReading | None, second: PageReading | None, expected: list[tuple[str, str]]
) -> None:
    for one, other in ((first, second), (second, first)):
        suggestions, _ = compare_readings([_line()], one, other)
        assert sorted((s.reason, s.suggestion_text) for s in suggestions) == sorted(expected)
        for suggestion in suggestions:
            assert (suggestion.line_id, suggestion.source_text) == ("p1-a", OCR)
            wanted = (
                SuggestionKind.WHOLE_LINE if suggestion.suggestion_text else SuggestionKind.FLAG
            )
            assert suggestion.kind is wanted


def test_a_change_of_typing_style_alone_is_not_offered() -> None:
    line = _line("εἶπε : „ναί“ - καὶ ἔφυγε")
    styled = _fix("εἶπε: «ναί» — καὶ ἔφυγε")

    assert compare_readings([line], styled, styled) == ((), ())
    # A doubt about such a line is still a doubt.
    unsure = PageReading(fixes=styled.fixes, unsure=("p1-a",))
    assert [s.reason for s in compare_readings([line], unsure, NOTHING)[0]] == [PROOFREAD_DISPUTED]


def test_readings_that_differ_in_style_agree_and_the_smaller_change_is_offered() -> None:
    line = _line("λέγει „ναἰ“ τότε")
    small, large = _fix("λέγει „ναί“ τότε"), _fix("λέγει «ναί» τότε")

    for one, other in ((small, large), (large, small)):
        ((suggestion,), _) = compare_readings([line], one, other)
        assert suggestion.reason == PROOFREAD_AGREED
        assert suggestion.suggestion_text == "λέγει „ναί“ τότε"


@pytest.mark.parametrize(
    ("one", "other"),
    [("ἡ", "ἢ"), ("ἀρχὴ", "ἀρχή"), ("ἁψίδος", "ἁψῖδος"), ("τῶ", "τῷ"), ("ἀ-", "ἀ"), ("δὲν", "δὲ")],
)
def test_accents_breathings_subscripts_and_hyphens_are_not_style(one: str, other: str) -> None:
    assert style_key(one) != style_key(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("«ναί»", '"ναί"'),
        ("ἀπ᾿ ἐδῶ", "ἀπ’ ἐδῶ"),
        ("τέλος .", "τέλος."),
        ("— 21 —", "–21–"),
        ("λόγος²", "λόγος2"),
        ("τέλος…", "τέλος..."),
        ("ἡ  πόλις", "ἡ πόλις"),
        ("\u1f21\u0301", "\u1f25"),
    ],
)
def test_typing_variants_share_one_key(one: str, other: str) -> None:
    assert style_key(one) == style_key(other)


def test_text_without_a_place_is_listed_once() -> None:
    lines = [_line(), _line("τέλος", "p1-b")]
    first = PageReading(
        fixes=(LineText("p1-a", FAR),),
        missing=(LineText("", "ΕΠΙΚΕΦΑΛΙΔΑ"), LineText("p1-b", "«λεζάντα»")),
    )
    second = PageReading(
        missing=(LineText("p1-b", '"λεζάντα"'), LineText("p1-a", "μόνο ἡ δεύτερη")),
    )

    _, unplaced = compare_readings(lines, first, second)

    assert unplaced == (
        LineText("p1-a", FAR),
        LineText("", "ΕΠΙΚΕΦΑΛΙΔΑ"),
        LineText("p1-b", "«λεζάντα»"),
        LineText("p1-a", "μόνο ἡ δεύτερη"),
    )


def test_a_far_text_both_readings_give_is_not_also_listed_without_a_place() -> None:
    assert compare_readings([_line()], _fix(FAR), _fix(FAR))[1] == ()


class _Reader:
    """A proofreader with a fixed answer."""

    def __init__(self, name: str, answer: Result[PageReading, EngineError]) -> None:
        self.name = name
        self.answer = answer
        self.seen: list[Sequence[OCRLine]] = []

    def read(
        self, page: RawPage, lines: Sequence[OCRLine], context: TenantContext
    ) -> Result[PageReading, EngineError]:
        self.seen.append(lines)
        return self.answer


_RAW = ImagePage(number=1, content=b"", width=100, height=100)


def test_review_adds_to_the_page_and_leaves_its_lines_alone() -> None:
    page = DocumentPage(1, 100, 100, lines=(_line(),))
    readers = (
        _Reader("one", Ok(PageReading(fixes=_fix(FIX).fixes, order_doubtful=True))),
        _Reader("two", Ok(_fix(FIX))),
    )

    reviewed = Proofreader(*readers).review(_RAW, page, CONTEXT)

    assert reviewed.lines == page.lines
    assert [s.reason for s in reviewed.suggestions] == [PROOFREAD_AGREED]
    assert reviewed.proofread is not None
    assert reviewed.proofread.errors == ()
    assert reviewed.proofread.order_doubtful
    assert [reader.seen for reader in readers] == [[page.lines], [page.lines]]
    assert page.proofread is None


def test_a_failed_reading_is_reported_and_leaves_the_other_disputed() -> None:
    page = DocumentPage(1, 100, 100, lines=(_line(),))
    failed = _Reader("one", Err(EngineError("no connection")))

    reviewed = Proofreader(failed, _Reader("two", Ok(_fix(FIX)))).review(_RAW, page, CONTEXT)

    assert [s.reason for s in reviewed.suggestions] == [PROOFREAD_DISPUTED]
    assert reviewed.proofread is not None
    assert reviewed.proofread.errors == ("one: no connection",)
    # A failure of the proofreader is not a page that could not be read.
    assert reviewed.failures == ()

    both = Proofreader(failed, failed).review(_RAW, page, CONTEXT)
    assert (both.lines, both.suggestions) == (page.lines, ())
    assert both.proofread is not None and len(both.proofread.errors) == 2
