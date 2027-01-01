"""The vision model's second opinion: when it is asked, and what becomes of its answer."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from omniocr.application.arbitration import (
    VLM_DIVERGENT,
    VLM_NOT_LOCATED,
    VLM_READING,
    VLM_UNAVAILABLE,
    disagreement,
    ends_in_hyphen,
    judge_reading,
    locate_reading,
)
from omniocr.application.pipeline import InMemoryPage, PipelineOrchestrator
from omniocr.application.reconcile import ConfidenceWeightedReconciler
from omniocr.domain.errors import EngineError, IngestError
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRBlock,
    OCRLine,
    Script,
    TenantContext,
)
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.review import build_review_document
from omniocr.ports.interfaces import IOCREngine, RawPage

CONTEXT = TenantContext("org", "user", "desktop")
KRAKEN = "τὸ τέρμα κατὰ περίεργο τρόπο"
NEAR = "τὸ τέρμα κατὰ περίεργο τρόπον"  # one letter off: below the trigger
FAR = "τὸ τ:ομα χατὰ πεοίεργ τρόπυ,"  # well above it


def _line(line_id: str, text: str) -> OCRLine:
    return OCRLine(
        id=line_id,
        text=text,
        confidence=Confidence(90.0),
        bbox=BBox(0, 0, 100, 20),
        script=Script.POLYTONIC,
    )


def test_disagreement_is_zero_for_equal_readings_and_grows_with_distance() -> None:
    chosen = _line("k", KRAKEN)
    assert disagreement(chosen, (chosen, _line("t", KRAKEN))) == 0.0
    near = disagreement(chosen, (chosen, _line("t", NEAR)))
    assert 0.0 < near < 0.15 < disagreement(chosen, (chosen, _line("t", FAR)))


def test_a_lone_reading_is_uncorroborated_and_no_reading_is_never_escalated() -> None:
    alone = _line("k", KRAKEN)
    assert disagreement(alone, (alone,)) == 1.0
    assert disagreement(alone, (alone, _line("t", "  "))) == 1.0
    blank = _line("k", "")
    assert disagreement(blank, (blank,)) == 0.0


def test_a_close_reading_becomes_a_whole_line_suggestion() -> None:
    chosen = _line("t", FAR)
    suggestion = judge_reading(f" {KRAKEN}\n", chosen, (chosen, _line("k", NEAR)))
    assert suggestion is not None
    assert (suggestion.reason, suggestion.suggestion_text) == (VLM_READING, KRAKEN)
    assert (suggestion.source_text, suggestion.reversible) == (FAR, True)


def test_a_reading_that_confirms_the_line_says_nothing() -> None:
    chosen = _line("k", KRAKEN)
    assert judge_reading(KRAKEN, chosen, (chosen,)) is None


@pytest.mark.parametrize(
    "reading", ["Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", KRAKEN + " " + KRAKEN * 3]
)
def test_an_invented_reading_is_flagged_and_its_text_withheld(reading: str) -> None:
    chosen = _line("k", KRAKEN)
    suggestion = judge_reading(reading, chosen, (chosen, _line("t", FAR)))
    assert suggestion is not None
    assert (suggestion.reason, suggestion.reversible) == (VLM_DIVERGENT, False)
    assert suggestion.suggestion_text == ""


PROSE = "καὶ οἱ στρατιῶτες ἔφυγαν πρὸς τὸ βουνό"


@pytest.mark.parametrize("before, after", [("", ""), (PROSE, ""), ("", PROSE), (PROSE, PROSE)])
def test_a_line_is_found_in_the_page_whole_words_only(before: str, after: str) -> None:
    page = f"{before} {KRAKEN}\n{after}"
    assert locate_reading(FAR, page) == KRAKEN
    assert locate_reading(KRAKEN[1:-1], page) == KRAKEN


CUT_PAGE = "τὸν ὁποῖον ἐλάτρευαν καὶ λατρεύουν ἀκόμη καὶ ὡρκίζοντο στὸ ὄνομά της"


def test_a_word_printed_across_two_lines_is_cut_where_the_print_cuts_it() -> None:
    first = "τὸν ὁποῖον ἐλάτοευαν καὶ λατρέύουν ἀκό-"
    second = "μη καὶ ὥρκίζοντο στὸ ὄνομά τῆς"
    assert locate_reading(first, CUT_PAGE, after=second) == (
        "τὸν ὁποῖον ἐλάτρευαν καὶ λατρεύουν ἀκό-"
    )
    assert locate_reading(second, CUT_PAGE, before=first) == "μη καὶ ὡρκίζοντο στὸ ὄνομά της"
    # The model read no cut word at all.
    page = CUT_PAGE.replace("ἀκόμη", "ἀκό")
    assert locate_reading(first, page, after=second).endswith(" ἀκό")


@pytest.mark.parametrize("half", ["ἀκό-", "ἀκ-", "ἀ-"])
def test_a_break_the_model_kept_restores_the_letters_before_it(half: str) -> None:
    page = CUT_PAGE.replace("ἀκόμη", "ἀκό-\nμη")
    first, second = f"ἐλάτρευαν καὶ λατρεύουν {half}", "μη καὶ ὥρκίζοντο στὸ ὄνομά"
    assert locate_reading(first, page, after=second) == "ἐλάτρευαν καὶ λατρεύουν ἀκό-"
    assert locate_reading(second, page, before=first) == "μη καὶ ὡρκίζοντο στὸ ὄνομά"


def test_the_halves_of_a_misread_cut_word_add_up_to_the_word() -> None:
    page = "τὰ τμήματα κιόνων καὶ κιονόκρανα καὶ ἄλλα ἀρχιτεκτονικὰ μέλη"
    first, second = "τὰ τμήματα κιόνων καὶ κκ-", "νόκρανα καὶ ἄλλα ἀρχιτεκτονικὰ"
    assert locate_reading(first, page, after=second) == "τὰ τμήματα κιόνων καὶ κιο-"
    assert locate_reading(second, page, before=first) == second


def test_a_mark_misread_as_a_hyphen_cuts_no_word() -> None:
    page = "ὁ ναὸς τῆς Παναγίας, καὶ πάνω ἀπὸ τὴν πόλη"
    first, second = "ὁ ναὸς τῆς Παναγίας-", "αὶ πάνω ἀπὸ τὴν πόλη"
    assert locate_reading(first, page, after=second) == "ὁ ναὸς τῆς Παναγίας,"
    assert locate_reading(second, page, before=first) == "καὶ πάνω ἀπὸ τὴν πόλη"


@pytest.mark.parametrize("dash", ["-", "--", "---", " -", " --"])
def test_a_dash_is_not_a_cut_word(dash: str) -> None:
    line, after = f"σὰν ἴχνος μνήμης μόνο{dash}", "τὸ παρεκκλήσιον"
    page = "σὰν ἴχνος μνήμης μόνο — τὸ παρεκκλήσιον τῆς Ἁγίας"
    assert ends_in_hyphen(line) == (dash == "-")
    assert "-" not in locate_reading(line, page, after=after)


def test_a_line_too_short_to_place_or_a_blank_reading_finds_nothing() -> None:
    assert locate_reading("κράτος", f"{PROSE} κράτος") == ""
    assert locate_reading(KRAKEN, "  ") == ""
    chosen = _line("k", "κράτος")
    suggestion = judge_reading("", chosen, (chosen,))
    assert suggestion is not None
    assert (suggestion.reason, suggestion.reversible) == (VLM_NOT_LOCATED, False)


class _Engine(IOCREngine):
    """Reads line ``n`` of the page as ``texts[n]``; an empty text is no block."""

    def __init__(self, name: str, texts: Sequence[str], confidence: float) -> None:
        self.name = name
        self._texts = texts
        self._confidence = confidence

    def extract(
        self, page: RawPage, context: TenantContext
    ) -> Result[Sequence[OCRBlock], EngineError]:
        return Ok(
            tuple(
                OCRBlock(
                    id=f"{self.name}-{index}",
                    text=text,
                    confidence=Confidence(self._confidence),
                    bbox=BBox(0, index * 20, 100, 20),
                )
                for index, text in enumerate(self._texts)
                if text
            )
        )


class _Reader(IOCREngine):
    """A vision model: ``answer`` is its whole-page text, or its error."""

    def __init__(self, answer: str | EngineError, name: str = "reader") -> None:
        self.name = name
        self._answer = answer
        self.pages: list[bytes] = []

    def extract(
        self, page: RawPage, context: TenantContext
    ) -> Result[Sequence[OCRBlock], EngineError]:
        self.pages.append(page.content)
        if isinstance(self._answer, EngineError):
            return Err(self._answer)
        return Ok((OCRBlock("b", self._answer, Confidence(0.0), BBox(0, 0, 100, 20)),))


class _Despeckle:
    def process(self, page: RawPage, context: TenantContext) -> Result[RawPage, IngestError]:
        return Ok(InMemoryPage(page.number, b"processed", page.width, page.height))


def _run(kraken: Sequence[str], tesseract: Sequence[str], *readers: _Reader) -> DocumentPage:
    engines = (_Engine("kraken", kraken, 90.0), _Engine("tesseract", tesseract, 50.0))

    class _Source:
        def stream(self, document: bytes):  # type: ignore[no-untyped-def]
            yield InMemoryPage(1, document, 100, max(1, 20 * len(kraken)))

    class _Layout:
        def segment(self, page: RawPage, context: TenantContext):  # type: ignore[no-untyped-def]
            return Ok(
                tuple(
                    OCRLine(
                        id=f"line-{index}",
                        text="",
                        confidence=Confidence(0.0),
                        bbox=BBox(0, index * 20, 100, 20),
                        script=Script.POLYTONIC,
                    )
                    for index in range(len(kraken))
                )
            )

    class _Router:
        def route(self, line: OCRLine, context: TenantContext):  # type: ignore[no-untyped-def]
            return engines

    pipeline = PipelineOrchestrator(
        page_source=_Source(),
        image_processor=_Despeckle(),
        layout_analyzer=_Layout(),
        router=_Router(),
        reconciler=ConfidenceWeightedReconciler(),
        page_readers=readers,
    )
    result = pipeline.run(b"raw", CONTEXT)
    assert isinstance(result, Ok)
    exported = pipeline.export(result.value, CONTEXT)
    assert isinstance(exported, Ok)
    assert exported.value.decode() == "\n".join(line.text for line in result.value.pages[0].lines)
    return result.value.pages[0]


def _reasons(page: DocumentPage) -> list[str]:
    return [s.reason for s in page.suggestions if s.reason.startswith("vlm")]


def test_a_page_with_a_contested_line_is_read_once_and_no_text_changes() -> None:
    reader = _Reader(f"{PROSE} {KRAKEN} {PROSE}")
    lines = (PROSE, FAR, FAR), (PROSE, KRAKEN, KRAKEN)
    page = _run(*lines, reader)
    assert reader.pages == [b"raw"]  # as ingested, not the preprocessed image
    offered = [s for s in page.suggestions if s.reason == VLM_READING]
    assert [(s.line_id, s.suggestion_text) for s in offered] == [
        (page.lines[1].id, KRAKEN),
        (page.lines[2].id, KRAKEN),
    ]
    assert [line.text for line in page.lines] == [line.text for line in _run(*lines).lines]
    assert page.unverified_text == ""


def test_a_word_cut_across_two_contested_lines_is_not_repeated() -> None:
    whole = f"{PROSE} μονόκρανα {PROSE}"
    first, second = f"{PROSE} μονό-", f"κρανα {PROSE}"
    lines = (first.replace("ἔφυγαν", "ξφνγον"), second.replace("ἔφυγαν", "ξφνγον"))
    page = _run(
        lines, (first.replace("βουνό", "ζδυψδ"), second.replace("βουνό", "ζδυψδ")), _Reader(whole)
    )
    offered = [s.suggestion_text for s in page.suggestions if s.reason == VLM_READING]
    assert offered == [first, second]


def test_a_page_the_engines_agree_on_is_never_sent() -> None:
    reader = _Reader(KRAKEN)
    assert _reasons(_run((KRAKEN, NEAR), (KRAKEN, KRAKEN), reader)) == []
    assert reader.pages == []


def test_when_every_reader_fails_each_contested_line_is_flagged_and_the_page_survives() -> None:
    reader = _Reader(EngineError("connection refused"))
    page = _run((FAR, FAR), (KRAKEN, KRAKEN), reader)
    assert len(reader.pages) == 1
    assert _reasons(page) == [VLM_UNAVAILABLE] * 2
    assert page.failures == ()


def test_the_second_reader_is_asked_only_when_the_first_fails() -> None:
    second = _Reader(KRAKEN, "second")
    _run((FAR,), (KRAKEN,), _Reader(KRAKEN), second)
    assert second.pages == []
    page = _run((FAR,), (KRAKEN,), _Reader(EngineError("down")), second)
    assert len(second.pages) == 1
    assert _reasons(page) == [VLM_READING]


@pytest.mark.parametrize("texts", [(), ("",)], ids=["no-lines", "empty-lines"])
def test_a_page_the_engines_read_nothing_on_carries_an_unverified_reading(
    texts: tuple[str, ...],
) -> None:
    page = _run(texts, texts, _Reader(KRAKEN))
    assert page.unverified_text == KRAKEN  # `_run` checks the export leaves it out
    assert page.suggestions == ()
    failed = _run(texts, texts, _Reader(EngineError("the answer was cut off")))
    assert failed.unverified_text == ""
    assert "the answer was cut off" in [w.message for w in failed.warnings]
    [review_page] = build_review_document(DocumentStructure((page,))).pages
    assert review_page.unverified_text == KRAKEN
