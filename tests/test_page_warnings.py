"""Words that fit no line and engines that failed beside others are reported, never dropped."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from editions.common.worker import run_job
from omniocr.application.pipeline import PipelineOrchestrator
from omniocr.application.structure.running_heads import without_running_heads
from omniocr.domain.errors import EngineError
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRBlock,
    OCRLine,
    PageWarning,
    TenantContext,
    WarningKind,
)
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure.review import build_review_document, build_review_page, unplaced_by_line

_CONTEXT = TenantContext("t", "u", "desktop")


def _word(text: str, x: int, y: int, w: int = 40, h: int = 20) -> OCRBlock:
    return OCRBlock(text, text, Confidence(90.0), BBox(x, y, w, h))


def _segment(number: int, box: BBox) -> OCRLine:
    return OCRLine(f"line-{number}", "", Confidence(0.0), box, reading_order=number)


class _Engine:
    """Returns its words; on a page whose content is in ``fails_on`` it fails."""

    def __init__(self, name: str, *words: OCRBlock, fails_on: Sequence[bytes] = ()) -> None:
        self.name, self._words, self._fails_on = name, words, fails_on

    def extract(self, page, context):
        if page.content in self._fails_on:
            return Err(EngineError(f"{self.name} is down"))
        return Ok(self._words)


class _Layout:
    def segment(self, page, context):
        return Ok((_segment(1, BBox(0, 0, 400, 30)), _segment(2, BBox(0, 50, 400, 30))))


class _Router:
    def __init__(self, *engines: _Engine) -> None:
        self._engines = engines

    def route(self, line, context):
        return self._engines


class _Inverted:
    """A variant: the same page with other content."""

    def process(self, page, context):
        from omniocr.application.pipeline import InMemoryPage

        return Ok(InMemoryPage(page.number, b"inverted", page.width, page.height))


def _pipeline(*engines: _Engine, **kwargs) -> PipelineOrchestrator:
    return PipelineOrchestrator(layout_analyzer=_Layout(), router=_Router(*engines), **kwargs)


def _page(*engines: _Engine, **kwargs) -> DocumentPage:
    result = _pipeline(*engines, **kwargs).run(b"page", _CONTEXT)
    assert isinstance(result, Ok)
    return result.value.pages[0]


def test_a_word_outside_every_line_is_reported_with_its_place() -> None:
    page = _page(_Engine("tesseract", _word("μέσα", 10, 5), _word("σχόλιον", 450, 52)))

    assert [line.text for line in page.lines] == ["μέσα", ""]
    assert page.warnings == (
        PageWarning(
            WarningKind.UNPLACED_TEXT, "read outside every line", "σχόλιον", BBox(450, 52, 40, 20)
        ),
    )
    assert not page.failures, "the page was read: it must not fail the run"


def test_one_word_read_by_several_engines_and_variants_is_reported_once() -> None:
    page = _page(
        _Engine("kraken", _word("σχόλιον", 450, 52), _word("σχόλιον", 450, 200)),
        _Engine("tesseract", _word("σχόλιον", 453, 50), _word("σχόλιου", 451, 51)),
        variants=(("inverted", _Inverted()),),
    )

    # The same word elsewhere, and another reading of the same place, are kept.
    assert [(w.text, w.bbox.y) for w in page.warnings if w.bbox] == [
        ("σχόλιον", 52),
        ("σχόλιον", 200),
        ("σχόλιου", 51),
    ]


def test_an_engine_that_fails_beside_another_is_a_warning() -> None:
    page = _page(_Engine("kraken", fails_on=[b"page"]), _Engine("tesseract", _word("α", 10, 5)))

    assert page.warnings == (PageWarning(WarningKind.ENGINE_FAILED, "kraken: kraken is down"),)
    assert not page.failures


def test_an_engine_that_fails_on_every_variant_is_reported_once() -> None:
    page = _page(
        _Engine("kraken", fails_on=[b"page", b"inverted"]),
        _Engine("tesseract", _word("α", 10, 5)),
        variants=(("inverted", _Inverted()),),
    )

    assert len(page.warnings) == 1


def test_a_page_where_every_engine_failed_is_a_failure_and_not_also_a_warning() -> None:
    page = _page(_Engine("kraken", fails_on=[b"page"]), _Engine("tesseract", fails_on=[b"page"]))

    assert [failure.error_type for failure in page.failures] == ["EngineError"]
    assert page.warnings == ()


def test_a_page_read_in_full_has_no_warnings() -> None:
    assert _page(_Engine("tesseract", _word("α", 10, 5))).warnings == ()


@pytest.mark.parametrize("small_first", [False, True])
def test_a_word_goes_to_the_smaller_of_two_lines_that_hold_it(small_first: bool) -> None:
    large, small = _segment(1, BBox(0, 0, 400, 100)), _segment(2, BBox(50, 40, 200, 30))
    lines = [small, large] if small_first else [large, small]

    (index,) = PipelineOrchestrator._assign_blocks(lines, [_word("α", 60, 45)])

    assert lines[index] is small


def test_a_larger_overlap_still_beats_a_smaller_line() -> None:
    lines = [_segment(1, BBox(0, 0, 400, 100)), _segment(2, BBox(50, 60, 200, 10))]

    assert list(PipelineOrchestrator._assign_blocks(lines, [_word("α", 60, 45)])) == [0]


def test_the_review_names_the_line_each_word_is_nearest_to() -> None:
    page = _page(
        _Engine(
            "tesseract",
            _word("β", 450, 55),
            _word("α", 450, 5),
            _word("γ", 500, 55),
            _word("δ", 5, 300),
        )
    )

    assert unplaced_by_line(build_review_page(page)) == [(1, "α"), (2, "β γ δ")]
    assert unplaced_by_line(build_review_page(DocumentPage(1, 9, 9))) == []


def test_warnings_survive_leaving_out_running_heads() -> None:
    page = _page(_Engine("tesseract", _word("σχόλιον", 450, 52)))

    (kept,) = without_running_heads(DocumentStructure((page,)))[0].pages

    assert kept.warnings == page.warnings
    assert build_review_document(DocumentStructure((kept,))).pages[0].source.warnings


def test_a_job_counts_the_pages_with_warnings_apart_from_the_failed_ones(tmp_path: Path) -> None:
    upload = tmp_path / "in.png"
    upload.write_bytes(b"page")
    pipeline = _pipeline(_Engine("tesseract", _word("α", 10, 5), _word("σχόλιον", 450, 52)))

    done = run_job(upload, tmp_path / "out.md", pipeline, _CONTEXT)

    assert done == {
        "pages_total": 1,
        "pages_failed": 0,
        "pages_warned": 1,
        "running_heads_dropped": 0,
    }


@pytest.mark.parametrize(("drop", "exported", "count"), [(True, "", 1), (False, "— 7 —", 0)])
def test_a_job_counts_the_heads_it_leaves_out(
    tmp_path: Path, drop: bool, exported: str, count: int
) -> None:
    upload, out = tmp_path / "in.png", tmp_path / "out.md"
    upload.write_bytes(b"page")
    pipeline = _pipeline(_Engine("tesseract", _word("— 7 —", 10, 5)))

    done = run_job(upload, out, pipeline, _CONTEXT, drop_running_heads=drop)

    assert done["running_heads_dropped"] == count
    assert out.read_text(encoding="utf-8").strip() == exported
