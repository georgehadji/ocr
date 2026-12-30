"""Pages where Kraken refuses to find lines because a photo is printed on them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from PIL import Image  # noqa: E402

from omniocr.infrastructure.kraken_lines import (  # noqa: E402
    _reading_order,
    _segment_around_photos,
    _split_at_gutters,
    _without_scraps,
    segment_lines,
)

PHOTO = (300, 1000, 200, 1200)  # top, bottom, left, right
ROWS = [60, 130, 200, 1100, 1170, 1240]


def _page(photo: bool = True, grain: float = 0.0) -> Any:
    """Six lines of letter-sized bars, and a photo made of dots between them."""
    page = np.full((1400, 1400), 255, "uint8")
    if photo:
        top, bottom, left, right = PHOTO
        page[top:bottom:8, left:right:8] = page[top + 1 : bottom : 8, left:right:8] = 0
        # The dark half of a halftone: joined ink with white holes, which Kraken counts.
        page[top:650, left:right] = 0
        page[top + 2 : 648 : 5, left + 2 : right - 2 : 5] = 255
    if grain:
        page[np.random.default_rng(1).random(page.shape) < grain] = 0
    for row in ROWS:
        for column in range(100, 1300, 30):
            page[row : row + 30, column : column + 14] = 0
    return Image.fromarray(page).convert("1")


def _line(*bbox: int) -> Any:
    return SimpleNamespace(bbox=bbox)


def test_the_second_try_sees_the_text_without_the_photo_and_drops_what_is_not_print() -> None:
    seen: list[Any] = []
    text = [_line(100, row, 1300, row + 30) for row in ROWS]

    def segment(image: Any) -> Any:
        seen.append(np.asarray(image.convert("L")))
        in_photo, accent = _line(500, 800, 700, 840), _line(400, 62, 430, 72)
        return SimpleNamespace(lines=[*text, in_photo, accent])

    found = _segment_around_photos(_page(), segment)

    assert found is not None and found.lines == text
    assert (seen[0][330:970, 230:1170] == 255).all()
    for row in ROWS:
        assert (seen[0][row : row + 30, 100:114] == 0).all()


@pytest.mark.parametrize("grain", [0.0, 0.002, 0.003, 0.02])
def test_a_page_without_a_photo_is_left_to_the_other_engine(grain: float) -> None:
    """Blanking grain would lose print, so there is no second try and no partial page."""

    def segment(image: Any) -> Any:
        raise AssertionError("no second try expected")

    assert _segment_around_photos(_page(photo=False, grain=grain), segment) is None


def test_kraken_finds_the_text_of_a_photo_page() -> None:
    pageseg = pytest.importorskip("kraken.pageseg")
    page = _page()
    assert not pageseg.segment(page).lines, "Kraken accepts this page, so it tests nothing"

    lines = segment_lines(page).lines

    assert len(lines) == len(ROWS)
    for row, line in zip(ROWS, lines, strict=True):
        assert line.bbox[1] <= row + 15 <= line.bbox[3]


STRIPS = [_line(100, 60 + step, 1300, 90 + step) for step in (0, 10, 70, 80)]
WHOLE = [_line(100, 60, 1300, 100), _line(100, 130, 1300, 170)]


@pytest.mark.parametrize(
    ("answers", "chosen", "calls"),
    [
        ([WHOLE], 0, 1),  # a clean page is not tried again
        ([STRIPS, STRIPS, WHOLE], 2, 3),  # stops at the first size without strips
        ([STRIPS, [], STRIPS, [*STRIPS[:2], WHOLE[1]], STRIPS], 3, 5),  # else the fewest
    ],
)
def test_overlapping_strips_are_looked_for_again_with_larger_letters(
    monkeypatch: pytest.MonkeyPatch, answers: list[list[Any]], chosen: int, calls: int
) -> None:
    pageseg = pytest.importorskip("kraken.pageseg")
    scales: list[float | None] = []

    def segment(image: Any, scale: float | None = None) -> Any:
        scales.append(scale)
        return SimpleNamespace(lines=answers[len(scales) - 1])

    monkeypatch.setattr(pageseg, "segment", segment)
    monkeypatch.setattr(pageseg, "estimate_scale", lambda ink: 20.0)

    assert segment_lines(_page(photo=False)).lines == answers[chosen]
    assert scales == [None, 25.0, 30.0, 35.0, 40.0][:calls]


def test_an_accent_boxed_inside_its_line_is_dropped_but_not_a_line_in_a_bad_box() -> None:
    accent = _line(300, 58, 330, 76)
    assert _without_scraps([WHOLE[0], accent, WHOLE[1]]) == WHOLE
    apart = _line(1400, 58, 1430, 76)
    assert _without_scraps([*WHOLE, apart]) == [*WHOLE, apart]

    two_rows = _line(100, 60, 1310, 170)
    assert _without_scraps([*WHOLE, two_rows]) == [*WHOLE, two_rows]


def _order(*boxes: tuple[int, int, int, int]) -> list[int]:
    return _reading_order(boxes)


def test_a_caption_beside_the_text_follows_it_instead_of_cutting_it() -> None:
    text = [(960, y, 1650, y + 45) for y in range(645, 915, 45)]
    caption = [(314, 780, 910, 810), (316, 812, 742, 840)]
    before, after = (266, 600, 1656, 645), (263, 915, 1649, 960)

    # Kraken's own order on such a page: one line of the text came after the caption.
    boxes = [before, text[0], *text[2:], *caption, text[1], after]

    assert [boxes[i] for i in _order(*boxes)] == [before, *text, *caption, after]


def test_two_columns_are_read_one_after_the_other_and_a_row_from_left_to_right() -> None:
    left = [(100, y, 600, y + 40) for y in (200, 245, 290)]
    right = [(700, y, 1200, y + 40) for y in (196, 241, 286)]  # a little higher than the left
    title = (100, 100, 1200, 140)

    boxes = [title, right[0], left[0], right[1], left[1], right[2], left[2]]

    assert [boxes[i] for i in _order(*boxes)] == [title, *left, *right]


def test_the_short_last_line_of_a_paragraph_stays_before_an_indented_one() -> None:
    # Page 69 of the measured book: the short line ends where the next one starts.
    boxes = [(387, 1519, 1661, 1562), (279, 1581, 389, 1608), (387, 1595, 1661, 1654)]
    follows = (276, 1650, 1661, 1695)

    assert _order(*boxes, follows) == [0, 1, 2, 3]


def test_no_lines_and_one_line_have_an_order() -> None:
    assert _order() == []
    assert _order((0, 0, 10, 10)) == [0]


def _printed(*rows: list[tuple[int, int]]) -> tuple[Any, list[Any]]:
    """A page with one line per row, inked over the given x ranges, and Kraken's boxes."""
    page = np.full((60 * len(rows) + 60, 1400), 255, "uint8")
    lines = []
    for index, ranges in enumerate(rows):
        top = 30 + 60 * index
        for left, right in ranges:
            page[top : top + 40, left:right] = 0
        lines.append(_line(ranges[0][0], top, ranges[-1][1], top + 40))
    return Image.fromarray(page).convert("1"), lines


def test_a_line_across_two_columns_of_verse_is_cut_at_the_gutter() -> None:
    image, lines = _printed(
        [(100, 500), (700, 1200)],
        [(100, 620), (704, 1100)],
        [(100, 450)],
        [(100, 560), (698, 1000)],
        [(100, 400), (701, 900)],
    )

    pieces = _split_at_gutters(image, lines)

    assert len(pieces) == 9
    assert [piece.bbox[1] for piece in pieces] == [30, 30, 90, 90, 150, 210, 210, 270, 270]
    assert pieces[2].bbox[2] > 620 and pieces[3].bbox[0] < 704  # no letter is cut
    assert pieces[4] is lines[2]
    order = _reading_order([piece.bbox for piece in pieces])
    assert [pieces[i].bbox[0] < 600 for i in order] == [True] * 5 + [False] * 4


def test_wide_blanks_that_do_not_line_up_leave_the_lines_whole() -> None:
    image, lines = _printed(
        [(100, 500), (560, 1200)],
        [(100, 700), (760, 1200)],
        [(100, 900), (960, 1200)],
        [(100, 505), (565, 1200)],
    )

    assert _split_at_gutters(image, lines) == lines


def test_a_short_list_of_titles_and_genres_stays_in_rows() -> None:
    image, lines = _printed(*[[(100, 500), (700, 1200)]] * 3)

    assert _split_at_gutters(image, lines) == lines


def test_a_running_head_over_the_right_column_does_not_pull_it_forward() -> None:
    head = (804, 154, 1263, 177)
    left = [(391, y, 763, y + 35) for y in (312, 358, 403)]
    right = [(1090, y, 1500, y + 35) for y in (316, 360, 405)]

    boxes = [head, *right, *left]

    assert [boxes[i] for i in _order(*boxes)] == [head, *left, *right]
