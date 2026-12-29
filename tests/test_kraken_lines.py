"""Pages where Kraken refuses to find lines because a photo is printed on them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from PIL import Image  # noqa: E402

from omniocr.infrastructure.kraken_lines import _segment_around_photos, segment_lines  # noqa: E402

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
