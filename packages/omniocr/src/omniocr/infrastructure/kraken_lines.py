"""Kraken's line finder, with a second try for photo pages and its own reading order.

A printed photo is thousands of dots. ``kraken.pageseg.segment`` counts more
connected components than it accepts and returns no lines at all, so the whole
page used to be read by Tesseract alone. The second try looks for lines on a
copy without the photo. Only line boxes come from that copy: recognition reads
the original image.

Kraken's order can put a caption, or one line of a column, in the middle of the
text beside it. ``_reading_order`` reads each column to its end instead. It can
also run one line across two columns; ``_split_at_gutters`` cuts those first.

The sizes are pixels at the 300 DPI this project renders at. They were measured
on the 12 photo pages of one book (docs/ENGINE_ACCURACY.md).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import copy
from itertools import pairwise
from typing import Any

_LOG = logging.getLogger("omniocr.kraken")

_SPECK_AREA = 12  # a tonos is about 64 px
_LETTER_HEIGHT, _LETTER_WIDTH = 150, 400  # a larger shape is a drawing, a frame or a photo
_WINDOW = 61  # about one line of print
_DOTS_PER_PIXEL = 0.0025  # about 9 specks in one window
_PHOTO_SIDE = 300
_PHOTO_DOTS_PER_PIXEL = 0.0045  # photos had 0.0049 or more, grain over print under 0.004
_PHOTO_EDGE = 28  # keeps a caption printed against the photo
_PIECE_WIDTH = 500  # a line of print is about 1,400
_SPECKS_PER_MARK = 1.2  # print has far fewer specks than letters
# Past this share the "photo" is more likely a page grainy all over, where
# blanking it would lose the text. No lines then means Tesseract's layout.
_MAX_PHOTO_SHARE = 0.6
_SAME_COLUMN = 0.3  # of the narrower line's width; boxes next to a photo reach into it
_GUTTER = 0.5  # of a line's height; a caption stood a full line height from the text
_BLANK_BAND = 1.5  # of a line's height; sets a running head off from the columns under it
# Justified print has blanks this wide too, so a blank is a gutter only when enough
# other lines nearby start where it ends.
_WIDE_BLANK = 1.0  # of the median line height, like the next two
_SAME_START = 0.5
_NEARBY = 6.0
_LINES_THAT_AGREE = 3  # verse had 3 or more; a list to be read row by row had 2


def segment_lines(image: Any) -> Any:
    """Kraken's lines for a bi-level page; without the page's photos if it found none."""
    from kraken.pageseg import segment

    found = segment(image)
    if not getattr(found, "lines", found):
        found = _segment_around_photos(image, segment) or found
    if lines := getattr(found, "lines", None):
        lines = _split_at_gutters(image, lines)
        found.lines = [lines[index] for index in _reading_order([line.bbox for line in lines])]
    return found


def _split_at_gutters(image: Any, lines: Sequence[Any]) -> list[Any]:
    """The lines, with each one that runs across two columns cut into its columns."""
    if len(lines) <= _LINES_THAT_AGREE:
        return list(lines)
    import numpy as np

    ink = np.asarray(image.convert("L")) == 0
    boxes = [tuple(int(value) for value in line.bbox) for line in lines]
    height = float(np.median([y1 - y0 for _, y0, _, y1 in boxes]))

    def blanks(box: tuple[int, ...]) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = box
        edge = (y1 - y0) // 6  # the lines above and below reach into the box
        columns = np.flatnonzero(ink[y0 + edge : y1 - edge, x0:x1].sum(axis=0) > 1)
        inked = [x0 + int(column) for column in columns]
        return [(a + 1, b) for a, b in pairwise(inked) if b - a > _WIDE_BLANK * height]

    found = [blanks(box) for box in boxes]
    starts = [[box[0], *(end for _, end in gaps)] for box, gaps in zip(boxes, found, strict=True)]

    def is_gutter(index: int, start: int, end: int) -> bool:
        x0, y0, x1, y1 = boxes[index]
        agreeing = sum(
            other != index
            and abs((box[1] + box[3]) - (y0 + y1)) / 2 <= _NEARBY * height
            and any(abs(x - end) <= _SAME_START * height for x in starts[other])
            for other, box in enumerate(boxes)
        )
        # A blank near the edge of the line sets off a speck, not a column.
        return agreeing >= _LINES_THAT_AGREE and min(start - x0, x1 - end) >= 2 * height

    pieces: list[Any] = []
    for index, line in enumerate(lines):
        x0, y0, x1, y1 = boxes[index]
        gutters = [gap for gap in found[index] if is_gutter(index, *gap)]
        if not gutters:
            pieces.append(line)
            continue
        # Each piece keeps a quarter of the blank, so no letter's edge is lost.
        margins = [(start, end, (end - start) // 4) for start, end in gutters]
        lefts = [x0, *(end - margin for _, end, margin in margins)]
        rights = [*(start + margin for start, _, margin in margins), x1]
        for left, right in zip(lefts, rights, strict=True):
            piece = copy(line)
            piece.bbox = (left, y0, right, y1)
            pieces.append(piece)
    return pieces


def _reading_order(boxes: Sequence[Sequence[int]]) -> list[int]:
    """Indices of ``(x0, y0, x1, y1)`` boxes, column by column.

    A line continues the open column it lies under. One that lies clear of all of them
    opens a new column. One that lies under several, such as a full-width line, ends them,
    and so does a blank band across the page. Columns come in the order they start, so a caption follows the text beside it.
    """

    def overlap(a: int, b: int) -> int:  # negative: the gap between them
        return min(boxes[a][2], boxes[b][2]) - max(boxes[a][0], boxes[b][0])

    def height(index: int) -> int:
        return boxes[index][3] - boxes[index][1]

    def middle(index: int) -> float:
        return (boxes[index][1] + boxes[index][3]) / 2

    def under(line: int, above: int) -> bool:
        narrower = min(boxes[i][2] - boxes[i][0] for i in (line, above))
        return overlap(line, above) > _SAME_COLUMN * narrower

    rows: list[list[int]] = []
    for index in sorted(range(len(boxes)), key=middle):
        first = rows[-1][0] if rows else index
        same_row = middle(index) - middle(first) < 0.5 * min(height(index), height(first))
        if rows and same_row:
            rows[-1].append(index)
        else:
            rows.append([index])

    done: list[list[int]] = []
    columns: list[list[int]] = []
    for line in (index for row in rows for index in sorted(row, key=lambda i: boxes[i][0])):
        bottom = max((boxes[column[-1]][3] for column in columns), default=0)
        if boxes[line][1] - bottom > _BLANK_BAND * height(line):
            done += columns
            columns = []
        above = [column for column in columns if under(line, column[-1])]
        if not above and columns:
            nearest = max(columns, key=lambda column: overlap(line, column[-1]))
            if overlap(line, nearest[-1]) > -_GUTTER * height(line):
                above = [nearest]
        if len(above) == 1:
            above[0].append(line)
            continue
        if above:
            done += columns
            columns = []
        columns.append([line])
    return [index for column in done + columns for index in column]


def _segment_around_photos(image: Any, segment: Any) -> Any | None:
    """The lines outside the page's photos, or None when there is nothing to gain."""
    if image.getextrema()[0]:  # no black pixel: a blank page
        return None
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    ink = np.asarray(image.convert("L")) == 0
    labels, _ = ndimage.label(ink)
    boxes = ndimage.find_objects(labels)
    speck = np.bincount(labels.ravel()) < _SPECK_AREA
    speck[0] = False
    tall = np.array([rows.stop - rows.start >= _LETTER_HEIGHT for rows, _ in boxes])
    wide = np.array([columns.stop - columns.start >= _LETTER_WIDTH for _, columns in boxes])
    text = ink & ~(speck | np.r_[False, tall | wide])[labels]

    # One pixel for each shape, so an area's sum is the number of shapes in it.
    corners = np.array([(rows.start, columns.start) for rows, columns in boxes])
    specks, marks = np.zeros(ink.shape, "float32"), np.zeros(ink.shape, "float32")
    specks[tuple(corners[speck[1:]].T)] = 1
    marks[tuple(corners[~speck[1:]].T)] = 1

    dotted, _ = ndimage.label(ndimage.uniform_filter(specks, _WINDOW) > _DOTS_PER_PIXEL)
    areas = [
        (area, ndimage.binary_fill_holes(np.pad(dotted[area] == index, 1)))
        for index, area in enumerate(ndimage.find_objects(dotted), 1)
        if min(side.stop - side.start for side in area) > _PHOTO_SIDE
    ]
    # Grain over print is thinner than any photo, and blanking it would lose text. One
    # area as thick as a photo is enough: the faint ones are then pieces of a photo too.
    if not any(
        specks[area][shape[1:-1, 1:-1]].mean() >= _PHOTO_DOTS_PER_PIXEL for area, shape in areas
    ):
        areas = []
    if sum(float(shape.sum()) for _, shape in areas) > _MAX_PHOTO_SHARE * ink.size:
        return None
    for area, shape in areas:
        text[area] &= ~(ndimage.distance_transform_edt(shape) > _PHOTO_EDGE)[1:-1, 1:-1]
    photos = [area for area, _ in areas]
    if not photos:  # a drawing whose strokes all touch is one large shape
        photos = [box for box, drawing in zip(boxes, tall & wide, strict=True) if drawing]
        for area in photos:
            text[area] = False
    if not photos:
        return None

    def is_text(line: Any) -> bool:
        x0, y0, x1, y1 = (int(value) for value in line.bbox)
        x, y = (x0 + x1) // 2, (y0 + y1) // 2
        in_photo = any(
            columns.start < x < columns.stop
            and rows.start + _PHOTO_EDGE < y < rows.stop - _PHOTO_EDGE
            and x1 - x0 < 0.9 * (columns.stop - columns.start)
            for rows, columns in photos
        )
        # Only short pieces: a full line of print on grainy paper has many specks too.
        specked = specks[y0:y1, x0:x1].sum() >= _SPECKS_PER_MARK * max(1, marks[y0:y1, x0:x1].sum())
        return not in_photo and not (specked and x1 - x0 < _PIECE_WIDTH)

    found = segment(Image.fromarray(np.where(text, 0, 255).astype("uint8")).convert("1"))
    lines = [line for line in found.lines if is_text(line)]
    found.lines = [line for line in lines if not any(_inside(line.bbox, o.bbox) for o in lines)]
    _LOG.info(
        "kraken_lines_around_photos",
        extra={"photos": len(photos), "lines": len(found.lines)},
    )
    return found if found.lines else None


def _inside(inner: Any, outer: Any) -> bool:
    """Whether most of ``inner`` lies in a larger ``outer`` box: a stray accent, not a line."""

    def area(x0: int, y0: int, x1: int, y1: int) -> int:
        return max(0, x1 - x0) * max(0, y1 - y0)

    shared = area(
        max(inner[0], outer[0]),
        max(inner[1], outer[1]),
        min(inner[2], outer[2]),
        min(inner[3], outer[3]),
    )
    return area(*inner) < area(*outer) and shared > 0.6 * area(*inner)


__all__ = ["segment_lines"]
