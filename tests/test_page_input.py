"""Images and PDF pages that are not plain 8-bit, upright and of ordinary size."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest
from PIL import Image

from omniocr.domain.models import TenantContext, UnreadablePage
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure import ingest
from omniocr.infrastructure.exporters import SearchablePdfExporter
from omniocr.infrastructure.ingest import DocumentPageSource, ImagePage, is_pdf, page_dpi
from omniocr.infrastructure.preprocess import DespeckleProcessor, GrayscaleProcessor
from omniocr.infrastructure.review import page_image
from omniocr.infrastructure.security import validate_upload

np = pytest.importorskip("numpy")

_CONTEXT = TenantContext("org", "user", "desktop")
_CORPUS = sorted((Path(__file__).parent / "corpus").glob("*.png"))


def _bytes(image: Image.Image, format: str = "PNG", **options: object) -> bytes:
    output = io.BytesIO()
    image.save(output, format, **options)
    return output.getvalue()


def _pages(document: bytes) -> list[ImagePage]:
    pages = list(DocumentPageSource().stream(document))
    assert all(isinstance(page, ImagePage) for page in pages)
    return pages  # type: ignore[return-value]


def _gray(document: bytes) -> "np.ndarray":
    """The single page as the engines get it, after checking the review pane shows the same."""
    (page,) = _pages(document)
    assert page_image(document, 1) == page.content
    result = GrayscaleProcessor().process(page, _CONTEXT)
    assert isinstance(result, Ok)
    assert (result.value.width, result.value.height) == (page.width, page.height)
    return np.asarray(Image.open(io.BytesIO(result.value.content)))


def _deep_page(dtype: str, paper: float) -> Image.Image:
    """Dark letters (an eighth of the paper's value) on light paper."""
    page = np.full((20, 30), paper, dtype=dtype)
    page[5:15, 5:10] = paper / 8
    return Image.fromarray(page)


@pytest.mark.parametrize(
    ("dtype", "paper", "format"),
    [
        ("<u2", 65535, "PNG"),
        ("<u2", 65535, "TIFF"),
        (">u2", 65535, "TIFF"),
        ("<u2", 4095, "PNG"),  # a 12-bit scan, which is stored in 16 bits
        ("i4", 1_000_000, "TIFF"),
        ("f4", 1.0, "TIFF"),
    ],
)
def test_deep_images_keep_their_letters(dtype: str, paper: float, format: str) -> None:
    gray = _gray(_bytes(_deep_page(dtype, paper), format))

    assert gray[0, 0] == 255
    assert gray[10, 7] in (31, 32)


def test_a_black_deep_image_is_not_an_error() -> None:
    assert _gray(_bytes(Image.fromarray(np.zeros((4, 4), dtype="<u2")))).max() == 0


def test_deep_pages_of_a_book_keep_their_letters() -> None:
    frames = [_deep_page("<u2", 4095), _deep_page("<u2", 65535)]
    book = _bytes(frames[0], "TIFF", save_all=True, append_images=frames[1:])

    for page in _pages(book):
        pixels = np.asarray(Image.open(io.BytesIO(page.content)).convert("L"))
        assert pixels[0, 0] == 255 and pixels[10, 7] in (31, 32)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_a_transparent_page_is_white_paper(mode: str) -> None:
    options = {}
    if mode == "P":
        page = Image.new("P", (20, 20), 0)
        page.putpalette([0, 0, 0, 0, 0, 0])
        options = {"transparency": 0}
        page.paste(1, (5, 5, 10, 10))
    else:
        clear, ink = ((0, 0, 0, 0), (0, 0, 0, 255)) if mode == "RGBA" else ((0, 0), (0, 255))
        page = Image.new(mode, (20, 20), clear)
        page.paste(ink, (5, 5, 10, 10))

    gray = _gray(_bytes(page, **options))

    assert gray[0, 0] == 255 and gray[7, 7] == 0


@pytest.mark.parametrize("format", ["JPEG", "TIFF", "PNG"])
def test_a_sideways_photo_is_turned_upright(format: str) -> None:
    page = Image.new("L", (40, 20), 255)
    page.paste(0, (0, 0, 10, 20))  # the left edge; upright, it is the top
    exif = Image.Exif()
    exif[0x0112] = 6

    gray = _gray(_bytes(page, format, exif=exif))

    assert gray.shape == (40, 20)
    assert gray[2, 10] < 50 and gray[35, 10] > 200


def test_only_the_first_image_of_an_mpo_file_is_a_page() -> None:
    preview = Image.new("RGB", (6, 4), "black")
    photo = _bytes(Image.new("RGB", (12, 8)), "MPO", save_all=True, append_images=[preview])

    (page,) = _pages(photo)

    assert (page.width, page.height) == (12, 8)
    assert page_image(photo, 2) == b""


@pytest.mark.parametrize("mode", ["1", "L", "P", "RGB", "RGBA"])
def test_an_ordinary_image_passes_through_byte_for_byte(mode: str) -> None:
    color = (9, 9, 9, 255) if mode == "RGBA" else 1
    document = _bytes(Image.new(mode, (12, 8), color))

    (page,) = _pages(document)

    assert page.content is document


def test_an_image_over_the_pixel_limit_is_a_failed_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "MAX_PAGE_PIXELS", 100)
    small, large = Image.new("L", (10, 10)), Image.new("L", (11, 10))
    book = _bytes(small, "TIFF", save_all=True, append_images=[large, small])

    pages = list(DocumentPageSource().stream(book))

    assert [isinstance(page, UnreadablePage) for page in pages] == [False, True, False]
    assert isinstance(pages[1], UnreadablePage) and "11 x 10 pixels" in str(pages[1])
    assert page_image(_bytes(large), 1) == b""


# ------------------------------------------------------------------------ PDF


def _pdf(width: float, height: float, text: str = "") -> bytes:
    fitz = pytest.importorskip("fitz")
    with fitz.open() as pdf:
        page = pdf.new_page(width=width, height=height)
        if text:
            page.insert_textbox(page.rect, text, fontsize=height / 20)
        data: bytes = pdf.tobytes()
    return data


@pytest.mark.parametrize(
    ("width", "height", "dpi"), [(595, 842, 300), (2384, 3370, 300), (14_400, 14_400, 61)]
)
def test_only_pages_larger_than_a0_are_read_at_a_lower_resolution(
    width: int, height: int, dpi: int
) -> None:
    fitz = pytest.importorskip("fitz")
    with fitz.open(stream=_pdf(width, height), filetype="pdf") as pdf:
        assert page_dpi(pdf[0]) == dpi
        assert page_dpi(pdf[0], 150) == min(dpi, 150)
    assert width * height / 72**2 * dpi**2 <= ingest.MAX_PAGE_PIXELS


def test_a_large_page_is_smaller_and_its_text_boxes_still_fit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    document = _pdf(300, 300, "the text of a page with enough words to be used as it is " * 8)
    (full,) = _pages(document)
    monkeypatch.setattr(ingest, "MAX_PAGE_PIXELS", full.width * full.height // 4)
    with caplog.at_level(logging.WARNING):
        (page,) = _pages(document)

    assert page.width * page.height <= ingest.MAX_PAGE_PIXELS
    assert page.width == pytest.approx(full.width / 2, abs=2)
    assert full.text_lines and len(page.text_lines) == len(full.text_lines)
    assert page.text_lines[-1].bbox.y == pytest.approx(full.text_lines[-1].bbox.y / 2, abs=2)
    assert "PDF page 1 is very large" in caplog.text
    # The review pane draws the page too, and has the same limit.
    shown = Image.open(io.BytesIO(page_image(document, 1, dpi=300)))
    assert shown.width * shown.height <= ingest.MAX_PAGE_PIXELS


def test_bytes_before_the_header_do_not_hide_a_pdf() -> None:
    document = b"\r\njunk\r\n" + _pdf(72, 144)

    (page,) = _pages(document)

    assert (page.width, page.height) == (300, 600)
    assert Image.open(io.BytesIO(page_image(document, 1))).size == (150, 300)
    created = SearchablePdfExporter.create(document)
    assert isinstance(created, Ok) or "not a PDF" not in str(created.error)
    # The API stays strict, and says so.
    refused = validate_upload(document, "book.pdf", 10_000)
    assert isinstance(refused, Err) and "does not match" in str(refused.error)
    assert not is_pdf(b"x" * 1024 + b"%PDF-1.7")


# ------------------------------------------------------------------- despeckle


def _ink(pixels: "np.ndarray") -> int:
    return int((pixels < 128).sum())


@pytest.mark.parametrize("path", _CORPUS, ids=lambda path: path.stem)
def test_despeckle_is_unchanged_on_pages_at_300_dpi(path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < 6
    small[0] = False
    expected = gray.copy()
    expected[small[labels]] = 255

    result = DespeckleProcessor().process(_pages(path.read_bytes())[0], _CONTEXT)

    assert isinstance(result, Ok)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(result.value.content))), expected)


@pytest.mark.parametrize("dpi", [300, 150, 100])
def test_despeckle_keeps_the_marks_of_a_clean_line(dpi: int) -> None:
    cv2 = pytest.importorskip("cv2")
    zoom = dpi / 300
    line = np.full((round(180 * zoom), round(900 * zoom)), 255, dtype=np.uint8)
    for n in range(12):  # a letter body, and above it a mark of 7 x 7 pixels at 300 DPI
        left, top = round((30 + n * 70) * zoom), round(90 * zoom)
        line[top : top + round(20 * zoom), left : left + round(15 * zoom)] = 0
        mark, high = round(7 * zoom), round(70 * zoom)
        line[high : high + mark, left : left + mark] = 0
    dirty = line.copy()
    dirty[3, ::40] = 0  # single pixels

    for page in (line, dirty):
        encoded = cv2.imencode(".png", page)[1].tobytes()
        result = DespeckleProcessor().process(_pages(encoded)[0], _CONTEXT)
        assert isinstance(result, Ok)
        cleaned = np.asarray(Image.open(io.BytesIO(result.value.content)))
        assert np.array_equal(cleaned, line)
