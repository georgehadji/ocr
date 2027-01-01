from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass
from typing import Any, Iterator

from omniocr.domain.errors import IngestError
from omniocr.domain.models import OCRLine, PageWarning, Script, UnreadablePage
from omniocr.infrastructure.text_layer import extract_text_layer, text_layer_warnings

# Render resolution for every PDF page entering the pipeline. Tesseract and
# Kraken need this for box-grounded recognition; downstream consumers that do
# not (the VLM) downscale from it rather than re-deriving a number. Prose that
# quotes a DPI figure should cite this constant, not restate the digits.
RENDER_DPI = 300
# PDF user-space unit: 1/72 inch. Fixed by the PDF spec, not a tuning knob.
_PDF_POINTS_PER_INCH = 72
# The most pixels one page may have. An A0 sheet at ``RENDER_DPI`` has about 140
# million, so real pages keep their resolution. Kept below the 179 million at which
# Pillow, with which the engines open a page, refuses an image.
MAX_PAGE_PIXELS = 150_000_000
# A PDF reader accepts other bytes before the header, within this many.
_PDF_HEADER_WITHIN = 1024
# PNG, JPEG, TIFF and BigTIFF in both byte orders, JPEG 2000, GIF, BMP and WebP.
_IMAGE_STARTS = (
    b"\x89PNG",
    b"\xff\xd8\xff",
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
    b"\x00\x00\x00\x0cjP",
    b"GIF8",
    b"BM",
    b"RIFF",
)
_EXIF_ORIENTATION = 0x0112

_LOG = logging.getLogger("omniocr.ingest")


def is_pdf(data: bytes) -> bool:
    """Whether ``data`` is a PDF, also when a few other bytes stand before its header.

    An image can hold the same bytes, in a comment for example, and stays an image.
    """
    return b"%PDF-" in data[:_PDF_HEADER_WITHIN] and not data.startswith(_IMAGE_STARTS)


def page_dpi(page: Any, dpi: int = RENDER_DPI) -> int:
    """``dpi``, or the lower one at which this PDF page has ``MAX_PAGE_PIXELS``."""
    square_inches = page.rect.width * page.rect.height / _PDF_POINTS_PER_INCH**2
    if square_inches * dpi**2 <= MAX_PAGE_PIXELS:
        return dpi
    return max(1, int(math.sqrt(MAX_PAGE_PIXELS / square_inches)))


@dataclass(frozen=True, slots=True)
class ImagePage:
    number: int
    content: bytes
    width: int
    height: int
    # Lines read from the PDF's own embedded text, when that text passes the
    # coverage gate in ``text_layer`` (docs/TEXT_LAYER_PLAN.md). Empty for
    # every scan and every image, which is the overwhelmingly common case.
    #
    # Additive with a default, so ``frozen``/``slots`` survive and every
    # existing construction site keeps working — the pattern
    # ``OCRLine.agreement`` used for A5. It is deliberately *not* added to the
    # ``RawPage`` protocol: that is structural with four implementations, and
    # only the PDF source can ever populate this.
    text_lines: tuple[OCRLine, ...] = ()
    # What a person should know about ``text_lines``.
    warnings: tuple[PageWarning, ...] = ()


class DocumentPageSource:
    """Lazily yield raster pages from a PDF or a single image document.

    A PDF page is always rasterised, even when its embedded text layer is used.
    The image is what a human reviews the text against (CLAUDE.md rule 1), and
    rendering is not the dominant cost of a run — recognition is. Skipping it
    would trade an unmeasured saving for a review UI with nothing to show.
    """

    def __init__(self, text_layer: bool = True, script: Script = Script.UNKNOWN) -> None:
        # The measurement escape hatch, not a feature toggle. The CER gate has
        # to be able to force recognition on a page that has a usable layer, or
        # it goes blind on mixed documents exactly the way it was blind to
        # preprocessing before A3 — a recognition regression on a born-digital
        # page would be invisible because recognition never ran.
        self._text_layer = text_layer
        # Stamped onto text-layer lines. These skip layout, which is where
        # the recognized path gets its script, so the composition root has
        # to pass the same value it configures the layout analyzer with or
        # the lexicon checks find no entry for the line and stay silent.
        self._script = script

    def stream(self, document: bytes) -> Iterator[ImagePage | UnreadablePage]:
        if is_pdf(document):
            yield from self._stream_pdf(document)
            return
        yield from self._stream_image(document)

    def _stream_pdf(self, document: bytes) -> Iterator[ImagePage | UnreadablePage]:
        # Opening the file is one failure: nothing can be read from it. A page
        # that fails after that is its own failure, so one bad page does not
        # end the book.
        try:
            import fitz

            pdf = fitz.open(stream=document, filetype="pdf")
            count = len(pdf)
        except Exception as exc:
            raise IngestError(f"PDF ingestion failed: {exc}") from exc
        try:
            for number in range(1, count + 1):
                try:
                    yield self._pdf_page(pdf, number)
                except Exception as exc:
                    yield UnreadablePage(number, f"PDF page {number} could not be read: {exc}")
        finally:
            pdf.close()

    def _pdf_page(self, pdf: Any, number: int) -> ImagePage:
        import fitz

        page = pdf[number - 1]
        dpi = page_dpi(page)
        if dpi < RENDER_DPI:
            _LOG.warning(
                "PDF page %d is very large: read at %d DPI, not %d", number, dpi, RENDER_DPI
            )
        # Gated while the page is already open, so this costs no extra I/O and
        # 9.9 ms on a page that rejects.
        text_lines = extract_text_layer(page, dpi, self._script) if self._text_layer else ()
        zoom = dpi / _PDF_POINTS_PER_INCH
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return ImagePage(
            number,
            pixmap.tobytes("png"),
            pixmap.width,
            pixmap.height,
            text_lines,
            text_layer_warnings(text_lines),
        )

    @staticmethod
    def _stream_image(document: bytes) -> Iterator[ImagePage | UnreadablePage]:
        """One page per frame: a multi-page TIFF is a book, not one image."""
        image, frames = _open_image(document)
        for number in range(1, frames + 1):
            yield _image_frame(document, image, frames, number)


def _open_image(document: bytes) -> tuple[Any, int]:
    """The image and its number of pages. Nothing is decoded yet.

    The image is None when it is a single page so large that Pillow refuses it.
    """
    try:
        from PIL import Image, TiffImagePlugin

        try:
            image = Image.open(io.BytesIO(document))
        except Image.DecompressionBombError:
            # Pillow judges a file by its first page. The others of a TIFF may be fine.
            try:
                image = TiffImagePlugin.TiffImageFile(io.BytesIO(document))
            except SyntaxError:
                return None, 1
        # The second image of an MPO file, which some phones write, is a preview or the
        # other eye of a 3D photo, not a page.
        return image, 1 if image.format == "MPO" else getattr(image, "n_frames", 1)
    except Exception as exc:
        raise IngestError(f"image ingestion failed: {exc}") from exc


def _image_frame(
    document: bytes, image: Any, frames: int, number: int
) -> ImagePage | UnreadablePage:
    try:
        if image is None:
            raise ValueError(f"it has more than {MAX_PAGE_PIXELS} pixels")
        image.seek(number - 1)
        if image.width * image.height > MAX_PAGE_PIXELS:
            raise ValueError(
                f"{image.width} x {image.height} is more than {MAX_PAGE_PIXELS} pixels"
            )
        frame = _normalized(image)
        if frame is image and frames <= 1:
            return ImagePage(1, document, image.width, image.height)
        # shortcut: modes PNG cannot hold (CMYK) are read as RGB.
        if frame.mode not in ("1", "L", "P", "RGB", "RGBA"):
            frame = frame.convert("RGB")
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
        return ImagePage(number, buffer.getvalue(), frame.width, frame.height)
    except Exception as exc:
        return UnreadablePage(number, f"image frame {number} could not be read: {exc}")


def _normalized(image: Any) -> Any:
    """``image`` as a reader sees it: upright, 8 bits deep, on white paper.

    The same object when it is all that already. The engines and OpenCV open a page
    each in their own way, and none of them does these three steps.
    """
    from PIL import Image, ImageOps

    if image.getexif().get(_EXIF_ORIENTATION, 1) != 1:
        image.load()  # Pillow turns a TIFF itself here, and then drops the tag
        image = ImageOps.exif_transpose(image)
    if image.mode.startswith(("I", "F")):
        image = _eight_bits(image)
    if "transparency" in image.info or image.getbands()[-1] in ("A", "a"):
        rgba = image.convert("RGBA")
        if rgba.getchannel("A").getextrema()[0] < 255:
            paper = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(paper, rgba).convert("RGB")
    return image


def _eight_bits(image: Any) -> Any:
    """A deep image scaled to 0-255 by its own maximum.

    A 12-bit scan is stored in 16 bits, and dividing by 256 would leave it almost black.
    """
    if image.mode.startswith("I"):
        deep = image.convert("I").convert("F")
    else:
        import numpy as np
        from PIL import Image

        values = np.asarray(image, dtype=np.float32)
        finite = values[np.isfinite(values)]
        # Where a value is missing there is nothing to read: paper, not ink.
        paper = float(finite.max()) if finite.size else 0.0
        deep = Image.fromarray(np.nan_to_num(values, nan=paper, posinf=paper, neginf=paper))
    low, high = deep.getextrema()
    low = min(low, 0)  # black is 0, unless the values go below it
    scale = 255 / ((high - low) or 1)
    gray = deep.point(lambda value: value * scale + (0.5 - low * scale)).convert("L")
    gray.info.pop("transparency", None)  # it names a value of the old scale
    return gray


def image_page(document: bytes, number: int) -> ImagePage | UnreadablePage:
    """Page ``number`` of an image document, without reading the pages before it."""
    image, frames = _open_image(document)
    if not 1 <= number <= frames:
        return UnreadablePage(number, f"the image has {frames} pages")
    return _image_frame(document, image, frames, number)


__all__ = [
    "MAX_PAGE_PIXELS",
    "RENDER_DPI",
    "DocumentPageSource",
    "ImagePage",
    "image_page",
    "is_pdf",
    "page_dpi",
]
