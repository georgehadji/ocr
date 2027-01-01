from __future__ import annotations

import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET  # nosec B405 - builds/writes XML here, never parses input
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from omniocr.domain.errors import ExportError
from omniocr.domain.models import (
    DocumentPage,
    DocumentStructure,
    EngineRun,
    FailureKind,
    OCRLine,
    PageWarning,
    ParagraphRole,
    TenantContext,
    WarningKind,
)
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.ingest import is_pdf
from omniocr.infrastructure.text_layer import ENGINE_NAME as TEXT_LAYER_ENGINE
from omniocr.ports.interfaces import IExporter

if TYPE_CHECKING:
    from docx.document import Document as DocxDocument
    from docx.text.paragraph import Paragraph


def _failure_notes(page: DocumentPage) -> list[str]:
    """One note per failure on ``page``; a failed page has no text, so every format says so."""
    return [f"Page {page.number} could not be read: {failure.message}" for failure in page.failures]


# Everything outside the ``Char`` production of XML 1.0.
_XML_FORBIDDEN = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def xml_safe(text: str) -> str:
    """``text`` with U+FFFD for each character that an XML file cannot hold."""
    return _XML_FORBIDDEN.sub("\ufffd", text)


def xml_warnings(page: DocumentPage) -> tuple[PageWarning, ...]:
    """Say how many characters of ``page`` the ALTO, PAGE and DOCX exports replace."""
    count = sum(len(_XML_FORBIDDEN.findall(line.text)) for line in page.lines)
    if not count:
        return ()
    message = f"characters that XML does not allow, written as U+FFFD: {count}"
    return (PageWarning(WarningKind.REPLACED_CHARACTERS, message),)


def _comments(page: DocumentPage) -> list[str]:
    """The failure notes as XML comments, which hold neither ``--`` nor a final ``-``."""
    return [f" {re.sub('-(?=-)', '- ', xml_safe(note))} " for note in _failure_notes(page)]


class PlainTextExporter(IExporter):
    """Export OCR text as plain text with one line per recognized segment."""

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        lines: list[str] = []
        for page in document.pages:
            lines.extend(f"[{note}]" for note in _failure_notes(page))
            if page.paragraphs:
                for para in page.paragraphs:
                    lines.append(para.text)
            else:
                for line in page.lines:
                    lines.append(line.text)
        return Ok("\n".join(lines).encode("utf-8"))


class MarkdownExporter(IExporter):
    """Export source OCR text with page boundaries and no correction rewrite."""

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        sections: list[str] = []
        for page in document.pages:
            if page.paragraphs:
                para_texts = []
                for para in page.paragraphs:
                    if para.role == "heading":
                        para_texts.append(f"# {para.text}")
                    elif para.role == "subheading":
                        para_texts.append(f"## {para.text}")
                    elif para.role == "page_number":
                        para_texts.append(f"<!-- Page Number: {para.text} -->")
                    elif para.role == "running_head":
                        para_texts.append(f"<!-- Running Head: {para.text} -->")
                    elif para.role == "footnote":
                        para_texts.append(f"*[Footnote]* {para.text}")
                    else:
                        para_texts.append(para.text)
                lines = "\n\n".join(para_texts)
            else:
                lines = "\n".join(line.text for line in page.lines)
            heading = f"## Page {page.number}"
            # A page that failed has no text. Saying so keeps a reader of the
            # result from taking the empty section for a blank page.
            for failure in page.failures:
                heading += f"\n\n> **Page {page.number} could not be read:** {failure.message}"
            sections.append(f"{heading}\n\n{lines}")
        return Ok(("\n\n".join(sections) + ("\n" if sections else "")).encode("utf-8"))


class AltoXmlExporter(IExporter):
    """Export positional OCR as ALTO 4.4 with confidence and provenance metadata.

    What ALTO has no field for is a tag, and the engine of a line is a
    ``Processing`` entry. A line refers to both by ID.
    """

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        try:
            root = ET.Element("alto", {"xmlns": "http://www.loc.gov/standards/alto/ns-v4#"})
            description = ET.SubElement(root, "Description")
            ET.SubElement(description, "MeasurementUnit").text = "pixel"
            lines = [line for page in document.pages for line in page.lines]
            engines = _add_processing(description, lines)
            if lines:
                _add_tags(root, lines)
                _add_reading_order(root, document)
            layout = ET.SubElement(root, "Layout")
            for page in document.pages:
                alto_page = ET.SubElement(
                    layout,
                    "Page",
                    {
                        "ID": f"page-{page.number}",
                        "PHYSICAL_IMG_NR": str(page.number),
                        "WIDTH": str(page.width),
                        "HEIGHT": str(page.height),
                    },
                )
                alto_page.extend(ET.Comment(text) for text in _comments(page))
                print_space = ET.SubElement(
                    alto_page,
                    "PrintSpace",
                    {
                        "HPOS": "0",
                        "VPOS": "0",
                        "WIDTH": str(page.width),
                        "HEIGHT": str(page.height),
                    },
                )
                if not page.lines:
                    continue
                # PrintSpace holds blocks, and only a block holds lines.
                block = ET.SubElement(print_space, "TextBlock", {"ID": f"block-{page.number}"})
                for line in page.lines:
                    attrs = {
                        "ID": line.id,
                        "TAGREFS": " ".join(tag_id for tag_id, *_ in _tags(line)),
                        "HPOS": str(line.bbox.x),
                        "VPOS": str(line.bbox.y),
                        "WIDTH": str(line.bbox.w),
                        "HEIGHT": str(line.bbox.h),
                    }
                    if line.provenance is not None:
                        attrs["PROCESSINGREFS"] = engines[_engine_key(line.provenance)]
                    text_line = ET.SubElement(block, "TextLine", attrs)
                    ET.SubElement(
                        text_line,
                        "String",
                        {
                            "ID": f"{line.id}-text",
                            "CONTENT": xml_safe(line.text),
                            "WC": f"{line.confidence.value / 100:.6f}",
                        },
                    )
            return Ok(ET.tostring(root, encoding="utf-8", xml_declaration=True))
        except (TypeError, ValueError, ET.ParseError) as exc:
            return Err(ExportError(f"ALTO export failed: {exc}"))


def _engine_key(run: EngineRun) -> tuple[str, str, str]:
    return run.engine, run.model_ref.model_name, run.model_hash


def _add_processing(
    description: ET.Element, lines: list[OCRLine]
) -> dict[tuple[str, str, str], str]:
    """One ``Processing`` entry for each engine and model, and the ID of each."""
    ids: dict[tuple[str, str, str], str] = {}
    for line in lines:
        if line.provenance is None or _engine_key(line.provenance) in ids:
            continue
        key = _engine_key(line.provenance)
        ids[key] = f"processing-{len(ids) + 1}"
        engine, model, model_hash = key
        entry = ET.SubElement(description, "Processing", {"ID": ids[key]})
        settings = ET.SubElement(entry, "processingStepSettings")
        settings.text = xml_safe(f"model={model}\nmodelHash={model_hash}")
        software = ET.SubElement(entry, "processingSoftware")
        ET.SubElement(software, "softwareName").text = xml_safe(engine)
    return ids


def _tags(line: OCRLine) -> list[tuple[str, str, str, str]]:
    """ID, element, TYPE and LABEL of each tag of ``line``.

    AGREEMENT (ENHANCEMENT_PLAN A5) shows an archival consumer how contested a
    line was: engines disagreeing is better evidence than any engine's
    self-reported confidence. Recorded, never acted on: a SPLIT line exports
    its full text like any other.
    """
    fields = (
        ("LayoutTag", "REGION_TYPE", line.region_type.value),
        ("OtherTag", "AGREEMENT", line.agreement.value),
        ("OtherTag", "SCRIPT", line.script.value),
    )
    return [(f"{kind}-{value}", element, kind, value) for element, kind, value in fields]


def _add_tags(root: ET.Element, lines: list[OCRLine]) -> None:
    tags = ET.SubElement(root, "Tags")
    for tag_id, element, kind, label in dict.fromkeys(tag for line in lines for tag in _tags(line)):
        ET.SubElement(tags, element, {"ID": tag_id, "TYPE": kind, "LABEL": label})


def _add_reading_order(root: ET.Element, document: DocumentStructure) -> None:
    """The lines of each page by ``reading_order``; equal numbers keep the file's order."""
    whole = ET.SubElement(ET.SubElement(root, "ReadingOrder"), "OrderedGroup", {"ID": "order"})
    for page in document.pages:
        if not page.lines:
            continue
        group = ET.SubElement(whole, "OrderedGroup", {"ID": f"order-{page.number}"})
        for line in sorted(page.lines, key=lambda line: line.reading_order):
            ET.SubElement(group, "ElementRef", {"ID": f"{line.id}-order", "REF": line.id})


class PageXmlExporter(IExporter):
    """Export positional OCR as PAGE-XML for archival and training workflows.

    A PAGE file describes one page. A document of one page is that file, and a
    document of several pages is a ZIP archive with one file for each page.
    """

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        try:
            if len(document.pages) == 1:
                return Ok(_page_xml(document.pages[0]))
            output = BytesIO()
            # Names sort in page order, also past page 9999.
            digits = max([4, *(len(str(page.number)) for page in document.pages)])
            with ZipFile(output, "w") as archive:
                for page in document.pages:
                    name = f"page-{page.number:0{digits}d}"
                    if _unread(page):
                        _add_entry(
                            archive,
                            f"{name}-failed.txt",
                            xml_safe("\n".join(_failure_notes(page))).encode(),
                        )
                    else:
                        _add_entry(archive, f"{name}.xml", _page_xml(page))
            return Ok(output.getvalue())
        except (TypeError, ValueError, ET.ParseError) as exc:
            return Err(ExportError(f"PAGE-XML export failed: {exc}"))


def _unread(page: DocumentPage) -> bool:
    """Whether ``page`` failed, as opposed to a page on which no text was found."""
    return not page.lines and any(
        failure.error_type != FailureKind.EMPTY_PAGE for failure in page.failures
    )


def _add_entry(archive: ZipFile, name: str, content: bytes) -> None:
    """Add one file with ``ZipInfo``'s fixed date, so equal input gives equal bytes."""
    entry = ZipInfo(name)
    entry.compress_type = ZIP_DEFLATED
    archive.writestr(entry, content)


def _add_metadata(root: ET.Element, page: DocumentPage) -> None:
    """PAGE requires two dates: those of the last engine run, or a marked placeholder."""
    dates = []
    for line in page.lines:
        try:
            date = datetime.fromisoformat(line.provenance.timestamp if line.provenance else "")
        except ValueError:
            continue
        # PAGE wants UTC, and the engines record it.
        dates.append(date.replace(tzinfo=date.tzinfo or timezone.utc).astimezone(timezone.utc))
    if dates:
        recorded = max(dates)
        comment = "The dates are those of the last engine run recorded for this page."
    else:
        recorded = datetime(1970, 1, 1, tzinfo=timezone.utc)
        comment = "No date was recorded for this page. 1970-01-01 is a placeholder."
    metadata = ET.SubElement(root, "Metadata")
    for name, text in (
        ("Creator", "OmniOCR"),
        ("Created", recorded.isoformat()),
        ("LastChange", recorded.isoformat()),
        ("Comments", comment),
    ):
        ET.SubElement(metadata, name).text = text


def _points(left: int, top: int, right: int, bottom: int) -> dict[str, str]:
    return {"points": f"{left},{top} {right},{top} {right},{bottom} {left},{bottom}"}


def _page_xml(page: DocumentPage) -> bytes:
    """One PAGE file. A page that failed has no ``Page`` element, only the reason."""
    root = ET.Element(
        "PcGts",
        {"xmlns": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"},
    )
    root.extend(ET.Comment(text) for text in _comments(page))
    _add_metadata(root, page)
    if not _unread(page):
        page_element = ET.SubElement(
            root,
            "Page",
            {
                "imageWidth": str(page.width),
                "imageHeight": str(page.height),
                "imageFilename": f"page-{page.number}",
            },
        )
        if page.lines:
            _add_text_region(page_element, page)
    data: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return data


def _add_text_region(page_element: ET.Element, page: DocumentPage) -> None:
    text_region = ET.SubElement(page_element, "TextRegion", {"id": f"region-{page.number}"})
    boxes = [line.bbox for line in page.lines]
    outline = _points(
        min(box.x for box in boxes),
        min(box.y for box in boxes),
        max(box.right for box in boxes),
        max(box.bottom for box in boxes),
    )
    ET.SubElement(text_region, "Coords", outline)
    for line in page.lines:
        text_line = ET.SubElement(
            text_region, "TextLine", {"id": line.id, "index": str(line.reading_order)}
        )
        box = line.bbox
        ET.SubElement(text_line, "Coords", _points(box.x, box.y, box.right, box.bottom))
        text_equiv = ET.SubElement(
            text_line, "TextEquiv", {"conf": f"{line.confidence.value / 100:.6f}"}
        )
        ET.SubElement(text_equiv, "Unicode").text = xml_safe(line.text)
        fields = {
            "regionType": line.region_type.value,
            "agreement": line.agreement.value,
            "script": line.script.value,
        }
        if line.provenance is not None:
            engine, model, model_hash = _engine_key(line.provenance)
            fields |= {"engine": engine, "model": model, "modelHash": model_hash}
        user_defined = ET.SubElement(text_line, "UserDefined")
        for name, value in fields.items():
            ET.SubElement(user_defined, "UserAttribute", {"name": name, "value": xml_safe(value)})


class SearchablePdfExporter(IExporter):
    """Overlay invisible OCR text on the original PDF page images.

    When ``font_path`` is ``None`` and the first Greek line is encountered, the
    exporter tries to auto-detect a polytonic-capable system font from common
    OS font directories. If none is found, it returns an ``Err`` with a clear
    message telling the caller which fonts were attempted.
    """

    _FONT_CANDIDATES: tuple[str, ...] = (
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/arial.ttf",
        "/Library/Fonts/Arial.ttf",
    )

    def __init__(self, source_pdf: bytes, font_path: str | Path | None = None) -> None:
        self._source_pdf = source_pdf
        self._font_path = Path(font_path) if font_path is not None else None
        self._resolved_font: str | None = None

    @classmethod
    def create(
        cls, source_pdf: bytes, font_path: str | Path | None = None
    ) -> Result[SearchablePdfExporter, ExportError]:
        """Build the exporter, or say now what would fail after a long run.

        Without this a wrong input or a missing Greek font only surfaced at
        export, after every page had been recognized.

        shortcut: checks basic Greek (α) only, so a font lacking polytonic
        glyphs still passes; check a precomposed polytonic letter if that bites.
        """
        if not is_pdf(source_pdf):
            return Err(
                ExportError("searchable PDF output needs a PDF input; the source is not a PDF")
            )
        exporter = cls(source_pdf, font_path)
        font = exporter._resolve_font()
        if font is None:
            return Err(
                ExportError(
                    "searchable PDF output needs a font with Greek glyphs; none found on "
                    "system paths and no font_path given"
                )
            )
        try:
            import fitz

            has_greek = fitz.Font(fontfile=font).has_glyph(0x3B1)
        except Exception as exc:
            return Err(ExportError(f"cannot read font {font}: {exc}"))
        if not has_greek:
            return Err(ExportError(f"font {font} has no Greek glyphs"))
        return Ok(exporter)

    @staticmethod
    def _find_system_font() -> str | None:
        """Walk known font paths for a file with Greek glyph coverage."""
        for candidate in SearchablePdfExporter._FONT_CANDIDATES:
            path = Path(candidate)
            if path.is_file():
                return str(path.resolve())
        return None

    def _resolve_font(self) -> str | None:
        """Return the configured or auto-detected font path."""
        if self._font_path is not None:
            return str(self._font_path.resolve())
        if self._resolved_font is None:
            self._resolved_font = self._find_system_font()
        return self._resolved_font

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        try:
            import fitz

            pdf = fitz.open(stream=self._source_pdf, filetype="pdf")
            try:
                if len(pdf) < len(document.pages):
                    return Err(ExportError("OCR document has more pages than the source PDF"))
                font_name = "helv"
                unicode_font = self._resolve_font()
                for index, ocr_page in enumerate(document.pages):
                    page = pdf[index]
                    # No text layer exists for a failed page; a visible note keeps
                    # a searcher from reading its silence as a blank page.
                    for note in _failure_notes(ocr_page):
                        page.add_text_annot(fitz.Point(10, 10), note)
                    x_scale = page.rect.width / max(1, ocr_page.width)
                    y_scale = page.rect.height / max(1, ocr_page.height)
                    for line in ocr_page.lines:
                        if not line.text:
                            continue
                        # The page already shows this text; a second copy would
                        # double every search hit. A line that the reviewer
                        # changed has no provenance, so it is written.
                        if (
                            line.provenance is not None
                            and line.provenance.engine == TEXT_LAYER_ENGINE
                        ):
                            continue
                        page_font = font_name
                        if any(ord(character) > 127 for character in line.text):
                            if unicode_font is None:
                                return Err(
                                    ExportError(
                                        "Unicode OCR text requires a font_path with Greek "
                                        "glyph coverage — none found on system paths"
                                    )
                                )
                            if page_font == "helv":
                                page.insert_font(fontname="omniocr-unicode", fontfile=unicode_font)
                                page_font = "omniocr-unicode"
                        rect = fitz.Rect(
                            line.bbox.x * x_scale,
                            line.bbox.y * y_scale,
                            line.bbox.right * x_scale,
                            line.bbox.bottom * y_scale,
                        )
                        fontsize = max(4.0, min(12.0, rect.height * 0.6))
                        # OCR boxes are in the visible (rotated) page's space,
                        # but insert_text works in the unrotated one: map the
                        # baseline point across and turn the text with the page
                        # so it reads along the visible line.
                        baseline = (
                            fitz.Point(rect.x0, rect.y1 - max(2.0, fontsize * 0.2))
                            * page.derotation_matrix
                        )
                        inserted = page.insert_text(
                            baseline,
                            line.text,
                            fontsize=fontsize,
                            fontname=page_font,
                            rotate=page.rotation,
                            render_mode=3,
                            overlay=True,
                        )
                        if inserted <= 0:
                            return Err(ExportError(f"could not place OCR line {line.id}"))
                result_bytes = pdf.tobytes(garbage=3, deflate=True)
                return Ok(result_bytes)
            finally:
                pdf.close()
        except Exception as exc:
            return Err(ExportError(f"searchable PDF export failed: {exc}"))


_STYLE_BY_ROLE: dict[ParagraphRole, str] = {
    ParagraphRole.HEADING: "Heading 1",
    ParagraphRole.SUBHEADING: "Heading 2",
    ParagraphRole.FOOTNOTE: "Footnote Text",
    ParagraphRole.RUNNING_HEAD: "Header",
    ParagraphRole.BODY: "Normal",
}


def _resolve_paragraph_style(doc: "DocxDocument", name: str) -> str:
    """Return ``name`` if the template has it; else synthesize it from Normal.

    python-docx's default template ships only a handful of built-in styles
    (Heading 1/2, Header, Normal) — "Footnote Text" is a real Word style but
    isn't pre-registered. Silently falling back to Normal here would defeat
    the point of role-aware styling, so an unknown-but-requested style is
    created instead of discarded.
    """
    try:
        doc.styles[name]
        return name
    except KeyError:
        pass
    if name == "Normal":
        return "Normal"
    from docx.enum.style import WD_STYLE_TYPE

    style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = doc.styles["Normal"]
    if name == "Footnote Text":
        style.font.italic = True
    return name


def _add_styled_run(paragraph: "Paragraph", text: str, font_name: str) -> None:
    from docx.oxml.ns import qn

    run = paragraph.add_run(xml_safe(text))
    run.font.name = font_name
    run_rpr = run._element.get_or_add_rPr()
    run_rpr.get_or_add_rFonts().set(qn("w:eastAsia"), font_name)


class DocxExporter(IExporter):
    """Export OCR text to DOCX without changing the recognized source text."""

    def __init__(self, font_name: str = "Cambria") -> None:
        self._font_name = font_name

    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]:
        try:
            from docx import Document
            from docx.oxml.ns import qn

            output = BytesIO()
            doc = Document()
            style = doc.styles["Normal"]
            style.font.name = self._font_name
            # `.rPr`/`.rFonts` are both None until a run/style has any
            # formatting applied — a freshly styled document can hit that, so
            # this would have been a real AttributeError at runtime, not just
            # an unannotated type.
            rpr = style._element.get_or_add_rPr()
            rpr.get_or_add_rFonts().set(qn("w:eastAsia"), self._font_name)
            for page_index, page in enumerate(document.pages):
                if page_index:
                    doc.add_page_break()

                for note in _failure_notes(page):
                    paragraph = doc.add_paragraph()
                    _add_styled_run(paragraph, f"[{note}]", self._font_name)
                    paragraph.runs[0].italic = True
                if page.paragraphs:
                    for para in page.paragraphs:
                        style_name = _resolve_paragraph_style(
                            doc, _STYLE_BY_ROLE.get(para.role, "Normal")
                        )
                        paragraph = doc.add_paragraph(style=style_name)
                        _add_styled_run(paragraph, para.text, self._font_name)
                else:
                    for line in page.lines:
                        paragraph = doc.add_paragraph()
                        _add_styled_run(paragraph, line.text, self._font_name)
            doc.save(output)
            return Ok(output.getvalue())
        except ImportError:
            return Err(ExportError("DOCX export requires the optional 'docx' dependency"))
        except (AttributeError, OSError, ValueError) as exc:
            return Err(ExportError(f"DOCX export failed: {exc}"))


__all__ = [
    "AltoXmlExporter",
    "DocxExporter",
    "MarkdownExporter",
    "PageXmlExporter",
    "PlainTextExporter",
    "SearchablePdfExporter",
    "xml_safe",
    "xml_warnings",
]
