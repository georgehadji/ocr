from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    EngineRun,
    ModelRef,
    OCRLine,
    OCRParagraph,
    PageFailure,
    ParagraphRole,
    RegionType,
    Script,
    TenantContext,
)
from omniocr.infrastructure.exporters import (
    AltoXmlExporter,
    DocxExporter,
    MarkdownExporter,
    PageXmlExporter,
    PlainTextExporter,
)
from omniocr.infrastructure.exporters import SearchablePdfExporter, xml_warnings
from omniocr.infrastructure.review import build_review_document, reviewed_document

_CONTEXT = TenantContext("o", "u", "desktop")


def test_docx_exporter_writes_a_package_with_requested_font() -> None:
    pytest.importorskip("docx")

    result = DocxExporter("New Athena Unicode").export(
        _document(), TenantContext("o", "u", "desktop")
    )

    assert result.is_ok()
    assert result.value.startswith(b"PK")


def test_page_xml_export_contains_coordinates_text_and_confidence() -> None:
    result = PageXmlExporter().export(_document(), TenantContext("o", "u", "desktop"))

    assert result.is_ok()
    root = ET.fromstring(result.value)
    text_line = next(element for element in root.iter() if element.tag.endswith("TextLine"))
    coords = next(element for element in root.iter() if element.tag.endswith("Coords"))
    unicode_element = next(element for element in root.iter() if element.tag.endswith("Unicode"))
    text_equiv = next(element for element in root.iter() if element.tag.endswith("TextEquiv"))
    user_attributes = {
        element.attrib["name"]: element.attrib["value"]
        for element in root.iter()
        if element.tag.endswith("UserAttribute")
    }
    assert text_line.attrib["id"] == "line-1"
    assert coords.attrib["points"] == "10,20 310,20 310,60 10,60"
    assert text_equiv.attrib["conf"] == "0.875000"
    assert unicode_element.text is not None
    assert user_attributes == {
        "regionType": "unknown",
        "agreement": "unknown",
        "script": "polytonic",
        "engine": "tesseract",
        "model": "ell",
        "modelHash": "hash-1",
    }


def _document() -> DocumentStructure:
    run = EngineRun(
        engine="tesseract",
        model_ref=ModelRef("tesseract", "ell", "hash-1"),
        model_hash="hash-1",
        params=(),
        timestamp="2026-01-01T00:00:00Z",
    )
    line = OCRLine(
        id="line-1",
        text="Ἑλληνικά & λόγος",
        confidence=Confidence(87.5),
        bbox=BBox(10, 20, 300, 40),
        script=Script.POLYTONIC,
        provenance=run,
    )
    return DocumentStructure((DocumentPage(1, 600, 800, (line,)),))


def test_markdown_export_preserves_unicode_and_page_heading() -> None:
    result = MarkdownExporter().export(_document(), TenantContext("o", "u", "desktop"))

    assert result.is_ok()
    assert result.value.decode("utf-8") == "## Page 1\n\nἙλληνικά & λόγος\n"


def test_markdown_export_says_when_a_page_could_not_be_read() -> None:
    """An empty section otherwise reads as a blank page."""
    failed = DocumentPage(
        2, 600, 800, (), failures=(PageFailure(error_type="EngineError", message="boom"),)
    )
    document = DocumentStructure((*_document().pages, failed))

    text = MarkdownExporter().export(document, TenantContext("o", "u", "desktop")).value.decode()

    assert "## Page 2\n\n> **Page 2 could not be read:** boom" in text
    assert "could not be read" not in text.split("## Page 2")[0]


def _document_with_failed_page() -> DocumentStructure:
    failed = DocumentPage(
        2, 600, 800, (), failures=(PageFailure(error_type="EngineError", message="boom"),)
    )
    return DocumentStructure((*_document().pages, failed))


def test_plain_text_export_says_when_a_page_could_not_be_read() -> None:
    text = PlainTextExporter().export(_document_with_failed_page(), _CONTEXT).value.decode()

    assert text.splitlines() == ["Ἑλληνικά & λόγος", "[Page 2 could not be read: boom]"]


def test_docx_export_says_when_a_page_could_not_be_read() -> None:
    from io import BytesIO

    docx = pytest.importorskip("docx")
    data = DocxExporter().export(_document_with_failed_page(), _CONTEXT).value

    paragraphs = [p for p in docx.Document(BytesIO(data)).paragraphs if p.text]
    assert [p.text for p in paragraphs] == ["Ἑλληνικά & λόγος", "[Page 2 could not be read: boom]"]
    assert paragraphs[1].runs[0].italic is True


def test_searchable_pdf_export_says_when_a_page_could_not_be_read() -> None:
    fitz = pytest.importorskip("fitz")
    source = fitz.open()
    source.new_page(width=100, height=100)
    source.new_page(width=100, height=100)
    source_pdf = source.tobytes()
    source.close()

    result = SearchablePdfExporter(source_pdf).export(_document_with_failed_page(), _CONTEXT)

    output = fitz.open(stream=result.value, filetype="pdf")
    notes = [a.info["content"] for a in output[1].annots()]
    assert notes == ["Page 2 could not be read: boom"]
    assert list(output[0].annots()) == []
    output.close()


def test_alto_export_contains_geometry_confidence_and_provenance() -> None:
    result = AltoXmlExporter().export(_document(), TenantContext("o", "u", "desktop"))

    assert result.is_ok()
    root = ET.fromstring(result.value)
    page = next(element for element in root.iter() if element.tag.endswith("Page"))
    text_line = next(element for element in root.iter() if element.tag.endswith("TextLine"))
    string = next(element for element in root.iter() if element.tag.endswith("String"))
    assert page.attrib["WIDTH"] == "600"
    assert text_line.attrib["HPOS"] == "10"
    assert string.attrib["WC"] == "0.875000"
    assert text_line.attrib["PROCESSINGREFS"] == "processing-1"
    assert "REGION_TYPE-unknown" in text_line.attrib["TAGREFS"].split()
    assert string.attrib["CONTENT"] == "Ἑλληνικά & λόγος"


def test_searchable_pdf_export_adds_text_layer_to_original_pdf() -> None:
    fitz = __import__("pytest").importorskip("fitz")
    source = fitz.open()
    source.new_page(width=100, height=100)
    source_pdf = source.tobytes()
    source.close()

    result = SearchablePdfExporter(source_pdf).export(
        DocumentStructure(
            (
                DocumentPage(
                    1,
                    100,
                    100,
                    (
                        OCRLine(
                            "line-1",
                            "searchable text",
                            Confidence(90),
                            BBox(10, 10, 80, 20),
                        ),
                    ),
                ),
            )
        ),
        TenantContext("o", "u", "desktop"),
    )

    assert result.is_ok()
    output = fitz.open(stream=result.value, filetype="pdf")
    assert "searchable text" in output[0].get_text()
    output.close()


def test_searchable_pdf_auto_detects_or_requires_unicode_font() -> None:
    """Auto-detect a system font for Greek; fail only when none is available."""
    fitz = __import__("pytest").importorskip("fitz")
    source = fitz.open()
    source.new_page(width=100, height=100)
    source_pdf = source.tobytes()
    source.close()

    result = SearchablePdfExporter(source_pdf).export(
        DocumentStructure(
            (
                DocumentPage(
                    1,
                    100,
                    100,
                    (OCRLine("line-1", "ἄνθρωπος", Confidence(90), BBox(10, 10, 80, 20)),),
                ),
            )
        ),
        TenantContext("o", "u", "desktop"),
    )

    if result.is_ok():
        output = fitz.open(stream=result.value, filetype="pdf")
        assert "ἄνθρωπος" in output[0].get_text()
        output.close()
    else:
        assert "font_path" in str(result.error)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_searchable_pdf_text_lands_inside_its_box_on_rotated_pages(rotation: int) -> None:
    """OCR boxes are in the visible page's space, whatever the page's /Rotate."""
    fitz = pytest.importorskip("fitz")
    source = fitz.open()
    source.new_page(width=400, height=600).set_rotation(rotation)
    source_pdf = source.tobytes()
    source.close()
    visible_width, visible_height = (400, 600) if rotation in (0, 180) else (600, 400)
    box = BBox(100, 100, 200, 30)

    result = SearchablePdfExporter(source_pdf).export(
        DocumentStructure(
            (
                DocumentPage(
                    1,
                    visible_width,
                    visible_height,
                    (OCRLine("line-1", "HELLO", Confidence(90), box),),
                ),
            )
        ),
        TenantContext("o", "u", "desktop"),
    )

    assert result.is_ok()
    output = fitz.open(stream=result.value, filetype="pdf")
    page = output[0]
    [word] = [w for w in page.get_text("words") if w[4] == "HELLO"]
    # get_text reports the unrotated page; map it back to what a reader sees.
    seen = fitz.Rect(word[:4]) * page.rotation_matrix
    expected = fitz.Rect(box.x - 3, box.y - 3, box.right + 3, box.bottom + 3)
    output.close()
    assert expected.contains(seen), f"{seen} not inside {expected}"


def _pdf_bytes() -> bytes:
    fitz = pytest.importorskip("fitz")
    source = fitz.open()
    source.new_page(width=100, height=100)
    data = source.tobytes()
    source.close()
    return data


def test_searchable_pdf_create_rejects_a_source_that_is_not_a_pdf() -> None:
    result = SearchablePdfExporter.create(b"\x89PNG\r\n\x1a\n not a pdf")

    assert not result.is_ok()
    assert "not a PDF" in str(result.error)


def test_searchable_pdf_create_rejects_an_unreadable_font(tmp_path) -> None:
    result = SearchablePdfExporter.create(_pdf_bytes(), font_path=tmp_path / "missing.ttf")

    assert not result.is_ok()
    assert "cannot read font" in str(result.error)


def test_searchable_pdf_create_accepts_a_pdf_with_a_greek_font() -> None:
    if SearchablePdfExporter._find_system_font() is None:
        pytest.skip("no Greek-capable system font on this machine")

    assert SearchablePdfExporter.create(_pdf_bytes()).is_ok()


def _critical_page() -> DocumentPage:
    """Return a page with main text, apparatus, and scholia regions."""
    run = EngineRun(
        engine="tesseract",
        model_ref=ModelRef("tesseract", "ell", "hash-1"),
        model_hash="hash-1",
        params=(),
        timestamp="2026-01-01T00:00:00Z",
    )
    return DocumentPage(
        number=1,
        width=600,
        height=900,
        lines=(
            OCRLine(
                id="line-1",
                text="κεφάλαιον Α",
                confidence=Confidence(95.0),
                bbox=BBox(10, 10, 580, 30),
                script=Script.ANCIENT,
                region_type=RegionType.MAIN_TEXT,
                reading_order=1,
                provenance=run,
            ),
            OCRLine(
                id="line-2",
                text="τοῦτο τὸ κείμενον",
                confidence=Confidence(92.0),
                bbox=BBox(10, 50, 400, 25),
                script=Script.ANCIENT,
                region_type=RegionType.MAIN_TEXT,
                reading_order=2,
                provenance=run,
            ),
            OCRLine(
                id="line-3",
                text="cf. line 1 supra",
                confidence=Confidence(70.0),
                bbox=BBox(10, 600, 580, 20),
                script=Script.MODERN,
                region_type=RegionType.APPARATUS,
                reading_order=3,
                provenance=run,
            ),
            OCRLine(
                id="line-4",
                text="σχόλιον",
                confidence=Confidence(85.0),
                bbox=BBox(420, 50, 180, 30),
                script=Script.ANCIENT,
                region_type=RegionType.SCHOLIA,
                reading_order=4,
                provenance=run,
            ),
        ),
    )


def test_alto_export_region_type_and_reading_order_preserved() -> None:
    """ALTO export preserves region_type and reading_order for critical editions."""
    document = DocumentStructure(pages=(_critical_page(),))
    result = AltoXmlExporter().export(document, TenantContext("o", "u", "d"))

    assert result.is_ok()
    root = ET.fromstring(result.value)
    text_lines = list(root.iter() if root.tag.endswith("TextLine") else root.iter())

    text_lines = [
        elem
        for elem in root.iter()
        if elem.tag.endswith("TextLine")
        and elem.attrib.get("ID") in {"line-1", "line-2", "line-3", "line-4"}
    ]

    regions = {
        elem.attrib["ID"]: {
            tag.attrib["TYPE"]: tag.attrib["LABEL"]
            for tag in root.iter()
            if "LABEL" in tag.attrib and tag.attrib["ID"] in elem.attrib["TAGREFS"].split()
        }
        for elem in text_lines
    }
    order = [elem.attrib["REF"] for elem in root.iter() if elem.tag.endswith("ElementRef")]

    assert regions["line-1"]["REGION_TYPE"] == "main"
    assert regions["line-3"]["REGION_TYPE"] == "apparatus"
    assert regions["line-4"]["REGION_TYPE"] == "scholia"
    assert order == ["line-1", "line-2", "line-3", "line-4"]


def test_page_xml_export_region_type_preserved() -> None:
    """PAGE-XML export preserves region_type for critical editions."""
    document = DocumentStructure(pages=(_critical_page(),))
    result = PageXmlExporter().export(document, TenantContext("o", "u", "d"))

    assert result.is_ok()
    root = ET.fromstring(result.value)
    text_lines = [
        elem
        for elem in root.iter()
        if elem.tag.endswith("TextLine")
        and elem.attrib.get("id") in {"line-1", "line-2", "line-3", "line-4"}
    ]

    regions = {
        elem.attrib["id"]: field.attrib["value"]
        for elem in text_lines
        for field in elem.iter()
        if field.attrib.get("name") == "regionType"
    }

    assert regions["line-1"] == "main"
    assert regions["line-3"] == "apparatus"
    assert regions["line-4"] == "scholia"
    assert len(text_lines) == 4


def test_paragraph_aware_exports() -> None:
    """Verify that PlainText, Markdown, and Docx exporters handle paragraphs and roles correctly."""
    run = EngineRun(
        engine="tesseract",
        model_ref=ModelRef("tesseract", "ell", "hash-1"),
        model_hash="hash-1",
        params=(),
        timestamp="2026-01-01T00:00:00Z",
    )
    line1 = OCRLine(
        id="line-1",
        text="This is a heading",
        confidence=Confidence(90.0),
        bbox=BBox(10, 10, 200, 30),
        script=Script.MODERN,
        provenance=run,
    )
    line2 = OCRLine(
        id="line-2",
        text="This is body text.",
        confidence=Confidence(95.0),
        bbox=BBox(10, 50, 400, 25),
        script=Script.MODERN,
        provenance=run,
    )
    line3 = OCRLine(
        id="line-3",
        text="A footnote text.",
        confidence=Confidence(80.0),
        bbox=BBox(10, 500, 300, 20),
        script=Script.MODERN,
        provenance=run,
    )

    para_heading = OCRParagraph(
        id="p-1",
        lines=(line1,),
        text="This is a heading",
        role=ParagraphRole.HEADING,
    )
    para_body = OCRParagraph(
        id="p-2",
        lines=(line2,),
        text="This is body text.",
        role=ParagraphRole.BODY,
    )
    para_footnote = OCRParagraph(
        id="p-3",
        lines=(line3,),
        text="A footnote text.",
        role=ParagraphRole.FOOTNOTE,
    )

    doc_struct = DocumentStructure(
        pages=(
            DocumentPage(
                number=1,
                width=600,
                height=800,
                lines=(line1, line2, line3),
                paragraphs=(para_heading, para_body, para_footnote),
            ),
        )
    )

    ctx = TenantContext("o", "u", "desktop")

    # 1. PlainTextExporter
    pt_result = PlainTextExporter().export(doc_struct, ctx)
    assert pt_result.is_ok()
    pt_text = pt_result.value.decode("utf-8")
    assert pt_text == "This is a heading\nThis is body text.\nA footnote text."

    # 2. MarkdownExporter
    md_result = MarkdownExporter().export(doc_struct, ctx)
    assert md_result.is_ok()
    md_text = md_result.value.decode("utf-8")
    expected_md = (
        "## Page 1\n\n# This is a heading\n\nThis is body text.\n\n*[Footnote]* A footnote text.\n"
    )
    assert md_text == expected_md

    # 3. DocxExporter
    pytest.importorskip("docx")
    from io import BytesIO

    from docx import Document

    docx_result = DocxExporter().export(doc_struct, ctx)
    assert docx_result.is_ok()
    written = Document(BytesIO(docx_result.value))
    styles = [p.style.name for p in written.paragraphs]
    texts = [p.text for p in written.paragraphs]
    assert styles == ["Heading 1", "Normal", "Footnote Text"]
    assert texts == ["This is a heading", "This is body text.", "A footnote text."]


_PAGE_NS = "{http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15}"
_ALTO_NS = "{http://www.loc.gov/standards/alto/ns-v4#}"


def _pages(*texts: str) -> DocumentStructure:
    line = _document().pages[0].lines[0]
    return DocumentStructure(
        tuple(
            DocumentPage(number, 600, 800, (replace(line, id=f"line-{number}", text=text),))
            for number, text in enumerate(texts, start=1)
        )
    )


@pytest.mark.parametrize("bad", ["\x02", "\ud800", "\uffff"])
def test_a_character_that_xml_forbids_is_replaced_and_counted(bad: str) -> None:
    docx = pytest.importorskip("docx")
    document = _pages(f"λό{bad}γος")

    alto = ET.fromstring(AltoXmlExporter().export(document, _CONTEXT).value)
    page = ET.fromstring(PageXmlExporter().export(document, _CONTEXT).value)
    word = docx.Document(BytesIO(DocxExporter().export(document, _CONTEXT).value))

    assert [e.get("CONTENT") for e in alto.iter(f"{_ALTO_NS}String")] == ["λό\ufffdγος"]
    assert [e.text for e in page.iter(f"{_PAGE_NS}Unicode")] == ["λό\ufffdγος"]
    assert [p.text for p in word.paragraphs] == ["λό\ufffdγος"]
    (warning,) = xml_warnings(document.pages[0])
    assert warning.kind == "replaced_characters"
    assert warning.message.endswith(": 1")
    assert document.pages[0].lines[0].text == f"λό{bad}γος"


def test_text_that_xml_allows_is_not_changed() -> None:
    text = "Ἑλληνικά\t& <λόγος> \U0001d54f \ue000"

    root = ET.fromstring(PageXmlExporter().export(_pages(text), _CONTEXT).value)

    assert [e.text for e in root.iter(f"{_PAGE_NS}Unicode")] == [text]
    assert xml_warnings(_pages(text).pages[0]) == ()


def test_alto_puts_the_lines_of_a_page_in_one_block() -> None:
    root = ET.fromstring(AltoXmlExporter().export(_pages("α", "β"), _CONTEXT).value)

    spaces = list(root.iter(f"{_ALTO_NS}PrintSpace"))
    assert [[child.tag for child in space] for space in spaces] == [[f"{_ALTO_NS}TextBlock"]] * 2
    assert [block.get("ID") for space in spaces for block in space] == ["block-1", "block-2"]
    assert [len(block) for space in spaces for block in space] == [1, 1]


def _failed(number: int, message: str = "boom", kind: str = "EngineError") -> DocumentPage:
    return DocumentPage(
        number, 600, 800, (), failures=(PageFailure(error_type=kind, message=message),)
    )


def test_alto_says_in_a_comment_that_a_page_could_not_be_read() -> None:
    document = DocumentStructure((*_document().pages, _failed(2, "a -- b ---")))

    data = AltoXmlExporter().export(document, _CONTEXT).value

    ET.fromstring(data)  # a comment that holds two hyphens is not XML
    assert b"<!-- Page 2 could not be read: a - - b - - - -->" in data


def test_page_export_of_one_page_is_one_xml_file() -> None:
    root = ET.fromstring(PageXmlExporter().export(_pages("α"), _CONTEXT).value)

    assert [child.tag for child in root] == [f"{_PAGE_NS}Metadata", f"{_PAGE_NS}Page"]


def test_page_export_of_one_failed_page_holds_the_reason_and_no_empty_page() -> None:
    data = PageXmlExporter().export(DocumentStructure((_failed(1),)), _CONTEXT).value

    assert b"<!-- Page 1 could not be read: boom -->" in data
    assert [child.tag for child in ET.fromstring(data)] == [f"{_PAGE_NS}Metadata"]


def test_page_export_of_several_pages_is_a_zip_with_one_file_for_each() -> None:
    pages = _pages("α", "β").pages
    document = DocumentStructure((replace(pages[0], number=9), replace(pages[1], number=10)))

    data = PageXmlExporter().export(document, _CONTEXT).value

    with ZipFile(BytesIO(data)) as archive:
        assert archive.namelist() == ["page-0009.xml", "page-0010.xml"]
        roots = [ET.fromstring(archive.read(name)) for name in archive.namelist()]
    assert [[e.text for e in root.iter(f"{_PAGE_NS}Unicode")] for root in roots] == [["α"], ["β"]]
    assert [len(root.findall(f"{_PAGE_NS}Page")) for root in roots] == [1, 1]
    assert PageXmlExporter().export(document, _CONTEXT).value == data


def test_page_export_gives_the_reason_for_a_failed_page_instead_of_a_page_file() -> None:
    blank = _failed(3, "no lines", "EmptyPage")
    document = DocumentStructure((*_document().pages, _failed(2), blank))

    data = PageXmlExporter().export(document, _CONTEXT).value

    with ZipFile(BytesIO(data)) as archive:
        assert archive.namelist() == ["page-0001.xml", "page-0002-failed.txt", "page-0003.xml"]
        assert archive.read("page-0002-failed.txt") == b"Page 2 could not be read: boom"
        assert b"no lines" in archive.read("page-0003.xml")


def _digital_page() -> tuple[bytes, DocumentPage]:
    """A PDF that holds the word ``digital``, and the page read from its own text."""
    fitz = pytest.importorskip("fitz")
    source = fitz.open()
    source.new_page(width=200, height=100).insert_text((10, 30), "digital")
    data = source.tobytes()
    source.close()
    run = EngineRun(
        "pdf_text_layer", ModelRef("pdf_text_layer", "embedded", "0"), "0", (), "2026-01-01"
    )
    line = OCRLine("line-1", "digital", Confidence(100), BBox(10, 15, 60, 20), provenance=run)
    return data, DocumentPage(1, 200, 100, (line,))


def _words(pdf: bytes) -> list[str]:
    fitz = pytest.importorskip("fitz")
    with fitz.open(stream=pdf, filetype="pdf") as document:
        return [word[4] for page in document for word in page.get_text("words")]


def test_searchable_pdf_holds_one_copy_of_the_text_that_the_pdf_already_had() -> None:
    data, page = _digital_page()

    result = SearchablePdfExporter(data).export(DocumentStructure((page,)), _CONTEXT)

    assert _words(result.value) == ["digital"]


def test_searchable_pdf_writes_a_line_that_the_reviewer_changed() -> None:
    data, page = _digital_page()
    review = build_review_document(DocumentStructure((page,)))
    document = reviewed_document(review, lambda line: "corrected")

    assert document.pages[0].lines[0].provenance is None
    result = SearchablePdfExporter(data).export(document, _CONTEXT)

    assert "corrected" in _words(result.value)


def test_searchable_pdf_writes_a_recognized_page_of_a_pdf_with_its_own_text() -> None:
    """A text layer that was refused is recognized, and that reading must be searchable."""
    data, page = _digital_page()
    run = _document().pages[0].lines[0].provenance
    read = replace(page, lines=(replace(page.lines[0], text="recognized", provenance=run),))

    result = SearchablePdfExporter(data).export(DocumentStructure((read,)), _CONTEXT)

    assert "recognized" in _words(result.value)


def test_one_searchable_pdf_exporter_can_export_twice() -> None:
    data, page = _digital_page()
    exporter = SearchablePdfExporter(data)

    first = exporter.export(DocumentStructure((page,)), _CONTEXT)
    second = exporter.export(DocumentStructure((page,)), _CONTEXT)

    assert _words(first.value) == _words(second.value) == ["digital"]
