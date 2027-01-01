"""The ALTO and PAGE exports against their official schemas, without a network."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import etree

from omniocr.domain.models import (
    AgreementTier,
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    EngineRun,
    ModelRef,
    OCRLine,
    PageFailure,
    RegionType,
    Script,
    TenantContext,
    page_scoped_id,
)
from omniocr.infrastructure.exporters import AltoXmlExporter, PageXmlExporter
from omniocr.infrastructure.review import build_review_document, reviewed_document

_SCHEMAS = Path(__file__).parent / "schemas"
_CONTEXT = TenantContext("o", "u", "desktop")
_ALTO = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
_PAGE = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"}

# A stand-in for the Library of Congress xlink.xsd, which ALTO imports. It holds
# only the one name that ALTO uses, and allows no link; the export writes none.
_XLINK_STAND_IN = b"""
<schema xmlns="http://www.w3.org/2001/XMLSchema" targetNamespace="http://www.w3.org/1999/xlink">
  <attributeGroup name="simpleLink"/>
</schema>"""


class _Offline(etree.Resolver):
    def resolve(self, url, public_id, context):
        if url.endswith("/xlink.xsd"):
            return self.resolve_string(_XLINK_STAND_IN, context)
        if url.startswith(("http:", "https:", "ftp:")):
            raise AssertionError(f"the test must not fetch {url}")
        return None


def _schema(name: str) -> etree.XMLSchema:
    parser = etree.XMLParser(no_network=True)
    parser.resolvers.add(_Offline())
    return etree.XMLSchema(etree.parse(str(_SCHEMAS / name), parser))


@pytest.fixture(scope="module")
def alto_schema() -> etree.XMLSchema:
    return _schema("alto-4-4.xsd")


@pytest.fixture(scope="module")
def page_schema() -> etree.XMLSchema:
    return _schema("pagecontent.xsd")


def _line(page: int, number: int, text: str = "λόγος", **changes: object) -> OCRLine:
    run = EngineRun(
        "kraken",
        ModelRef("kraken", "greek.mlmodel", "abc"),
        "abc",
        (),
        f"2026-05-0{number}T12:00:00.5+00:00",
    )
    line = OCRLine(
        page_scoped_id(page, f"line-{number}"),
        text,
        Confidence(87.5),
        BBox(10, 40 * number, 300, 30),
        script=Script.POLYTONIC,
        region_type=RegionType.APPARATUS,
        reading_order=number,
        agreement=AgreementTier.SPLIT,
        provenance=run,
    )
    return replace(line, **changes)


def _failed(number: int, kind: str) -> DocumentPage:
    return DocumentPage(number, 600, 800, (), failures=(PageFailure(kind, "a -- b"),))


def _book() -> DocumentStructure:
    """Every kind of page: read, corrected, blank, failed, and with odd characters."""
    read = DocumentPage(1, 600, 800, (_line(1, 1), _line(1, 2, provenance=None)))
    corrected = reviewed_document(
        build_review_document(DocumentStructure((DocumentPage(2, 600, 800, (_line(2, 1),)),))),
        lambda line: "διορθωμένο",
    ).pages[0]
    odd = DocumentPage(5, 600, 800, (_line(5, 1, "λό\x02γ\ud800ος & <b>"),))
    return DocumentStructure(
        (read, corrected, _failed(3, "EmptyPage"), _failed(4, "EngineError"), odd)
    )


def test_an_alto_book_is_valid(alto_schema) -> None:
    alto_schema.assertValid(etree.fromstring(AltoXmlExporter().export(_book(), _CONTEXT).value))


def test_every_page_file_of_a_book_is_valid(page_schema) -> None:
    with ZipFile(BytesIO(PageXmlExporter().export(_book(), _CONTEXT).value)) as archive:
        names = [name for name in archive.namelist() if name.endswith(".xml")]
        for name in names:
            page_schema.assertValid(etree.fromstring(archive.read(name)))
        assert archive.namelist()[3] == "page-0004-failed.txt"
    assert names == [f"page-000{number}.xml" for number in (1, 2, 3, 5)]


@pytest.mark.parametrize("page", [0, 1, 2, 4])
def test_one_page_is_valid_in_both_formats(alto_schema, page_schema, page: int) -> None:
    document = DocumentStructure((_book().pages[page],))

    alto_schema.assertValid(etree.fromstring(AltoXmlExporter().export(document, _CONTEXT).value))
    page_schema.assertValid(etree.fromstring(PageXmlExporter().export(document, _CONTEXT).value))


def test_a_failed_page_alone_is_valid_alto_but_not_valid_page(alto_schema, page_schema) -> None:
    """PAGE requires a ``Page``, and an empty one would pass for a blank page."""
    document = DocumentStructure((_book().pages[3],))

    alto_schema.assertValid(etree.fromstring(AltoXmlExporter().export(document, _CONTEXT).value))
    root = etree.fromstring(PageXmlExporter().export(document, _CONTEXT).value)
    assert not page_schema.validate(root)
    assert [error.message for error in page_schema.error_log] == [
        f"Element '{{{_PAGE['p']}}}PcGts': Missing child element(s). "
        f"Expected is ( {{{_PAGE['p']}}}Page )."
    ]
    assert root.xpath("string(comment())") == " Page 4 could not be read: a - - b "


def test_alto_keeps_every_field_of_a_line() -> None:
    lines = (_line(1, 2), _line(1, 1, provenance=None))
    document = DocumentStructure((DocumentPage(1, 600, 800, lines),))

    root = etree.fromstring(AltoXmlExporter().export(document, _CONTEXT).value)

    line, other = root.iterfind(".//a:TextLine", _ALTO)
    tags = {
        tag.get("ID"): (tag.get("TYPE"), tag.get("LABEL")) for tag in root.find("a:Tags", _ALTO)
    }
    assert [tags[ref] for ref in line.get("TAGREFS").split()] == [
        ("REGION_TYPE", "apparatus"),
        ("AGREEMENT", "split"),
        ("SCRIPT", "polytonic"),
    ]
    (engine,) = root.iterfind(".//a:Processing", _ALTO)
    assert line.get("PROCESSINGREFS") == engine.get("ID")
    assert other.get("PROCESSINGREFS") is None
    assert engine.findtext(".//a:softwareName", namespaces=_ALTO) == "kraken"
    settings = engine.findtext("a:processingStepSettings", namespaces=_ALTO)
    assert settings == "model=greek.mlmodel\nmodelHash=abc"
    assert line.find("a:String", _ALTO).get("WC") == "0.875000"
    assert line.get("ID") == "p1-line-2"
    order = [ref.get("REF") for ref in root.iterfind(".//a:ElementRef", _ALTO)]
    assert order == ["p1-line-1", "p1-line-2"]


def test_page_keeps_every_field_of_a_line() -> None:
    document = DocumentStructure((DocumentPage(1, 600, 800, (_line(1, 2),)),))

    root = etree.fromstring(PageXmlExporter().export(document, _CONTEXT).value)

    line = root.find(".//p:TextLine", _PAGE)
    assert (line.get("id"), line.get("index")) == ("p1-line-2", "2")
    assert line.find("p:TextEquiv", _PAGE).get("conf") == "0.875000"
    fields = {e.get("name"): e.get("value") for e in line.iterfind(".//p:UserAttribute", _PAGE)}
    assert fields == {
        "regionType": "apparatus",
        "agreement": "split",
        "script": "polytonic",
        "engine": "kraken",
        "model": "greek.mlmodel",
        "modelHash": "abc",
    }


def _metadata(*lines: OCRLine) -> dict[str, str]:
    document = DocumentStructure((DocumentPage(1, 600, 800, lines),))
    data = PageXmlExporter().export(document, _CONTEXT).value
    assert PageXmlExporter().export(document, _CONTEXT).value == data
    metadata = etree.fromstring(data).find("p:Metadata", _PAGE)
    return {etree.QName(child).localname: child.text for child in metadata}


def test_page_dates_are_those_of_the_last_engine_run() -> None:
    metadata = _metadata(_line(1, 2), _line(1, 1), _line(1, 3, provenance=None))

    assert metadata["Created"] == metadata["LastChange"] == "2026-05-02T12:00:00.500000+00:00"
    assert "last engine run" in metadata["Comments"]


def test_a_page_without_a_recorded_date_says_that_its_date_is_a_placeholder() -> None:
    metadata = _metadata(_line(1, 1, provenance=None))

    assert metadata["Created"] == metadata["LastChange"] == "1970-01-01T00:00:00+00:00"
    assert "placeholder" in metadata["Comments"]
