"""Proofreading wired into a run: the page survives it, and the command says what it does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from omniocr.application.arbitration import VLM_READING
from omniocr.application.pipeline import PipelineOrchestrator
from omniocr.application.proofreading import (
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
    PROOFREAD_REASONS,
    Proofreader,
)
from omniocr.application.reconcile import ConfidenceWeightedReconciler
from omniocr.composition import create_ensemble_pipeline, desktop
from omniocr.domain.errors import EngineError, IngestError
from omniocr.domain.models import (
    BBox,
    Confidence,
    DocumentPage,
    DocumentStructure,
    OCRBlock,
    OCRLine,
    PageFailure,
    Script,
    Suggestion,
    TenantContext,
)
from omniocr.domain.proofreading import LineText, PageReading, ProofreadReport
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.exporters import MarkdownExporter
from omniocr.infrastructure.ingest import ImagePage
from omniocr.infrastructure.review import VISION_REASONS
from omniocr.interfaces import cli
from omniocr.ports.interfaces import RawPage

CONTEXT = TenantContext("org", "user", "desktop")
TEXT = "καὶ τὸν λόγον"
FIX = "καὶ τὴν λόγον"


def _line(line_id: str = "l1", text: str = TEXT) -> OCRLine:
    return OCRLine(line_id, text, Confidence(90.0), BBox(0, 0, 100, 20), script=Script.POLYTONIC)


class _Reader:
    name = "reader"

    def __init__(self, answer: Result[PageReading, EngineError] | Exception) -> None:
        self.answer = answer

    def read(self, page: RawPage, lines: Any, context: TenantContext) -> Any:
        if isinstance(self.answer, Exception):
            raise self.answer
        if isinstance(self.answer, Ok):
            return Ok(PageReading(fixes=(LineText(lines[0].id, FIX),)))
        return self.answer


class _Source:
    def stream(self, document: bytes) -> Any:
        yield ImagePage(1, document, 100, 20)


class _Layout:
    def segment(self, page: RawPage, context: TenantContext) -> Any:
        return Ok((_line(text=""),))


class _Engine:
    name = "kraken"

    def extract(self, page: RawPage, context: TenantContext) -> Any:
        return Ok((OCRBlock("b", TEXT, Confidence(90.0), BBox(0, 0, 100, 20)),))


def _run(answer: Result[PageReading, EngineError] | Exception | None) -> tuple[DocumentPage, bytes]:
    class _Router:
        def route(self, line: OCRLine, context: TenantContext) -> Any:
            return (_Engine(),)

    reader = None if answer is None else _Reader(answer)
    pipeline = PipelineOrchestrator(
        page_source=_Source(),
        layout_analyzer=_Layout(),
        router=_Router(),
        reconciler=ConfidenceWeightedReconciler(),
        exporter=MarkdownExporter(),
        proofreader=None if reader is None else Proofreader(reader, reader),
    )
    ((_, page),) = pipeline.run_iteratively(b"raw", CONTEXT)
    exported = pipeline.export(DocumentStructure(pages=(page,)), CONTEXT)
    assert isinstance(exported, Ok)
    return page, exported.value


def test_the_pipeline_adds_suggestions_and_exports_the_same_text() -> None:
    plain, plain_text = _run(None)
    proofread, proofread_text = _run(Ok(PageReading()))

    assert plain.proofread is None
    assert [s.reason for s in proofread.suggestions] == [PROOFREAD_AGREED]
    assert [line.text for line in proofread.lines] == [line.text for line in plain.lines] == [TEXT]
    assert proofread_text == plain_text


@pytest.mark.parametrize("answer", [Err(EngineError("down")), RuntimeError("secret page text")])
def test_a_proofreader_that_fails_or_raises_keeps_the_page(
    answer: Result[PageReading, EngineError] | Exception,
) -> None:
    page, _ = _run(answer)

    assert [line.text for line in page.lines] == [TEXT]
    assert page.failures == ()
    assert page.proofread is not None and page.proofread.errors
    assert "secret" not in " ".join(page.proofread.errors)


# ------------------------------------------------------------ composition


def _build(**options: Any) -> PipelineOrchestrator:
    options.setdefault("script", Script.POLYTONIC)
    return create_ensemble_pipeline(
        tesseract_language="grc", kraken_model_path="not-a-real-model.mlmodel", **options
    )


def test_proofreading_replaces_the_cloud_page_reader() -> None:
    plain = _build(vlm_api_key="k")
    proofread = _build(vlm_api_key="k", proofread_models=("a", "b"))

    assert plain._proofreader is None and len(plain._page_readers) == 1
    assert proofread._proofreader is not None and len(proofread._page_readers) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"vlm_api_key": "k", "proofread_models": ("a",)},
        {"proofread_models": ("a", "b")},
        {"vlm_api_key": "k", "proofread_models": ("a", "b"), "script": Script.PONTIAN},
    ],
    ids=["one model", "no key and no address", "pontian"],
)
def test_proofreading_that_cannot_work_is_refused(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="proofreading"):
        _build(**options)


def test_a_server_of_ones_own_needs_no_key() -> None:
    pipeline = _build(vlm_api_url="http://localhost:1/v1", proofread_models=("a", "a"))
    assert pipeline._proofreader is not None


def test_stored_answers_need_no_key() -> None:
    pipeline = _build(proofread_models=("a", "b"), proofread_from_store=True)
    assert pipeline._proofreader is not None


def test_no_vision_suggestion_can_be_accepted_in_bulk() -> None:
    assert VISION_REASONS == PROOFREAD_REASONS | {VLM_READING}


# ------------------------------------------------------------ command line


class _Orchestrator:
    """A wired pipeline that tells what was on stderr when the first page was asked for."""

    def __init__(self, page: DocumentPage, capsys: pytest.CaptureFixture[str]) -> None:
        self._page = page
        self._capsys = capsys
        self.notice = ""

    def count_pages(self, document: bytes) -> int:
        return 74

    def run_iteratively(self, document: bytes, context: TenantContext) -> Any:
        self.notice = self._capsys.readouterr().err
        yield 1, self._page

    def assemble(self, document: DocumentStructure, context: TenantContext) -> Any:
        return Ok(document)

    def export(self, document: DocumentStructure, context: TenantContext) -> Any:
        return Ok(b"text")


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("VLM_API_KEY", "VLM_API_URL", "PROOFREAD_MODELS", "ENABLE_VLM"):
        monkeypatch.delenv(f"OMNIOCR_{name}", raising=False)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())
    monkeypatch.setattr(cli, "_select_kraken_model", lambda args, payload: "x.mlmodel")
    path = tmp_path / "in.png"
    path.write_bytes(b"image")
    return path


def _page(errors: tuple[str, ...] = ()) -> DocumentPage:
    return DocumentPage(
        1,
        100,
        100,
        lines=(_line(), _line("l2"), _line("l3")),
        suggestions=(
            Suggestion("l1", TEXT, FIX, PROOFREAD_AGREED),
            # Two readings of one line are one disputed line.
            Suggestion("l2", TEXT, FIX, PROOFREAD_DISPUTED),
            Suggestion("l2", TEXT, "καὶ τὰ λόγον", PROOFREAD_DISPUTED),
            Suggestion("l3", TEXT, FIX, "lexicon"),
        ),
        proofread=ProofreadReport(errors=errors, order_doubtful=True),
    )


@pytest.mark.parametrize(("errors", "code"), [((), cli.EXIT_OK), (("a: down",), cli.EXIT_FAILURE)])
def test_a_proofreading_run_says_where_pages_go_and_what_came_back(
    errors: tuple[str, ...],
    code: int,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OMNIOCR_VLM_API_KEY", "hunter2")
    pipeline = _Orchestrator(_page(errors), capsys)
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: pipeline)
    out = source.with_suffix(".md")

    command = ["run", str(source), "--out", str(out), "--json", "--proofread-models", "a/x, b/y"]
    assert cli.main(command) == code

    captured = capsys.readouterr()
    for expected in ("openrouter.ai", "a/x", "b/y", "74 page(s)", "148 requests"):
        assert expected in pipeline.notice
    assert "1 agreed, 1 disputed" in captured.err
    assert "hunter2" not in pipeline.notice + captured.err + captured.out
    assert json.loads(captured.out)["proofread"] == {
        "models": ["a/x", "b/y"],
        "agreed": 1,
        "disputed": 1,
        "pages_incomplete": [1] if errors else [],
        "pages_order_doubtful": [1],
    }
    assert out.read_bytes() == b"text"


@pytest.mark.parametrize(
    ("limits", "requests"),
    [(["--max-pages", "3"], 6), (["--max-pages", "3", "--workers", "2"], 12)],
)
def test_the_notice_counts_pages_already_under_way(
    limits: list[str],
    requests: int,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OMNIOCR_PROOFREAD_MODELS", "a,b")
    pipeline = _Orchestrator(_page(), capsys)
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: pipeline)

    cli.main(["run", str(source), "--out", str(source.with_suffix(".md")), "--proofread", *limits])

    assert f"at most {requests} requests" in pipeline.notice


def test_without_the_flag_nothing_is_proofread(
    source: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OMNIOCR_PROOFREAD_MODELS", "a,b")
    monkeypatch.setenv("OMNIOCR_VLM_API_KEY", "k")
    built: dict[str, Any] = {}

    def fake(**options: Any) -> _Orchestrator:
        built.update(options)
        return _Orchestrator(DocumentPage(1, 1, 1, lines=(_line(),)), capsys)

    monkeypatch.setattr(desktop, "create_ensemble_pipeline", fake)
    monkeypatch.setattr(cli, "_resolve_model", lambda model, script=None: "x.mlmodel")

    cli.main(["run", str(source), "--out", str(source.with_suffix(".md")), "--json"])

    assert (built["proofread_models"], built["vlm_api_key"]) == ((), None)
    assert "proofread" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("options", "code"),
    [
        (["--proofread", "--engine", "tesseract"], cli.EXIT_USAGE),
        (["--proofread-models", "a,b", "--script", "modern"], cli.EXIT_USAGE),
        (["--proofread-models", "a,b", "--script", "pontian"], cli.EXIT_USAGE),
        (["--proofread"], cli.EXIT_ENVIRONMENT),
        (["--proofread-models", "a,b"], cli.EXIT_ENVIRONMENT),
    ],
    ids=["tesseract", "modern", "pontian", "no models", "no key"],
)
def test_a_run_that_cannot_be_proofread_does_not_start(
    options: list[str], code: int, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = source.with_suffix(".md")
    assert cli.main(["run", str(source), "--out", str(out), *options]) == code
    assert "proofread" in capsys.readouterr().err
    assert not out.exists()


def test_a_document_that_cannot_be_opened_is_reported_as_without_the_flag(
    source: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _Unreadable(_Orchestrator):
        def count_pages(self, document: bytes) -> int:
            raise IngestError("not a pdf")

    monkeypatch.setenv("OMNIOCR_VLM_API_KEY", "k")
    failed = DocumentPage(1, 1, 1, failures=(PageFailure("IngestError", "not a pdf"),))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: _Unreadable(failed, capsys))
    out = source.with_suffix(".md")

    command = ["run", str(source), "--out", str(out), "--json", "--proofread-models", "a,b"]
    assert cli.main(command) == cli.EXIT_FAILURE
    assert json.loads(capsys.readouterr().out)["failures"][0]["message"] == "not a pdf"


@pytest.mark.parametrize("value", ["a", "a,b,c", "a,", ","])
def test_the_flag_takes_exactly_two_models(value: str) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.build_parser().parse_args(["run", "in.pdf", "--proofread-models", value])
    assert stop.value.code == cli.EXIT_USAGE
