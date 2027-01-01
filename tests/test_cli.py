"""Tests for the headless CLI entry point.

The CLI is the contract an unattended caller (agent, CI job, batch script)
depends on, so these tests pin the parts that such a caller cannot recover
from if they drift: exit codes, JSON-on-stdout, and diagnostics-on-stderr.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from omniocr.interfaces import cli


class _StubOrchestrator:
    """Stands in for a wired pipeline so CLI tests need no OCR engine."""

    def __init__(self, pages, export_result, assemble=None) -> None:
        self._pages = pages
        self._export_result = export_result
        self._assemble = assemble
        self.exported = False
        self.exported_document = None

    def run_iteratively(self, document, context):
        for page in self._pages:
            yield (page.number, page)

    def assemble(self, document, context):
        from omniocr.domain.result import Ok

        return self._assemble(document) if self._assemble else Ok(document)

    def export(self, document, context):
        self.exported = True
        self.exported_document = document
        return self._export_result


def _page(number: int, lines=(), failures=(), suggestions=()):
    from omniocr.domain.models import DocumentPage

    return DocumentPage(
        number=number,
        width=100,
        height=100,
        lines=tuple(lines),
        failures=tuple(failures),
        suggestions=tuple(suggestions),
    )


def _line(line_id: str, text: str):
    from omniocr.domain.models import BBox, Confidence, OCRLine

    return OCRLine(id=line_id, text=text, confidence=Confidence(90.0), bbox=BBox(0, 0, 10, 10))


# ---------------------------------------------------------------- parsing


def test_format_inferred_from_extension() -> None:
    assert cli._resolve_format(Path("out.docx"), None) == "docx"
    assert cli._resolve_format(Path("out.md"), None) == "md"
    assert cli._resolve_format(Path("out.xml"), None) == "alto"


def test_format_override_wins() -> None:
    assert cli._resolve_format(Path("out.txt"), "page") == "page"


def test_unknown_extension_is_a_usage_error() -> None:
    with pytest.raises(ValueError, match="cannot infer output format"):
        cli._resolve_format(Path("out.rtf"), None)


def test_out_is_optional() -> None:
    """--out may be omitted; the caller gets a default path instead of an error."""
    args = cli.build_parser().parse_args(["run", "book.pdf"])
    assert args.out is None


def test_workers_defaults_to_sequential() -> None:
    args = cli.build_parser().parse_args(["run", "book.pdf"])
    assert args.workers == 1


def test_workers_flag_parses() -> None:
    args = cli.build_parser().parse_args(["run", "book.pdf", "--workers", "4"])
    assert args.workers == 4


def test_no_subcommand_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.build_parser().parse_args([])
    assert excinfo.value.code == cli.EXIT_USAGE


# ---------------------------------------------------------------- doctor


def test_doctor_json_goes_to_stdout(capsys, monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "_environment",
        lambda: {
            "tesseract": {
                "available": True,
                "path": "/usr/bin/tesseract",
                "languages": ["ell", "grc"],
            },
            "kraken": {"installed": True, "models": ["models/a.mlmodel"]},
            "device": {"selected": "cpu"},
            "extras": {"pdf": True, "docx": True, "opencv": True, "pillow": True},
        },
    )
    code = cli.main(["doctor", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == cli.EXIT_OK
    assert payload["ok"] is True
    assert payload["problems"] == []


def test_doctor_exits_environment_when_language_pack_missing(capsys, monkeypatch) -> None:
    """The failure this exists to catch: tesseract present, `grc` absent."""
    monkeypatch.setattr(
        cli,
        "_environment",
        lambda: {
            "tesseract": {"available": True, "path": "/usr/bin/tesseract", "languages": ["eng"]},
            "kraken": {"installed": True, "models": ["models/a.mlmodel"]},
            "device": {"selected": "cpu"},
            "extras": {"pdf": True, "docx": True, "opencv": True, "pillow": True},
        },
    )
    code = cli.main(["doctor", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == cli.EXIT_ENVIRONMENT
    assert payload["ok"] is False
    assert any("ell, grc" in problem or "grc" in problem for problem in payload["problems"])


class TestDoctorListsSettingsProblems:
    """A combination the settings accept but cannot honour is the kind of thing `doctor` is for."""

    @staticmethod
    def _healthy(monkeypatch) -> None:
        monkeypatch.setattr(
            cli,
            "_environment",
            lambda: {
                "tesseract": {
                    "available": True,
                    "path": "/usr/bin/tesseract",
                    "languages": ["ell", "grc"],
                },
                "kraken": {"installed": True, "models": ["models/a.mlmodel"]},
                "device": {"selected": "cpu"},
                "extras": {"pdf": True, "docx": True, "opencv": True, "pillow": True},
            },
        )

    def test_vlm_on_without_a_voter_is_a_problem(self, capsys, monkeypatch) -> None:
        self._healthy(monkeypatch)
        monkeypatch.setenv("OMNIOCR_ENABLE_VLM", "1")
        monkeypatch.delenv("OMNIOCR_VLM_API_KEY", raising=False)
        monkeypatch.delenv("OMNIOCR_UNLIMITED_OCR_URL", raising=False)

        code = cli.main(["doctor", "--json"])
        payload = json.loads(capsys.readouterr().out)

        assert code == cli.EXIT_ENVIRONMENT
        assert payload["ok"] is False
        assert any("OMNIOCR_ENABLE_VLM" in problem for problem in payload["problems"])

    def test_an_unreadable_setting_is_a_problem_not_a_crash(self, capsys, monkeypatch) -> None:
        self._healthy(monkeypatch)
        monkeypatch.setenv("OMNIOCR_ENABLE_VLM", "maybe")

        code = cli.main(["doctor", "--json"])
        payload = json.loads(capsys.readouterr().out)

        assert code == cli.EXIT_ENVIRONMENT
        assert any("OMNIOCR_ENABLE_VLM must be a boolean" in p for p in payload["problems"])

    def test_clean_settings_add_no_problem(self, capsys, monkeypatch) -> None:
        self._healthy(monkeypatch)
        for name in ("OMNIOCR_ENABLE_VLM", "OMNIOCR_VLM_API_KEY", "OMNIOCR_UNLIMITED_OCR_URL"):
            monkeypatch.delenv(name, raising=False)

        code = cli.main(["doctor", "--json"])

        assert code == cli.EXIT_OK
        assert json.loads(capsys.readouterr().out)["problems"] == []


class TestDoctorReportsTheDevice:
    """ "Do I have a GPU?" is the question `doctor` exists to answer."""

    @staticmethod
    def _env(device: dict[str, str]) -> dict[str, object]:
        return {
            "tesseract": {
                "available": True,
                "path": "/usr/bin/tesseract",
                "languages": ["ell", "grc"],
            },
            "kraken": {"installed": True, "models": ["models/a.mlmodel"]},
            "device": device,
            "extras": {"pdf": True, "docx": True, "opencv": True, "pillow": True},
        }

    def test_device_is_top_level_not_nested_under_kraken(self, capsys, monkeypatch) -> None:
        """Fine-tuning uses the same device, so it is not a Kraken sub-field."""
        monkeypatch.setattr(cli, "_environment", lambda: self._env({"selected": "cuda:0"}))

        cli.main(["doctor", "--json"])

        assert json.loads(capsys.readouterr().out)["device"]["selected"] == "cuda:0"

    def test_text_output_prints_the_device(self, capsys, monkeypatch) -> None:
        monkeypatch.setattr(cli, "_environment", lambda: self._env({"selected": "cuda:0"}))

        cli.main(["doctor"])

        assert "device    : cuda:0" in capsys.readouterr().out

    def test_text_output_prints_the_note_when_cpu_is_explainable(self, capsys, monkeypatch) -> None:
        """A bare "cpu" hides the difference between no GPU and the wrong torch wheel."""
        monkeypatch.setattr(
            cli,
            "_environment",
            lambda: self._env({"selected": "cpu", "note": "torch 2.10.0+cpu is a CPU-only build."}),
        )

        cli.main(["doctor"])

        assert "CPU-only build" in capsys.readouterr().out

    def test_no_note_is_printed_when_there_is_nothing_to_explain(self, capsys, monkeypatch) -> None:
        monkeypatch.setattr(cli, "_environment", lambda: self._env({"selected": "cuda:0"}))

        cli.main(["doctor"])

        assert "note" not in capsys.readouterr().out


class TestJsonIsAlwaysUtf8:
    """``--json`` is the contract an unattended caller parses.

    ``print()`` encodes through the console codepage — cp1253 on the Greek
    Windows install this project targets — so a payload holding a Greek
    filename reached the caller as bytes that were not valid UTF-8 and
    ``json.loads`` failed outright.
    """

    def test_payload_is_written_as_utf8_bytes(self, monkeypatch) -> None:
        written = io.BytesIO()

        class _Cp1253Stdout:
            """Stands in for a console that cannot encode Greek."""

            encoding = "cp1253"
            buffer = written

            def write(self, text: str) -> int:
                raise UnicodeEncodeError("cp1253", text, 0, 1, "cannot encode")

            def flush(self) -> None:
                pass

        monkeypatch.setattr(cli.sys, "stdout", _Cp1253Stdout())

        cli._emit_json({"input": "Πολυχρονιάδης Δεδούσης 2.0.pdf", "ok": True})

        payload = json.loads(written.getvalue().decode("utf-8"))
        assert payload["input"] == "Πολυχρονιάδης Δεδούσης 2.0.pdf"

    def test_greek_text_survives_the_round_trip(self, monkeypatch) -> None:
        written = io.BytesIO()
        monkeypatch.setattr(
            cli.sys, "stdout", type("S", (), {"buffer": written, "flush": lambda self: None})()
        )

        cli._emit_json({"lines": ["ΤΑ ΒΥΖΑΝΤΙΝΑ ΜΝΗΜΕΙ͂Α", "ΤῊΣ ΘΕΣΣΑΛΟΝΙΚΗΣ"]})

        assert json.loads(written.getvalue().decode("utf-8"))["lines"][1] == "ΤῊΣ ΘΕΣΣΑΛΟΝΙΚΗΣ"


def test_environment_problems_flags_missing_kraken_model() -> None:
    problems = cli._environment_problems(
        {
            "tesseract": {"available": True, "path": "t", "languages": ["ell", "grc"]},
            "kraken": {"installed": True, "models": []},
            "extras": {"pdf": True},
        }
    )
    assert any("mlmodel" in problem for problem in problems)


# ---------------------------------------------------------------- run


def test_run_writes_output_and_reports_json(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.result import Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    out = tmp_path / "nested" / "out.txt"

    greek = "Ἑλληνικά"
    stub = _StubOrchestrator([_page(1, lines=(_line("l1", greek),))], Ok(greek.encode("utf-8")))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(out), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == cli.EXIT_OK
    assert out.read_bytes() == "Ἑλληνικά".encode("utf-8")
    assert payload["ok"] is True
    assert payload["pages"] == 1
    assert payload["lines"] == 1
    assert payload["failures"] == []


def _run_json(tmp_path, capsys, monkeypatch, stub) -> dict:
    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())
    cli.main(["run", str(source), "--out", str(tmp_path / "out.txt"), "--json"])
    return json.loads(capsys.readouterr().out)


def test_run_json_reports_the_engines_the_run_used(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.result import Ok
    from omniocr.infrastructure.resilience import CircuitBreakerEngine

    class _Engine:
        name = "unlimited-ocr"

    class _WithEngines(_StubOrchestrator):
        def engines(self):
            return (CircuitBreakerEngine(_Engine()),)

    stub = _WithEngines([_page(1, lines=(_line("l1", "α"),))], Ok(b"x"))

    payload = _run_json(tmp_path, capsys, monkeypatch, stub)

    assert payload["engines"] == [{"name": "unlimited-ocr", "device": None, "breaker": "closed"}]


def test_run_json_has_an_empty_engine_list_when_the_pipeline_cannot_say(
    tmp_path, capsys, monkeypatch
) -> None:
    from omniocr.domain.result import Ok

    stub = _StubOrchestrator([_page(1, lines=(_line("l1", "α"),))], Ok(b"x"))

    assert _run_json(tmp_path, capsys, monkeypatch, stub)["engines"] == []


def test_pdf_output_from_a_png_exits_before_the_pipeline_is_built(tmp_path, monkeypatch) -> None:
    source = tmp_path / "in.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\n fake-image")
    built = []
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: built.append(1))

    code = cli.main(["run", str(source), "--out", str(tmp_path / "out.pdf")])

    assert code == cli.EXIT_ENVIRONMENT
    assert built == []


def test_a_failed_write_keeps_the_previous_output(tmp_path, monkeypatch) -> None:
    from omniocr.domain.result import Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    out = tmp_path / "out.txt"
    out.write_bytes(b"previous good output")
    stub = _StubOrchestrator([_page(1, lines=(_line("l1", "new"),))], Ok(b"new output"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    def half_write(self, data):
        with open(self, "wb") as handle:
            handle.write(data[:3])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", half_write)

    with pytest.raises(OSError, match="disk full"):
        cli.main(["run", str(source), "--out", str(out)])

    monkeypatch.undo()
    assert out.read_bytes() == b"previous good output"
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("extra", [[], ["--format", "txt"]])
@pytest.mark.parametrize("linked", [False, True])
def test_the_output_never_replaces_the_input(tmp_path, capsys, monkeypatch, extra, linked) -> None:
    """``run book.pdf --out book.pdf`` destroyed the book after recognizing it."""
    import os

    from omniocr.domain.result import Ok

    source = out = tmp_path / "book.pdf"
    source.write_bytes(b"the only copy")
    if linked:
        out = tmp_path / "link.pdf"
        os.link(source, out)
    stub = _StubOrchestrator([_page(1, lines=(_line("l1", "new"),))], Ok(b"text"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(out), *extra])

    assert code == cli.EXIT_USAGE
    assert "would replace the input" in capsys.readouterr().err
    assert not stub.exported
    assert (source.read_bytes(), out.read_bytes()) == (b"the only copy", b"the only copy")


def test_run_exports_the_assembled_document(tmp_path, monkeypatch) -> None:
    """--structure is applied by the assembler; the CLI must export its result.

    It used to export the raw streamed pages, so --structure did nothing:
    no paragraphs, no joined hyphens, no running heads.
    """
    import dataclasses

    from omniocr.domain.models import DocumentStructure
    from omniocr.domain.result import Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    assembled = DocumentStructure(pages=(dataclasses.replace(_page(1), width=999),))
    stub = _StubOrchestrator(
        [_page(1, lines=(_line("l1", "ok"),))], Ok(b"ok"), assemble=lambda doc: Ok(assembled)
    )
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(tmp_path / "out.txt"), "--structure"])

    assert code == cli.EXIT_OK
    assert stub.exported_document == assembled


def test_drop_running_heads_implies_structure_and_drops_them(tmp_path, monkeypatch) -> None:
    import dataclasses

    from omniocr.domain.models import DocumentStructure, RegionType
    from omniocr.domain.result import Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    head = dataclasses.replace(_line("h", "ΙΛΙΑΔΟΣ Α"), region_type=RegionType.RUNNING_HEAD)
    assembled = DocumentStructure(pages=(_page(1, lines=(head, _line("b", "body"))),))
    stub = _StubOrchestrator([_page(1)], Ok(b"ok"), assemble=lambda doc: Ok(assembled))
    built_with: list[bool] = []

    def build(args, exporter):
        built_with.append(args.structure)
        return stub

    monkeypatch.setattr(cli, "_build_pipeline", build)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(tmp_path / "o.txt"), "--drop-running-heads"])

    assert code == cli.EXIT_OK
    assert built_with == [True]
    assert [line.id for line in stub.exported_document.pages[0].lines] == ["b"]


@pytest.mark.parametrize(
    ("flags", "exported", "dropped"),
    [([], ["b"], 1), (["--keep-running-heads"], ["b", "f"], 0)],
)
def test_running_heads_and_folios_are_left_out_unless_kept(
    tmp_path, capsys, monkeypatch, flags, exported, dropped
) -> None:
    from omniocr.domain.result import Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    stub = _StubOrchestrator([_page(1, lines=(_line("b", "body"), _line("f", "— 7 —")))], Ok(b"ok"))
    built_with: list[bool] = []

    def build(args, exporter):
        built_with.append(args.structure)
        return stub

    monkeypatch.setattr(cli, "_build_pipeline", build)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(tmp_path / "o.txt"), "--json", *flags])

    assert code == cli.EXIT_OK
    assert built_with == [False]  # leaving heads out does not join paragraphs
    assert [line.id for line in stub.exported_document.pages[0].lines] == exported
    report = json.loads(capsys.readouterr().out)
    assert report["running_heads_dropped"] == dropped
    assert report["running_heads"] == [{"page": 1, "text": "— 7 —"}][:dropped]
    assert report["lines"] == 2  # what was recognized, not what was exported


def test_run_fails_when_assembly_fails(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.errors import LayoutError
    from omniocr.domain.result import Err, Ok

    source = tmp_path / "in.png"
    source.write_bytes(b"fake-image")
    stub = _StubOrchestrator(
        [_page(1, lines=(_line("l1", "ok"),))],
        Ok(b"ok"),
        assemble=lambda doc: Err(LayoutError("no geometry")),
    )
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(tmp_path / "out.txt")])

    assert code == cli.EXIT_FAILURE
    assert not stub.exported
    assert "no geometry" in capsys.readouterr().err


def test_default_output_path_uses_input_stem() -> None:
    assert cli._default_output_path(Path("book.pdf"), "docx") == Path("Outputs/book.docx")
    assert cli._default_output_path(Path("scan.png"), "txt") == Path("Outputs/scan.txt")
    assert cli._default_output_path(Path("page.png"), "page") == Path("Outputs/page.xml")


def test_run_without_out_writes_into_outputs_dir(tmp_path, capsys, monkeypatch) -> None:
    """The default output location this exists to guarantee."""
    from omniocr.domain.result import Ok

    monkeypatch.setattr(cli, "_OUTPUT_DIR", tmp_path / "Outputs")
    source = tmp_path / "book.png"
    source.write_bytes(b"fake-image")

    stub = _StubOrchestrator([_page(1, lines=(_line("l1", "ok"),))], Ok(b"ok"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--json"])
    payload = json.loads(capsys.readouterr().out)

    expected = tmp_path / "Outputs" / "book.txt"
    assert code == cli.EXIT_OK
    assert expected.is_file()
    assert expected.read_bytes() == b"ok"
    assert payload["output"] == str(expected)


def test_run_without_out_respects_format_override(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.result import Ok

    monkeypatch.setattr(cli, "_OUTPUT_DIR", tmp_path / "Outputs")
    source = tmp_path / "book.png"
    source.write_bytes(b"fake-image")

    stub = _StubOrchestrator([_page(1)], Ok(b"<xml/>"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    cli.main(["run", str(source), "--format", "alto", "--json"])

    assert (tmp_path / "Outputs" / "book.xml").is_file()


def test_run_max_pages_stops_early(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.result import Ok

    source = tmp_path / "in.pdf"
    source.write_bytes(b"fake-pdf")
    out = tmp_path / "out.txt"

    stub = _StubOrchestrator([_page(n) for n in range(1, 11)], Ok(b""))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(out), "--max-pages", "3", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == cli.EXIT_OK
    assert payload["pages"] == 3


def test_run_reports_page_failures_and_exits_nonzero(tmp_path, capsys, monkeypatch) -> None:
    """Partial output is written, but the caller must be able to detect it."""
    from omniocr.domain.models import PageFailure
    from omniocr.domain.result import Ok

    source = tmp_path / "in.pdf"
    source.write_bytes(b"fake-pdf")
    out = tmp_path / "out.txt"

    failed = _page(2, failures=(PageFailure(error_type="EngineError", message="boom"),))
    stub = _StubOrchestrator([_page(1, lines=(_line("l1", "ok"),)), failed], Ok(b"ok"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(out), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == cli.EXIT_FAILURE
    assert out.is_file(), "partial output must still be written"
    assert payload["ok"] is False
    assert payload["failures"] == [{"page": 2, "type": "EngineError", "message": "boom"}]


def _run_with_pages(tmp_path, capsys, monkeypatch, pages):
    from omniocr.domain.result import Ok

    source = tmp_path / "in.pdf"
    source.write_bytes(b"fake-pdf")
    stub = _StubOrchestrator(pages, Ok(b"ok"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())
    code = cli.main(["run", str(source), "--out", str(tmp_path / "out.txt"), "--json"])
    return code, json.loads(capsys.readouterr().out)


def _empty(number):
    from omniocr.domain.models import PageFailure

    return _page(number, failures=(PageFailure(error_type="EmptyPage", message="no lines"),))


def test_run_exits_ok_when_only_some_pages_are_blank(tmp_path, capsys, monkeypatch) -> None:
    """A book has blank pages; they are listed but do not fail the run."""
    pages = [_empty(1), _page(2, lines=(_line("l1", "ok"),)), _empty(3)]

    code, payload = _run_with_pages(tmp_path, capsys, monkeypatch, pages)

    assert code == cli.EXIT_OK
    assert payload["ok"] is True
    assert payload["failures"] == []
    assert payload["empty_pages"] == [1, 3]


def test_run_lists_warnings_and_still_exits_ok(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.models import PageWarning, WarningKind
    from omniocr.domain.result import Ok

    warned = replace(
        _page(4, lines=(_line("l1", "ok"),)),
        warnings=(
            PageWarning(WarningKind.UNPLACED_TEXT, "read outside every line", "σχόλιον"),
            PageWarning(WarningKind.UNPLACED_TEXT, "read outside every line", "12"),
            PageWarning(WarningKind.ENGINE_FAILED, "kraken: down"),
            PageWarning(WarningKind.UNUSABLE_CHARACTERS, "3 characters"),
        ),
    )
    source = tmp_path / "in.pdf"
    source.write_bytes(b"fake-pdf")
    stub = _StubOrchestrator([warned], Ok(b"ok"))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(tmp_path / "out.txt"), "--json"])

    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert (code, payload["ok"], payload["failures"]) == (cli.EXIT_OK, True, [])
    assert payload["warnings"] == [
        {
            "page": 4,
            "type": "unplaced_text",
            "message": "read outside every line",
            "text": "σχόλιον",
        },
        {"page": 4, "type": "unplaced_text", "message": "read outside every line", "text": "12"},
        {"page": 4, "type": "engine_failed", "message": "kraken: down"},
        {"page": 4, "type": "unusable_characters", "message": "3 characters"},
    ]
    assert "page 4: left out 2 words read outside every line: σχόλιον 12\n" in output.err
    assert "page 4: an engine failed: kraken: down\n" in output.err
    assert "page 4: 3 characters\n" in output.err


def test_run_exits_failure_when_every_page_is_blank(tmp_path, capsys, monkeypatch) -> None:
    """Nothing read at all means a wrong model or script, not a book."""
    code, payload = _run_with_pages(tmp_path, capsys, monkeypatch, [_empty(1), _empty(2)])

    assert code == cli.EXIT_FAILURE
    assert payload["ok"] is False


def test_run_exits_failure_when_a_page_fails_beside_blank_ones(
    tmp_path, capsys, monkeypatch
) -> None:
    from omniocr.domain.models import PageFailure

    broken = _page(3, failures=(PageFailure(error_type="EngineError", message="boom"),))
    pages = [_page(1, lines=(_line("l1", "ok"),)), _empty(2), broken]

    code, payload = _run_with_pages(tmp_path, capsys, monkeypatch, pages)

    assert code == cli.EXIT_FAILURE
    assert [f["page"] for f in payload["failures"]] == [3]
    assert payload["empty_pages"] == [2]


def test_run_export_failure_exits_failure(tmp_path, capsys, monkeypatch) -> None:
    from omniocr.domain.errors import ExportError
    from omniocr.domain.result import Err

    source = tmp_path / "in.png"
    source.write_bytes(b"x")
    out = tmp_path / "out.txt"

    stub = _StubOrchestrator([_page(1)], Err(ExportError("no font")))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(["run", str(source), "--out", str(out), "--json"])
    captured = capsys.readouterr()

    assert code == cli.EXIT_FAILURE
    assert not out.exists()
    assert "no font" in captured.err
    assert captured.out == "", "stdout must stay clean for machine consumers"


def test_run_missing_input_exits_usage(tmp_path, capsys) -> None:
    code = cli.main(
        ["run", str(tmp_path / "nope.pdf"), "--out", str(tmp_path / "out.txt"), "--json"]
    )
    assert code == cli.EXIT_USAGE
    assert "input not found" in capsys.readouterr().err


def test_run_missing_kraken_model_exits_environment(tmp_path, capsys, monkeypatch) -> None:
    source = tmp_path / "in.png"
    source.write_bytes(b"x")
    monkeypatch.setattr(cli, "_MODELS_DIR", tmp_path / "empty-models")
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    code = cli.main(
        ["run", str(source), "--out", str(tmp_path / "out.txt"), "--engine", "kraken", "--json"]
    )
    assert code == cli.EXIT_ENVIRONMENT
    assert "no Kraken model" in capsys.readouterr().err


def test_progress_never_pollutes_stdout(tmp_path, capsys, monkeypatch) -> None:
    """Human progress goes to stderr so `--json | jq` is always safe."""
    from omniocr.domain.result import Ok

    source = tmp_path / "in.pdf"
    source.write_bytes(b"x")
    out = tmp_path / "out.txt"

    stub = _StubOrchestrator([_page(n) for n in (1, 2)], Ok(b""))
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: stub)
    monkeypatch.setattr(cli, "_build_exporter", lambda fmt, payload: object())

    cli.main(["run", str(source), "--out", str(out), "--json"])
    captured = capsys.readouterr()

    json.loads(captured.out)  # stdout must be exactly one JSON document
    assert "page 1" in captured.err


# --- doctor and run say what is wrong with the choice of model --------------


def _damaged_manifest(tmp_path, monkeypatch) -> None:
    (tmp_path / "only.mlmodel").write_bytes(b"x")
    (tmp_path / "manifest.json").write_text("{ cut of", encoding="utf-8")
    monkeypatch.setattr(cli, "_MODELS_DIR", tmp_path)


def test_doctor_reports_a_damaged_manifest(tmp_path, capsys, monkeypatch) -> None:
    _damaged_manifest(tmp_path, monkeypatch)

    code = cli.main(["doctor", "--json"])

    assert code == cli.EXIT_ENVIRONMENT
    assert any(
        "cannot read the model manifest" in p
        for p in json.loads(capsys.readouterr().out)["problems"]
    )


def test_doctor_shows_a_damaged_promotion_and_one_of_unknown_parent(
    tmp_path, capsys, monkeypatch
) -> None:
    from test_model_registry import _edit_index, _models, _promote

    models = _models(tmp_path)
    _promote(tmp_path, "bad", "")
    _promote(tmp_path, "old", "")
    _edit_index(models, lambda records: records[0].pop("engine"))
    monkeypatch.setattr(cli, "_MODELS_DIR", models)

    cli.main(["doctor", "--json"])
    payload = json.loads(capsys.readouterr().out)
    cli.main(["doctor"])
    text = capsys.readouterr().out

    assert any("ignoring record 1" in p for p in payload["problems"])
    assert len(payload["model_notes"]) == 1
    assert "its parent is unknown" in payload["model_notes"][0]
    assert payload["model_notes"][0] in text


@pytest.mark.parametrize("command", ["run", "eval"])
def test_a_damaged_manifest_ends_the_command_with_the_environment_code(
    tmp_path, capsys, monkeypatch, command
) -> None:
    _damaged_manifest(tmp_path, monkeypatch)
    (tmp_path / "test").mkdir()
    page = tmp_path / "test" / "modern-1.png"
    page.write_bytes(b"page")
    page.with_suffix(".txt").write_text("α", encoding="utf-8")
    arguments = {
        "run": ["run", str(page), "--out", str(tmp_path / "out.txt")],
        "eval": ["eval", "--engine", "kraken", "--corpus", str(tmp_path)],
    }

    assert cli.main(arguments[command]) == cli.EXIT_ENVIRONMENT
    assert "cannot read the model manifest" in capsys.readouterr().err


# ---------------------------------------------------------------- PAGE output


def _run_page_export(tmp_path, monkeypatch, numbers, *arguments: str) -> int:
    """Run ``--format page`` with the real exporter over ready-made pages."""
    from omniocr.infrastructure.exporters import PageXmlExporter

    class _Book(_StubOrchestrator):
        def count_pages(self, document: bytes) -> int:
            return len(numbers)

        def export(self, document, context=None):
            return PageXmlExporter().export(document, context)

    source = tmp_path / "in.v1.pdf"
    source.write_bytes(b"fake-pdf")
    pages = [_page(number, lines=(_line(f"l{number}", "λό\x02γος"),)) for number in numbers]
    monkeypatch.setattr(cli, "_build_pipeline", lambda args, exporter: _Book(pages, None))
    monkeypatch.setattr(cli, "_OUTPUT_DIR", tmp_path / "Outputs")
    return cli.main(["run", str(source), "--format", "page", *arguments])


@pytest.mark.parametrize(("numbers", "name"), [([1], "in.v1.xml"), ([1, 2], "in.v1.zip")])
def test_page_export_names_the_default_file_after_its_content(
    tmp_path, monkeypatch, numbers, name
) -> None:
    assert _run_page_export(tmp_path, monkeypatch, numbers) == cli.EXIT_OK

    (written,) = (tmp_path / "Outputs").iterdir()
    assert written.name == name
    assert written.read_bytes().startswith(b"PK" if name.endswith(".zip") else b"<?xml")


@pytest.mark.parametrize(
    ("numbers", "asked", "right"), [([1, 2], "b.xml", "b.zip"), ([1], "b.zip", "b.xml")]
)
def test_page_export_refuses_a_name_that_does_not_fit_its_content(
    tmp_path, capsys, monkeypatch, numbers, asked, right
) -> None:
    out = tmp_path / asked

    code = _run_page_export(tmp_path, monkeypatch, numbers, "--out", str(out))

    output = capsys.readouterr().err
    assert code == cli.EXIT_USAGE
    assert str(tmp_path / right) in output
    assert "page 1: ok" not in output  # refused before the first page is read
    assert not out.exists()


def test_page_export_of_the_first_page_of_a_book_is_xml(tmp_path, monkeypatch) -> None:
    out = tmp_path / "b.xml"

    code = _run_page_export(tmp_path, monkeypatch, [1, 2], "--out", str(out), "--max-pages", "1")

    assert code == cli.EXIT_OK
    assert out.read_bytes().startswith(b"<?xml")


def test_run_reports_the_characters_that_xml_cannot_hold(tmp_path, capsys, monkeypatch) -> None:
    assert _run_page_export(tmp_path, monkeypatch, [1, 2], "--json") == cli.EXIT_OK

    output = capsys.readouterr()
    warnings = json.loads(output.out)["warnings"]
    assert [(w["page"], w["type"]) for w in warnings] == [
        (1, "replaced_characters"),
        (2, "replaced_characters"),
    ]
    assert "page 2: characters that XML does not allow, written as U+FFFD: 1\n" in output.err


# ---------------------------------------------------------------- option checks


@pytest.mark.parametrize(
    "option",
    [("--max-pages", "0"), ("--max-pages", "-1"), ("--variants", "0")]
    + [("--variants", "2"), ("--variants", "5")],
)
def test_a_count_that_cannot_work_is_refused_while_parsing(option, capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["run", "book.pdf", "--out", "book.txt", *option])
    assert stopped.value.code == cli.EXIT_USAGE
    assert option[0] in capsys.readouterr().err


# ---------------------------------------------------------------- eval --baseline


def _run_eval(tmp_path, monkeypatch, capsys, baseline: str, *options: str):
    """Evaluate one modern and one ancient page; the engine reads both as "α"."""
    from PIL import Image

    from omniocr.domain.models import BBox, Confidence, OCRBlock
    from omniocr.domain.result import Ok

    class _Engine:
        name = "stub"

        def extract(self, page, context):
            return Ok((OCRBlock("b", "α", Confidence(1.0), BBox(0, 0, 10, 10)),))

    (tmp_path / "test").mkdir()
    for name, truth in (("modern-1", "α"), ("ancient-1", "β")):
        Image.new("L", (20, 20), 255).save(tmp_path / "test" / f"{name}.png")
        (tmp_path / "test" / f"{name}.txt").write_text(truth, encoding="utf-8")
    path = tmp_path / "baseline.json"
    path.write_text(baseline, encoding="utf-8")
    monkeypatch.setattr(cli, "_build_eval_engine", lambda args: _Engine())
    code = cli.main(["eval", "--corpus", str(tmp_path), "--baseline", str(path), *options])
    return code, capsys.readouterr()


GOOD, BAD = '{"cer": 1.0, "wer": 1.0}', '{"cer": 0.0, "wer": 0.0}'


@pytest.mark.parametrize(
    ("baseline", "code", "regressed", "missing"),
    [
        (f'{{"modern": {GOOD}, "ancient": {GOOD}}}', cli.EXIT_OK, [], []),
        (f'{{"modern": {GOOD}}}', cli.EXIT_USAGE, [], ["ancient"]),
        # Both are reported, and the measured regression decides the exit code.
        (f'{{"ancient": {BAD}}}', cli.EXIT_FAILURE, ["ancient"], ["modern"]),
        ("{}", cli.EXIT_USAGE, [], ["ancient", "modern"]),
    ],
)
def test_eval_names_each_script_the_baseline_lacks(
    tmp_path, monkeypatch, capsys, baseline, code, regressed, missing
) -> None:
    got, output = _run_eval(tmp_path, monkeypatch, capsys, baseline, "--json")
    report = json.loads(output.out)

    assert got == code
    assert report["ok"] is (code == cli.EXIT_OK)
    assert report["regressed"] == regressed
    assert sorted(report["not_in_baseline"]) == missing
    assert set(report["per_script_cer"]) == {"modern", "ancient"}  # still measured and shown
    assert all(script in output.err for script in missing)


@pytest.mark.parametrize("name", ["baselines.json", "engine_baselines.json"])
def test_a_baseline_file_for_pages_is_explained(tmp_path, monkeypatch, capsys, name) -> None:
    pages = (Path(__file__).parent / "corpus" / name).read_text(encoding="utf-8")
    code, output = _run_eval(tmp_path, monkeypatch, capsys, pages)

    assert code == cli.EXIT_USAGE
    assert "one entry for each script" in output.err
    assert "not for each page" in output.err
    assert "modern     cer=0.0000" in output.out


@pytest.mark.parametrize(
    "baseline", ["not json", "[]", '{"modern": {"cer": 0.1}}', '{"modern": {"cer": NaN, "wer": 0}}']
)
def test_a_baseline_that_cannot_be_used_is_refused(tmp_path, monkeypatch, capsys, baseline) -> None:
    code, output = _run_eval(tmp_path, monkeypatch, capsys, baseline)
    assert code == cli.EXIT_USAGE
    assert "cannot use the baseline" in output.err
