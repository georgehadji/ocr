"""The training script's page-image loading: the corrections name pages by number."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable

import pytest

from omniocr.domain.corrections import Correction
from omniocr.domain.models import BBox, ModelRef, Script, document_id
from omniocr.domain.errors import PromotionRefused, RefusalReason, TrainingError
from omniocr.domain.result import Err, Ok
from omniocr.domain.training import TrainingOutcome, TrainingReport
from omniocr.infrastructure.corrections_store import SqliteCorrectionStore

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "train_kraken.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("train_kraken", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_page_images(pages_dir: Path) -> dict[int, bytes]:
    images: dict[int, bytes] = _load_script()._load_page_images(pages_dir)
    return images


def _stored(tmp_path: Path, *lines: tuple[str, int]) -> list[str]:
    """A store with one correction for each (document id, page), as script arguments."""
    path = tmp_path / "corrections.db"
    store = SqliteCorrectionStore(path)
    store.append_many(
        [
            Correction(
                line_id=f"p{page}-l1",
                page_number=page,
                original_text="a",
                corrected_text="b",
                corrected_by="tester",
                corrected_at="2026-01-01",
                bbox=BBox(0, 0, 10, 10),
                script=Script.MODERN,
                document_id=book,
            )
            for book, page in lines
        ]
    )
    store.close()
    return ["--corrections-db", str(path)]


class _CapturingOrchestrator:
    def __init__(self, result: object = None) -> None:
        self.parent: ModelRef | None = None
        self.page_images: dict[tuple[str, int], bytes] = {}
        self._result = result or Ok(TrainingReport(TrainingOutcome.NO_CORRECTIONS))

    def run_training(
        self, parent_model: ModelRef, page_images: dict[tuple[str, int], bytes], **_: object
    ) -> object:
        self.parent = parent_model
        self.page_images = page_images
        return self._result


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    resolve: Callable[..., str],
    *extra: str,
    result: object = None,
    code: list[int] | None = None,
) -> ModelRef | None:
    pages = tmp_path / "pages"
    pages.mkdir(exist_ok=True)
    (pages / "1.png").write_bytes(b"page")
    module = _load_script()
    orchestrator = _CapturingOrchestrator(result)
    monkeypatch.setattr(module, "create_training_pipeline", lambda **_: orchestrator)
    monkeypatch.setattr(module, "resolve_kraken_model", resolve)
    argv = ["train_kraken.py", "--corpus", str(tmp_path), "--pages-dir", str(pages), *extra]
    argv += _stored(tmp_path, ("book", 1))
    monkeypatch.setattr(sys, "argv", argv)
    exit_code = module.main()
    if code is not None:
        code.append(int(exit_code))
    return orchestrator.parent


def test_base_model_defaults_to_the_resolved_model_for_the_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    resolved = tmp_path / "promoted.mlmodel"
    resolved.write_bytes(b"weights")
    seen: list[Script | None] = []

    def resolve(script: Script | None = None) -> str:
        seen.append(script)
        return str(resolved)

    parent = _run_main(monkeypatch, tmp_path, resolve, "--script", "ancient")

    assert parent is not None and parent.model_name == str(resolved)
    assert seen == [Script.ANCIENT]


def test_explicit_base_model_skips_the_resolver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    explicit = tmp_path / "explicit.mlmodel"
    explicit.write_bytes(b"weights")

    def resolve(script: Script | None = None) -> str:
        raise AssertionError("resolver must not run when --base-model is given")

    parent = _run_main(monkeypatch, tmp_path, resolve, "--base-model", str(explicit))

    assert parent is not None and parent.model_name == str(explicit)


def test_page_images_are_keyed_by_the_number_in_the_file_name(tmp_path: Path) -> None:
    (tmp_path / "1.png").write_bytes(b"one")
    (tmp_path / "12.JPG").write_bytes(b"twelve")
    (tmp_path / "notes.txt").write_bytes(b"not an image")
    (tmp_path / "cover.png").write_bytes(b"no page number")

    assert _load_page_images(tmp_path) == {1: b"one", 12: b"twelve"}


# --- how the run ended: exit code and --json --------------------------------


def _ended(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    result: object,
    *extra: str,
) -> tuple[int, str, str]:
    base = tmp_path / "base.mlmodel"
    base.write_bytes(b"weights")
    code: list[int] = []
    _run_main(
        monkeypatch,
        tmp_path,
        lambda script=None: str(base),
        "--base-model",
        str(base),
        *extra,
        result=result,
        code=code,
    )
    captured = capsys.readouterr()
    return code[0], captured.out, captured.err


def _promoted_report(tmp_path: Path) -> TrainingReport:
    from test_model_registry import _promoted

    return TrainingReport(TrainingOutcome.PROMOTED, promoted=_promoted(tmp_path, b"w"))


def test_a_promoted_run_exits_zero(monkeypatch, tmp_path, capsys) -> None:
    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(_promoted_report(tmp_path)))

    assert code == 0
    assert "Model promoted!" in out


def _refused() -> TrainingReport:
    return TrainingReport(
        TrainingOutcome.REFUSED,
        refusal=PromotionRefused("script polytonic CER regressed", RefusalReason.SCRIPT_REGRESSED),
    )


def test_a_refused_run_still_exits_zero_and_says_why(monkeypatch, tmp_path, capsys) -> None:
    # Before the outcome was typed this exited 0; a caller that retrains on a
    # schedule must not start failing because the candidate was not good enough.
    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(_refused()))

    assert code == 0
    assert "Not promoted: script polytonic CER regressed" in out


@pytest.mark.parametrize("outcome", [TrainingOutcome.NO_CORRECTIONS, TrainingOutcome.NO_SAMPLES])
def test_nothing_to_train_on_still_exits_zero(monkeypatch, tmp_path, capsys, outcome) -> None:
    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(TrainingReport(outcome)))

    assert code == 0
    assert "Nothing to train on" in out


def test_strict_exit_refused_exits_four(monkeypatch, tmp_path, capsys) -> None:
    code, _, _ = _ended(monkeypatch, tmp_path, capsys, Ok(_refused()), "--strict-exit")

    assert code == 4


@pytest.mark.parametrize("outcome", [TrainingOutcome.NO_CORRECTIONS, TrainingOutcome.NO_SAMPLES])
def test_strict_exit_nothing_to_train_on_exits_five(monkeypatch, tmp_path, capsys, outcome) -> None:
    code, _, _ = _ended(monkeypatch, tmp_path, capsys, Ok(TrainingReport(outcome)), "--strict-exit")

    assert code == 5


def test_strict_exit_leaves_a_promoted_run_at_zero(monkeypatch, tmp_path, capsys) -> None:
    code, _, _ = _ended(
        monkeypatch, tmp_path, capsys, Ok(_promoted_report(tmp_path)), "--strict-exit"
    )

    assert code == 0


def test_a_training_error_exits_one_on_stderr(monkeypatch, tmp_path, capsys) -> None:
    code, out, err = _ended(monkeypatch, tmp_path, capsys, Err(TrainingError("ketos exploded")))

    assert code == 1
    assert "Training failed: ketos exploded" in err
    assert out == ""


def test_a_missing_base_model_exits_three(monkeypatch, tmp_path, capsys) -> None:
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "1.png").write_bytes(b"page")
    module = _load_script()
    argv = [
        "train_kraken.py",
        "--corpus",
        str(tmp_path),
        "--pages-dir",
        str(pages),
        "--base-model",
        str(tmp_path / "absent.mlmodel"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert module.main() == 3
    assert "Base model not found" in capsys.readouterr().err


def test_json_is_one_object_a_caller_can_branch_on(monkeypatch, tmp_path, capsys) -> None:
    import json

    refused = TrainingReport(
        TrainingOutcome.REFUSED,
        refusal=PromotionRefused(
            "improvement 0.10% is below minimum", RefusalReason.BELOW_THRESHOLD
        ),
    )

    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(refused), "--json")

    record = json.loads(out)
    assert code == 0
    assert record["outcome"] == "refused"
    assert record["exit_code"] == 0
    assert record["reason"] == "below_threshold"


def test_json_with_strict_exit_reports_the_finer_code(monkeypatch, tmp_path, capsys) -> None:
    import json

    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(_refused()), "--json", "--strict-exit")

    record = json.loads(out)
    assert code == 4
    assert record["outcome"] == "refused"
    assert record["exit_code"] == 4


@pytest.mark.parametrize("flag", ["--json", "--js"])
def test_json_reports_a_usage_error_as_json(monkeypatch, capsys, flag) -> None:
    """A --json caller parses stdout; argparse's plain-text error would break it.

    ``--js`` is an abbreviation argparse accepts for ``--json``, so it counts too.
    """
    import json

    module = _load_script()
    monkeypatch.setattr(sys, "argv", ["train_kraken.py", flag, "--corpus", "c"])

    with pytest.raises(SystemExit) as exited:
        module.main()

    record = json.loads(capsys.readouterr().out)
    assert exited.value.code == 2
    assert record["outcome"] == "error"
    assert record["exit_code"] == 2
    assert "--pages-dir" in record["message"]


def test_without_json_a_usage_error_stays_argparse_text(monkeypatch, capsys) -> None:
    module = _load_script()
    monkeypatch.setattr(sys, "argv", ["train_kraken.py", "--corpus", "c"])

    with pytest.raises(SystemExit) as exited:
        module.main()

    captured = capsys.readouterr()
    assert exited.value.code == 2
    assert captured.out == ""
    assert "--pages-dir" in captured.err


class _Crashes:
    def run_training(self, **_: object) -> object:
        raise RuntimeError("disk vanished")


def _crash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> int:
    base = tmp_path / "base.mlmodel"
    base.write_bytes(b"weights")
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "1.png").write_bytes(b"page")
    module = _load_script()
    monkeypatch.setattr(module, "create_training_pipeline", lambda **_: _Crashes())
    argv = ["train_kraken.py", "--corpus", str(tmp_path), "--pages-dir", str(pages)]
    argv += _stored(tmp_path, ("book", 1))
    monkeypatch.setattr(sys, "argv", [*argv, "--base-model", str(base), *extra])
    return int(module.main())


def test_json_reports_a_crash_as_json(monkeypatch, tmp_path, capsys) -> None:
    import json

    code = _crash(monkeypatch, tmp_path, "--json")

    record = json.loads(capsys.readouterr().out)
    assert code == 1
    assert record == {
        "outcome": "error",
        "exit_code": 1,
        "message": "Training crashed: RuntimeError: disk vanished",
    }


def test_without_json_a_crash_keeps_its_traceback(monkeypatch, tmp_path) -> None:
    with pytest.raises(RuntimeError, match="disk vanished"):
        _crash(monkeypatch, tmp_path)


def test_json_of_a_promotion_carries_the_model(monkeypatch, tmp_path, capsys) -> None:
    import json

    report = _promoted_report(tmp_path)

    _, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(report), "--json")

    record = json.loads(out)
    assert record["outcome"] == "promoted"
    assert record["model_hash"] == report.promoted.model_ref.model_hash
    assert record["improvement_pct"] == report.promoted.improvement_pct


def test_a_sideways_page_image_is_cropped_upright_as_the_review_saw_it(tmp_path: Path) -> None:
    import io

    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("L", (40, 20)).save(tmp_path / "1.jpg", exif=exif)

    images = _load_page_images(tmp_path)

    assert Image.open(io.BytesIO(images[1])).size == (20, 40)


# --- which book the corrections are of -------------------------------------


def _train(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *arguments: str
) -> tuple[int, _CapturingOrchestrator]:
    base = tmp_path / "base.mlmodel"
    base.write_bytes(b"weights")
    module = _load_script()
    orchestrator = _CapturingOrchestrator()
    monkeypatch.setattr(module, "create_training_pipeline", lambda **_: orchestrator)
    argv = ["train_kraken.py", "--corpus", str(tmp_path), "--base-model", str(base)]
    argv += ["--output-dir", str(tmp_path / "out"), *arguments]
    monkeypatch.setattr(sys, "argv", argv)
    return int(module.main()), orchestrator


def _pages(tmp_path: Path) -> list[str]:
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "1.png").write_bytes(b"page")
    return ["--pages-dir", str(pages)]


def _pdf(path: Path, *widths: int) -> str:
    """A PDF with a page of each width in points; returns its document id."""
    fitz = pytest.importorskip("fitz")
    with fitz.open() as pdf:
        for width in widths:
            pdf.new_page(width=width, height=72)
        pdf.save(path)
    return document_id(path.read_bytes())


def test_only_the_corrected_pages_of_each_document_are_rendered_at_the_pipelines_scale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io

    from PIL import Image

    from omniocr.infrastructure.ingest import DocumentPageSource

    first, second = tmp_path / "first.pdf", tmp_path / "second.pdf"
    one, two = _pdf(first, 72, 144, 216), _pdf(second, 288)
    store = _stored(tmp_path, (one, 2), (one, 2), (two, 1))

    code, ran = _train(
        monkeypatch, tmp_path, "--document", str(first), "--document", str(second), *store
    )

    assert code == 0
    sizes = {key: Image.open(io.BytesIO(data)).size for key, data in ran.page_images.items()}
    read = {
        (book, page.number): (page.width, page.height)
        for book, path in ((one, first), (two, second))
        for page in DocumentPageSource().stream(path.read_bytes())
    }
    assert sizes == {(one, 2): read[one, 2], (two, 1): read[two, 1]}


def test_a_directory_of_pages_belongs_to_the_one_document_in_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code, ran = _train(monkeypatch, tmp_path, *_pages(tmp_path), *_stored(tmp_path, ("book", 1)))

    assert code == 0
    assert ran.page_images == {("book", 1): b"page"}


def test_a_directory_of_pages_is_refused_when_the_store_holds_two_documents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _stored(tmp_path, ("book", 1), ("other", 1))

    code, ran = _train(monkeypatch, tmp_path, *_pages(tmp_path), *store)

    assert code == 2
    assert ran.parent is None
    assert "--document" in capsys.readouterr().err


def test_corrections_that_are_left_out_are_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    book = tmp_path / "book.pdf"
    store = _stored(tmp_path, (_pdf(book, 72), 1), ("", 1), ("", 2), ("other", 1))

    _train(monkeypatch, tmp_path, "--document", str(book), *store)
    text = capsys.readouterr().out
    _train(monkeypatch, tmp_path, "--document", str(book), *store, "--json")
    record = json.loads(capsys.readouterr().out)

    assert "Left out 2 corrections stored without their document" in text
    assert "Left out 1 corrections of documents that were not given" in text
    assert record["corrections_without_document"] == 2
    assert record["corrections_of_other_documents"] == 1


def test_a_missing_store_is_an_error_and_is_not_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    absent = tmp_path / "absent.db"

    code, _ = _train(monkeypatch, tmp_path, *_pages(tmp_path), "--corrections-db", str(absent))

    assert code == 3
    assert "Corrections store not found" in capsys.readouterr().err
    assert not absent.exists()


def test_a_damaged_store_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    damaged = tmp_path / "corrections.db"
    damaged.write_bytes(b"not a database" * 100)

    code, _ = _train(monkeypatch, tmp_path, *_pages(tmp_path), "--corrections-db", str(damaged))

    assert code == 3
    assert "corrections.db" in capsys.readouterr().err


def test_a_page_that_the_document_does_not_have_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = tmp_path / "book.pdf"
    store = _stored(tmp_path, (_pdf(book, 72), 9))

    code, _ = _train(monkeypatch, tmp_path, "--document", str(book), *store)

    assert code == 3
    assert "Page 9 of" in capsys.readouterr().err


def test_a_document_that_is_not_there_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _stored(tmp_path, ("book", 1))

    assert _train(monkeypatch, tmp_path, "--document", str(tmp_path / "no.pdf"), *store)[0] == 3


def test_a_damaged_manifest_exits_three(monkeypatch, tmp_path, capsys) -> None:
    from omniocr.infrastructure.model_manifest import ManifestError

    def resolve(script: Script | None = None) -> str:
        raise ManifestError("cannot read the model manifest")

    code: list[int] = []
    _run_main(monkeypatch, tmp_path, resolve, code=code)

    assert code == [3]
    assert "cannot read the model manifest" in capsys.readouterr().err


@pytest.mark.parametrize("over_the_default", [True, False])
def test_a_promotion_says_whether_recognition_will_use_it(
    monkeypatch, tmp_path, capsys, over_the_default: bool
) -> None:
    import json

    from test_model_registry import _models, _promote

    from omniocr.infrastructure.model_manifest import kraken_promotions
    from omniocr.infrastructure.model_registry import FileModelRegistry
    from omniocr.infrastructure.models import sha256_file

    default = sha256_file(_models(tmp_path) / "default.mlmodel")
    _promote(tmp_path, "tuned", default if over_the_default else "f" * 64)
    stored = FileModelRegistry(tmp_path / "models" / "promoted")
    promoted = stored.promoted_for_script(Script.POLYTONIC)
    monkeypatch.chdir(tmp_path)
    report = Ok(TrainingReport(TrainingOutcome.PROMOTED, promoted=promoted))

    code, text, _ = _ended(monkeypatch, tmp_path, capsys, report, "--strict-exit")
    _, out, _ = _ended(monkeypatch, tmp_path, capsys, report, "--json")

    assert code == 0
    assert ("recognition will not use it by default" in text) is not over_the_default
    assert json.loads(out)["used_by_default"] is over_the_default
    assert (
        kraken_promotions().promoted_for_script(Script.POLYTONIC) is not None
    ) is over_the_default


def test_a_damaged_manifest_after_training_does_not_hide_the_promotion(
    monkeypatch, tmp_path, capsys
) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "manifest.json").write_text("{", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    code, out, _ = _ended(monkeypatch, tmp_path, capsys, Ok(_promoted_report(tmp_path)))

    assert code == 0
    assert "Model promoted!" in out and "will not use it by default" in out
