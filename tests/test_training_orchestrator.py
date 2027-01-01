"""Evaluation counts misses, and training compares real engines (audit PR4)."""

from __future__ import annotations

from pathlib import Path

from omniocr.application.evaluation import evaluate
from omniocr.application.ground_truth import SampleSpecification, assemble_training_samples
from omniocr.application.promotion import BeatsParentOnHeldOut
from omniocr.application.training_orchestrator import TrainingOrchestrator
from omniocr.composition.training import _CorpusEvaluator
from omniocr.domain.corpus import SplitName
from omniocr.domain.corrections import Correction
from omniocr.domain.errors import CorrectionStoreError, RefusalReason, TrainingError
from omniocr.domain.models import BBox, Confidence, ModelRef, OCRBlock, Script
from omniocr.domain.result import Err, Ok
from omniocr.domain.training import ModelCandidate
from omniocr.infrastructure.corpus_repository import FileCorpusRepository
from omniocr.infrastructure.mlflow_registry import InMemoryModelRegistry

TEXT = "γειά σου"


def _block(text: str) -> OCRBlock:
    return OCRBlock("b", text, Confidence(90), BBox(0, 0, 10, 10))


def _corpus(root: Path, pages: int) -> FileCorpusRepository:
    split = root / "test"
    split.mkdir(parents=True)
    for number in range(1, pages + 1):
        (split / f"modern-{number}.png").write_bytes(f"page-{number}".encode())
        (split / f"modern-{number}.txt").write_text(TEXT, encoding="utf-8")
    return FileCorpusRepository(root)


# --- [10] an empty output is an error, not a missing sample ---------------


def test_a_model_that_reads_one_page_of_ten_scores_cer_0_9(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path / "corpus", 10)

    class ReadsPageOne:
        name = "reads-page-one"

        def extract(self, page, context):
            return Ok((_block(TEXT),) if page.content == b"page-1" else ())

    result = evaluate(ReadsPageOne(), corpus.pages(SplitName.TEST), SplitName.TEST)

    assert result.is_ok()
    assert abs(result.value.per_script_cer[Script.MODERN] - 0.9) < 1e-9
    assert abs(result.value.per_script_wer[Script.MODERN] - 0.9) < 1e-9


# --- [11] the orchestrator evaluates the candidate and its parent ---------


class _Store:
    def __init__(self, corrections: list[Correction]) -> None:
        self._corrections = corrections

    def all_accepted(self):
        return Ok(self._corrections)


class _Cropper:
    def crop(self, page_image, bbox):
        return Ok(b"crop")


class _Exporter:
    def export(self, samples, out):
        out.mkdir(parents=True, exist_ok=True)
        return Ok(out)


class _Trainer:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def train(self, data, parent, params):
        path = self._directory / "candidate.mlmodel"
        path.write_bytes(b"weights")
        return Ok(ModelCandidate(path, "c" * 64, parent, "run-1"))


def _correction() -> Correction:
    return Correction(
        line_id="p1-line-1",
        page_number=1,
        original_text="x",
        corrected_text=TEXT,
        corrected_by="tester",
        corrected_at="2026-11-04T12:00:00",
        bbox=BBox(0, 0, 100, 20),
        script=Script.MODERN,
        document_id="book",
    )


class _EngineOn:
    """Reads every corpus page correctly (``good``) or not at all."""

    def __init__(self, path: Path, good: bool) -> None:
        self.name = f"engine:{path.name}"
        self._good = good

    def extract(self, page, context):
        return Ok((_block(TEXT),) if self._good else ())


def _orchestrator(tmp_path: Path, candidate_is_good: bool, calls: list[Path], evaluator):
    def factory(path: Path):
        calls.append(path)
        return _EngineOn(path, good=candidate_is_good and path.name == "candidate.mlmodel")

    return TrainingOrchestrator(
        correction_store=_Store([_correction()]),
        cropper=_Cropper(),
        exporter=_Exporter(),
        trainer=_Trainer(tmp_path),
        evaluator=evaluator,
        promotion_policy=BeatsParentOnHeldOut(min_improvement_pct=1.0, min_sample_count=1),
        model_registry=InMemoryModelRegistry(),
        engine_factory=factory,
    )


def _run(orchestrator: TrainingOrchestrator, tmp_path: Path):
    parent = ModelRef("kraken", str(tmp_path / "parent.mlmodel"), "p" * 64)
    return orchestrator.run_training(parent, {("book", 1): b"page"}, tmp_path / "out")


def test_training_runs_end_to_end_and_promotes_a_candidate_that_beats_its_parent(
    tmp_path: Path,
) -> None:
    calls: list[Path] = []
    evaluator = _CorpusEvaluator(_corpus(tmp_path / "corpus", 2))

    result = _run(_orchestrator(tmp_path, True, calls, evaluator), tmp_path)

    assert result.is_ok() and result.value.promoted is not None
    assert result.value.promoted.checkpoint == tmp_path / "candidate.mlmodel"
    assert result.value.promoted.parent_hash == "p" * 64
    # Both the candidate and the parent were built from their own weights.
    assert calls == [tmp_path / "parent.mlmodel", tmp_path / "candidate.mlmodel"]


def test_a_candidate_that_does_not_beat_its_parent_is_not_promoted(tmp_path: Path) -> None:
    evaluator = _CorpusEvaluator(_corpus(tmp_path / "corpus", 2))

    result = _run(_orchestrator(tmp_path, False, [], evaluator), tmp_path)

    assert result.is_ok() and result.value.promoted is None
    assert result.value.outcome == "refused"


def test_without_an_evaluation_corpus_training_refuses_to_start(tmp_path: Path) -> None:
    result = _run(_orchestrator(tmp_path, True, [], None), tmp_path)

    assert isinstance(result, Err)
    assert isinstance(result.error, TrainingError)
    assert "no evaluation corpus" in str(result.error)


# --- a crop under the minimum height is skipped ---------------------------


def test_a_line_shorter_than_the_minimum_height_is_not_a_training_sample(tmp_path: Path) -> None:
    from dataclasses import replace

    tall = _correction()
    short = replace(tall, line_id="p1-line-2", bbox=BBox(0, 30, 100, 3))

    result = assemble_training_samples(
        [tall, short],
        _Cropper(),
        {("book", 1): b"page"},
        tmp_path,
        SampleSpecification(min_line_height=8),
    )

    assert isinstance(result, Ok)
    assert [s.image_path.name for s in result.value] == ["line-book-p1-line-1-0-0-100-20.png"]


# --- what cannot succeed stops before the training run ---------------------


class _NeverTrains:
    def train(self, data, parent, params):
        raise AssertionError("the training run was started")


def test_an_empty_test_split_stops_before_training(tmp_path: Path) -> None:
    orchestrator = _orchestrator(
        tmp_path, True, [], _CorpusEvaluator(_corpus(tmp_path / "corpus", 0))
    )
    orchestrator._trainer = _NeverTrains()

    report = _run(orchestrator, tmp_path).value

    assert report.outcome == "refused"
    assert report.refusal.reason is RefusalReason.TOO_FEW_SAMPLES


def test_a_parent_without_errors_stops_before_training(tmp_path: Path) -> None:
    orchestrator = _orchestrator(
        tmp_path, True, [], _CorpusEvaluator(_corpus(tmp_path / "corpus", 2))
    )
    orchestrator._trainer = _NeverTrains()
    orchestrator._engine_factory = lambda path: _EngineOn(path, good=True)

    assert _run(orchestrator, tmp_path).value.refusal.reason is RefusalReason.PARENT_CER_ZERO


def test_a_store_that_cannot_be_read_is_an_error_and_not_nothing_to_train(tmp_path: Path) -> None:
    class _Damaged:
        def all_accepted(self):
            return Err(CorrectionStoreError("damaged"))

    orchestrator = _orchestrator(
        tmp_path, True, [], _CorpusEvaluator(_corpus(tmp_path / "corpus", 2))
    )
    orchestrator._correction_store = _Damaged()

    assert isinstance(_run(orchestrator, tmp_path).error, CorrectionStoreError)


def test_corrections_of_a_book_that_was_not_given_are_left_out(tmp_path: Path) -> None:
    from dataclasses import replace

    orchestrator = _orchestrator(
        tmp_path, True, [], _CorpusEvaluator(_corpus(tmp_path / "corpus", 2))
    )
    others = [replace(_correction(), document_id=book) for book in ("other", "")]
    orchestrator._correction_store = _Store(others)

    assert _run(orchestrator, tmp_path).value.outcome == "no_corrections"


# --- line breaks are layout, not reading errors ----------------------------


def test_a_perfect_reading_of_three_lines_has_no_errors(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path / "corpus", 1)
    (tmp_path / "corpus" / "test" / "modern-1.txt").write_text("α β\nγ\nδ\n", encoding="utf-8")

    class _Reads:
        name = "perfect"

        def extract(self, page, context):
            return Ok((_block("α β"), _block("γ"), _block("δ")))

    report = evaluate(_Reads(), corpus.pages(SplitName.TEST), SplitName.TEST).value

    assert report.per_script_cer == {Script.MODERN: 0.0}
    assert report.per_script_wer == {Script.MODERN: 0.0}
