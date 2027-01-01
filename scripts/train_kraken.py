"""Fine-tune a Kraken OCR model using the v2 training pipeline.

Usage::

    python scripts/train_kraken.py \\
        --corpus my-corpus --document book.pdf \\
        --output-dir ./training_output \\
        --epochs 10

``--corpus`` needs a ``test/`` folder with page images and their ``.txt`` files;
``tests/corpus`` has none.

Requires: ``kraken``, ``Pillow``, (optional) ``mlflow``.
"""

from __future__ import annotations

import argparse
import json
import sys
from enum import IntEnum
from pathlib import Path
from typing import NoReturn, Sequence

from omniocr.composition import create_training_pipeline
from omniocr.application.ground_truth import PageKey
from omniocr.domain.corrections import Correction
from omniocr.domain.errors import CorrectionStoreError, IngestError
from omniocr.domain.models import ModelRef, Script, document_id
from omniocr.domain.result import Err
from omniocr.domain.training import PromotedModel, TrainingOutcome, TrainingReport
from omniocr.infrastructure.corrections_store import (
    SqliteCorrectionStore,
    default_corrections_path,
)
from omniocr.infrastructure.ingest import RENDER_DPI, ImagePage, image_page
from omniocr.infrastructure.model_manifest import (
    ManifestError,
    kraken_promotions,
    resolve_kraken_model,
)
from omniocr.infrastructure.models import sha256_file
from omniocr.infrastructure.review import page_image


class _Parser(argparse.ArgumentParser):
    """A ``--json`` caller parses stdout, so a usage error is one JSON object too."""

    json_mode = False

    def error(self, message: str) -> NoReturn:
        if self.json_mode:
            code = int(TrainExit.USAGE)
            print(json.dumps({"outcome": "error", "exit_code": code, "message": message}))
            self.exit(code)
        super().error(message)


def _parse_args() -> argparse.Namespace:
    parser = _Parser(description="Fine-tune a Kraken model on human-verified corrections (v2)")
    # Known before parsing, so that a parse error can already answer in JSON.
    # A probe parser, not a string search, so that an abbreviation argparse
    # accepts (``--js``) counts as ``--json`` here too.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--json", action="store_true")
    parser.json_mode = probe.parse_known_args(sys.argv[1:])[0].json
    parser.add_argument(
        "--corrections-db",
        default=default_corrections_path(),
        type=Path,
        help="Path to the SQLite corrections store (default: %(default)s, where the review UI "
        "commits corrections)",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        type=Path,
        help="Path to the pretrained Kraken .mlmodel file (default: the newest promoted model "
        "for --script, else the manifest default)",
    )
    parser.add_argument(
        "--script",
        choices=[script.value for script in Script],
        default=Script.POLYTONIC.value,
        help="script variety whose promoted model is the default base (default: polytonic)",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="Evaluation corpus root holding a test/ split of page images + .txt ground truth",
    )
    pages = parser.add_mutually_exclusive_group(required=True)
    pages.add_argument(
        "--document",
        action="append",
        type=Path,
        help="A PDF or image that was reviewed, unchanged since; give it once for each book. "
        "Its corrected pages are rendered from it",
    )
    pages.add_argument(
        "--pages-dir",
        type=Path,
        help="Instead of --document, a directory of the page images, named <page number>.<ext> "
        "(1.png, 2.png, ...). Only for a corrections store that holds one document",
    )
    parser.add_argument(
        "--min-samples",
        default=10,
        type=int,
        help="Minimum number of held-out pages the candidate must be judged on",
    )
    parser.add_argument(
        "--mlflow-uri",
        default="sqlite:///mlflow.db",
        help="MLflow tracking URI for the model registry",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("training_output"),
        type=Path,
        help="Output directory for training artifacts",
    )
    parser.add_argument(
        "--epochs",
        default=10,
        type=int,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--learning-rate",
        default=None,
        type=float,
        help="Learning rate for training",
    )
    parser.add_argument(
        "--batch-size",
        default=None,
        type=int,
        help="Batch size for training",
    )
    parser.add_argument(
        "--min-improvement",
        default=1.0,
        type=float,
        help="Minimum CER improvement percentage for promotion",
    )
    parser.add_argument(
        "--db-corrected-by",
        default="cli-user",
        help="Default corrected_by for any corrections added",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object on stdout describing how the run ended "
        "(its 'outcome' says promoted, refused, no_corrections, no_samples or error)",
    )
    parser.add_argument(
        "--strict-exit",
        action="store_true",
        help="exit 4 when the candidate is not promoted and 5 when there is nothing to "
        "train on; without it both exit 0, as they always did "
        "(1 failed, 2 usage and 3 environment apply either way)",
    )
    return parser.parse_args()


_PAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _load_page_images(pages_dir: Path) -> dict[int, bytes]:
    """Map page number to image bytes, from files named ``<page number>.<ext>``.

    Each is read as the pipeline reads it, upright for example, because the boxes
    of the corrections were measured on that picture.
    """
    images: dict[int, bytes] = {}
    for path in sorted(pages_dir.iterdir()):
        if path.suffix.lower() in _PAGE_SUFFIXES and path.stem.isdigit():
            document = path.read_bytes()
            try:
                page = image_page(document, 1)
            except IngestError:  # cropping reports it, and only if a correction needs it
                page = None
            images[int(path.stem)] = page.content if isinstance(page, ImagePage) else document
    return images


def _read_corrections(path: Path) -> Sequence[Correction]:
    """The corrections to train on. Raises ``CorrectionStoreError`` when there is no store."""
    if not path.is_file():  # opening it would create an empty one
        raise CorrectionStoreError(f"Corrections store not found: {path}")
    store = SqliteCorrectionStore(path)
    try:
        accepted = store.all_accepted()
    finally:
        store.close()
    if isinstance(accepted, Err):
        raise accepted.error
    return accepted.value


def _render_corrected_pages(
    files: Sequence[Path], corrections: Sequence[Correction]
) -> dict[PageKey, bytes]:
    """The pages of ``files`` that have corrections, at the scale their boxes were measured at."""
    images: dict[PageKey, bytes] = {}
    for path in files:
        content = path.read_bytes()
        book = document_id(content)
        for number in sorted({c.page_number for c in corrections if c.document_id == book}):
            image = page_image(content, number, RENDER_DPI)
            if not image:
                raise IngestError(
                    f"Page {number} of {path} could not be read (a PDF needs PyMuPDF)"
                )
            images[book, number] = image
    return images


class TrainExit(IntEnum):
    """Exit codes, so a caller can branch on how the run ended.

    0-3 mean what they mean for the ``omniocr`` CLI. 4 and 5 are the two ways a
    run can finish cleanly without producing a model; they are returned only
    with ``--strict-exit``, because those runs have always exited 0 and a
    scheduled retrain must not start failing on them.
    """

    PROMOTED = 0
    FAILURE = 1  # training itself failed
    USAGE = 2  # argparse default for bad arguments
    ENVIRONMENT = 3  # a model or directory the run needs is missing
    NOT_PROMOTED = 4  # trained, but the candidate did not beat its parent
    NOTHING_TO_TRAIN = 5  # no accepted corrections, or none made a training line


_BY_OUTCOME = {
    TrainingOutcome.PROMOTED: TrainExit.PROMOTED,
    TrainingOutcome.REFUSED: TrainExit.NOT_PROMOTED,
    TrainingOutcome.NO_CORRECTIONS: TrainExit.NOTHING_TO_TRAIN,
    TrainingOutcome.NO_SAMPLES: TrainExit.NOTHING_TO_TRAIN,
}
_ERRORS = {TrainExit.FAILURE, TrainExit.USAGE, TrainExit.ENVIRONMENT}


def _emit(
    args: argparse.Namespace, code: TrainExit, outcome: str, message: str, **fields: object
) -> TrainExit:
    """Say how the run ended: one JSON object on stdout with ``--json``, else plain text."""
    if args.json:
        record = {"outcome": outcome, "exit_code": int(code), "message": message, **fields}
        print(json.dumps(record, ensure_ascii=False))
    else:
        print(message, file=sys.stderr if code in _ERRORS else sys.stdout)
    return code


def _used_by_default(promoted: PromotedModel) -> bool:
    """Whether recognition would now choose this model for a script it was measured on."""
    try:
        registry = kraken_promotions()
    except ManifestError:
        return False
    chosen = (registry.promoted_for_script(script) for script in promoted.report.per_script_cer)
    digest = promoted.model_ref.model_hash
    return any(model is not None and model.model_ref.model_hash == digest for model in chosen)


def _describe(report: TrainingReport) -> tuple[str, dict[str, object]]:
    """The message and the extra JSON fields for a finished run."""
    if report.promoted is not None:
        promoted = report.promoted
        used = _used_by_default(promoted)
        note = (
            ""
            if used
            else "\nIt is registered, but recognition will not use it by default. Select it with "
            "--model; `omniocr doctor` says why."
        )
        return (
            f"Model promoted! Improvement: {promoted.improvement_pct:+.2f}%\n"
            f"Model hash: {promoted.model_ref.model_hash}\n"
            f"Model path: {promoted.model_ref.model_name}{note}",
            {
                "improvement_pct": promoted.improvement_pct,
                "model_hash": promoted.model_ref.model_hash,
                "model_path": promoted.model_ref.model_name,
                "used_by_default": used,
            },
        )
    if report.refusal is not None:
        reason = report.refusal.reason
        return (
            f"Not promoted: {report.refusal}",
            {"reason": None if reason is None else str(reason)},
        )
    if report.outcome is TrainingOutcome.NO_CORRECTIONS:
        return "Nothing to train on: no accepted corrections.", {}
    return "Nothing to train on: every correction was filtered out of the sample set.", {}


def main() -> int:
    args = _parse_args()
    try:
        return _run(args)
    except Exception as exc:
        # Under --json stdout must stay one object; without it, the traceback is
        # what a person debugging the run needs, so it is left to propagate.
        if not args.json:
            raise
        message = f"Training crashed: {type(exc).__name__}: {exc}"
        return _emit(args, TrainExit.FAILURE, "error", message)


def _run(args: argparse.Namespace) -> int:
    # Validate inputs
    if args.base_model is None:
        try:
            args.base_model = Path(resolve_kraken_model(script=Script(args.script)))
        except (FileNotFoundError, ManifestError) as exc:
            return _emit(args, TrainExit.ENVIRONMENT, "error", str(exc))
    if not args.base_model.is_file():
        return _emit(
            args, TrainExit.ENVIRONMENT, "error", f"Base model not found: {args.base_model}"
        )

    try:
        corrections = _read_corrections(args.corrections_db)
    except CorrectionStoreError as exc:
        return _emit(args, TrainExit.ENVIRONMENT, "error", str(exc))
    books = {c.document_id for c in corrections if c.document_id}

    page_images: dict[PageKey, bytes]
    if args.document:
        try:
            page_images = _render_corrected_pages(args.document, corrections)
        except (OSError, IngestError) as exc:
            return _emit(args, TrainExit.ENVIRONMENT, "error", str(exc))
    else:
        if not args.pages_dir.is_dir():
            return _emit(
                args, TrainExit.ENVIRONMENT, "error", f"Pages directory not found: {args.pages_dir}"
            )
        images = _load_page_images(args.pages_dir)
        if not images:
            return _emit(
                args,
                TrainExit.ENVIRONMENT,
                "error",
                f"No page images named <page number>.<ext> in {args.pages_dir}",
            )
        if len(books) > 1:
            return _emit(
                args,
                TrainExit.USAGE,
                "error",
                f"The corrections are of {len(books)} documents, and --pages-dir does not say "
                "which one its pages are from. Give each document with --document",
            )
        page_images = {(book, number): image for book in books for number, image in images.items()}

    # A correction is trained on only when its book is known and given.
    given = {book for book, _ in page_images}
    unknown = sum(1 for c in corrections if not c.document_id)
    others = sum(1 for c in corrections if c.document_id and c.document_id not in given)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Wire the training pipeline
    orchestrator = create_training_pipeline(
        corrections_db=args.corrections_db,
        corpus_root=args.corpus,
        mlflow_tracking_uri=args.mlflow_uri,
        min_improvement_pct=args.min_improvement,
        min_sample_count=args.min_samples,
    )

    # Build parent model ref
    parent_model = ModelRef(
        engine="kraken",
        model_name=str(args.base_model),
        model_hash=sha256_file(args.base_model),
    )

    # Hyperparameters
    params: dict[str, str] = {"epochs": str(args.epochs)}
    if args.learning_rate is not None:
        params["learning_rate"] = str(args.learning_rate)
    if args.batch_size is not None:
        params["batch_size"] = str(args.batch_size)

    # Run the training pipeline
    result = orchestrator.run_training(
        parent_model=parent_model,
        page_images=page_images,
        output_dir=args.output_dir,
        hyperparameters=params,
    )

    if isinstance(result, Err):
        return _emit(args, TrainExit.FAILURE, "error", f"Training failed: {result.error}")

    message, fields = _describe(result.value)
    if unknown:
        message += f"\nLeft out {unknown} corrections stored without their document."
    if others:
        message += f"\nLeft out {others} corrections of documents that were not given."
    fields |= {
        "corrections_without_document": unknown,
        "corrections_of_other_documents": others,
    }
    code = _BY_OUTCOME[result.value.outcome] if args.strict_exit else TrainExit.PROMOTED
    return _emit(args, code, str(result.value.outcome), message, **fields)


if __name__ == "__main__":
    raise SystemExit(main())
