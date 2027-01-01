from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final, Iterator, Mapping, Protocol, Sequence

from omniocr.domain.corrections import Correction
from omniocr.domain.corpus import CorpusPage, SplitName
from omniocr.domain.errors import EngineError, ExportError, IngestError, LayoutError, TrainingError
from omniocr.domain.models import (
    BBox,
    DocumentStructure,
    ModelRef,
    OCRBlock,
    OCRLine,
    Script,
    Suggestion,
    TenantContext,
)
from omniocr.domain.proofreading import PageReading
from omniocr.domain.result import Result
from omniocr.domain.training import EvaluationReport, ModelCandidate, PromotedModel, TrainingSample


class RawPage(Protocol):
    @property
    def number(self) -> int: ...

    @property
    def content(self) -> bytes: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...


class IPageSource(Protocol):
    def stream(self, document: bytes) -> Iterator[RawPage]: ...


class IImageProcessor(Protocol):
    def process(self, page: RawPage, context: TenantContext) -> Result[RawPage, IngestError]: ...


class IOCREngine(Protocol):
    name: str

    def extract(
        self, page: RawPage, context: TenantContext
    ) -> Result[Sequence[OCRBlock], EngineError]: ...


class IProofreader(Protocol):
    """Compares a page's recognized lines with the print and reports what differs.

    An answer that cannot be parsed is an ``Err``, never an empty
    ``PageReading``: empty means that the page is correct.
    """

    name: str

    def read(
        self, page: RawPage, lines: Sequence[OCRLine], context: TenantContext
    ) -> Result[PageReading, EngineError]: ...


class ILayoutAnalyzer(Protocol):
    def segment(
        self, page: RawPage, context: TenantContext
    ) -> Result[Sequence[OCRLine], LayoutError]: ...


class IRouter(Protocol):
    def route(self, line: OCRLine, context: TenantContext) -> Sequence[IOCREngine]: ...


class IReconciler(Protocol):
    def reconcile(
        self, candidates: Sequence[OCRLine], context: TenantContext
    ) -> Result[OCRLine, EngineError]: ...


class IPostCorrector(Protocol):
    def correct(
        self, line: OCRLine, context: TenantContext
    ) -> Result[Sequence[Suggestion], EngineError]: ...


class ILexicon(Protocol):
    """Read-only vocabulary used to highlight, never rewrite, OCR text."""

    name: str

    def contains(self, token: str) -> bool: ...


class IExporter(Protocol):
    def export(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[bytes, ExportError]: ...


class IEventBus(Protocol):
    def publish(self, event: object) -> None: ...


class ILineCropper(Protocol):
    """Crop a page image to a line-level region by bounding box."""

    def crop(self, page_image: bytes, bbox: BBox) -> Result[bytes, TrainingError]: ...


class ICorrectionStore(Protocol):
    """Append-only repository for human-verified corrections."""

    def append(self, correction: Correction) -> Result[None, TrainingError]: ...

    def append_many(self, corrections: Sequence[Correction]) -> Result[int, TrainingError]:
        """Persist all of ``corrections`` or none of them."""
        ...

    def for_document(self, document_id: str) -> Result[Sequence[Correction], TrainingError]:
        """Every correction of one document, oldest first."""
        ...

    def all_accepted(self) -> Result[Sequence[Correction], TrainingError]:
        """The newest correction of each line, without the lines it rejects."""
        ...


class ITrainingDataExporter(Protocol):
    """Export training samples into a format consumable by a trainer backend."""

    def export(
        self, samples: Sequence[TrainingSample], out: Path
    ) -> Result[Path, TrainingError]: ...


class ITrainer(Protocol):
    """Train or fine-tune a model. Returns ModelCandidate, never PromotedModel."""

    def train(
        self, data: Path, parent: ModelRef, params: Mapping[str, str]
    ) -> Result[ModelCandidate, TrainingError]: ...


class IModelRegistry(Protocol):
    """Registry for promoted models that the router can query."""

    def register(self, model: PromotedModel) -> Result[None, TrainingError]: ...

    def promoted_for_script(self, script: Script) -> PromotedModel | None: ...

    def promoted_for_typeface(self, typeface: str) -> PromotedModel | None: ...


class IEvaluator(Protocol):
    """Evaluate an OCR engine against a held-out corpus split."""

    def evaluate(
        self, engine: IOCREngine, split: SplitName
    ) -> Result[EvaluationReport, TrainingError]: ...


class ICorpusRepository(Protocol):
    """Repository over structured corpus pages."""

    def pages(self, split: SplitName, script: Script | None = None) -> Sequence[CorpusPage]: ...


class IDocumentAssembler(Protocol):
    def assemble(
        self, document: DocumentStructure, context: TenantContext
    ) -> Result[DocumentStructure, LayoutError]: ...


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    # The queue has no record of the job: never submitted, or past its TTL.
    NOT_FOUND = "not_found"


# The backend moves a job forward only: it is queued, then runs, then ends. The
# API never moves it; it reads. NOT_FOUND is not a step in this chain: the queue
# reports it for any job it has dropped, so it is declared as entered from outside.
JOB_TRANSITIONS: Final[Mapping[JobState, frozenset[JobState]]] = MappingProxyType(
    {
        JobState.QUEUED: frozenset({JobState.RUNNING, JobState.FAILED}),
        JobState.RUNNING: frozenset({JobState.DONE, JobState.FAILED}),
        JobState.DONE: frozenset[JobState](),
        JobState.FAILED: frozenset[JobState](),
        JobState.NOT_FOUND: frozenset[JobState](),
    }
)


@dataclass(frozen=True, slots=True)
class JobStatus:
    """A job's state plus what a client needs to act on it.

    ``reason`` says why a job is ``FAILED`` (or why a ``DONE`` job has no result)
    in words that are safe to show a client. ``pages_failed`` on a ``DONE`` job
    tells a partial result from a complete one; ``pages_warned`` counts pages that
    were read but need a look (``PageWarning``), and ``running_heads_dropped`` the
    lines left out of the result. All five are optional: a queue that knows only the
    state still returns a valid status.
    """

    state: JobState
    reason: str = ""
    pages_total: int | None = None
    pages_failed: int | None = None
    pages_warned: int | None = None
    running_heads_dropped: int | None = None


class IJobQueue(Protocol):
    """Where an edition's API hands a stored upload to its OCR worker.

    The queue carries the *path* of the upload, never its bytes. State comes
    from the queue's own backend, so any number of API processes agree on it.
    Both methods raise ``QueueError`` when the broker is unreachable.
    """

    def submit(self, job_id: str, upload: Path, filename: str, tenant: str) -> None: ...

    def state(self, job_id: str) -> JobState: ...

    def status(self, job_id: str) -> JobStatus:
        """The state with its reason and page counts. Queues that know only the state need not override."""
        return JobStatus(self.state(job_id))


__all__ = [
    "IJobQueue",
    "JOB_TRANSITIONS",
    "JobState",
    "JobStatus",
    "ICorrectionStore",
    "ICorpusRepository",
    "IEvaluator",
    "IEventBus",
    "IExporter",
    "IDocumentAssembler",
    "IImageProcessor",
    "ILexicon",
    "ILayoutAnalyzer",
    "ILineCropper",
    "IModelRegistry",
    "IOCREngine",
    "IPageSource",
    "IPostCorrector",
    "IReconciler",
    "IRouter",
    "ITrainer",
    "ITrainingDataExporter",
    "RawPage",
]
