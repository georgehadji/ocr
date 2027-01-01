"""Edition-neutral OCR job: what an RQ or Celery worker runs for one upload."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from time import monotonic, perf_counter, time

from omniocr.application.pipeline import PipelineOrchestrator
from omniocr.application.structure.running_heads import without_running_heads
from omniocr.domain.errors import TimeLimitReached
from omniocr.domain.models import TenantContext
from omniocr.domain.result import Err
from omniocr.infrastructure.atomic_write import write_atomic
from omniocr.infrastructure.config import Settings
from omniocr.infrastructure.prometheus_metrics import WorkerMetrics
from omniocr.ports.interfaces import JobState, JobStatus

_LOG = logging.getLogger("omniocr.worker")

# A reason longer than this is cut: it goes back to an API client.
_REASON_MAX = 200

# What the editions write, named by ``queue_id``; anything else in the folders is not
# theirs to delete. The two never match the same file, so each age limit applies to its
# own files even when uploads and results share a folder.
_RESULT_FILE = re.compile(r"[0-9a-f]{16}-[0-9a-f]{32}\.md(?:\.part)?|\.[0-9a-f]{32}\.part")
_UPLOAD_FILE = re.compile(r"[0-9a-f]{16}-[0-9a-f]{32}\.(?!md$)\w+")


class JobFailed(RuntimeError):
    """A run that failed for a reason that is safe to show the API client.

    Every other exception a worker raises (a disk error, a bug) reaches the
    client as a generic reason, so a path or a stack frame never leaves the
    server.
    """


def warn_if_vlm_enabled(settings: Settings) -> None:
    """Say that the server and cloud editions ignore ``OMNIOCR_ENABLE_VLM``.

    A vision model's answer is a suggestion or unverified text, never exported
    text, and ``run_job`` keeps only the export. Sending it page images would
    cost money and disclose the page for an answer nobody can see.
    """
    if settings.enable_vlm:
        _LOG.warning(
            "OMNIOCR_ENABLE_VLM is on, but the server and cloud editions never use a vision "
            "model: their API returns only the exported text, which holds no suggestions. "
            "No page is sent to one. Use the desktop review UI to see suggestions"
        )


def failure_reason(exc_text: str | None) -> str:
    """The client-safe reason for a failed job, from its recorded exception text.

    RQ records a traceback; Celery records the message. Only a ``JobFailed``
    that is the final exception is quoted, first line only. The final exception
    starts on the first unindented line after the last indented frame line, so a
    multi-line message is found by its head, and a ``JobFailed`` that a later
    error replaced (``During handling ...``) is not quoted.
    """
    lines = [line for line in (exc_text or "").strip().splitlines() if line.strip()]
    frames = [i for i, line in enumerate(lines) if line[:1].isspace()]
    start = frames[-1] + 1 if frames else 0
    head = lines[start] if start < len(lines) else ""
    marker = f"{JobFailed.__module__}.{JobFailed.__qualname__}:"
    if head.startswith(marker):
        return head[len(marker) :].strip()[:_REASON_MAX]
    return "job failed"


def done_status(value: object) -> JobStatus:
    """A finished job's status, with the counts from its worker's return value.

    A result from an older worker keeps the counts that it has.
    """
    if isinstance(value, dict):
        total, failed = value.get("pages_total"), value.get("pages_failed")
        warned, heads = value.get("pages_warned"), value.get("running_heads_dropped")
        if isinstance(total, int) and isinstance(failed, int):
            return JobStatus(
                JobState.DONE,
                pages_total=total,
                pages_failed=failed,
                pages_warned=warned if isinstance(warned, int) else None,
                running_heads_dropped=heads if isinstance(heads, int) else None,
            )
    return JobStatus(JobState.DONE)


def upload_exists(upload_dir: Path, job_id: str) -> bool:
    """Whether a stored upload for ``job_id`` is still on disk.

    The API writes the upload before it queues the job and the worker deletes it
    when the job ends, so a job that is queued or running always has one.
    """
    return (upload_dir / job_id).exists() or any(upload_dir.glob(f"{job_id}.*"))


def queue_id(tenant: str, job_id: str) -> str:
    """The id a job has inside the queue and on disk.

    The client sees only ``job_id``. Prefixing a hash of the tenant means one
    tenant's id resolves to nothing under another tenant's key, with no
    metadata store, and two tenants can never write the same result file.
    """
    return f"{hashlib.sha256(tenant.encode()).hexdigest()[:16]}-{job_id}"


def result_path(settings: Settings, job_id: str) -> Path:
    return settings.result_dir / f"{job_id}.md"


def purge_expired(folder: Path, names: re.Pattern[str], max_age_s: float, now: float) -> None:
    """Delete files in ``folder`` that match ``names``, last written over ``max_age_s`` ago.

    Only regular files: a link or a folder is left alone, whatever its name.
    A file that cannot be deleted is logged and left: cleaning up never fails a job.
    """
    try:
        found = [path for path in folder.iterdir() if names.fullmatch(path.name)]
    except OSError:  # no folder yet: nothing was ever stored
        return
    for path in found:
        try:
            found_stat = path.lstat()  # never the target of a link
            if stat.S_ISREG(found_stat.st_mode) and now - found_stat.st_mtime > max_age_s:
                path.unlink()
        except FileNotFoundError:
            pass  # another worker was faster
        except OSError as exc:
            _LOG.warning("could not delete expired %s: %s", path.name, exc)


def start_job(settings: Settings, upload: Path) -> None:
    """Clean up before a job: expired results, and uploads that a killed worker left.

    ``upload`` is this job's own. It counts as new from here on, so that neither
    this call nor another worker's deletes it after a long wait in the queue.
    """
    with suppress(OSError):
        os.utime(upload)
    now = time()
    purge_expired(settings.result_dir, _RESULT_FILE, settings.result_ttl_s, now)
    purge_expired(settings.upload_dir, _UPLOAD_FILE, settings.upload_ttl_s, now)


def _time_left(job_timeout_s: int | None) -> Callable[[], bool] | None:
    """Whether a job that starts now may begin another page.

    It says no a little before the queue's own limit. RQ raises its alarm once,
    and a page that it interrupts is recorded as failed like any other, so a
    check against the full limit could let the job run on with no second alarm.
    """
    if job_timeout_s is None:
        return None
    ends = monotonic() + job_timeout_s - min(60.0, job_timeout_s * 0.1)
    return lambda: monotonic() < ends


def run_job(
    upload: Path,
    out: Path,
    pipeline: PipelineOrchestrator,
    context: TenantContext,
    metrics: WorkerMetrics | None = None,
    job_timeout_s: int | None = None,
    drop_running_heads: bool = True,
) -> dict[str, int]:
    """Recognize ``upload``, write the export to ``out`` atomically, delete the upload.

    A failed run, or one where every page failed, raises ``JobFailed``, so the
    queue records the job as failed; ``out`` is only ever created whole.
    ``metrics`` counts the job and the failures on its pages. Returns the page
    counts, which the queue keeps as the job's result: a run where some pages
    failed is ``done`` and the counts are how a client tells it from a full one.
    ``job_timeout_s`` is the queue's limit; a job about to reach it fails.
    Nobody reviews this export, so the result says how many lines
    ``drop_running_heads`` left out of it.
    """
    started = perf_counter()
    outcome = JobState.FAILED.value
    try:
        # A ``JobFailed`` message goes back to the API client, so it is built
        # from names only (an error class, a failure kind, a stage). The raw
        # text, which may carry a server path or URL, stays in the worker log.
        result = pipeline.run(upload.read_bytes(), context, _time_left(job_timeout_s))
        if isinstance(result, Err):
            if isinstance(result.error, TimeLimitReached):
                _LOG.warning("job reached its time limit: %s", upload.name)
                raise JobFailed("the job reached its time limit")
            _LOG.warning("job failed reading %s: %s", upload.name, result.error)
            raise JobFailed(f"the document could not be read ({type(result.error).__name__})")
        # A page that fails is kept in the document with its failure, so a run
        # where every page failed still "succeeds" with nothing in it. Serving
        # that as done would hand the client an empty result.
        pages = result.value.pages
        if metrics is not None:
            metrics.record_failures(pages)
        if pages and all(page.failures for page in pages):
            first = pages[0].failures[0]
            _LOG.warning("every page failed in %s; first: %s", upload.name, first.message)
            where = f" during {first.stage}" if first.stage else ""
            raise JobFailed(f"every page failed ({len(pages)}); first: {first.error_type}{where}")
        document, left_out = (
            without_running_heads(result.value) if drop_running_heads else (result.value, ())
        )
        exported = pipeline.export(document, context)
        if isinstance(exported, Err):
            _LOG.warning("job failed exporting %s: %s", upload.name, exported.error)
            raise JobFailed(f"export failed ({type(exported.error).__name__})")
        write_atomic(out, exported.value)
        outcome = JobState.DONE.value
        return {
            "pages_total": len(pages),
            "pages_failed": sum(1 for page in pages if page.failures),
            "pages_warned": sum(1 for page in pages if page.warnings),
            "running_heads_dropped": len(left_out),
        }
    finally:
        upload.unlink(missing_ok=True)
        if metrics is not None:
            metrics.record_job(outcome, perf_counter() - started)
