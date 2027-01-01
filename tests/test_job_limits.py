"""A job ends at its time limit, and nothing it leaves behind stays for good."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from editions.common import worker
from editions.common.worker import (
    _RESULT_FILE,
    _UPLOAD_FILE,
    JobFailed,
    purge_expired,
    queue_id,
    run_job,
    start_job,
)
from omniocr.application.pipeline import InMemoryPage, PipelineOrchestrator
from omniocr.domain.errors import TimeLimitReached
from omniocr.domain.models import TenantContext
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.config import Settings
from omniocr.ports.interfaces import RawPage

_CONTEXT = TenantContext("tenant-a", "worker", "server")


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Book:
    """A page source; ``on_read`` runs while a page is recognized."""

    def __init__(self, pages: int) -> None:
        self._pages = pages
        self.read: list[int] = []

    def stream(self, document: bytes) -> Iterator[RawPage]:
        for number in range(1, self._pages + 1):
            yield InMemoryPage(number, b"page")

    def process(self, page: RawPage, context: TenantContext) -> Result[RawPage, Exception]:
        self.read.append(page.number)
        self.on_read(page.number)
        return Ok(page)

    def on_read(self, number: int) -> None:
        pass


def _pipeline(book: _Book, workers: int | None = None) -> PipelineOrchestrator:
    return PipelineOrchestrator(page_source=book, image_processor=book, max_workers=workers)  # type: ignore[arg-type]


def _upload(tmp_path: Path) -> Path:
    upload = tmp_path / "in.pdf"
    upload.write_bytes(b"pdf")
    return upload


def test_a_job_stops_at_its_limit_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock, book = _Clock(), _Book(4)
    monkeypatch.setattr(worker, "monotonic", clock)
    book.on_read = lambda number: setattr(clock, "now", clock.now + 300)  # type: ignore[method-assign]
    upload, out = _upload(tmp_path), tmp_path / "out.md"

    with pytest.raises(JobFailed, match=r"^the job reached its time limit$"):
        run_job(upload, out, _pipeline(book), _CONTEXT, job_timeout_s=650)

    # 650 less the margin of 60: page 2 ends at 600, so page 3 does not start.
    assert book.read == [1, 2]
    assert not out.exists() and not upload.exists()


def test_the_queues_alarm_inside_a_page_ends_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RQ raises once, inside the page; that only failed the page and the job went on."""
    clock, book = _Clock(), _Book(4)
    monkeypatch.setattr(worker, "monotonic", clock)

    def alarm(number: int) -> None:
        if number == 2:
            clock.now += 599.9  # the job's own clock started a little after RQ's
            raise RuntimeError("Task exceeded maximum timeout value")

    book.on_read = alarm  # type: ignore[method-assign]

    with pytest.raises(JobFailed, match="time limit"):
        run_job(_upload(tmp_path), tmp_path / "o.md", _pipeline(book), _CONTEXT, job_timeout_s=600)

    assert book.read == [1, 2]


def test_a_book_whose_last_page_passes_the_limit_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock, book = _Clock(), _Book(2)
    monkeypatch.setattr(worker, "monotonic", clock)
    book.on_read = lambda number: setattr(clock, "now", clock.now + 50)  # type: ignore[method-assign]

    done = run_job(
        _upload(tmp_path), tmp_path / "o.md", _pipeline(book), _CONTEXT, job_timeout_s=100
    )

    assert done["pages_total"] == 2


def test_parallel_pages_stop_too() -> None:
    book = _Book(50)

    result = _pipeline(book, workers=2).run(b"", _CONTEXT, lambda: len(book.read) < 5)

    assert isinstance(result, Err) and isinstance(result.error, TimeLimitReached)
    assert len(book.read) < 15


_ID = queue_id("tenant-a", "a" * 32)
_NOW = 1_000_000.0


def _aged(folder: Path, name: str, age: float) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"x")
    os.utime(path, (_NOW - age, _NOW - age))
    return path


def test_only_expired_files_of_ours_are_deleted(tmp_path: Path) -> None:
    gone = [
        _aged(tmp_path, f"{_ID}.md", 101),
        _aged(tmp_path, f"{_ID}.md.part", 101),
        _aged(tmp_path, f".{'b' * 32}.part", 101),
    ]
    kept = [_aged(tmp_path, f"{_ID}.pdf", 99), _aged(tmp_path, "my-book.pdf", 10_000)]
    (tmp_path / f"{_ID}.d").mkdir()
    os.utime(tmp_path / f"{_ID}.d", (0, 0))

    for names in (_RESULT_FILE, _UPLOAD_FILE):
        purge_expired(tmp_path, names, 100, _NOW)

    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in kept) and (tmp_path / f"{_ID}.d").is_dir()
    purge_expired(tmp_path / "missing", _UPLOAD_FILE, 100, _NOW)


def test_cleanup_never_reaches_outside_its_folder(tmp_path: Path) -> None:
    outside = _aged(tmp_path / "outside", f"{_ID}.pdf", 500)
    folder = tmp_path / "uploads"
    folder.mkdir()
    try:
        (folder / f"{_ID}.pdf").symlink_to(outside)
        (folder / f"{_ID}.d").symlink_to(outside.parent, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create links")

    purge_expired(folder, _UPLOAD_FILE, 100, _NOW)

    assert outside.exists()
    assert len(list(folder.iterdir())) == 2


@pytest.mark.parametrize("error", [FileNotFoundError("gone"), PermissionError("in use")])
def test_a_file_that_cannot_be_deleted_does_not_stop_the_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: OSError,
) -> None:
    """Gone: another worker was faster, nothing to say. Anything else is logged."""
    stuck = _aged(tmp_path, f"{_ID}.md", 500)
    other = _aged(tmp_path, f"{_ID}.pdf", 500)
    unlink = Path.unlink

    def failing(path: Path, missing_ok: bool = False) -> None:
        if path == stuck:
            raise error
        unlink(path, missing_ok)

    monkeypatch.setattr(Path, "unlink", failing)

    for names in (_RESULT_FILE, _UPLOAD_FILE):
        purge_expired(tmp_path, names, 100, _NOW)

    assert not other.exists()
    logged = [record.getMessage() for record in caplog.records]
    assert [stuck.name in message for message in logged] == (
        [] if isinstance(error, FileNotFoundError) else [True]
    )


def test_two_workers_clean_up_at_the_same_time(tmp_path: Path) -> None:
    for n in range(200):
        _aged(tmp_path, f"{queue_id('tenant-a', f'{n:032x}')}.pdf", 500)

    with ThreadPoolExecutor(4) as workers:
        for done in [
            workers.submit(purge_expired, tmp_path, _UPLOAD_FILE, 100, _NOW) for _ in range(4)
        ]:
            done.result()

    assert list(tmp_path.iterdir()) == []


def test_a_job_cleans_both_folders_and_keeps_its_own_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        upload_dir=tmp_path / "up", result_dir=tmp_path / "res", result_ttl_s=100, upload_ttl_s=200
    )
    monkeypatch.setattr(worker, "time", lambda: _NOW)
    mine = _aged(settings.upload_dir, f"{_ID}.pdf", 500)
    left_by_a_killed_worker = _aged(
        settings.upload_dir, f"{queue_id('tenant-b', 'c' * 32)}.pdf", 500
    )
    recent = _aged(settings.upload_dir, f"{queue_id('tenant-b', 'd' * 32)}.pdf", 150)
    expired = _aged(settings.result_dir, f"{_ID}.md", 150)

    start_job(settings, mine)

    assert mine.exists() and recent.exists()
    assert not left_by_a_killed_worker.exists() and not expired.exists()


@pytest.mark.parametrize(("result_ttl_s", "upload_ttl_s"), [(100, 900), (900, 100)])
def test_each_age_limit_applies_to_its_own_files_in_a_shared_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result_ttl_s: int, upload_ttl_s: int
) -> None:
    settings = Settings(
        upload_dir=tmp_path,
        result_dir=tmp_path,
        result_ttl_s=result_ttl_s,
        upload_ttl_s=upload_ttl_s,
    )
    monkeypatch.setattr(worker, "time", lambda: _NOW)
    result = _aged(tmp_path, f"{_ID}.md", 500)
    uploads = [_aged(tmp_path, f"{_ID}{suffix}", 500) for suffix in (".pdf", ".png", ".jpeg")]

    start_job(settings, tmp_path / "mine.pdf")

    assert result.exists() == (result_ttl_s > 500)
    assert [path.exists() for path in uploads] == [upload_ttl_s > 500] * 3


def test_a_leftover_upload_no_longer_reads_as_queued_once_it_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("celery")
    from types import SimpleNamespace

    from editions.cloud import queue as cloud_queue
    from omniocr.ports.interfaces import JobState

    monkeypatch.setattr(
        cloud_queue, "AsyncResult", lambda job_id, app: SimpleNamespace(state="PENDING")
    )
    queue = cloud_queue.CeleryJobQueue(object(), tmp_path)  # type: ignore[arg-type]
    _aged(tmp_path, f"{_ID}.pdf", 500)
    assert queue.state(_ID) is JobState.QUEUED

    purge_expired(tmp_path, _UPLOAD_FILE, 200, _NOW)

    assert queue.state(_ID) is JobState.NOT_FOUND


@pytest.mark.parametrize("edition", ["server", "cloud"])
def test_both_editions_clean_up_and_pass_on_the_limit(
    edition: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import ModuleType

    module: ModuleType
    if edition == "server":
        from editions.server import composition as module
    else:
        pytest.importorskip("celery")
        from editions.cloud import tasks as module
    calls: list[object] = []
    monkeypatch.setenv("OMNIOCR_JOB_TIMEOUT_S", "1234")
    monkeypatch.setenv("OMNIOCR_DROP_RUNNING_HEADS", "false")
    monkeypatch.setattr(module, f"create_{edition}_pipeline", lambda *args: None)
    monkeypatch.setattr(module, "start_job", lambda settings, upload: calls.append(upload))
    monkeypatch.setattr(module, "run_job", lambda *args: calls.extend(args[-2:]) or {})

    job = module.run_ocr_job if edition == "server" else module.process_ocr.run
    job("id", "in.pdf", "tenant-a")

    assert calls == [Path("in.pdf"), 1234, False]


def test_an_upload_ttl_below_the_job_limit_is_reported() -> None:
    settings = Settings.from_env({"OMNIOCR_JOB_TIMEOUT_S": "100", "OMNIOCR_UPLOAD_TTL_S": "50"})

    assert any("OMNIOCR_UPLOAD_TTL_S" in problem for problem in settings.problems())
    assert Settings().problems() == ()
    with pytest.raises(ValueError, match="upload_ttl_s"):
        Settings(upload_ttl_s=0)
