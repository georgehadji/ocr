"""HTTP layer shared by the server and cloud editions.

The two editions used to carry copies of these routes. They differ only in the
``IJobQueue`` they are built with, so the routes live here once.

Handlers are plain ``def``: FastAPI runs them in its threadpool, so copying a
large upload to disk never blocks the event loop (CLAUDE.md rule 6).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePath
from typing import BinaryIO

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST

from omniocr.domain.errors import QueueError
from omniocr.domain.result import Err
from omniocr.infrastructure.config import Settings
from omniocr.infrastructure.prometheus_metrics import ApiMetrics, render
from omniocr.infrastructure.security import validate_upload
from omniocr.ports.interfaces import IJobQueue, JobState, JobStatus

from editions.common.upload_guard import (
    CHALLENGE,
    UNAUTHORIZED,
    UploadGuard,
    tenant_for,
    too_large,
)
from editions.common.worker import queue_id, result_path, warn_if_vlm_enabled

_SUBMIT_PATH = "/ocr/submit"
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")
_CHUNK_BYTES = 1024 * 1024
# Enough to check a file's magic bytes without reading it.
_HEAD_BYTES = 16


class _TooLarge(Exception):
    pass


def _copy_limited(source: BinaryIO, dest: Path, limit: int) -> None:
    """Copy ``source`` to ``dest`` in chunks, stopping once ``limit`` bytes are exceeded."""
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := source.read(_CHUNK_BYTES):
                written += len(chunk)
                if written > limit:
                    raise _TooLarge
                out.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def _authenticator(settings: Settings) -> Callable[..., str]:
    def authenticate(authorization: str | None = Header(None)) -> str:
        """Return the tenant that owns the presented ``Authorization: Bearer`` key."""
        tenant = tenant_for(settings.api_keys, authorization)
        if tenant is None:
            raise HTTPException(401, UNAUTHORIZED, headers=CHALLENGE)
        return tenant

    return authenticate


def build_router(queue: IJobQueue, settings: Settings, metrics: ApiMetrics) -> APIRouter:
    router = APIRouter()
    authenticate = _authenticator(settings)

    @router.get("/metrics")
    def scrape(_tenant: str = Depends(authenticate)) -> Response:
        """Prometheus text for the API and, when the metrics volume is shared, the workers.

        Needs a valid key (Prometheus: ``authorization`` with ``type: Bearer``). Carries no
        tenant labels, so any tenant's key reveals nothing about another's jobs.
        """
        return Response(content=render(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    def current_status(tenant: str, job_id: str) -> JobStatus:
        if not _JOB_ID.match(job_id):
            raise HTTPException(404, "Job not found")
        job_queue_id = queue_id(tenant, job_id)
        # A queue that matches ``IJobQueue`` without subclassing it has not
        # inherited the protocol's default ``status``; its ``state`` is enough.
        read_status: Callable[[str], JobStatus] | None = getattr(queue, "status", None)
        try:
            status = (
                read_status(job_queue_id)
                if read_status is not None
                else JobStatus(queue.state(job_queue_id))
            )
        except QueueError as exc:
            raise HTTPException(503, "Job queue unavailable") from exc
        if status.state is JobState.NOT_FOUND:
            raise HTTPException(404, "Job not found")
        return status

    @router.post(_SUBMIT_PATH, status_code=202)
    def submit_ocr(
        file: UploadFile = File(...), tenant: str = Depends(authenticate)
    ) -> dict[str, str]:
        """Store an upload and queue it. Poll ``/ocr/status/{job_id}`` for progress."""
        filename = file.filename or ""
        head = file.file.read(_HEAD_BYTES)
        file.file.seek(0)
        checked = validate_upload(head, filename, max(settings.max_upload_bytes, len(head)))
        if isinstance(checked, Err):
            raise HTTPException(400, str(checked.error))

        job_id = uuid.uuid4().hex
        internal_id = queue_id(tenant, job_id)
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        upload = settings.upload_dir / f"{internal_id}{PurePath(filename).suffix.lower()}"
        try:
            _copy_limited(file.file, upload, settings.max_upload_bytes)
        except _TooLarge:
            raise HTTPException(413, too_large(settings.max_upload_bytes)) from None

        try:
            queue.submit(internal_id, upload, filename, tenant)
        except QueueError as exc:
            # Nothing was queued, so nothing will ever delete this file.
            upload.unlink(missing_ok=True)
            raise HTTPException(503, "Job queue unavailable") from exc
        metrics.jobs_submitted.inc()
        return {"job_id": job_id, "status": JobState.QUEUED.value}

    @router.get("/ocr/status/{job_id}")
    def job_status(job_id: str, tenant: str = Depends(authenticate)) -> dict[str, str | int]:
        """The job's state. ``reason`` and the page counts appear only when known.

        ``reason`` explains a ``failed`` job, or a ``done`` one whose result file is
        gone. ``pages_failed`` above zero on a ``done`` job means a partial result.
        ``pages_warned`` counts pages that were read but need a look, and
        ``running_heads_dropped`` the lines left out of the result as running heads
        and page numbers.
        """
        status = current_status(tenant, job_id)
        reason = status.reason
        if (
            status.state is JobState.DONE
            and not result_path(settings, queue_id(tenant, job_id)).is_file()
        ):
            reason = reason or "result missing"
        body: dict[str, str | int] = {"job_id": job_id, "status": status.state.value}
        if reason:
            body["reason"] = reason
        if status.pages_total is not None:
            body["pages_total"] = status.pages_total
        if status.pages_failed is not None:
            body["pages_failed"] = status.pages_failed
        if status.pages_warned is not None:
            body["pages_warned"] = status.pages_warned
        if status.running_heads_dropped is not None:
            body["running_heads_dropped"] = status.running_heads_dropped
        return body

    @router.get("/ocr/result/{job_id}")
    def job_result(job_id: str, tenant: str = Depends(authenticate)) -> Response:
        state = current_status(tenant, job_id).state
        if state is not JobState.DONE:
            raise HTTPException(400, f"Job is {state.value}, not completed")
        path = result_path(settings, queue_id(tenant, job_id))
        if not path.is_file():
            raise HTTPException(404, "Result file not found")
        return Response(content=path.read_bytes(), media_type="text/markdown")

    return router


def _package_version() -> str:
    """The installed ``omniocr`` version: ``pyproject.toml`` is its only source."""
    try:
        return version("omniocr")
    except PackageNotFoundError:  # running from a checkout that was never installed
        return "0+unknown"


def create_app(title: str, queue: IJobQueue, settings: Settings) -> FastAPI:
    """The FastAPI app for an edition: its queue, plus same-origin-by-default security."""
    warn_if_vlm_enabled(settings)
    app = FastAPI(title=title, version=_package_version())
    # Added first, so it runs last: its refusals get CORS headers and are counted.
    app.add_middleware(UploadGuard, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["POST", "GET"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    metrics = ApiMetrics()

    @app.middleware("http")
    async def count_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        # The route template, never the URL: a job id in the label would make a series per job.
        route = request.scope.get("route")
        # An upload the guard refused never reached a route.
        refused = _SUBMIT_PATH if request.url.path == _SUBMIT_PATH else "unmatched"
        metrics.requests.labels(
            method=request.method,
            route=route.path if route is not None else refused,
            status=str(response.status_code),
        ).inc()
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "app": settings.app_name}

    app.include_router(build_router(queue, settings, metrics))
    return app
