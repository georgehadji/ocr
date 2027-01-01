"""Refuses an upload before its body is read.

FastAPI reads the whole body, large files into temporary ones, before it runs a
dependency or a handler. A key or a size checked there is checked too late.
"""

from __future__ import annotations

import hmac
from collections.abc import Sequence

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from omniocr.infrastructure.config import Settings

UNAUTHORIZED = "Missing or invalid API key"
CHALLENGE = {"WWW-Authenticate": "Bearer"}
# Room for the boundaries and part headers a multipart body puts around its file.
_FRAME_BYTES = 64 * 1024


def tenant_for(keys: Sequence[tuple[str, str]], authorization: str | None) -> str | None:
    """The tenant that owns the key in an ``Authorization: Bearer`` header, if any does."""
    presented = ""
    if authorization is not None and authorization.lower().startswith("bearer "):
        presented = authorization[7:].strip()
    tenant: str | None = None
    # Compare against every key, never stopping at the first match, so the
    # time taken does not say which key was close.
    for key, owner in keys:
        if hmac.compare_digest(key.encode(), presented.encode()):
            tenant = owner
    return tenant


def too_large(limit: int) -> str:
    return f"Upload exceeds {limit} byte limit"


class UploadGuard:
    """ASGI middleware: no POST body is read without a valid key, or past the size limit.

    It covers every POST, not one path: only uploads have a body here, and a
    path that is written in an unexpected way then cannot pass it by.
    """

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self._app = app
        self._keys = settings.api_keys
        self._max_upload_bytes = settings.max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if tenant_for(self._keys, headers.get("authorization")) is None:
            refusal = JSONResponse({"detail": UNAUTHORIZED}, 401, CHALLENGE)
            await refusal(scope, receive, send)
            return
        limit = self._max_upload_bytes + _FRAME_BYTES
        detail = too_large(self._max_upload_bytes)
        declared = headers.get("content-length", "")
        if declared.isdecimal() and int(declared) > limit:
            await JSONResponse({"detail": detail}, 413)(scope, receive, send)
            return
        received = 0

        async def counted() -> Message:
            # A chunked request declares no length, so what arrives is counted.
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                # FastAPI passes this type on while it reads a body; any other
                # exception would become a 400.
                raise HTTPException(413, detail)
            return message

        await self._app(scope, counted, send)


__all__ = ["CHALLENGE", "UNAUTHORIZED", "UploadGuard", "tenant_for", "too_large"]
