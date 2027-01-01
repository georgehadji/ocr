"""An upload is refused before its body is read.

These run the real FastAPI: a version that stops passing on an ``HTTPException``
raised while it reads a body turns the 413 for an undeclared length into a 400,
and fails here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from editions.common.api import create_app  # noqa: E402
from editions.common.upload_guard import _FRAME_BYTES  # noqa: E402
from omniocr.infrastructure.config import Settings  # noqa: E402
from omniocr.ports.interfaces import IJobQueue, JobState  # noqa: E402

_LIMIT = 1000
_KEY = (b"authorization", b"Bearer key-a")
_CHUNK = b"x" * 8192


class _Queue(IJobQueue):
    def submit(self, job_id: str, upload: Path, filename: str, tenant: str) -> None:
        raise AssertionError("a refused upload must not be queued")

    def state(self, job_id: str) -> JobState:
        return JobState.NOT_FOUND


class _Client:
    """One raw ASGI request with a body far over the limit; counts what the app reads of it."""

    def __init__(self, tmp_path: Path) -> None:
        self._app = create_app(
            "test",
            _Queue(),
            Settings(
                upload_dir=tmp_path / "uploads",
                api_keys=(("key-a", "tenant-a"),),
                allowed_hosts=("testserver",),
                cors_origins=("https://ui.example",),
                max_upload_bytes=_LIMIT,
            ),
        )
        self.bytes_read = 0

    def post(self, *headers: tuple[bytes, bytes], path: str = "/ocr/submit") -> tuple[int, Any]:
        body = self._long_upload()
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            chunk = next(body)
            self.bytes_read += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": True}

        async def send(message: Any) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"testserver"),
                (b"origin", b"https://ui.example"),
                (b"content-type", b"multipart/form-data; boundary=b"),
                *headers,
            ],
            "client": ("127.0.0.1", 1),
            "server": ("testserver", 80),
        }
        asyncio.run(asyncio.wait_for(self._app(scope, receive, send), 30))
        self.headers = dict(sent[0]["headers"])
        content = b"".join(m.get("body", b"") for m in sent[1:])
        return sent[0]["status"], json.loads(content)

    @staticmethod
    def _long_upload() -> Iterator[bytes]:
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'
        for _ in range(200):
            yield _CHUNK
        raise AssertionError("the whole upload was read")


@pytest.fixture
def client(tmp_path: Path) -> _Client:
    return _Client(tmp_path)


@pytest.mark.parametrize(
    "headers", [(), ((b"authorization", b"Bearer nope"),), ((b"authorization", b"key-a"),)]
)
@pytest.mark.parametrize("path", ["/ocr/submit", "//ocr/submit"])
def test_without_a_valid_key_nothing_is_read(
    client: _Client, headers: tuple[tuple[bytes, bytes], ...], path: str
) -> None:
    assert client.post(*headers, path=path) == (401, {"detail": "Missing or invalid API key"})
    assert client.bytes_read == 0
    assert client.headers[b"www-authenticate"] == b"Bearer"
    # A browser shows the refusal to the page only with this header.
    assert client.headers[b"access-control-allow-origin"] == b"https://ui.example"


def test_a_declared_length_over_the_limit_is_refused_unread(client: _Client) -> None:
    status, body = client.post(_KEY, (b"content-length", b"1000000"))

    assert (status, body) == (413, {"detail": "Upload exceeds 1000 byte limit"})
    assert client.bytes_read == 0


@pytest.mark.parametrize("length", [(), ((b"content-length", b"10"),)], ids=["none", "false"])
def test_an_upload_that_hides_its_length_is_cut_off_at_the_limit(
    client: _Client, length: tuple[tuple[bytes, bytes], ...]
) -> None:
    status, body = client.post(_KEY, *length)

    assert (status, body) == (413, {"detail": "Upload exceeds 1000 byte limit"})
    assert client.bytes_read <= _LIMIT + _FRAME_BYTES + len(_CHUNK)
