"""The request behind every vision-model adapter: what is sent, retried and kept secret."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from typing import Any

import pytest

from omniocr.composition.desktop import create_ensemble_pipeline
from omniocr.domain.models import TenantContext
from omniocr.domain.result import Err
from omniocr.infrastructure.chat_client import MAX_RETRY_WAIT_S, ChatClient
from omniocr.infrastructure.ingest import ImagePage
from omniocr.infrastructure.vlm import VLMEngine

KEY = "sk-or-v1-abcdef123456"
ANSWER = {"choices": [{"message": {"content": "ok"}}]}


class _Server:
    """Stands in for ``urlopen``: gives the listed outcomes in turn."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return io.BytesIO(json.dumps(outcome).encode("utf-8"))


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Server]:
    def install(*outcomes: Any) -> _Server:
        server = _Server(*outcomes)
        monkeypatch.setattr(urllib.request, "urlopen", server)
        return server

    return install


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    return slept


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://localhost/v1", code, "no", headers, io.BytesIO(b""))


def _client(*, retry: bool = False) -> ChatClient:
    return ChatClient("http://localhost:8000/v1/", KEY, "some/model", retry=retry)


def test_the_request_holds_the_prompt_every_image_and_the_limits(
    serve: Callable[..., _Server],
) -> None:
    server = serve(ANSWER)

    answer = _client().complete(
        "read", [b"one", b"two"], max_tokens=50, temperature=0.4, reasoning="low"
    )

    assert answer == ANSWER
    (request,) = server.requests
    assert request.full_url == "http://localhost:8000/v1/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert isinstance(request.data, bytes)
    body = json.loads(request.data)
    text, *images = body["messages"][0]["content"]
    assert text == {"type": "text", "text": "read"}
    assert [base64.b64decode(i["image_url"]["url"].split(",")[1]) for i in images] == [
        b"one",
        b"two",
    ]
    assert (body["model"], body["max_tokens"], body["temperature"]) == ("some/model", 50, 0.4)
    assert body["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("model", "reasoning"),
    [
        ("google/gemini-x", {"effort": "minimal"}),
        ("anthropic/claude-x", {"effort": "low"}),
        ("some/model", None),
    ],
)
def test_the_page_reader_sends_what_it_sent_before(
    serve: Callable[..., _Server], model: str, reasoning: dict[str, str] | None
) -> None:
    server = serve(ANSWER)

    VLMEngine(api_key=KEY, model=model, site_url="https://example.com")._call_api(b"image")

    (request,) = server.requests
    assert isinstance(request.data, bytes)
    body = json.loads(request.data)
    assert body.get("reasoning") == reasoning
    assert (body["max_tokens"], body["temperature"], body["top_p"]) == (8192, 0.0, 1.0)
    assert request.get_header("Http-referer") == "https://example.com"
    assert request.get_header("X-title") == "OmniOCR"


@pytest.mark.parametrize(
    "outcome",
    [
        _http_error(429),
        _http_error(503),
        TimeoutError("read timed out"),
        urllib.error.URLError(TimeoutError("connect timed out")),
    ],
    ids=["429", "503", "read timeout", "connect timeout"],
)
def test_a_passing_fault_is_retried_once_and_only_when_asked(
    serve: Callable[..., _Server], waits: list[float], outcome: OSError
) -> None:
    server = serve(outcome, ANSWER)
    assert _client(retry=True).complete("read", [], max_tokens=1) == ANSWER
    assert (len(server.requests), waits) == (2, [1])

    server = serve(outcome, outcome, ANSWER)
    with pytest.raises(OSError):
        _client(retry=True).complete("read", [], max_tokens=1)
    assert len(server.requests) == 2

    server = serve(outcome, ANSWER)
    with pytest.raises(OSError):
        _client().complete("read", [], max_tokens=1)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "outcome",
    [_http_error(400), _http_error(401), _http_error(402), urllib.error.URLError("refused")],
    ids=["400", "401", "402", "no connection"],
)
def test_a_lasting_fault_is_not_retried(
    serve: Callable[..., _Server], waits: list[float], outcome: OSError
) -> None:
    server = serve(outcome, ANSWER)

    with pytest.raises(OSError):
        _client(retry=True).complete("read", [], max_tokens=1)

    assert (len(server.requests), waits) == (1, [])


@pytest.mark.parametrize(
    ("asked", "waited"),
    [("7", 7), ("3600", MAX_RETRY_WAIT_S), ("Wed, 21 Oct 2026 07:28:00 GMT", 1), (None, 1)],
)
def test_the_server_says_how_long_to_wait_within_reason(
    serve: Callable[..., _Server], waits: list[float], asked: str | None, waited: int
) -> None:
    serve(_http_error(429, asked), ANSWER)

    _client(retry=True).complete("read", [], max_tokens=1)

    assert waits == [waited]


def test_the_key_never_appears() -> None:
    assert KEY not in repr(_client())
    # http.client quotes a refused header, so such a key must not get that far.
    with pytest.raises(ValueError) as caught:
        ChatClient("http://localhost/v1", f"{KEY}\nX-Other: 1", "some/model")
    assert KEY not in str(caught.value)


def test_a_key_read_with_its_line_break_works(serve: Callable[..., _Server]) -> None:
    server = serve(ANSWER)
    ChatClient("http://localhost/v1", f"{KEY}\n", "some/model").complete("read", [], max_tokens=1)
    assert server.requests[0].get_header("Authorization") == f"Bearer {KEY}"


def test_a_refused_call_of_the_page_reader_does_not_show_the_key(
    serve: Callable[..., _Server],
) -> None:
    serve(_http_error(401))
    page = ImagePage(number=1, content=b"image", width=10, height=10)

    result = VLMEngine(api_key=KEY).extract(page, TenantContext("o", "u", "desktop"))

    assert isinstance(result, Err)
    assert "401" in str(result.error) and KEY not in str(result.error)


LINE = "10,10,210,30|α"
CUT_OFF = {"choices": [{"message": {"content": LINE}, "finish_reason": "length"}]}
CHAT = {"choices": [{"message": {"content": "Here is the text."}}]}
READ = {"choices": [{"message": {"content": LINE}, "finish_reason": "stop"}]}


@pytest.mark.parametrize(
    ("reader", "outcomes", "calls", "is_read"),
    [
        ({"vlm_api_key": KEY}, [CUT_OFF, READ], 1, False),
        ({"vlm_api_key": KEY}, [CHAT, READ], 1, False),
        ({"vlm_api_key": KEY}, [_http_error(503), READ], 2, True),
        ({"unlimited_ocr_url": "http://localhost:30000/v1"}, [TimeoutError(), READ], 1, False),
    ],
    ids=["cut-off", "chat-style", "503", "unlimited-ocr-timeout"],
)
def test_a_page_reader_repeats_only_for_trouble_on_the_server(
    serve: Callable[..., _Server],
    waits: list[float],
    reader: dict[str, str],
    outcomes: list[Any],
    calls: int,
    is_read: bool,
) -> None:
    """Through the real wiring, so a wrapper that repeats the call would show."""
    server = serve(*outcomes)
    pipeline = create_ensemble_pipeline(
        tesseract_language="grc",
        kraken_model_path="x.mlmodel",
        **reader,  # type: ignore[arg-type]
    )
    [engine] = pipeline._page_readers

    result = engine.extract(ImagePage(1, b"image", 400, 100), TenantContext("o", "u", "desktop"))

    assert len(server.requests) == calls
    assert result.is_ok() is is_read
