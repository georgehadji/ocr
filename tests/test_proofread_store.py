"""Stored proofreading answers: nothing is asked twice, nothing stale is served."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from omniocr.domain.models import BBox, Confidence, OCRLine, TenantContext
from omniocr.domain.proofreading import LineText, PageReading
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure import proofread_store, vlm_proofreader
from omniocr.infrastructure.chat_client import ChatClient
from omniocr.infrastructure.ingest import ImagePage
from omniocr.infrastructure.proofread_store import StoredProofreader
from omniocr.infrastructure.vlm_proofreader import VLMProofreader

CONTEXT = TenantContext("org", "user", "desktop")
CORPUS = Path(__file__).parent / "corpus"
PAGE = ImagePage(1, (CORPUS / "polytonic-scan-1.png").read_bytes(), 100, 100)
TEXTS = ("πρώτη γραμμὴ", "δεύτερη γραμμὴ", "— 21 —")
ANSWER = {
    "fixes": [{"line": 1, "text": "πρώτη γραμμή"}],
    "missing": [{"after": 0, "text": "ΤΙΤΛΟΣ"}, {"after": 2, "text": "τρίτη"}],
    "not_text": [3],
    "unsure": [2],
    "order_doubtful": True,
}


def _lines(prefix: str = "a", texts: tuple[str, ...] = TEXTS) -> list[OCRLine]:
    return [
        OCRLine(f"{prefix}{n}", text, Confidence(90.0), BBox(0, 0, 10, 10))
        for n, text in enumerate(texts)
    ]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The models asked, in order; every one gives ``ANSWER``."""
    models: list[str] = []

    def complete(self: ChatClient, prompt: str, images: list[bytes], **options: Any) -> Any:
        models.append(self.model)
        content = "no idea" if self.model == "broken" else json.dumps(ANSWER)
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    monkeypatch.setattr(ChatClient, "complete", complete)
    return models


def _reader(
    directory: Path, *, url: str = "http://localhost/v1", model: str = "m", **options: Any
) -> StoredProofreader:
    options.setdefault("reading", 1)
    return StoredProofreader(VLMProofreader(ChatClient(url, "k", model), **options), directory)


def test_a_second_run_asks_nothing_and_reads_the_same(sent: list[str], tmp_path: Path) -> None:
    first = _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    # New objects, another tenant and new line ids, as in the next run.
    again = _reader(tmp_path).read(PAGE, _lines("b"), TenantContext("cli", "cli", "desktop"))

    assert sent == ["m"]
    assert isinstance(first, Ok)
    assert again == Ok(
        PageReading(
            fixes=(LineText("b0", "πρώτη γραμμή"),),
            missing=(LineText("", "ΤΙΤΛΟΣ"), LineText("b1", "τρίτη")),
            not_text=("b2",),
            unsure=("b1",),
            order_doubtful=True,
        )
    )


@pytest.mark.parametrize(
    "changed",
    [
        # Above all the reading: with one model twice, sharing it would make every line agree.
        lambda d: _reader(d, reading=2).read(PAGE, _lines(), CONTEXT),
        lambda d: _reader(d, model="other").read(PAGE, _lines(), CONTEXT),
        lambda d: _reader(d, url="http://localhost:1/v1").read(PAGE, _lines(), CONTEXT),
        lambda d: _reader(d, temperature=0.5).read(PAGE, _lines(), CONTEXT),
        lambda d: _reader(d, reasoning={"effort": "low"}).read(PAGE, _lines(), CONTEXT),
        lambda d: _reader(d).read(PAGE, _lines(texts=("ἄλλο", *TEXTS[1:])), CONTEXT),
        lambda d: _reader(d).read(
            ImagePage(1, (CORPUS / "polytonic-scan-2.png").read_bytes(), 100, 100),
            _lines(),
            CONTEXT,
        ),
    ],
    ids=["reading", "model", "address", "temperature", "reasoning", "text", "image"],
)
def test_whatever_shapes_an_answer_is_part_of_its_key(
    changed: Callable[[Path], object], sent: list[str], tmp_path: Path
) -> None:
    _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    changed(tmp_path)
    assert len(sent) == 2


def test_a_new_prompt_is_asked_again(
    sent: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    monkeypatch.setattr(vlm_proofreader, "_PROMPT", vlm_proofreader._PROMPT + " ")
    _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    assert len(sent) == 2


def test_a_failed_reading_is_not_stored(sent: list[str], tmp_path: Path) -> None:
    for _ in range(2):
        assert isinstance(_reader(tmp_path, model="broken").read(PAGE, _lines(), CONTEXT), Err)
    asked = len(sent)
    assert asked >= 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", [b"", b"{", b"\xff\xfe", b"[" * 100_000, b'{"fixes": 3}'])
def test_a_damaged_file_counts_as_absent(sent: list[str], tmp_path: Path, damage: bytes) -> None:
    _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    (path,) = tmp_path.iterdir()
    path.write_bytes(damage)

    assert isinstance(_reader(tmp_path).read(PAGE, _lines(), CONTEXT), Ok)
    assert len(sent) == 2
    _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    assert len(sent) == 2


def test_an_answer_that_cannot_be_stored_is_still_used(
    sent: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(source: object, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(proofread_store.os, "replace", full)

    assert isinstance(_reader(tmp_path).read(PAGE, _lines(), CONTEXT), Ok)
    assert not list(tmp_path.iterdir())


def test_the_store_alone_never_asks(sent: list[str], tmp_path: Path) -> None:
    def stored_only() -> StoredProofreader:
        # Another key, as in a review UI that has none.
        client = ChatClient("http://localhost/v1", "EMPTY", "m")
        return StoredProofreader(VLMProofreader(client, reading=1), tmp_path, ask=False)

    missing = stored_only().read(PAGE, _lines(), CONTEXT)
    assert isinstance(missing, Err) and "no stored answer" in str(missing.error)
    assert sent == []

    answer = _reader(tmp_path).read(PAGE, _lines(), CONTEXT)
    assert stored_only().read(PAGE, _lines(), CONTEXT) == answer
    assert sent == ["m"]
