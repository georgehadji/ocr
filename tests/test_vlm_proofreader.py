"""A page and its lines go out, a typed reading or an error comes back."""

from __future__ import annotations

import io
import json
import logging
import urllib.error
from collections.abc import Callable, Sequence
from email.message import Message
from http.client import IncompleteRead
from typing import Any, Literal

import pytest
from PIL import Image

from omniocr.domain.models import BBox, Confidence, OCRLine, TenantContext
from omniocr.domain.proofreading import LineText, PageReading
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure.chat_client import ChatClient
from omniocr.infrastructure.ingest import ImagePage
from omniocr.infrastructure.vlm_proofreader import (
    MAX_FAILED_CALLS,
    VLMProofreader,
    parse_reading,
)

CONTEXT = TenantContext("org", "user", "desktop")
HEIGHT = 200
LINES = tuple(
    OCRLine(f"p1-{name}", text, Confidence(90.0), BBox(0, 0, 10, 10))
    for name, text in (("a", "πρώτη γραμμὴ"), ("b", "δεύτερη γραμμὴ"), ("c", "τρίτη γραμμὴ"))
)


def _page() -> ImagePage:
    """A page whose every row has its own shade, so a strip shows where it was cut."""
    image = Image.new("L", (20, HEIGHT))
    image.putdata([row for row in range(HEIGHT) for _ in range(20)])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return ImagePage(number=4, content=buffer.getvalue(), width=20, height=HEIGHT)


def _content(**changes: Any) -> dict[str, Any]:
    empty = {"fixes": [], "missing": [], "not_text": [], "unsure": [], "order_doubtful": False}
    return {**empty, **changes}


def _answer(content: object, finish_reason: str = "stop") -> dict[str, Any]:
    text = json.dumps(content, ensure_ascii=False) if isinstance(content, dict) else content
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 30},
    }


GOOD = _answer(_content())


class _Calls:
    """Stands in for ``ChatClient.complete``: gives the listed outcomes in turn."""

    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.prompts: list[str] = []
        self.images: list[list[bytes]] = []
        self.options: list[dict[str, Any]] = []

    def __call__(self, prompt: str, images: list[bytes], **options: Any) -> Any:
        self.prompts.append(prompt)
        self.images.append(images)
        self.options.append(options)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Calls]:
    def install(*outcomes: Any) -> _Calls:
        calls = _Calls(outcomes)
        monkeypatch.setattr(
            ChatClient,
            "complete",
            lambda self, prompt, images, **opts: calls(prompt, images, **opts),
        )
        return calls

    return install


def _proofreader(reading: Literal[1, 2] = 1, **options: Any) -> VLMProofreader:
    client = ChatClient("http://localhost/v1", "k", "some/model")
    return VLMProofreader(client, reading=reading, **options)


def _rows(strip: bytes) -> tuple[int, int]:
    """First and last row of the page that a strip shows."""
    image = Image.open(io.BytesIO(strip)).convert("L")
    first, last = image.getpixel((0, 0)), image.getpixel((0, image.height - 1))
    assert isinstance(first, int) and isinstance(last, int)
    return first, last


def test_the_strips_cover_the_page_overlap_and_differ_between_the_readings(
    answers: Callable[..., _Calls],
) -> None:
    calls = answers(GOOD, GOOD)
    for reading in (1, 2):
        assert isinstance(_proofreader(reading).read(_page(), LINES, CONTEXT), Ok)

    cuts = []
    for strips in calls.images:
        rows = [_rows(strip) for strip in strips]
        assert len(rows) == 4
        assert (rows[0][0], rows[-1][1]) == (0, HEIGHT - 1)
        shared = [above[1] - below[0] + 1 for above, below in zip(rows, rows[1:], strict=False)]
        assert shared == [HEIGHT // 10] * 3
        cuts.append({row for pair in rows for row in pair} - {0, HEIGHT - 1})
    assert not cuts[0] & cuts[1]


def test_the_model_is_shown_every_line_with_its_number(answers: Callable[..., _Calls]) -> None:
    calls = answers(GOOD)
    broken = OCRLine("p1-d", "δύο\nσειρὲς", Confidence(1.0), BBox(0, 0, 1, 1))

    _proofreader(max_tokens=77, temperature=0.3, reasoning="low").read(
        _page(), (*LINES, broken), CONTEXT
    )

    assert calls.prompts[0].endswith(
        "Lines:\n1: πρώτη γραμμὴ\n2: δεύτερη γραμμὴ\n3: τρίτη γραμμὴ\n4: δύο σειρὲς"
    )
    assert calls.options == [{"max_tokens": 77, "temperature": 0.3, "reasoning": "low"}]


def test_line_numbers_become_the_ids_of_the_lines() -> None:
    content = _content(
        fixes=[{"line": 2, "text": " δευτέρα  γραμμή "}],
        missing=[{"after": 0, "text": "ΤΙΤΛΟΣ"}, {"after": 3, "text": "ἕνα\nδύο"}],
        not_text=[3],
        unsure=[1],
        order_doubtful=True,
    )

    assert parse_reading(_answer(content), LINES) == PageReading(
        fixes=(LineText("p1-b", "δευτέρα γραμμή"),),
        missing=(LineText("", "ΤΙΤΛΟΣ"), LineText("p1-c", "ἕνα"), LineText("p1-c", "δύο")),
        not_text=("p1-c",),
        unsure=("p1-a",),
        order_doubtful=True,
    )


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```\n", " {} "])
def test_a_code_fence_around_the_answer_is_removed(fence: str) -> None:
    body = json.dumps(_content(unsure=[2]))
    assert parse_reading(_answer(fence.replace("{}", body)), LINES).unsure == ("p1-b",)


def test_text_is_normalized_and_a_fix_that_changes_nothing_is_dropped() -> None:
    decomposed = "πρω\u0301τη γραμμη\u0300"
    same = _content(fixes=[{"line": 1, "text": decomposed}])
    assert parse_reading(_answer(same), LINES) == PageReading()

    changed = _content(fixes=[{"line": 1, "text": decomposed + "."}])
    assert parse_reading(_answer(changed), LINES).fixes == (LineText("p1-a", "πρώτη γραμμὴ."),)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        # Corrected and "not text": the correction stays, as a doubtful one.
        (
            _content(fixes=[{"line": 1, "text": "ἄλλο"}], not_text=[1]),
            PageReading(fixes=(LineText("p1-a", "ἄλλο"),), unsure=("p1-a",)),
        ),
        (
            _content(fixes=[{"line": 1, "text": "ἄλλο"}, {"line": 1, "text": "τρίτο"}]),
            PageReading(fixes=(LineText("p1-a", "ἄλλο"),), unsure=("p1-a",)),
        ),
        (_content(not_text=[1], unsure=[1]), PageReading(unsure=("p1-a",))),
        # An emptied line says that nothing is printed there.
        (_content(fixes=[{"line": 1, "text": " "}]), PageReading(not_text=("p1-a",))),
    ],
)
def test_contradictions_become_doubts(content: dict[str, Any], expected: PageReading) -> None:
    assert parse_reading(_answer(content), LINES) == expected


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"choices": []},
        {"error": {"message": "overloaded"}},
        [],
        None,
        _answer(None),
        _answer("Sorry, I can't help."),
        _answer("[]"),
        _answer("[" * 100_000),
        _answer({}),
        _answer(_content(), finish_reason="length"),
        _answer({key: value for key, value in _content().items() if key != "missing"}),
        _answer(_content(order_doubtful="no")),
        _answer(_content(fixes={"1": "ἄλλο"})),
        _answer(_content(fixes=["ἄλλο"])),
        _answer(_content(fixes=[{"line": 1}])),
        _answer(_content(fixes=[{"line": "1", "text": "ἄλλο"}])),
        _answer(_content(fixes=[{"line": 4, "text": "ἄλλο"}])),
        _answer(_content(fixes=[{"line": 0, "text": "ἄλλο"}])),
        _answer(_content(fixes=[{"line": 1, "text": "δύο\nγραμμὲς"}])),
        _answer(_content(missing=[{"after": 4, "text": "ἄλλο"}])),
        _answer(_content(missing=[{"after": False, "text": "ἄλλο"}])),
        _answer(_content(not_text=[-1])),
        _answer(_content(unsure=[True])),
    ],
)
def test_a_bad_answer_is_an_error_and_never_a_correct_page(
    answers: Callable[..., _Calls], answer: object
) -> None:
    answers(answer)

    result = _proofreader().read(_page(), LINES, CONTEXT)

    assert isinstance(result, Err)
    assert "unusable answer" in str(result.error)
    # Reports and logs must not carry the text of a page.
    assert "ἄλλο" not in str(result.error) and "Sorry" not in str(result.error)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://localhost", code, "no", Message(), io.BytesIO(b""))


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("refused"),
        TimeoutError("slow"),
        IncompleteRead(b""),
        *(_http_error(code) for code in (401, 402, 429, 500, 503)),
    ],
    ids=repr,
)
def test_three_failed_calls_in_a_row_stop_the_calls(
    answers: Callable[..., _Calls], failure: Exception
) -> None:
    calls = answers(*[failure] * MAX_FAILED_CALLS, GOOD)
    proofreader = _proofreader()

    results = [proofreader.read(_page(), LINES, CONTEXT) for _ in range(MAX_FAILED_CALLS + 2)]

    assert all(isinstance(result, Err) for result in results)
    assert len(calls.prompts) == MAX_FAILED_CALLS
    assert "not asked" in str(results[-1])


@pytest.mark.parametrize(
    "answered",
    [GOOD, _answer("no JSON"), _answer("", "length"), _http_error(400), ValueError("not JSON")],
    ids=["good", "not JSON", "cut off", "HTTP 400", "body not JSON"],
)
def test_any_answer_starts_the_count_again(
    answers: Callable[..., _Calls], answered: object
) -> None:
    refused = urllib.error.URLError("refused")
    before = [refused] * (MAX_FAILED_CALLS - 1)
    calls = answers(*before, answered, *before, GOOD)
    proofreader = _proofreader()

    results = [proofreader.read(_page(), LINES, CONTEXT) for _ in range(2 * MAX_FAILED_CALLS)]

    assert isinstance(results[-1], Ok)
    assert len(calls.prompts) == 2 * MAX_FAILED_CALLS


def test_a_page_that_cannot_be_cut_is_an_error_without_a_call(
    answers: Callable[..., _Calls],
) -> None:
    calls = answers(GOOD)
    damaged = ImagePage(number=1, content=b"not an image", width=10, height=10)

    assert isinstance(_proofreader().read(damaged, LINES, CONTEXT), Err)
    assert calls.prompts == []


def test_the_log_holds_counts_and_no_text(
    answers: Callable[..., _Calls], caplog: pytest.LogCaptureFixture
) -> None:
    answers(_answer(_content(fixes=[{"line": 1, "text": "ἄλλο"}])))

    with caplog.at_level(logging.INFO):
        _proofreader(2).read(_page(), LINES, CONTEXT)

    (record,) = [r for r in caplog.records if r.message == "proofread_answer"]
    fields = record.__dict__
    assert fields["proofreader"] == "some/model, reading 2"
    assert (fields["page_number"], fields["fixes"]) == (4, 1)
    assert fields["usage"] == {"prompt_tokens": 900, "completion_tokens": 30}
    assert "ἄλλο" not in str(fields) and "γραμμὴ" not in str(fields)
