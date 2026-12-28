"""The proofreading measurement: a wrong score here would approve a bad model."""

from __future__ import annotations

import importlib.util
import io
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from omniocr.application.arbitration import flag
from omniocr.application.proofreading import (
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
    PROOFREAD_DIVERGENT,
)
from omniocr.domain.models import BBox, Confidence, DocumentPage, OCRLine, Suggestion

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_proofread.py"

REFERENCE = ["ἡ πρώτη γραμμὴ", "", "ἡ δευτέρα γραμμὴ", "τὸ τρίτον μέρος", "ἐν τέλει ὅμως"]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_proofread", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_proofread"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _page(*texts: str) -> DocumentPage:
    lines = (
        OCRLine(str(index), text, Confidence(90.0), BBox(0, 0, 10, 10))
        for index, text in enumerate(texts)
    )
    return DocumentPage(1, 100, 100, lines=tuple(lines))


def _offer(page: DocumentPage, index: int, text: str, reason: str) -> Suggestion:
    line = page.lines[index]
    return Suggestion(line.id, line.text, text, reason)


def test_lines_are_matched_by_text_whatever_their_order(script: ModuleType) -> None:
    page = _page("τὸ τρίτον μέοος", "ἡ πρώτη γραμμῆ", "%%%%")
    assert script.match_lines(page.lines, REFERENCE) == {"0": 3, "1": 0}


@pytest.mark.parametrize("swaps", ["_MARKS", "_LETTERS"])
def test_a_planted_error_changes_one_sign(script: ModuleType, swaps: str) -> None:
    damaged = script.plant_error("ἡ πρώτη γραμμὴ", getattr(script, swaps))
    assert script.edit_distance("ἡ πρώτη γραμμὴ", damaged) == 1
    assert script.plant_error("— 21 —", getattr(script, swaps)) == "— 21 —"


def test_errors_are_planted_only_in_every_second_correct_line(script: ModuleType) -> None:
    page = _page(REFERENCE[0], "ἡ δευτέοα γραμμὴ", REFERENCE[3], REFERENCE[4])
    matches = script.match_lines(page.lines, REFERENCE)

    damaged, planted = script.plant_errors(page, REFERENCE, matches)

    assert planted == {"2"}
    changed = [a.id for a, b in zip(page.lines, damaged.lines, strict=True) if a != b]
    assert changed == ["2"]


def test_the_score_of_a_page(script: ModuleType) -> None:
    page = _page("ἡ πρώτη γοαμμὴ", "ἡ δευτέοα γραμμὴ", "τὸ τρίτον μέοος", "ἐν τέλει ὅμως", "%%%%")
    matches = {"0": 0, "1": 2, "2": 3, "3": 4}
    page = replace(
        page,
        suggestions=(
            _offer(page, 0, REFERENCE[0], PROOFREAD_AGREED),
            _offer(page, 1, "ἡ δεντέρα γραμμὴ", PROOFREAD_AGREED),  # repairs one, breaks one
            _offer(page, 2, REFERENCE[3], PROOFREAD_DISPUTED),
            _offer(page, 2, "τὸ τρίτον", PROOFREAD_DISPUTED),
            _offer(page, 4, "κάτι", PROOFREAD_AGREED),
            flag(page.lines[3], PROOFREAD_DIVERGENT),
        ),
    )

    score = script.score_page(page, REFERENCE, matches, frozenset())

    assert (score.agreed, score.disputed_lines) == (3, 1)
    assert (score.errors_before, score.errors_after) == (3, 2)
    assert [(change.reference_line, change.offered) for change in score.wrong] == [
        (3, "ἡ δεντέρα γραμμὴ"),
        (None, "κάτι"),
    ]


def test_planted_lines_are_scored_on_their_own(script: ModuleType) -> None:
    page = _page("ἡ πρώτη γοαμμὴ", "ἡ δευτέοα γραμμὴ", "τὸ τρίτον μέοος")
    matches = {"0": 0, "1": 2, "2": 3}
    page = replace(
        page,
        suggestions=(
            _offer(page, 0, REFERENCE[0], PROOFREAD_AGREED),
            _offer(page, 1, REFERENCE[2], PROOFREAD_DISPUTED),
        ),
    )

    score = script.score_page(page, REFERENCE, matches, frozenset({"0", "1", "2"}))

    assert score == script.Score(planted=3, planted_agreed=1, planted_offered=2)


def test_nothing_is_sent_without_a_key(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OMNIOCR_VLM_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["check_proofread.py", "a/b,a/b"])
    monkeypatch.setattr(script, "_recognize", lambda fixture: pytest.fail("work was started"))

    with pytest.raises(SystemExit) as caught:
        script.main()

    assert caught.value.code == 2
    assert "OMNIOCR_VLM_API_KEY" in capsys.readouterr().err


def test_greek_can_be_printed_to_a_windows_pipe(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", pipe)
    monkeypatch.setattr(sys, "argv", ["check_proofread.py"])
    with pytest.raises(SystemExit):
        script.main()
    print("ἡ πρώτη γραμμὴ", file=pipe, flush=True)
