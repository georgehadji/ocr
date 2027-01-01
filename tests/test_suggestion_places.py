"""A suggestion stays on the word it was made for."""

from __future__ import annotations

import pytest

from omniocr.domain.models import Suggestion, apply_suggestion, apply_suggestions


def _span(source: str, text: str, start: int) -> Suggestion:
    return Suggestion("l", source, text, "x", start=start, end=start + len(source))


def test_two_proposals_for_one_word_do_not_reach_its_other_copy() -> None:
    first, second = _span("αα", "βββ", 0), _span("αα", "γ", 0)

    assert apply_suggestions("αα καὶ αα", [first, second]) == "βββ καὶ αα"


def test_both_copies_change_when_each_has_its_own_suggestion() -> None:
    fixes = [_span("αα", "βββ", 0), _span("αα", "γ", 7)]

    assert apply_suggestions("αα καὶ αα", fixes) == "βββ καὶ γ"


def test_of_overlapping_spans_the_first_given_is_applied() -> None:
    wide, narrow = _span("αα ββ", "X", 0), _span("ββ", "Y", 3)

    assert apply_suggestions("αα ββ γγ", [wide, narrow]) == "X γγ"
    assert apply_suggestions("αα ββ γγ", [narrow, wide]) == "αα Y γγ"


def test_a_word_read_twice_is_not_looked_for_elsewhere() -> None:
    first = _span("αα", "γ", 0)

    assert apply_suggestion("βββ καὶ αα", first, read_as="αα καὶ αα") == "βββ καὶ αα"


def test_a_word_read_once_is_found_after_the_line_changed() -> None:
    fix = _span("αα", "γ", 4)

    assert apply_suggestion("βββββ αα", fix, read_as="βββ αα") == "βββββ γ"


@pytest.mark.parametrize(
    ("read_as", "fix"),
    [
        ("κοιμένη καὶ", _span("κοιμένη", "κοιμένης", 0)),
        ("καὶ κοιμένη", _span("κοιμένη", "κοιμένης", 4)),
        ("καὶ μένη", _span("μένη", "κοιμένη", 4)),
        ("μένη καὶ", _span("μένη", "κοιμένη", 0)),  # found again further right
        ("τέλος καὶ", _span("τέλος", "τέλος,", 0)),
    ],
)
def test_an_applied_suggestion_is_not_applied_again(read_as: str, fix: Suggestion) -> None:
    once = apply_suggestion(read_as, fix, read_as=read_as)

    assert once != read_as
    assert apply_suggestion(once, fix, read_as=read_as) == once


def test_a_suggestion_that_shortens_a_word_applies() -> None:
    assert apply_suggestion("ααβ γ", _span("ααβ", "αα", 0), read_as="ααβ γ") == "αα γ"


def test_a_word_at_the_end_is_still_found_when_the_reviewer_adds_a_word() -> None:
    assert apply_suggestion("β αα γ", _span("αα", "δ", 2), read_as="β αα") == "β δ γ"
