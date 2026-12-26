"""When to ask a vision model for a second look at a line, and whether to believe it.

ENHANCEMENT_PLAN A9(a). Everything here is a pure function of its arguments;
the pipeline owns the calls.

**The trigger is how far apart the engines are, not that they differ.** A9 as
written escalates every ``SPLIT`` line, but with two engines nearly every line
is ``SPLIT``: 145 of 152 on the three scan fixtures. Measured there (see
docs/ENGINE_ACCURACY.md), a character distance of 0.15 between the readings
flags about a fifth of the lines and finds 13 of the 15 worst ones, and it
ranks bad lines better than the engines' own confidence does.

Its blind spot is a line both engines misread the same way, which is what a
layout error (two columns merged into one line) looks like.

**The model reads the page, not the line.** Given single-line crops, both models
tried were far worse than the engines they were meant to check; given the whole
page, the better one beat them on the flagged lines. Its line breaks are not
reliable, so each line's words are found by matching (``locate_reading``).

**Faithfulness (CLAUDE.md rule 1).** A vision model's reading is only ever a
``Suggestion``. One that strays too far from every grounded reading is not even
that: it becomes a flag, because fluent text that is not on the page is exactly
what a tired reviewer accepts.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from omniocr.application.metrics import character_error_rate, edit_distance
from omniocr.application.structure.hyphenation import HYPHENS
from omniocr.domain.models import OCRLine, Suggestion

# shortcut: both cut-offs come from three pages of one book; re-measure them
# when the corpus holds a second book.
DISAGREEMENT_THRESHOLD = 0.15
DIVERGENCE_CEILING = 0.35
# A shorter line resembles unrelated words by chance: searched for in the wrong
# page's reading, lines of 6 and 10 characters found a "match", longer ones none.
MIN_LOCATABLE_LENGTH = 12

VLM_READING = "vlm_reading"
VLM_DIVERGENT = "vlm_divergent"
VLM_NOT_LOCATED = "vlm_not_located"
VLM_UNAVAILABLE = "vlm_unavailable"


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def disagreement(chosen: OCRLine, candidates: Sequence[OCRLine]) -> float:
    """Largest character distance between ``chosen`` and another engine's reading.

    A line only one engine read scores 1.0: nothing corroborates it. A line no
    engine read scores 0.0, because there is no reading to check a vision model
    against, so asking would only produce text nothing can vouch for.
    """
    text = _normalized(chosen.text)
    if not text:
        return 0.0
    others = [_normalized(candidate.text) for candidate in candidates if candidate.id != chosen.id]
    others = [other for other in others if other]
    if not others:
        return 1.0
    return max(min(1.0, character_error_rate(text, other)) for other in others)


def ends_in_hyphen(text: str) -> bool:
    """True when a word is cut at the end of the line. A dash is not a cut, even typed ``--``."""
    text = _normalized(text)
    return text[-1:] in HYPHENS and text[-2:-1].isalpha()


def _cut(word: str, head: str, tail: str) -> int | None:
    """Where the print cuts ``word`` into ``head`` and ``tail``, or None when it does not.

    ``head`` ends one line and ``tail`` starts the next. They are halves of
    ``word`` only when, joined, they resemble it more than either does alone; a
    speck or a comma read as a hyphen fails that. Both lines ask with the same
    arguments, so the halves they are offered always add up to the word.
    """
    if not head or not tail or word[-1:] in HYPHENS:
        return None
    alone = min(edit_distance(word, head), edit_distance(word, tail))
    if edit_distance(word, head + tail) >= alone:
        return None
    # On a tie the later cut wins: the end of a line is misread more often.
    return min(
        range(1, len(word)),
        key=lambda at: (edit_distance(word[:at], head) + edit_distance(word[at:], tail), -at),
    )


def locate_reading(line_text: str, page_text: str, *, before: str = "", after: str = "") -> str:
    """The stretch of ``page_text`` closest to ``line_text``, in whole words.

    Approximate substring search: edit distance where skipping page text before
    and after the match is free. Empty when the line is too short to place.

    The model joins words the print cuts across two lines. Taken whole, such a
    word would stand on both, so it is cut again where the print cuts it.
    ``before`` and ``after`` are the neighbouring lines, which hold its other half.
    """
    line, page = _normalized(line_text), _normalized(page_text)
    hyphen = line[-1] if ends_in_hyphen(line) else ""
    line = line.removesuffix(hyphen)
    if len(line) < MIN_LOCATABLE_LENGTH or not page:
        return ""
    # Each cell is (distance, where in the page this match started).
    previous = [(0, index) for index in range(len(page) + 1)]
    for row, wanted in enumerate(line, start=1):
        current = [(row, 0)]
        for index, found in enumerate(page, start=1):
            diagonal, above, left = previous[index - 1], previous[index], current[index - 1]
            current.append(
                min(
                    (diagonal[0] + (wanted != found), diagonal[1]),
                    (above[0] + 1, above[1]),
                    (left[0] + 1, left[1]),
                )
            )
        previous = current
    # On a tie a cut line takes the longer match: its last half-word is often
    # misread, and the shorter match would leave it out.
    end = min(
        range(len(previous)),
        key=lambda index: (previous[index][0], -index if hyphen else index),
    )
    start = previous[end][1]
    start += page[start : start + 1] == " "

    def word_at(index: int) -> tuple[int, str]:
        first = page.rfind(" ", 0, index) + 1
        return first, page[first:].split(" ", 1)[0]

    first, word = word_at(start)
    head = _normalized(before).split(" ")[-1][:-1] if ends_in_hyphen(before) else ""
    start = first + (_cut(word, head, line.split(" ")[0]) or 0)
    first, word = word_at(end)
    cut = _cut(word, line.split(" ")[-1], _normalized(after).split(" ")[0]) if hyphen else None
    if cut is None:
        return page[start : first + len(word)].strip()
    return page[start : first + cut].rstrip("".join(HYPHENS)) + hyphen


def judge_reading(
    reading: str, chosen: OCRLine, candidates: Sequence[OCRLine]
) -> Suggestion | None:
    """Turn a vision model's reading of a line into a suggestion, a flag, or nothing.

    Nothing when it agrees with ``chosen``. A flag when it is empty (the line
    was not found in the page) or further than ``DIVERGENCE_CEILING`` from every
    engine's reading; the rejected text is left out of the flag so it cannot be
    accepted by mistake.
    """
    text = _normalized(reading)
    if not text:
        return flag(chosen, VLM_NOT_LOCATED)
    if text == _normalized(chosen.text):
        return None
    grounded = [_normalized(candidate.text) for candidate in candidates if candidate.text.strip()]
    nearest = min((character_error_rate(other, text) for other in grounded), default=1.0)
    if nearest > DIVERGENCE_CEILING:
        return flag(chosen, VLM_DIVERGENT)
    return Suggestion(
        line_id=chosen.id,
        source_text=chosen.text,
        suggestion_text=text,
        reason=VLM_READING,
    )


def flag(line: OCRLine, reason: str) -> Suggestion:
    """Mark ``line`` for the reviewer without offering a replacement."""
    return Suggestion(
        line_id=line.id,
        source_text=line.text,
        suggestion_text="",
        reason=reason,
        reversible=False,
    )


__all__ = [
    "DISAGREEMENT_THRESHOLD",
    "DIVERGENCE_CEILING",
    "MIN_LOCATABLE_LENGTH",
    "VLM_DIVERGENT",
    "VLM_NOT_LOCATED",
    "VLM_READING",
    "VLM_UNAVAILABLE",
    "disagreement",
    "ends_in_hyphen",
    "flag",
    "judge_reading",
    "locate_reading",
]
