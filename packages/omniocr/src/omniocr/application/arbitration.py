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

from omniocr.application.metrics import character_error_rate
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


def locate_reading(line_text: str, page_text: str) -> str:
    """The stretch of ``page_text`` closest to ``line_text``, in whole words.

    Approximate substring search: edit distance where skipping page text before
    and after the match is free. Empty when the line is too short to place.
    """
    line, page = _normalized(line_text), _normalized(page_text)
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
    end = min(range(len(previous)), key=lambda index: previous[index][0])
    start = previous[end][1]
    while start > 0 and page[start - 1] != " ":
        start -= 1
    while end < len(page) and page[end] != " ":
        end += 1
    return page[start:end].strip()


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
    "flag",
    "judge_reading",
    "locate_reading",
]
