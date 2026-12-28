"""Measure whether two vision-model readings can be trusted to proofread a page.

Step 3 of docs/PROOFREAD_PLAN.md, which says what the result must be. Each scan
fixture is recognized once. Then every setup, a pair of models, reads it twice,
and the changes both readings make are compared with the corrected reference.
A model that trusts the text it is shown would look good on correct lines, so
errors are planted in every second one, and those lines are scored on their own.

THE PAGE IMAGES AND THEIR TEXT ARE SENT TO THE ADDRESS IN --url, and a paid
provider bills them. The key is read from OMNIOCR_VLM_API_KEY. Run from the
repository root; ``A,A`` is one model reading twice:

    python scripts/check_proofread.py provider/model-a,provider/model-b provider/model-a,provider/model-a
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from omniocr.application.metrics import character_error_rate, edit_distance
from omniocr.application.proofreading import (
    PROOFREAD_AGREED,
    PROOFREAD_DISPUTED,
    Proofreader,
    style_key,
)
from omniocr.composition.desktop import create_ensemble_pipeline
from omniocr.domain.models import DocumentPage, OCRLine, Script, TenantContext
from omniocr.infrastructure.chat_client import ChatClient
from omniocr.infrastructure.config import Settings
from omniocr.infrastructure.ingest import DocumentPageSource
from omniocr.infrastructure.vlm import DEFAULT_API_URL
from omniocr.infrastructure.vlm_proofreader import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TIMEOUT_S,
    VLMProofreader,
)
from omniocr.ports.interfaces import RawPage

CORPUS = Path("tests/corpus")
FIXTURES = ("polytonic-scan-1", "polytonic-scan-2", "polytonic-scan-3")
CONTEXT = TenantContext("cli", "cli", "desktop")
# An OCR line further than this from every reference line has no counterpart.
MATCH_CEILING = 0.5

# What a planted error swaps: marks that change the meaning, and look-alike letters.
_MARKS = {"\u0313": "\u0314", "\u0314": "\u0313", "\u0301": "\u0300", "\u0300": "\u0301"}
_LETTERS = {"ν": "υ", "υ": "ν", "ο": "σ", "ρ": "ο", "γ": "χ", "ε": "ο"}


@dataclass(frozen=True)
class MeteredClient(ChatClient):
    """Keeps the token use of every answer, also of those that cannot be used."""

    usage: list[dict[str, Any]] = field(default_factory=list)

    def complete(
        self,
        prompt: str,
        images: Sequence[bytes],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        reasoning: str | None = None,
    ) -> Any:
        answer = super().complete(
            prompt, images, max_tokens=max_tokens, temperature=temperature, reasoning=reasoning
        )
        if isinstance(answer, dict) and isinstance(answer.get("usage"), dict):
            self.usage.append(answer["usage"])
        return answer


@dataclass(frozen=True)
class Change:
    """An agreed change that is not what the reference says, for a person to judge."""

    reference_line: int | None  # line number in the .txt file; None without a counterpart
    ocr: str
    offered: str
    reference: str


@dataclass(frozen=True)
class Score:
    agreed: int = 0
    disputed_lines: int = 0
    errors_before: int = 0  # characters, on lines without a planted error
    errors_after: int = 0  # the same with every agreed change accepted
    planted: int = 0
    planted_agreed: int = 0  # both readings restored the line
    planted_offered: int = 0  # at least one did
    wrong: tuple[Change, ...] = ()

    def __add__(self, other: Score) -> Score:
        return Score(
            self.agreed + other.agreed,
            self.disputed_lines + other.disputed_lines,
            self.errors_before + other.errors_before,
            self.errors_after + other.errors_after,
            self.planted + other.planted,
            self.planted_agreed + other.planted_agreed,
            self.planted_offered + other.planted_offered,
            self.wrong + other.wrong,
        )


def match_lines(lines: Sequence[OCRLine], reference: Sequence[str]) -> dict[str, int]:
    """The index of the closest reference line for each OCR line that has one."""
    matches: dict[str, int] = {}
    for line in lines:
        rates = [
            character_error_rate(text, line.text) if text.strip() else 1.0 for text in reference
        ]
        if rates and min(rates) <= MATCH_CEILING:
            matches[line.id] = rates.index(min(rates))
    return matches


def plant_error(text: str, swaps: dict[str, str]) -> str:
    """``text`` with the swappable sign nearest its middle replaced; unchanged if it has none."""
    signs = unicodedata.normalize("NFD", text)
    places = [
        index
        for index, sign in enumerate(signs)
        # A letter that carries a mark stays: its look-alike could not carry it.
        if sign in swaps
        and (
            unicodedata.combining(sign) or not unicodedata.combining(signs[index + 1 :][:1] or " ")
        )
    ]
    if not places:
        return text
    at = min(places, key=lambda index: abs(index - len(signs) // 2))
    return unicodedata.normalize("NFC", signs[:at] + swaps[signs[at]] + signs[at + 1 :])


def plant_errors(
    page: DocumentPage, reference: Sequence[str], matches: dict[str, int]
) -> tuple[DocumentPage, frozenset[str]]:
    """Damage every second correct line, a mark and a letter in turn; also returns their ids."""
    lines: list[OCRLine] = []
    planted: set[str] = set()
    correct = 0
    for line in page.lines:
        index = matches.get(line.id)
        if index is not None and style_key(line.text) == style_key(reference[index]):
            correct += 1
            if correct % 2 == 0:
                damaged = plant_error(line.text, _MARKS if correct % 4 else _LETTERS)
                if damaged != line.text:
                    planted.add(line.id)
                    line = replace(line, text=damaged)
        lines.append(line)
    return replace(page, lines=tuple(lines)), frozenset(planted)


def score_page(
    page: DocumentPage,
    reference: Sequence[str],
    matches: dict[str, int],
    planted: frozenset[str],
) -> Score:
    """Compare a proofread page with its reference. Typing style is not an error."""
    offered: dict[str, list[tuple[str, str]]] = {}
    for suggestion in page.suggestions:
        if suggestion.reason in (PROOFREAD_AGREED, PROOFREAD_DISPUTED):
            offered.setdefault(suggestion.line_id, []).append(
                (suggestion.reason, suggestion.suggestion_text)
            )
    total = Score()
    for line in page.lines:
        index = matches.get(line.id)
        wanted = style_key(reference[index]) if index is not None else None
        changes = offered.get(line.id, [])
        agreed = next((text for reason, text in changes if reason == PROOFREAD_AGREED), None)
        if line.id in planted:
            total += Score(
                planted=1,
                planted_agreed=int(agreed is not None and style_key(agreed) == wanted),
                planted_offered=int(any(style_key(text) == wanted for _, text in changes)),
            )
            continue
        before = edit_distance(wanted, style_key(line.text)) if wanted is not None else 0
        after = before
        wrong: tuple[Change, ...] = ()
        if agreed is not None:
            if wanted is not None:
                after = edit_distance(wanted, style_key(agreed))
            if style_key(agreed) != wanted:
                number, text = (None, "") if index is None else (index + 1, reference[index])
                wrong = (Change(number, line.text, agreed, text),)
        total += Score(
            agreed=int(agreed is not None),
            disputed_lines=int(any(reason == PROOFREAD_DISPUTED for reason, _ in changes)),
            errors_before=before,
            errors_after=after,
            wrong=wrong,
        )
    return total


def _recognize(fixture: str) -> tuple[RawPage, DocumentPage]:
    settings = Settings.from_env()
    pipeline = create_ensemble_pipeline(
        settings.tesseract_language, settings.kraken_model_path, script=Script.POLYTONIC
    )
    document = (CORPUS / f"{fixture}.png").read_bytes()
    ((_, page),) = pipeline.run_iteratively(document, CONTEXT)
    if not page.lines:
        raise SystemExit(f"{fixture}: nothing was recognized: {page.failures}")
    # Only the proofreader's suggestions are counted.
    return next(iter(DocumentPageSource().stream(document))), replace(page, suggestions=())


def _setup(value: str) -> tuple[str, str]:
    models = tuple(name.strip() for name in value.split(","))
    if len(models) != 2 or not all(models):
        raise argparse.ArgumentTypeError(f"{value!r} is not two model names, like A,B or A,A")
    return models[0], models[1]


def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Piped on Windows it is cp1252, and the first Greek line would end a paid run.
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("setups", nargs="+", type=_setup, metavar="A,B")
    parser.add_argument("--url", default=DEFAULT_API_URL, help="default: %(default)s")
    parser.add_argument("--fixtures", nargs="+", default=list(FIXTURES))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--reasoning", help='effort of a reasoning model, e.g. "low"')
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds for one answer"
    )
    args = parser.parse_args()
    key = os.environ.get("OMNIOCR_VLM_API_KEY", "")
    if not key and args.url == DEFAULT_API_URL:
        parser.error("OMNIOCR_VLM_API_KEY is not set")

    requests = 2 * len(args.setups) * len(args.fixtures)
    print(
        f"Sending {len(args.fixtures)} page(s) to {args.url}: {requests} requests, "
        "each repeated at most once.",
        file=sys.stderr,
        flush=True,
    )
    pages = []
    for fixture in args.fixtures:
        reference = (CORPUS / f"{fixture}.txt").read_text(encoding="utf-8").splitlines()
        raw, page = _recognize(fixture)
        matches = match_lines(page.lines, reference)
        damaged, planted = plant_errors(page, reference, matches)
        pages.append((fixture, raw, damaged, reference, matches, planted))

    failed = False
    for first, second in args.setups:
        clients = [
            MeteredClient(args.url, key or "EMPTY", model, timeout_s=args.timeout, retry=True)
            for model in (first, second)
        ]
        limits = {"max_tokens": args.max_tokens, "reasoning": args.reasoning}
        proofreader = Proofreader(
            VLMProofreader(clients[0], reading=1, **limits),
            VLMProofreader(clients[1], reading=2, **limits),
        )
        print(f"\n== {first} + {second}")
        total, scored, start = Score(), 0, time.monotonic()
        for fixture, raw, page, reference, matches, planted in pages:
            reviewed = proofreader.review(raw, page, CONTEXT)
            errors = reviewed.proofread.errors if reviewed.proofread else ()
            if errors:
                # A page read once cannot agree, so counting it would flatter the setup.
                failed = True
                print(f"{fixture}: not scored: {'; '.join(errors)}", flush=True)
                continue
            score = score_page(reviewed, reference, matches, planted)
            scored += 1
            total += score
            print(
                f"{fixture}: agreed {score.agreed}, not as the reference {len(score.wrong)}, "
                f"disputed lines {score.disputed_lines}",
                flush=True,
            )
            for change in score.wrong:
                print(
                    f"  line {change.reference_line or '?'}\n    OCR       {change.ocr}\n"
                    f"    offered   {change.offered}\n    reference {change.reference}"
                )
        usage = [answer for client in clients for answer in client.usage]
        tokens_in, tokens_out = (
            sum(int(answer.get(name) or 0) for answer in usage)
            for name in ("prompt_tokens", "completion_tokens")
        )
        print(
            f"pages scored {scored} of {len(pages)}\n"
            f"agreed changes {total.agreed}, not as the reference {len(total.wrong)} "
            "(judge each against the print)\n"
            f"character errors {total.errors_before} -> {total.errors_after}\n"
            f"planted errors {total.planted}: restored by both {total.planted_agreed}, "
            f"by at least one {total.planted_offered}\n"
            f"disputed lines {total.disputed_lines}\n"
            f"tokens in {tokens_in}, out {tokens_out}; "
            f"{(time.monotonic() - start) / len(pages):.0f} s per page",
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
