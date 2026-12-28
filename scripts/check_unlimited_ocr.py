"""Score a page reader end to end against a live endpoint.

Drives the real adapter (request, downscale, parse) over HTTP for each
polytonic scan fixture and scores the joined block text with the same metrics
as ``tests/test_engine_accuracy.py``. Point it at SGLang or at
``scripts/serve_unlimited_ocr.py``. Run from the repository root:

    python scripts/check_unlimited_ocr.py http://127.0.0.1:30000/v1

With ``--models`` it scores the cloud page reader, ``VLMEngine``, once per model
instead, to choose its default. That sends the fixture pages to the endpoint and
costs money; the key comes from ``OMNIOCR_VLM_API_KEY``:

    python scripts/check_unlimited_ocr.py https://openrouter.ai/api/v1 --models a/b c/d
"""

from __future__ import annotations

import argparse
import os
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from omniocr.application.metrics import character_error_rate, word_error_rate
from omniocr.domain.models import TenantContext
from omniocr.domain.result import Ok
from omniocr.infrastructure.unlimited_ocr import UnlimitedOCREngine
from omniocr.infrastructure.vlm import VLMEngine

CORPUS = Path("tests/corpus")
FIXTURES = ("polytonic-scan-1", "polytonic-scan-2", "polytonic-scan-3")


@dataclass(frozen=True)
class _Page:
    number: int
    content: bytes
    width: int
    height: int


class _MeteredVLM(VLMEngine):
    """Prints what an answer cost and why it ended, also when it cannot be used."""

    def _call_api(self, image_bytes: bytes) -> Any:
        answer = super()._call_api(image_bytes)
        usage = answer.get("usage") or {}
        print(
            f"  tokens={usage.get('prompt_tokens')}/{usage.get('completion_tokens')} "
            f"cost=${usage.get('cost') or 0:.4f} "
            f"finish={answer['choices'][0].get('finish_reason')}",
            flush=True,
        )
        return answer


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def _score(engine: VLMEngine, fixtures: list[str]) -> None:
    context = TenantContext("cli", "cli", "desktop")
    for fixture in fixtures:
        path = CORPUS / f"{fixture}.png"
        with Image.open(path) as image:
            width, height = image.size
        start = time.time()
        result = engine.extract(_Page(1, path.read_bytes(), width, height), context)
        seconds = time.time() - start
        if not isinstance(result, Ok):
            print(f"{fixture} failed: {result}", flush=True)
            continue
        hypothesis = _normalize(" ".join(block.text for block in result.value))
        reference = _normalize((CORPUS / f"{fixture}.txt").read_text(encoding="utf-8"))
        print(
            f"{fixture} {width}x{height} blocks={len(result.value)} "
            f"cer={character_error_rate(reference, hypothesis):.4f} "
            f"wer={word_error_rate(reference, hypothesis):.4f} secs={seconds:.0f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("url", help="OpenAI-compatible base URL, e.g. http://host:30000/v1")
    parser.add_argument("fixtures", nargs="*", default=list(FIXTURES))
    parser.add_argument("--models", nargs="+", help="score VLMEngine with each of these models")
    args = parser.parse_args()

    if args.models:
        key = os.environ.get("OMNIOCR_VLM_API_KEY", "")
        if not key:
            parser.error("--models needs OMNIOCR_VLM_API_KEY")
        for model in args.models:
            print(model, flush=True)
            _score(_MeteredVLM(api_key=key, api_url=args.url, model=model), args.fixtures)
        return
    _score(UnlimitedOCREngine(api_url=args.url), args.fixtures)


if __name__ == "__main__":
    main()
