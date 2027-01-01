"""Optional VLM engine adapter behind an opt-in toggle.

Per ARCHITECTURE.md §4 and BUILD_PLAN §4.8: the VLM is always opt-in and never
the unaudited sole source.

The adapter defaults to `OpenRouter <https://openrouter.ai>`_ as the
API provider. Set ``api_key`` to your OpenRouter API key and optionally
configure ``site_url``/``site_name`` for OpenRouter ranking attribution.

To use a different OpenAI-compatible provider, pass its base URL as
``api_url`` (e.g. ``https://api.openai.com/v1``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from omniocr.domain.errors import EngineError
from omniocr.domain.models import (
    BBox,
    Confidence,
    EngineRun,
    ModelRef,
    OCRBlock,
    TenantContext,
)
from omniocr.domain.result import Err, Ok, Result
from omniocr.infrastructure.chat_client import ChatClient
from omniocr.ports.interfaces import IOCREngine, RawPage

# Single source of truth for the defaults. Composition roots must reference
# these rather than restate them: desktop.py previously hardcoded its own
# ``https://api.openai.com/v1`` fallback while still passing an OpenRouter
# model id, so an unconfigured caller sent ``google/...`` to OpenAI.
DEFAULT_API_URL = "https://openrouter.ai/api/v1"
# The most accurate of five measured page readers: see docs/MODEL_CHOICE.md.
DEFAULT_MODEL = "anthropic/claude-sonnet-5.6"
# Longest-edge cap for the image sent to the VLM. Ingest renders at
# ``ingest.RENDER_DPI`` for box-grounded engines; the VLM bills per tile and
# does not need that resolution. See docs/VLM_COST_OPTIMIZATION.md.
DEFAULT_MAX_EDGE_PX = 1400


class VLMEngine(IOCREngine):
    """Optional cloud-API vision-language model adapter.

    Endpoint and model default to ``DEFAULT_API_URL`` / ``DEFAULT_MODEL``
    (OpenRouter). The values live in those module constants and are
    deliberately not restated here.

    Requires an explicit ``api_key`` at construction time.
    The caller must check ``Settings.enable_vlm`` before wiring this adapter.

    Its text is not checked here. Composition wires it as a page reader, and
    ``application/arbitration.py`` compares each line with what the box-grounded
    engines read before a reviewer is offered it.

    For OpenRouter thinking/reasoning models (e.g., DeepSeek R1), append
    ``:thinking`` to the model name:
    ``VLMEngine(api_key=..., model="deepseek/deepseek-r1:thinking")``.
    """

    name = "vlm"
    # Class-level so a subclass serving a different model can change them
    # without restating the request: a local model can take minutes per page.
    # A dense polytonic page is about 2,500 tokens before its boxes, and a
    # model's reasoning counts toward the limit too. Only used tokens are billed.
    max_tokens = 8192
    timeout_s = 120
    # Repeat only for a slow, busy or broken server. An answer that cannot be used
    # would most likely come back the same at temperature 0, and is paid for.
    retry = True

    def __init__(
        self,
        api_key: str,
        api_url: str = DEFAULT_API_URL,
        model: str = DEFAULT_MODEL,
        site_url: str = "",
        site_name: str = "OmniOCR",
        prompt: str = (
            "Extract all visible text from this image in its original language. "
            "Return each line of text with its approximate bounding box "
            "in the format: x1,y1,x2,y2|text (one per line)."
        ),
        max_edge_px: int = DEFAULT_MAX_EDGE_PX,
    ) -> None:
        if max_edge_px < 1:
            raise ValueError("max_edge_px must be positive")
        self._client = ChatClient(
            api_url=api_url,
            api_key=api_key,
            model=model,
            timeout_s=self.timeout_s,
            site_url=site_url,
            site_name=site_name,
            retry=self.retry,
        )
        self._model = model
        self._prompt = prompt
        self._max_edge_px = max_edge_px

    def __repr__(self) -> str:
        return f"VLMEngine(model={self._model!r}, api_url={self._client.api_url!r})"

    def extract(
        self, page: RawPage, context: TenantContext
    ) -> Result[Sequence[OCRBlock], EngineError]:
        try:
            payload_bytes, scale = self._downscale(page.content)
            response = self._call_api(payload_bytes)
            blocks = self._parse_response(response, page.width, page.height, scale=scale)
            return Ok(tuple(blocks))
        except Exception as exc:
            return Err(EngineError(f"VLM extraction failed: {exc}"))

    def _downscale(self, image_bytes: bytes) -> tuple[bytes, float]:
        """Shrink the page so the longest edge is at most ``max_edge_px``.

        Returns ``(image_bytes, scale)``. **The scale must be applied back to
        the model's returned coordinates**: the VLM reports boxes in the pixel
        space of the image it was handed, so a shrunken image yields shrunken
        boxes that would not land on the full-resolution page.

        Ingest renders at 300 DPI because Tesseract and Kraken need it for
        box-grounded recognition. The VLM inherited that resolution by accident
        — it consumes the same RawPage — and pays for it: vision models bill
        per tile, so at 300 DPI an A5 page is ~12 tiles (~3,100 tokens) and A4
        ~20 (~5,160). Tile count is a ceiling on *both* axes, so halving the
        dimensions roughly quarters the cost.

        Downscaling is safe here in a way it would not be in a system that
        trusted the VLM: a line of its text is offered only when it is close to
        what a box-grounded engine read, so an illegible image yields readings
        that are rejected. The failure mode is wasted spend, not corrupted text
        — which also makes the share of ``vlm_divergent`` flags the signal to
        tune this against.

        Returns the original bytes unchanged if the image is already small
        enough, or if Pillow is unavailable (the VLM extra does not depend on
        it, and paying full price beats failing the page).
        """
        try:
            import io

            from PIL import Image

            image = Image.open(io.BytesIO(image_bytes))
            longest = max(image.width, image.height)
            if longest <= self._max_edge_px:
                return image_bytes, 1.0
            scale = self._max_edge_px / longest
            resized = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG")
            return buffer.getvalue(), scale
        except Exception:
            return image_bytes, 1.0

    def _call_api(self, image_bytes: bytes) -> Any:
        """Send the image to the VLM API and return the parsed response.

        Expects bytes already sized by ``_downscale`` — the caller owns that so
        it can keep the scale factor needed to map coordinates back.
        """
        model = self._model.lower()
        reasoning = "minimal" if "gemini" in model else "low" if "claude" in model else None
        return self._client.complete(
            self._prompt, [image_bytes], max_tokens=self.max_tokens, reasoning=reasoning
        )

    def _engine_run(self) -> EngineRun:
        return EngineRun(
            engine=self.name,
            model_ref=ModelRef(
                engine=self.name,
                model_name=self._model,
                model_hash="",
                params=(),
            ),
            model_hash="",
            params=(),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _parse_response(
        self, data: Any, page_width: int, page_height: int, scale: float = 1.0
    ) -> list[OCRBlock]:
        """Parse the API response into OCRBlocks.

        ``scale`` is the factor ``_downscale`` applied to the image before it
        was sent. Coordinates come back in the sent image's pixel space, so
        they are divided by it to land back in full-page space.

        Raises ``ValueError`` (which ``extract`` turns into an ``Err``) when the
        answer was cut off at ``max_tokens``: the page would look fully read.
        """
        run = self._engine_run()
        blocks: list[OCRBlock] = []

        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return blocks
        if choice.get("finish_reason") == "length":
            raise ValueError(f"the answer was cut off at {self.max_tokens} tokens")

        for index, line in enumerate(text.strip().split("\n")):
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|", 1)
            coords = parts[0].strip()
            content = parts[1].strip()
            coord_parts = coords.split(",")
            if len(coord_parts) != 4:
                continue
            try:
                x, y, x2, y2 = (
                    int(coord_parts[0]),
                    int(coord_parts[1]),
                    int(coord_parts[2]),
                    int(coord_parts[3]),
                )
            except (ValueError, TypeError):
                continue
            if scale != 1.0:
                x, y, x2, y2 = (
                    round(x / scale),
                    round(y / scale),
                    round(x2 / scale),
                    round(y2 / scale),
                )
            # Only the text is used, so a box a little off the page must not lose it.
            x, y = max(0, x), max(0, y)
            bbox = BBox(x=x, y=y, w=max(1, x2 - x), h=max(1, y2 - y))
            blocks.append(
                OCRBlock(
                    id=f"vlm-{index}",
                    text=content,
                    confidence=Confidence(0.0),
                    bbox=bbox,
                    provenance=run,
                )
            )

        if not blocks and text.strip():
            # Text with no `x1,y1,x2,y2|text` line is a chat-style reply, not a
            # transcription. extract() turns this into an Err.
            raise ValueError("VLM output has no 'x1,y1,x2,y2|text' lines")

        return blocks


__all__ = ["VLMEngine"]
