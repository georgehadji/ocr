"""One request to an OpenAI-compatible ``/chat/completions`` endpoint.

Shared by the adapters that show page images to a vision model. It knows nothing
about pages or text: it sends a prompt with images and returns the decoded
answer. Failures are the exceptions of ``urllib``, for the adapter to translate.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_RETRY_WAIT_S = 30


@dataclass(frozen=True, slots=True)
class ChatClient:
    """Where to send a request, with which key, and to which model."""

    api_url: str
    api_key: str = field(repr=False)
    model: str
    timeout_s: float = 120
    # Attribution headers that OpenRouter uses for its rankings.
    site_url: str = ""
    site_name: str = ""
    # Repeat a request once when the server is slow, busy or broken. Leave it
    # off where a wrapper such as ``RetryingEngine`` already repeats the call.
    retry: bool = False

    def __post_init__(self) -> None:
        # api_url is operator/env-configured, not per-request input — but a
        # misconfigured value (file://, custom scheme) must fail at
        # construction, not silently open something other than an HTTP API.
        if not self.api_url.startswith(("http://", "https://")):
            raise ValueError(f"api_url must be http(s), got: {self.api_url!r}")
        # http.client quotes a header it refuses in its error, so a key read
        # with its line break would end up in logs and reports.
        key = self.api_key.strip()
        if not (key.isascii() and key.isprintable()):
            raise ValueError("api_key holds a character that cannot be sent")
        object.__setattr__(self, "api_key", key)
        object.__setattr__(self, "api_url", self.api_url.rstrip("/"))

    def complete(
        self,
        prompt: str,
        images: Sequence[bytes],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        reasoning: str | None = None,
    ) -> Any:
        """POST ``prompt`` with PNG ``images`` and return the decoded JSON response.

        ``reasoning`` is the effort of a reasoning model ("minimal", "low", …);
        None leaves the provider's own default.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        # No `detail` hint: it is an OpenAI convention that
                        # OpenRouter does not document for other providers, so
                        # on the default Gemini model it is either ignored (and
                        # misleading) or honoured as ~85 tokens (a thumbnail
                        # that cannot resolve polytonic diacritics). The caller
                        # controls the resolution by resizing the image.
                        *(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(image).decode("ascii")
                                },
                            }
                            for image in images
                        ),
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
        }
        if reasoning is not None:
            payload["reasoning"] = {"effort": reasoning}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url
        if self.site_name:
            headers["X-Title"] = self.site_name

        request = urllib.request.Request(
            f"{self.api_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            return self._send(request)
        except OSError as exc:
            if not self.retry or not _is_transient(exc):
                raise
            time.sleep(_retry_wait(exc))
        return self._send(request)

    def _send(self, request: urllib.request.Request) -> Any:
        with urllib.request.urlopen(  # nosec B310 - scheme validated in __post_init__
            request, timeout=self.timeout_s
        ) as response:
            return json.loads(response.read().decode("utf-8"))


def _is_transient(exc: OSError) -> bool:
    """True for a timeout, a 429 and a 5xx: the same request may succeed now."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    # urllib wraps a timeout while connecting, not one while reading.
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, TimeoutError)


def _retry_wait(exc: OSError) -> int:
    """Seconds the server asks to wait, within reason; one when it does not say."""
    headers = exc.headers if isinstance(exc, urllib.error.HTTPError) else None
    asked = str(headers.get("Retry-After", "")) if headers is not None else ""
    return min(MAX_RETRY_WAIT_S, int(asked)) if asked.isdecimal() else 1


__all__ = ["MAX_RETRY_WAIT_S", "ChatClient"]
