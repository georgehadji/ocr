"""The container files pass on the documented settings, with the defaults of the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from omniocr.infrastructure.config import Settings

_EDITIONS = Path(__file__).resolve().parent.parent / "editions"


@pytest.mark.parametrize("edition", ["server", "cloud"])
def test_compose_passes_settings_on_with_the_code_defaults(edition: str) -> None:
    text = (_EDITIONS / edition / "docker-compose.yml").read_text(encoding="utf-8")
    # `NAME: ${NAME:-default}`: the shell's value, or the default when unset or empty.
    passed = dict(re.findall(r"^  (OMNIOCR_\w+): \$\{\1:-(.*)\}$", text, re.MULTILINE))

    assert {
        "OMNIOCR_ALLOWED_HOSTS",
        "OMNIOCR_CORS_ORIGINS",
        "OMNIOCR_DROP_RUNNING_HEADS",
        "OMNIOCR_JOB_TIMEOUT_S",
        "OMNIOCR_MAX_UPLOAD_BYTES",
        "OMNIOCR_RESULT_TTL_S",
        "OMNIOCR_UPLOAD_TTL_S",
    } <= passed.keys()
    assert Settings.from_env(passed) == Settings.from_env({})
