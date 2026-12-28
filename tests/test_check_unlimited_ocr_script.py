"""The page reader measurement: a variant that is not sent would be scored as if it were."""

from __future__ import annotations

import argparse
import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image

from omniocr.infrastructure.chat_client import ChatClient

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_unlimited_ocr.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_unlimited_ocr", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_unlimited_ocr"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def test_every_variant_reaches_the_model_and_is_saved(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Image.new("RGB", (200, 300), "white").save(tmp_path / "page.png")
    (tmp_path / "page.txt").write_text("ἐν ἀρχῇ", encoding="utf-8")
    sent: list[tuple[int, str]] = []

    def complete(self: ChatClient, prompt: str, images: list[bytes], **_: Any) -> dict[str, Any]:
        sent.append((max(Image.open(io.BytesIO(images[0])).size), prompt))
        content = "0,0,9,9|ἐν ἀρχῇ"
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    monkeypatch.setattr(ChatClient, "complete", complete)
    monkeypatch.setattr(script, "CORPUS", tmp_path)
    monkeypatch.setenv("OMNIOCR_VLM_API_KEY", "test-value")
    saved = tmp_path / "saved"
    variants = ["100:default", "150:faithful", "150:faithful"]
    argv = ["x", "http://h/v1", "page", "--models", "a/b", "--save", str(saved), "--variants"]
    monkeypatch.setattr(sys, "argv", argv + variants)
    script.main()

    assert [edge for edge, _ in sent] == [100, 150, 150]
    assert sent[1][1] == script.PROMPTS["faithful"] != sent[0][1]
    assert len(list(saved.iterdir())) == 3  # a repeated variant does not overwrite the first
    assert capsys.readouterr().out.count("cer=0.0000") == 3


@pytest.mark.parametrize("value", ["1400", "1400:other", "0:default", "x:default"])
def test_a_misspelled_variant_is_refused(script: ModuleType, value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        script._variant(value)
