"""The layering gate sees every form of import and refuses what is not listed."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_layering.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_layering", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _problems(root: Path, file: str, source: str) -> list[str]:
    (root / "packages/omniocr/src/omniocr").mkdir(parents=True)
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    problems: list[str] = _load_script().find_problems(root)
    return problems


_APPLICATION = "packages/omniocr/src/omniocr/application/structure/new.py"


@pytest.mark.parametrize(
    "source",
    [
        "from omniocr.infrastructure.unlimited_ocr import UnlimitedOCREngine",
        "from omniocr.infrastructure import unlimited_ocr",
        "from omniocr import infrastructure",
        "import omniocr.infrastructure.unlimited_ocr",
        "from ...infrastructure import unlimited_ocr",
        "from ... import infrastructure",
        "def f():\n    import omniocr.infrastructure.unlimited_ocr as engine",
    ],
)
def test_application_may_not_import_infrastructure(tmp_path: Path, source: str) -> None:
    assert len(_problems(tmp_path, _APPLICATION, source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        "from omniocr.domain.models import BBox",
        "from .geometry import x",
        "from ..metrics import x",
        "import json",
        "# from omniocr.infrastructure import unlimited_ocr",
    ],
)
def test_application_may_import_inward(tmp_path: Path, source: str) -> None:
    assert _problems(tmp_path, _APPLICATION, source) == []


@pytest.mark.parametrize(
    "source",
    [
        "from omniocr.infrastructure.unlimited_ocr import UnlimitedOCREngine",
        "from omniocr.infrastructure import kraken",
        "import omniocr.infrastructure.tesseract",
        "from omniocr.application.router import ScriptRouter",
        "from omniocr.infrastructure.reviewer import x",
    ],
)
def test_editions_may_not_wire_adapters(tmp_path: Path, source: str) -> None:
    assert len(_problems(tmp_path, "editions/desktop/new.py", source)) == 1


def test_editions_may_use_composition_and_listed_modules(tmp_path: Path) -> None:
    source = (
        "from omniocr.composition import create_ensemble_pipeline\n"
        "from omniocr.infrastructure.config import Settings\n"
    )
    assert _problems(tmp_path, "editions/desktop/new.py", source) == []


def test_a_new_layer_must_be_listed(tmp_path: Path) -> None:
    problems = _problems(tmp_path, "packages/omniocr/src/omniocr/plugins/new.py", "import json")
    assert len(problems) == 1


def test_the_repository_passes() -> None:
    assert _load_script().main() == 0
