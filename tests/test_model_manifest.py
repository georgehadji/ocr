"""Tests for ModelManifest — hash-pinned artifact registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from omniocr.infrastructure.model_manifest import (
    ManifestEntry,
    ManifestError,
    ModelManifest,
    resolve_kraken_model,
)


def _entry(name: str = "greek-porson", sha256: str = "abc123") -> ManifestEntry:
    return ManifestEntry(
        engine="kraken",
        name=name,
        source="https://example.org/models",
        licence="CC-BY-4.0",
        sha256=sha256,
        description="19c Porson Greek",
        params=("cpu",),
    )


def test_missing_manifest_file_loads_as_empty(tmp_path: Path) -> None:
    manifest = ModelManifest(tmp_path / "no_such_manifest.json")

    assert manifest.all() == ()
    assert manifest.get("anything") is None


@pytest.mark.parametrize(
    "content",
    [
        b'{"models": [{"engine": "kraken", "na',  # cut off
        b"",
        b"\xff\xfe\x00",  # not UTF-8
        b"[]",
        b"{}",
        b'{"models": [7]}',
        b'{"models": [{"engine": "kraken", "name": "no hash"}]}',
    ],
)
def test_a_manifest_that_cannot_be_read_is_an_error_and_not_an_empty_one(
    tmp_path: Path, content: bytes
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(content)

    with pytest.raises(ManifestError, match="manifest.json"):
        ModelManifest(manifest_path)


def test_a_failed_save_keeps_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = ModelManifest(tmp_path / "manifest.json")
    manifest.add(_entry("first"))

    def full(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("omniocr.infrastructure.atomic_write.os.replace", full)
    with pytest.raises(OSError, match="disk full"):
        manifest.add(_entry("second"))

    assert [e.name for e in ModelManifest(tmp_path / "manifest.json").all()] == ["first"]


def test_add_persists_and_reloads_from_disk(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest = ModelManifest(manifest_path)

    manifest.add(_entry())

    assert manifest_path.is_file()
    reloaded = ModelManifest(manifest_path)
    entry = reloaded.get("greek-porson")
    assert entry is not None
    assert entry.engine == "kraken"
    assert entry.sha256 == "abc123"
    assert entry.params == ("cpu",)


def test_add_overwrites_an_existing_entry_by_name(tmp_path: Path) -> None:
    manifest = ModelManifest(tmp_path / "manifest.json")
    manifest.add(_entry(sha256="old-hash"))

    manifest.add(_entry(sha256="new-hash"))

    assert manifest.get("greek-porson").sha256 == "new-hash"
    assert len(manifest.all()) == 1


def test_verify_returns_false_for_unknown_name(tmp_path: Path) -> None:
    manifest = ModelManifest(tmp_path / "manifest.json")

    assert manifest.verify("unknown", tmp_path / "some.mlmodel") is False


def test_verify_returns_false_when_artifact_missing(tmp_path: Path) -> None:
    manifest = ModelManifest(tmp_path / "manifest.json")
    manifest.add(_entry())

    assert manifest.verify("greek-porson", tmp_path / "does_not_exist.mlmodel") is False


def test_verify_returns_true_when_hash_matches(tmp_path: Path) -> None:
    model_path = tmp_path / "model.mlmodel"
    model_bytes = b"fake model weights"
    model_path.write_bytes(model_bytes)
    real_hash = hashlib.sha256(model_bytes).hexdigest()

    manifest = ModelManifest(tmp_path / "manifest.json")
    manifest.add(_entry(sha256=real_hash))

    assert manifest.verify("greek-porson", model_path) is True


def test_verify_returns_false_when_hash_mismatches(tmp_path: Path) -> None:
    model_path = tmp_path / "model.mlmodel"
    model_path.write_bytes(b"tampered bytes")

    manifest = ModelManifest(tmp_path / "manifest.json")
    manifest.add(_entry(sha256="not-the-real-hash"))

    assert manifest.verify("greek-porson", model_path) is False


class TestDefaultSelection:
    """Model choice was decided by `sorted(glob(...))[0]` — a filename.

    Measured on page 31 of the target document, the three bundled Kraken
    models score 0.038, 0.147 and 0.264 CER; the alphabetically first one is
    the 0.264. See docs/ENGINE_ACCURACY.md.
    """

    @staticmethod
    def _manifest(tmp_path: Path, entries: list[dict[str, object]]) -> ModelManifest:
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps({"models": entries}), encoding="utf-8")
        return ModelManifest(path)

    @staticmethod
    def _entry(name: str, **extra: object) -> dict[str, object]:
        base: dict[str, object] = {
            "engine": "kraken",
            "name": name,
            "source": "s",
            "licence": "CC-BY-4.0",
            "sha256": "deadbeef",
        }
        base.update(extra)
        return base

    def test_returns_the_entry_flagged_default(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path,
            [
                self._entry("a-alphabetically-first.mlmodel"),
                self._entry("z-best.mlmodel", default=True),
            ],
        )

        chosen = manifest.default_for("kraken")

        assert chosen is not None
        assert chosen.name == "z-best.mlmodel", "the flag wins, not the filename"

    def test_returns_none_when_no_default_is_declared(self, tmp_path: Path) -> None:
        """Callers must be able to fall back rather than fail."""
        manifest = self._manifest(tmp_path, [self._entry("only.mlmodel")])

        assert manifest.default_for("kraken") is None

    def test_does_not_return_another_engines_default(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path, [self._entry("t.traineddata", engine="tesseract", default=True)]
        )

        assert manifest.default_for("kraken") is None

    def test_default_survives_a_save_reload_round_trip(self, tmp_path: Path) -> None:
        """`add()` rewrites the whole file; the flag must not be dropped."""
        manifest = self._manifest(tmp_path, [self._entry("best.mlmodel", default=True)])

        manifest.add(
            ManifestEntry(
                engine="kraken", name="other.mlmodel", source="s", licence="l", sha256="h"
            )
        )
        reloaded = ModelManifest(tmp_path / "manifest.json")

        assert reloaded.default_for("kraken") is not None
        assert reloaded.default_for("kraken").name == "best.mlmodel"


def test_shipped_manifest_declares_exactly_one_kraken_default() -> None:
    """The real manifest, not a fixture: ambiguity here silently picks a model."""
    manifest = ModelManifest("models/manifest.json")
    defaults = [e for e in manifest.all() if e.engine == "kraken" and e.default]

    assert len(defaults) == 1, f"expected one default, found {[e.name for e in defaults]}"
    assert defaults[0].name == "greek-polytonic_multibook.mlmodel"


def _models_dir(tmp_path: Path, names: list[str], default: str | None) -> Path:
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    manifest = ModelManifest(tmp_path / "manifest.json")
    for name in names:
        manifest.add(
            ManifestEntry(
                engine="kraken",
                name=name,
                source="s",
                licence="l",
                sha256="h",
                default=name == default,
            )
        )
    return tmp_path


def test_resolve_kraken_model_returns_an_explicit_path_untouched(tmp_path: Path) -> None:
    assert resolve_kraken_model("mine.mlmodel", tmp_path) == "mine.mlmodel"


def test_resolve_kraken_model_prefers_the_manifest_default_over_filename_order(
    tmp_path: Path,
) -> None:
    models = _models_dir(tmp_path, ["a-first.mlmodel", "z-best.mlmodel"], default="z-best.mlmodel")

    assert resolve_kraken_model(None, models) == str(models / "z-best.mlmodel")


def test_resolve_kraken_model_uses_the_only_model_when_the_default_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = _models_dir(tmp_path, ["a-first.mlmodel", "z-best.mlmodel"], default="z-best.mlmodel")
    (models / "z-best.mlmodel").unlink()

    assert resolve_kraken_model(None, models) == str(models / "a-first.mlmodel")
    assert "z-best.mlmodel is missing" in capsys.readouterr().err


@pytest.mark.parametrize("default", [None, "gone.mlmodel"])
def test_resolve_kraken_model_does_not_choose_among_several_models(
    tmp_path: Path, default: str | None
) -> None:
    names = ["a.mlmodel", "b.mlmodel", *([default] if default else [])]
    models = _models_dir(tmp_path, names, default=default)
    if default:
        (models / default).unlink()

    with pytest.raises(ManifestError, match="a.mlmodel, b.mlmodel"):
        resolve_kraken_model(None, models)


def test_resolve_kraken_model_says_that_it_uses_the_only_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "only.mlmodel").write_bytes(b"x")

    assert resolve_kraken_model(None, tmp_path) == str(tmp_path / "only.mlmodel")
    assert "using the only model there, only.mlmodel" in capsys.readouterr().err


def test_resolve_kraken_model_stops_at_a_damaged_manifest(tmp_path: Path) -> None:
    models = _models_dir(tmp_path, ["a.mlmodel", "b.mlmodel"], default="b.mlmodel")
    (models / "manifest.json").write_text("{", encoding="utf-8")

    with pytest.raises(ManifestError, match="cannot read"):
        resolve_kraken_model(None, models)


def test_resolve_kraken_model_without_any_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no Kraken model"):
        resolve_kraken_model(None, tmp_path)
