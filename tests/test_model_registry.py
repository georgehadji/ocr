"""FileModelRegistry: promoted weights survive the process and recognition reads them back."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from omniocr.domain.models import ModelRef, Script
from omniocr.domain.training import EvaluationReport, PromotedModel
from omniocr.infrastructure.mlflow_registry import MlflowModelRegistry
from omniocr.infrastructure.model_manifest import (
    ManifestEntry,
    ModelManifest,
    kraken_promotions,
    resolve_kraken_model,
)
from omniocr.infrastructure.model_registry import FileModelRegistry
from omniocr.infrastructure.models import sha256_file


def _promoted(
    tmp_path: Path, payload: bytes, script: Script = Script.POLYTONIC, name: str = "cand"
) -> PromotedModel:
    weights = tmp_path / f"{name}.mlmodel"
    weights.write_bytes(payload)
    digest = sha256_file(weights)
    return PromotedModel(
        model_ref=ModelRef(engine="kraken", model_name=str(weights), model_hash=digest),
        report=EvaluationReport(
            model_hash=digest,
            per_script_cer={script: 0.03},
            per_script_wer={script: 0.12},
            sample_count=4,
            evaluated_on="test",
        ),
        improvement_pct=23.5,
        checkpoint=weights,
    )


def test_a_registered_model_is_found_again_by_a_new_registry(tmp_path: Path) -> None:
    store = tmp_path / "promoted"
    model = _promoted(tmp_path, b"weights-1")

    assert FileModelRegistry(store).register(model).is_ok()
    found = FileModelRegistry(store).promoted_for_script(Script.POLYTONIC)

    assert found is not None
    assert found.model_ref.model_hash == model.model_ref.model_hash
    assert found.checkpoint.parent == store
    assert found.checkpoint.read_bytes() == b"weights-1"
    assert found.improvement_pct == 23.5
    assert found.report.per_script_cer == {Script.POLYTONIC: 0.03}
    assert found.report.sample_count == 4


def test_the_newest_promotion_for_a_script_wins(tmp_path: Path) -> None:
    registry = FileModelRegistry(tmp_path / "promoted")
    registry.register(_promoted(tmp_path, b"old", name="old"))
    newer = _promoted(tmp_path, b"new", name="new")
    registry.register(newer)

    found = registry.promoted_for_script(Script.POLYTONIC)

    assert found is not None and found.model_ref.model_hash == newer.model_ref.model_hash


def test_a_script_without_a_promotion_gets_none(tmp_path: Path) -> None:
    registry = FileModelRegistry(tmp_path / "promoted")
    registry.register(_promoted(tmp_path, b"w"))

    assert registry.promoted_for_script(Script.MODERN) is None
    assert FileModelRegistry(tmp_path / "empty").promoted_for_script(Script.POLYTONIC) is None


def test_weights_that_changed_after_promotion_are_not_trusted(tmp_path: Path) -> None:
    store = tmp_path / "promoted"
    registry = FileModelRegistry(store)
    registry.register(_promoted(tmp_path, b"genuine"))
    next(store.glob("*.mlmodel")).write_bytes(b"swapped")

    assert registry.promoted_for_script(Script.POLYTONIC) is None


def test_registering_weights_that_do_not_match_their_hash_is_refused(tmp_path: Path) -> None:
    model = _promoted(tmp_path, b"weights")
    model.checkpoint.write_bytes(b"changed after hashing")

    result = FileModelRegistry(tmp_path / "promoted").register(model)

    assert result.is_err()


def test_recognition_uses_the_promoted_model_for_its_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "default.mlmodel").write_bytes(b"default")
    FileModelRegistry(models / "promoted").register(_promoted(tmp_path, b"tuned"))

    chosen = resolve_kraken_model(None, models, Script.POLYTONIC)

    assert Path(chosen).parent == models / "promoted"
    assert Path(chosen).read_bytes() == b"tuned"
    assert "using promoted model" in capsys.readouterr().err


def test_an_explicit_model_beats_a_promoted_one(tmp_path: Path) -> None:
    models = tmp_path / "models"
    FileModelRegistry(models / "promoted").register(_promoted(tmp_path, b"tuned"))

    assert resolve_kraken_model("mine.mlmodel", models, Script.POLYTONIC) == "mine.mlmodel"


def test_other_scripts_and_script_less_calls_keep_the_manifest_default(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "default.mlmodel").write_bytes(b"default")
    FileModelRegistry(models / "promoted").register(_promoted(tmp_path, b"tuned"))

    assert resolve_kraken_model(None, models, Script.MODERN) == str(models / "default.mlmodel")
    assert resolve_kraken_model(None, models) == str(models / "default.mlmodel")


def test_mlflow_registry_records_into_and_reads_from_its_inner_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("omniocr.infrastructure.mlflow_registry._HAS_MLFLOW", False)
    inner = FileModelRegistry(tmp_path / "promoted")
    registry = MlflowModelRegistry(inner=inner)

    assert registry.register(_promoted(tmp_path, b"w")).is_ok()

    assert inner.promoted_for_script(Script.POLYTONIC) is not None
    assert registry.promoted_for_script(Script.POLYTONIC) is not None


def test_an_mlflow_failure_does_not_undo_a_promotion_already_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    inner = FileModelRegistry(tmp_path / "promoted")
    registry = MlflowModelRegistry(inner=inner)

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("tracking server unreachable")

    monkeypatch.setattr(mlflow, "set_experiment", _boom)

    assert registry.register(_promoted(tmp_path, b"w")).is_ok()
    assert inner.promoted_for_script(Script.POLYTONIC) is not None


def test_mlflow_registry_logs_a_run_to_a_sqlite_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")
    # A sqlite store keeps artifacts under ./mlruns of the working directory.
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    registry = MlflowModelRegistry(
        tracking_uri=uri, experiment_name="check", inner=FileModelRegistry(tmp_path / "p")
    )

    assert registry.register(_promoted(tmp_path, b"w")).is_ok()

    runs = mlflow.search_runs(experiment_names=["check"])
    assert len(runs) == 1
    assert runs["metrics.improvement_pct"].iloc[0] == 23.5


# --- a damaged record, and a promotion over another model ------------------


def _models(tmp_path: Path, default: bytes = b"default") -> Path:
    """A models directory whose manifest names a default; returns the directory."""
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "default.mlmodel").write_bytes(default)
    digest = sha256_file(models / "default.mlmodel")
    ModelManifest(models / "manifest.json").add(
        ManifestEntry("kraken", "default.mlmodel", "s", "l", digest, default=True)
    )
    return models


def _promote(tmp_path: Path, name: str, parent: str) -> str:
    """Record a promotion over the model with hash ``parent``; returns its own hash."""
    model = replace(_promoted(tmp_path, name.encode(), name=name), parent_hash=parent)
    assert FileModelRegistry(tmp_path / "models" / "promoted").register(model).is_ok()
    return model.model_ref.model_hash


def _chosen(models: Path) -> bytes:
    return Path(resolve_kraken_model(None, models, Script.POLYTONIC)).read_bytes()


def _edit_index(models: Path, edit) -> None:
    index = models / "promoted" / "promoted.json"
    records = json.loads(index.read_text(encoding="utf-8"))
    edit(records)
    index.write_text(json.dumps(records), encoding="utf-8")


def test_the_parent_survives_the_registry(tmp_path: Path) -> None:
    default = sha256_file(_models(tmp_path) / "default.mlmodel")
    _promote(tmp_path, "tuned", default)

    found = kraken_promotions(tmp_path / "models").promoted_for_script(Script.POLYTONIC)

    assert found is not None and found.parent_hash == default


def test_a_chain_of_two_promotions_over_the_default_counts(tmp_path: Path) -> None:
    models = _models(tmp_path)
    first = _promote(tmp_path, "first", sha256_file(models / "default.mlmodel"))
    _promote(tmp_path, "second", first)

    assert _chosen(models) == b"second"
    assert kraken_promotions(models).findings() == ([], [])


def test_a_chain_does_not_count_after_the_default_changed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    models = _models(tmp_path)
    first = _promote(tmp_path, "first", sha256_file(models / "default.mlmodel"))
    _promote(tmp_path, "second", first)
    _models(tmp_path, default=b"a better default")

    assert _chosen(models) == b"a better default"
    assert "was not measured against the current default" in caplog.text
    assert len(kraken_promotions(models).findings()[1]) == 2


def test_an_older_promotion_over_the_default_beats_a_newer_one_over_another_model(
    tmp_path: Path,
) -> None:
    models = _models(tmp_path)
    _promote(tmp_path, "good", sha256_file(models / "default.mlmodel"))
    _promote(tmp_path, "stray", "f" * 64)

    assert _chosen(models) == b"good"


def test_parents_that_lead_in_a_circle_do_not_count(tmp_path: Path) -> None:
    models = _models(tmp_path)
    first = _promote(tmp_path, "first", "f" * 64)
    second = _promote(tmp_path, "second", first)
    _edit_index(models, lambda records: records[0].update(parent_hash=second))

    assert _chosen(models) == b"default"


def test_a_record_from_before_parents_were_stored_is_still_used(tmp_path: Path) -> None:
    models = _models(tmp_path)
    _promote(tmp_path, "old", "")
    _edit_index(models, lambda records: records[0].pop("parent_hash"))

    assert _chosen(models) == b"old"
    problems, notes = kraken_promotions(models).findings()
    assert problems == []
    assert len(notes) == 1 and "its parent is unknown" in notes[0]


@pytest.mark.parametrize(
    "damage",
    [
        {"per_script_cer": {"polytonic": "much"}},
        {"per_script_cer": {"klingon": 0.1, "polytonic": 0.1}},
        {"per_script_cer": None},
        {"sample_count": None},
        {"sample_count": float("inf")},
        {"file": "../default.mlmodel"},
        {"parent_hash": None},
    ],
)
def test_a_damaged_record_is_skipped_and_reported_and_the_others_are_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: dict[str, object]
) -> None:
    models = _models(tmp_path)
    default = sha256_file(models / "default.mlmodel")
    _promote(tmp_path, "good", default)
    _promote(tmp_path, "bad", default)
    _edit_index(models, lambda records: records[1].update(damage))

    assert _chosen(models) == b"good"
    assert "ignoring record 2" in caplog.text
    problems, _ = kraken_promotions(models).findings()
    assert len(problems) == 1 and "ignoring record 2" in problems[0]


def test_an_entry_that_is_no_record_does_not_hide_the_others(tmp_path: Path) -> None:
    models = _models(tmp_path)
    _promote(tmp_path, "good", sha256_file(models / "default.mlmodel"))
    _edit_index(models, lambda records: records.append(7))

    assert _chosen(models) == b"good"
