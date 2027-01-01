"""File-backed registry of promoted models — what recognition reads.

Training promotes a candidate only after it beat its parent on the held-out
split. Without a durable record that promotion changed nothing: the in-memory
registry died with the process and MLflow was optional and write-only. This
registry copies the promoted weights into one directory, beside a
``promoted.json`` that says what each one was measured to do::

    models/promoted/
    ├── promoted.json
    └── 1291a7208643013a.mlmodel      # first 16 hex digits of its SHA-256

The newest promotion for a script wins. ``promoted_for_script`` re-hashes the
file, so a truncated or swapped weights file is ignored, not trusted.

A promotion says that a model beat its parent, and nothing about any other model.
So it counts only while its parents lead back to the current default.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from omniocr.domain.errors import TrainingError
from omniocr.domain.models import ModelRef, Script
from omniocr.domain.result import Err, Ok, Result
from omniocr.domain.training import EvaluationReport, PromotedModel
from omniocr.infrastructure.atomic_write import write_atomic
from omniocr.infrastructure.models import sha256_file
from omniocr.ports.interfaces import IModelRegistry

_LOG = logging.getLogger("omniocr.model_registry")

INDEX_FILENAME = "promoted.json"


def parse_record(raw: object, directory: Path) -> Result[PromotedModel, TrainingError]:
    """One entry of the index, whose weights lie in ``directory``."""
    try:
        if not isinstance(raw, dict):
            raise TypeError(f"not a record: {raw!r}")
        name, digest, parent = raw["file"], raw["model_hash"], raw.get("parent_hash", "")
        if not all(isinstance(text, str) for text in (name, digest, parent)):
            raise TypeError("file, model_hash and parent_hash must be text")
        if not name or Path(name).name != name:
            raise ValueError(f"file must be a plain file name: {name!r}")
        weights = directory / name
        return Ok(
            PromotedModel(
                model_ref=ModelRef(
                    engine=str(raw["engine"]), model_name=str(weights), model_hash=digest
                ),
                report=EvaluationReport(
                    model_hash=digest,
                    per_script_cer={Script(k): float(v) for k, v in raw["per_script_cer"].items()},
                    per_script_wer={Script(k): float(v) for k, v in raw["per_script_wer"].items()},
                    sample_count=int(raw["sample_count"]),
                    evaluated_on=str(raw["evaluated_on"]),
                ),
                improvement_pct=float(raw["improvement_pct"]),
                checkpoint=weights,
                parent_hash=parent,
            )
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return Err(TrainingError(f"{type(exc).__name__}: {exc}"))


class FileModelRegistry(IModelRegistry):
    """Promoted models kept as plain files under ``directory``.

    ``default_hash`` is the model that recognition would use without a promotion.
    With ``None`` the parents of a promotion are not checked.
    """

    def __init__(self, directory: str | Path, default_hash: str | None = None) -> None:
        self._dir = Path(directory)
        self._default_hash = default_hash
        self._index = self._dir / INDEX_FILENAME

    def register(self, model: PromotedModel) -> Result[None, TrainingError]:
        digest = model.model_ref.model_hash
        # Before anything is written: a damaged index stops the registration with
        # nothing copied and the index exactly as it was.
        loaded = self._load()
        if isinstance(loaded, Err):
            return Err(loaded.error)
        records = loaded.value
        if not all(isinstance(record, dict) for record in records):
            return Err(TrainingError(f"{INDEX_FILENAME} is not a list of records: {self._index}"))
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            weights = self._dir / f"{digest[:16]}.mlmodel"
            if not weights.is_file():
                shutil.copyfile(model.checkpoint, weights)
            if sha256_file(weights) != digest:
                weights.unlink(missing_ok=True)
                return Err(TrainingError(f"promoted weights do not match their hash {digest}"))
            records.append(
                {
                    "engine": model.model_ref.engine,
                    "file": weights.name,
                    "model_hash": digest,
                    "improvement_pct": model.improvement_pct,
                    "sample_count": model.report.sample_count,
                    "evaluated_on": model.report.evaluated_on,
                    "per_script_cer": {s.value: v for s, v in model.report.per_script_cer.items()},
                    "per_script_wer": {s.value: v for s, v in model.report.per_script_wer.items()},
                    "parent_hash": model.parent_hash,
                    "registered_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            # A crash must not leave a torn index.
            write_atomic(
                self._index, json.dumps(records, ensure_ascii=False, indent=2).encode("utf-8")
            )
        except OSError as exc:
            return Err(TrainingError(f"could not record the promoted model: {exc}"))
        return Ok(None)

    def promoted_for_script(self, script: Script) -> PromotedModel | None:
        models, problems = self._read()
        for problem in problems:
            _LOG.warning("%s", problem)
        for model in reversed(models):
            if script not in model.report.per_script_cer:
                continue
            if not self._descends_from_default(model, models):
                _LOG.warning("%s", _other_parent(model))
                continue
            weights = model.checkpoint
            if not weights.is_file() or sha256_file(weights) != model.model_ref.model_hash:
                _LOG.warning("ignoring promoted model %s: missing or altered", weights)
                continue
            return model
        return None

    def findings(self) -> tuple[list[str], list[str]]:
        """What is damaged in the index, and what to know about the promotions in it."""
        models, problems = self._read()
        notes = []
        for model in models:
            if not model.parent_hash:
                notes.append(
                    f"promoted model {model.checkpoint.name} is used, but its parent is unknown: "
                    "it may not have been measured against the current default"
                )
            elif not self._descends_from_default(model, models):
                notes.append(_other_parent(model))
        return problems, notes

    def _descends_from_default(self, model: PromotedModel, models: Sequence[PromotedModel]) -> bool:
        """Whether its parents lead to the default, or to one whose own parent is unknown."""
        if self._default_hash is None:
            return True
        seen: set[str] = set()
        ahead = [model.parent_hash]
        while ahead:
            parent = ahead.pop()
            if parent in ("", self._default_hash):
                return True
            if parent not in seen:
                seen.add(parent)
                ahead += [m.parent_hash for m in models if m.model_ref.model_hash == parent]
        return False

    def promoted_for_typeface(self, typeface: str) -> PromotedModel | None:
        # A promotion is measured per script; no typeface is recorded with it.
        return None

    def _load(self) -> Result[list[Any], TrainingError]:
        """The index's records. A missing index is an empty registry; a damaged one is an error.

        Telling them apart is what keeps ``register`` from rewriting a corrupt
        index as if it were empty, which would erase every earlier promotion.
        """
        try:
            text = self._index.read_text(encoding="utf-8")
        except FileNotFoundError:
            return Ok([])
        except OSError as exc:
            return Err(TrainingError(f"could not read {self._index}: {exc}"))
        try:
            data = json.loads(text)
        except ValueError as exc:
            return Err(TrainingError(f"{INDEX_FILENAME} is not valid JSON ({exc}): {self._index}"))
        if not isinstance(data, list):
            return Err(TrainingError(f"{INDEX_FILENAME} is not a list of records: {self._index}"))
        return Ok(data)

    def _read(self) -> tuple[list[PromotedModel], list[str]]:
        """The usable records, and what is wrong with the rest: recognition must not fail."""
        loaded = self._load()
        if isinstance(loaded, Err):
            return [], [f"ignoring the promoted models: {loaded.error}"]
        models, problems = [], []
        for number, raw in enumerate(loaded.value, start=1):
            parsed = parse_record(raw, self._dir)
            if isinstance(parsed, Err):
                problems.append(f"ignoring record {number} of {self._index}: {parsed.error}")
            else:
                models.append(parsed.value)
        return models, problems


def _other_parent(model: PromotedModel) -> str:
    return (
        f"promoted model {model.checkpoint.name} is not used: it was not measured against "
        "the current default or a model that was"
    )


__all__ = ["FileModelRegistry", "parse_record"]
