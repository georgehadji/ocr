"""Ketos trainer — adapter over the Kraken CLI for model fine-tuning.

Uses Kraken's CLI (not its Python API) to keep the heavy training stack
out of the inference process — same reasoning as Calamari's isolation.
Includes timeouts, resource caps, and structured logging.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess  # nosec B404 - argv list, no shell, CLI isolation is the point
import sys
from pathlib import Path
from typing import Mapping

from omniocr.domain.errors import TrainingError
from omniocr.domain.models import ModelRef
from omniocr.domain.result import Err, Ok, Result
from omniocr.domain.training import ModelCandidate
from omniocr.infrastructure.device import select_device
from omniocr.infrastructure.models import sha256_file
from omniocr.ports.interfaces import ITrainer

_LOG = logging.getLogger("omniocr.ketos_trainer")

# Fine-tuning moves a trained model a little; ketos' own default (1e-3) is a
# from-scratch rate. 1e-4 is what improved a held-out page in the leave-one-out
# run recorded in docs/ENGINE_ACCURACY.md.
_DEFAULT_LEARNING_RATE = "0.0001"


class KetosTrainer(ITrainer):
    """Train or fine-tune a Kraken model via subprocess.

    Runs ``ketos train`` (Kraken 7) on line crops with ``.gt.txt`` sidecars. The
    training process runs in a subprocess with configurable timeout and
    resource limits.
    """

    def __init__(
        self,
        timeout_seconds: int = 7200,
        device: str | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        # Resolved per-run in `train()`, not here: probing CUDA imports torch,
        # and the composition root builds this trainer whether or not a
        # training run is ever started.
        self._requested_device = device

    def train(
        self,
        data: Path,
        parent: ModelRef,
        params: Mapping[str, str],
    ) -> Result[ModelCandidate, TrainingError]:
        """Fine-tune a Kraken model on the given training data.

        Args:
            data: What ``TrainingDataExporter`` wrote: its ``train.json``
                (which is what ``export`` returns) or the directory holding it,
                beside an ``images/`` folder of line crops, each next to a
                ``.gt.txt`` file holding its transcription. Only the lines that
                ``train.json`` lists are used.
            parent: The base model reference to fine-tune from.
            params: Training hyperparameters (``epochs``, ``learning_rate``,
                ``batch_size``, ``momentum``, ``run_id``).

        Returns:
            A ``ModelCandidate`` pointing to the fine-tuned artifact, or an
            error.
        """
        # The orchestrator passes on the exporter's return value, the manifest.
        if data.name == "train.json":
            data = data.parent
        train_json = data / "train.json"
        if not train_json.is_file():
            return Err(TrainingError(f"training data not found: {train_json}"))

        # Determine the parent model path
        parent_path = Path(parent.model_name)
        if not parent_path.is_file():
            return Err(TrainingError(f"parent model not found: {parent_path}"))

        # The manifest and not the folder, which may hold lines of an earlier run.
        try:
            records = json.loads(train_json.read_text(encoding="utf-8"))
            lines = [data / record["image"] for record in records]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return Err(TrainingError(f"cannot read {train_json}: {exc!r}"))
        if not lines:
            return Err(TrainingError(f"no line images in {train_json}"))
        missing = [line for line in lines if not line.is_file()]
        if missing:
            return Err(
                TrainingError(f"{len(missing)} line images are missing, the first: {missing[0]}")
            )
        # A path list, not one argument per line: a book's worth of lines
        # overruns the Windows command-line limit.
        path_list = data / "paths.txt"
        path_list.write_text("\n".join(str(line.resolve()) for line in lines), encoding="utf-8")

        # ``-o`` names a directory of checkpoints; the model is picked out of it.
        output_dir = data.parent / "ketos_out"
        output_path = data.parent / "ketos_finetuned.mlmodel"
        # Whatever an earlier run left here must not be mistaken for this run's
        # model: the newest ``best_*`` is picked below, and a run that wrote none
        # would otherwise promote last time's weights.
        shutil.rmtree(output_dir, ignore_errors=True)

        # Fine-tuning is the most GPU-sensitive step in the project — an epoch
        # that takes minutes on a GPU takes hours on CPU. `select_device`
        # returns `cuda:0`, not `cuda`, because ketos' own `to_ptl_device`
        # splits the string on ":" and indexes [1] unconditionally.
        device = select_device(self._requested_device)

        # ``--device`` belongs to the ``ketos`` group, before ``train``.
        epochs = params.get("epochs", "10")
        cmd = [
            sys.executable,
            "-c",
            "from kraken.ketos import cli; cli()",
            "--device",
            device,
            "train",
            "--format-type",
            "path",
            "--load",
            str(parent_path),
            # The fine-tune data may use characters the parent never saw.
            "--resize",
            "union",
            # Early stopping needs a validation signal that a few dozen lines
            # cannot give; run the epochs asked for.
            "--quit",
            "fixed",
            "--epochs",
            epochs,
            "--lrate",
            params.get("learning_rate", _DEFAULT_LEARNING_RATE),
            "--weights-format",
            "coreml",
            "--output",
            str(output_dir),
            "--training-data",
            str(path_list),
        ]

        # Optional parameters
        if "batch_size" in params:
            cmd.extend(["--batch-size", params["batch_size"]])
        if "momentum" in params:
            cmd.extend(["--momentum", params["momentum"]])

        _LOG.info(
            "ketos_train_start train_json=%s parent=%s epochs=%s device=%s lines=%d",
            str(train_json),
            str(parent_path),
            epochs,
            device,
            len(lines),
        )

        try:
            result = subprocess.run(  # nosec B603 - argv list, no shell
                cmd,
                capture_output=True,
                text=True,
                # ketos draws its progress bar in UTF-8; the Windows locale codec cannot read it.
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired:
            return Err(TrainingError(f"ketos training timed out after {self._timeout}s"))

        if result.returncode != 0:
            stderr = result.stderr[-2000:] if result.stderr else ""
            return Err(TrainingError(f"ketos train failed (exit {result.returncode}): {stderr}"))

        # ketos converts its best checkpoint to ``best_<score>.mlmodel``.
        produced = sorted(output_dir.glob("best_*.mlmodel"), key=lambda p: p.stat().st_mtime)
        if not produced:
            return Err(TrainingError(f"ketos did not produce output model: {output_dir}"))
        shutil.copyfile(produced[-1], output_path)

        model_hash = sha256_file(output_path)
        run_id = params.get("run_id", "unknown")

        candidate = ModelCandidate(
            path=output_path,
            model_hash=model_hash,
            parent=parent,
            run_id=run_id,
        )

        _LOG.info(
            "ketos_train_complete output=%s model_hash=%s",
            str(output_path),
            model_hash,
        )

        return Ok(candidate)


__all__ = ["KetosTrainer"]
