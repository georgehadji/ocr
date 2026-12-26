"""Cloud Edition composition root for OmniOCR.

Multi-tenant pipeline with Celery-backed async processing,
upload validation, and full engine ensemble.

This edition does not wire adapters itself. It delegates to the core
composition root and supplies only what is genuinely cloud-specific — its
settings. Re-wiring the pipeline here would silently drop the
invariants ``create_ensemble_pipeline`` enforces (resilience decorators,
script lexicons, promoted-model routing).
"""

from __future__ import annotations

from omniocr.application.pipeline import PipelineOrchestrator
from omniocr.composition import create_ensemble_pipeline
from omniocr.domain.models import Script
from omniocr.infrastructure.config import Settings
from omniocr.ports.interfaces import IEventBus

from editions.common.worker import warn_if_vlm_enabled


def create_cloud_pipeline(
    settings: Settings | None = None,
    event_bus: IEventBus | None = None,
) -> PipelineOrchestrator:
    """Build a multi-tenant cloud pipeline with the full engine ensemble.

    Everything — engines, resilience wrapping, routing, post-correction —
    comes from the shared composition root. No vision model is wired:
    ``run_job`` keeps only the exported text, so its suggestions would be lost.
    """
    cfg = settings or Settings.from_env()
    warn_if_vlm_enabled(cfg)
    return create_ensemble_pipeline(
        tesseract_language=cfg.tesseract_language,
        kraken_model_path=cfg.kraken_model_path,
        script=Script.POLYTONIC,
        event_bus=event_bus,
        workers=cfg.max_workers,
    )
