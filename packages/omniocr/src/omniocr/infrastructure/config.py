from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from collections.abc import Mapping
from pathlib import Path

_LOG = logging.getLogger("omniocr.config")

_DEFAULT_APP_NAME = "omniocr"
_DEFAULT_DESKTOP_MODE = True
_DEFAULT_ENABLE_VLM = False
_DEFAULT_ENABLE_CALAMARI = False
_DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
_DEFAULT_REDIS_URL = "redis://localhost:6379/0"
_DEFAULT_MAX_WORKERS = 1
_DEFAULT_JOB_TIMEOUT_S = 6 * 3600
_DEFAULT_RESULT_TTL_S = 7 * 24 * 3600
_DEFAULT_UPLOAD_TTL_S = 7 * 24 * 3600
_DEFAULT_DROP_RUNNING_HEADS = True
_DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1")
# Public: the single source of truth for the Tesseract language stack.
# Four different defaults for this one value used to be spread across the
# codebase — "eng" in TesseractEngine and the desktop root, "grc" on the CLI,
# "grc+ell+eng" here. "eng" runs English on Greek text; "grc" alone loads no
# Latin pack, which silently disables ScriptAwareReconciler's Latin-preference
# branch (it checks provenance for a LATIN_LANGUAGE_PACKS member). The
# combined stack is the only one that makes both work.
DEFAULT_TESSERACT_LANGUAGE = "grc+ell+eng"
_DEFAULT_TESSERACT_LANGUAGE = DEFAULT_TESSERACT_LANGUAGE
_DEFAULT_KRAKEN_MODEL_PATH = ""


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str = _DEFAULT_APP_NAME
    desktop_mode: bool = _DEFAULT_DESKTOP_MODE
    enable_vlm: bool = _DEFAULT_ENABLE_VLM
    enable_calamari: bool = _DEFAULT_ENABLE_CALAMARI
    max_upload_bytes: int = _DEFAULT_MAX_UPLOAD_BYTES
    redis_url: str = _DEFAULT_REDIS_URL
    # Engine selection lives here so server/cloud editions configure recognition
    # instead of hardcoding it. Both previously passed an empty Kraken model
    # path, and the server passed ``app_name`` as the Tesseract language. An
    # empty ``kraken_model_path`` now means the manifest default (see
    # ``resolve_kraken_model``).
    tesseract_language: str = _DEFAULT_TESSERACT_LANGUAGE
    kraken_model_path: str = _DEFAULT_KRAKEN_MODEL_PATH
    vlm_api_key: str | None = field(default=None, repr=False)
    # Where the cloud page reader and ``--proofread`` send pages; None is OpenRouter.
    vlm_api_url: str | None = None
    # The two models of ``omniocr run --proofread``. Setting them sends nothing: only
    # that flag does. The review UI shows the answers it stored for these models.
    proofread_models: tuple[str, ...] = ()
    # OpenAI-compatible endpoint serving Unlimited-OCR-2. Gated by
    # ``enable_vlm`` like the key above: it is a VLM, so it stays opt-in.
    unlimited_ocr_url: str | None = None
    # Server and cloud editions. ``shortcut:`` the API and the worker share
    # these directories (a named volume in docker-compose), which assumes they
    # run on one host; move uploads and results to object storage when they are
    # deployed on separate machines.
    upload_dir: Path = Path("uploads")
    result_dir: Path = Path("results")
    # A book takes hours: the queue's own timeout must not cut it short.
    job_timeout_s: int = _DEFAULT_JOB_TIMEOUT_S
    result_ttl_s: int = _DEFAULT_RESULT_TTL_S
    # A worker deletes its upload when the job ends; this is for the ones a killed
    # worker left. Longer than any job waits in the queue, or its upload goes too.
    upload_ttl_s: int = _DEFAULT_UPLOAD_TTL_S
    # ``(api_key, tenant)`` pairs from ``OMNIOCR_API_KEYS="key:tenant,..."``.
    # No keys configured means every request is refused, not allowed.
    api_keys: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    cors_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = _DEFAULT_ALLOWED_HOSTS
    # Pages a server or cloud worker recognizes at once (the CLI's ``--workers``).
    # Each page runs the engines on its own thread, so memory and CPU use grow
    # with it; 1 keeps the pages strictly one after another.
    max_workers: int = _DEFAULT_MAX_WORKERS
    # Whether a server or cloud result leaves out running heads and page numbers.
    drop_running_heads: bool = _DEFAULT_DROP_RUNNING_HEADS

    def __post_init__(self) -> None:
        if not self.app_name.strip():
            raise ValueError("app_name must not be empty")
        if self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive")
        if not self.redis_url.strip():
            raise ValueError("redis_url must not be empty")
        if self.job_timeout_s <= 0 or self.result_ttl_s <= 0 or self.upload_ttl_s <= 0:
            raise ValueError("job_timeout_s, result_ttl_s and upload_ttl_s must be positive")
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        # Warn, never raise: an existing environment that carries one of these
        # combinations has been running, and refusing to start would break it.
        for problem in self.problems():
            _LOG.warning(problem)

    def problems(self) -> tuple[str, ...]:
        """Combinations that are accepted but do not do what they appear to.

        The vision models (a cloud API key, an Unlimited-OCR server) run only when
        ``enable_vlm`` is on, so the switch and what it enables must agree.
        Messages name the setting, never its value: a key must not reach a log.
        """
        has_reader = bool(self.vlm_api_key) or bool(self.unlimited_ocr_url)
        found: list[str] = []
        if self.enable_vlm and not has_reader:
            found.append(
                "OMNIOCR_ENABLE_VLM is on but neither OMNIOCR_VLM_API_KEY nor "
                "OMNIOCR_UNLIMITED_OCR_URL is set: no vision model will run"
            )
        if not self.enable_vlm:
            if self.vlm_api_key and not self.proofread_models:
                found.append(
                    "OMNIOCR_VLM_API_KEY is set but OMNIOCR_ENABLE_VLM is off and "
                    "OMNIOCR_PROOFREAD_MODELS is empty: only --proofread-models uses it"
                )
            if self.unlimited_ocr_url:
                found.append(
                    "OMNIOCR_UNLIMITED_OCR_URL is set but OMNIOCR_ENABLE_VLM is off: it is ignored"
                )
        if self.proofread_models:
            if len(self.proofread_models) != 2:
                found.append(
                    "OMNIOCR_PROOFREAD_MODELS must hold two model names, A,B or A,A: "
                    "--proofread will not start"
                )
            if not self.vlm_api_key and not self.vlm_api_url:
                found.append(
                    "OMNIOCR_PROOFREAD_MODELS is set but neither OMNIOCR_VLM_API_KEY nor "
                    "OMNIOCR_VLM_API_URL is: --proofread will not start"
                )
        if self.upload_ttl_s < self.job_timeout_s:
            found.append(
                "OMNIOCR_UPLOAD_TTL_S is below OMNIOCR_JOB_TIMEOUT_S: a job that waits behind "
                "a long one can lose its upload before it starts"
            )
        return tuple(found)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Load validated settings from ``OMNIOCR_*`` environment variables."""
        values = environ if environ is not None else os.environ
        return cls(
            app_name=values.get("OMNIOCR_APP_NAME", _DEFAULT_APP_NAME),
            desktop_mode=_env_bool(values, "OMNIOCR_DESKTOP_MODE", _DEFAULT_DESKTOP_MODE),
            enable_vlm=_env_bool(values, "OMNIOCR_ENABLE_VLM", _DEFAULT_ENABLE_VLM),
            enable_calamari=_env_bool(values, "OMNIOCR_ENABLE_CALAMARI", _DEFAULT_ENABLE_CALAMARI),
            max_upload_bytes=_env_int(
                values, "OMNIOCR_MAX_UPLOAD_BYTES", _DEFAULT_MAX_UPLOAD_BYTES
            ),
            redis_url=values.get("OMNIOCR_REDIS_URL", _DEFAULT_REDIS_URL),
            tesseract_language=values.get(
                "OMNIOCR_TESSERACT_LANGUAGE", _DEFAULT_TESSERACT_LANGUAGE
            ),
            kraken_model_path=values.get("OMNIOCR_KRAKEN_MODEL_PATH", _DEFAULT_KRAKEN_MODEL_PATH),
            drop_running_heads=_env_bool(
                values, "OMNIOCR_DROP_RUNNING_HEADS", _DEFAULT_DROP_RUNNING_HEADS
            ),
            vlm_api_key=values.get("OMNIOCR_VLM_API_KEY"),
            vlm_api_url=values.get("OMNIOCR_VLM_API_URL", "").strip() or None,
            proofread_models=_env_list(values.get("OMNIOCR_PROOFREAD_MODELS", "")),
            unlimited_ocr_url=values.get("OMNIOCR_UNLIMITED_OCR_URL", "").strip() or None,
            upload_dir=Path(values.get("OMNIOCR_UPLOAD_DIR", "uploads")),
            result_dir=Path(values.get("OMNIOCR_RESULT_DIR", "results")),
            job_timeout_s=_env_int(values, "OMNIOCR_JOB_TIMEOUT_S", _DEFAULT_JOB_TIMEOUT_S),
            result_ttl_s=_env_int(values, "OMNIOCR_RESULT_TTL_S", _DEFAULT_RESULT_TTL_S),
            upload_ttl_s=_env_int(values, "OMNIOCR_UPLOAD_TTL_S", _DEFAULT_UPLOAD_TTL_S),
            api_keys=_env_api_keys(values.get("OMNIOCR_API_KEYS", "")),
            cors_origins=_env_list(values.get("OMNIOCR_CORS_ORIGINS", "")),
            allowed_hosts=_env_list(values.get("OMNIOCR_ALLOWED_HOSTS", ""))
            or _DEFAULT_ALLOWED_HOSTS,
            max_workers=_env_int(values, "OMNIOCR_MAX_WORKERS", _DEFAULT_MAX_WORKERS),
        )


def _env_list(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _env_api_keys(raw: str) -> tuple[tuple[str, str], ...]:
    """Parse ``key:tenant,key:tenant``; a key may not contain ``:``."""
    pairs: list[tuple[str, str]] = []
    for item in _env_list(raw):
        key, separator, tenant = item.partition(":")
        if not separator or not key.strip() or not tenant.strip():
            raise ValueError("OMNIOCR_API_KEYS entries must look like key:tenant")
        pairs.append((key.strip(), tenant.strip()))
    return tuple(pairs)


def _env_bool(values: Mapping[str, str], name: str, default: bool) -> bool:
    raw = values.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _env_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be an integer value") from exc
