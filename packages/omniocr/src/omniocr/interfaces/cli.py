"""Headless command-line entry point.

Designed for unattended callers (agents, CI, batch scripts):

- never prompts, never opens a UI, never writes to stdin
- ``--json`` emits one machine-readable object on **stdout**; all progress
  and diagnostics go to **stderr**, so ``omniocr ... --json | jq`` is safe
- exit codes are stable and meaningful (see ``ExitCode``)

    omniocr doctor --json
    omniocr run book.pdf --out book.docx --engine tesseract --lang ell
    omniocr run scan.png --out page.txt --max-pages 5

This module is a composition root: it parses arguments, wires adapters via
``omniocr.composition.desktop``, and formats output. It contains no
recognition, correction, or export logic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess  # nosec B404 - fixed argv, no shell, used only to query tesseract
import sys
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from omniocr.domain.corpus import SplitName
from omniocr.domain.errors import IngestError
from omniocr.infrastructure.atomic_write import write_atomic
from omniocr.infrastructure.config import DEFAULT_TESSERACT_LANGUAGE
from omniocr.infrastructure.model_manifest import (
    MANIFEST_PATH,
    MODELS_DIR,
    ManifestError,
    kraken_promotions,
    resolve_kraken_model,
)
from omniocr.domain.models import (
    DocumentPage,
    DocumentStructure,
    FailureKind,
    OCRLine,
    Script,
    TenantContext,
    WarningKind,
)
from omniocr.domain.result import Err
from omniocr.ports.interfaces import IExporter

if TYPE_CHECKING:
    from omniocr.application.metrics import RegressionBaseline
    from omniocr.application.pipeline import PipelineOrchestrator
    from omniocr.infrastructure.config import Settings


# Exit codes. Stable contract for scripted callers — do not renumber.
class ExitCode(IntEnum):
    OK = 0
    FAILURE = 1  # pipeline or export failed
    USAGE = 2  # argparse default for bad arguments
    ENVIRONMENT = 3  # a required engine/model/dependency is missing


# The names scripts and tests already import; same members, same numbers.
EXIT_OK = ExitCode.OK
EXIT_FAILURE = ExitCode.FAILURE
EXIT_USAGE = ExitCode.USAGE
EXIT_ENVIRONMENT = ExitCode.ENVIRONMENT

# Re-exported from the module that owns the layout, not redefined here.
_MODELS_DIR = MODELS_DIR
_OUTPUT_DIR = Path("Outputs")  # default destination when --out is omitted


def _emit_json(payload: dict[str, Any]) -> None:
    """Write one JSON object to stdout as UTF-8, whatever the console codepage.

    ``print()`` encodes through ``sys.stdout``, which on Windows is the active
    console codepage — cp1253 on a Greek install, the exact machine this
    project targets. A payload containing a Greek filename then reached the
    caller as bytes that are not valid UTF-8, so ``json.loads`` on the other
    end failed outright. Writing to the underlying buffer keeps the documented
    contract true regardless of locale.
    """
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:  # captured stdout in tests has no buffer
        sys.stdout.write(encoded.decode("utf-8") + "\n")
        return
    buffer.write(encoded + b"\n")
    buffer.flush()


# Output format per --out extension. --format overrides.
_FORMAT_BY_SUFFIX: dict[str, str] = {
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".docx": "docx",
    ".pdf": "pdf",
    ".xml": "alto",
}
# Reverse of the above, plus "page" (which has no unique suffix above since
# both ALTO and PAGE-XML are ".xml") — used only to name a *default* path.
_SUFFIX_BY_FORMAT: dict[str, str] = {
    "txt": ".txt",
    "md": ".md",
    "docx": ".docx",
    "pdf": ".pdf",
    "alto": ".xml",
    "page": ".xml",
}


# --------------------------------------------------------------------------
# environment probing (shared by `doctor` and `run` preflight)
# --------------------------------------------------------------------------


def _tesseract_report() -> dict[str, Any]:
    binary = shutil.which("tesseract")
    if binary is None:
        return {"available": False, "path": None, "languages": []}
    try:
        completed = subprocess.run(  # nosec B603 - argv list, no shell, resolved path
            [binary, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        languages = sorted(
            line.strip()
            for line in completed.stdout.splitlines()
            if line.strip() and " " not in line.strip()
        )
    except (OSError, subprocess.SubprocessError):
        languages = []
    return {"available": True, "path": binary, "languages": languages}


def _kraken_report(models_dir: Path = _MODELS_DIR) -> dict[str, Any]:
    try:
        import kraken  # noqa: F401

        installed = True
    except ImportError:
        installed = False
    models = sorted(str(path) for path in models_dir.glob("*.mlmodel"))
    report: dict[str, Any] = {"installed": installed, "models": models}
    return report


def _torch_stack_report() -> dict[str, Any]:
    """Report whether torch and torchvision are ABI-compatible with each other.

    ``import kraken`` succeeds even when the torch stack is incoherent, because
    kraken defers its torch imports. So ``doctor`` reported a healthy Kraken
    while every page failed with ``operator torchvision::nms does not exist`` —
    a message that names neither the cause nor the fix.

    The usual cause is installing one of the pair from a ``--index-url`` while
    leaving the other alone. Each CUDA index carries its own ceiling: cu124
    tops out at torch 2.6 / torchvision 0.21, so ``pip install --force-reinstall
    torch --index-url .../cu124`` silently *downgrades* torch and strands a
    torchvision built for a newer one. They must be installed together, from
    one index.

    Probing ``torchvision.ops`` rather than the bare import is deliberate: the
    module imports fine and only fails when its compiled extension is first
    touched, which is what makes the real failure land mid-run.
    """
    try:
        import torch
    except ImportError:
        return {"installed": False}
    except Exception as exc:  # pragma: no cover - depends on a broken install
        # A partially installed or ABI-broken torch raises OSError from the
        # import itself (WinError 126: a missing DLL in torch/lib), not
        # ImportError. Catching only ImportError made `doctor` crash on the
        # exact condition it exists to report, which is worse than the bug.
        return {"installed": True, "torch": None, "coherent": False, "error": str(exc)}

    report: dict[str, Any] = {"installed": True, "torch": str(torch.__version__)}
    try:
        import torchvision

        getattr(torchvision.ops, "nms")  # noqa: B009 - forces the C++ extension to load
        report["torchvision"] = str(torchvision.__version__)
        report["coherent"] = True
    except Exception as exc:  # pragma: no cover - depends on a broken install
        report["torchvision"] = None
        report["coherent"] = False
        report["error"] = str(exc)
    return report


def _device_report() -> dict[str, Any]:
    """Report the compute device up front.

    It is the difference between minutes and seconds per page, the caller
    sizes its timeouts on it, and it governs fine-tuning as well as
    recognition — so it is a top-level fact, not a Kraken sub-field.
    """
    from omniocr.infrastructure.device import device_note, select_device

    report: dict[str, Any] = {"selected": select_device()}
    note = device_note()
    if note is not None:
        report["note"] = note
    return report


def _optional_module_report() -> dict[str, bool]:
    """Report which optional extras are importable."""
    names = {"pdf": "fitz", "docx": "docx", "opencv": "cv2", "pillow": "PIL"}
    report: dict[str, bool] = {}
    for extra, module in names.items():
        try:
            __import__(module)
            report[extra] = True
        except ImportError:
            report[extra] = False
    return report


def _environment() -> dict[str, Any]:
    return {
        "tesseract": _tesseract_report(),
        "kraken": _kraken_report(),
        "torch_stack": _torch_stack_report(),
        "device": _device_report(),
        "extras": _optional_module_report(),
    }


def _environment_problems(env: dict[str, Any]) -> list[str]:
    """Return human-readable blockers. Empty list means the install is usable."""
    problems: list[str] = []
    tess = env["tesseract"]
    if not tess["available"]:
        problems.append("tesseract binary not found on PATH")
    else:
        missing = sorted({"ell", "grc"} - set(tess["languages"]))
        if missing:
            problems.append(f"tesseract language packs missing: {', '.join(missing)}")
    if not env["kraken"]["installed"]:
        problems.append("kraken not installed (pip install 'omniocr[kraken]')")
    elif not env["kraken"]["models"]:
        problems.append(f"no Kraken .mlmodel found in {_MODELS_DIR}/ — see models/README.md")
    # Absent key means a caller that predates this check, not a healthy stack;
    # `_environment` always populates it (asserted in tests/test_torch_stack.py).
    stack = env.get("torch_stack", {"installed": False})
    if stack["installed"] and not stack.get("coherent", True):
        problems.append(
            f"torch {stack['torch']} and torchvision are ABI-incompatible "
            f"({stack.get('error', 'unknown error')}) — Kraken cannot run. "
            "Reinstall both from one index, e.g. pip install --force-reinstall "
            "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
        )
    if not env["extras"]["pdf"]:
        problems.append(
            "PyMuPDF not installed (pip install 'omniocr[pdf]') — PDF input unavailable"
        )
    return problems


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------


def _build_exporter(fmt: str, source_bytes: bytes) -> IExporter:
    """Return the exporter for a format key. Imported lazily: optional extras."""
    from omniocr.infrastructure import exporters

    if fmt == "txt":
        return exporters.PlainTextExporter()
    if fmt == "md":
        return exporters.MarkdownExporter()
    if fmt == "docx":
        return exporters.DocxExporter()
    if fmt == "alto":
        return exporters.AltoXmlExporter()
    if fmt == "page":
        return exporters.PageXmlExporter()
    if fmt == "pdf":
        # Overlays the invisible text layer on the original page images, so it
        # needs the source document, not just the recognized structure.
        #
        # Built before any page is recognized: a non-PDF input or a missing
        # Greek font would otherwise only fail at export, after the whole run.
        # _cmd_run turns the ValueError into EXIT_ENVIRONMENT.
        created = exporters.SearchablePdfExporter.create(source_pdf=source_bytes)
        if isinstance(created, Err):
            raise ValueError(str(created.error))
        return created.value
    raise ValueError(f"unsupported output format: {fmt}")


def _resolve_format(out: Path, override: str | None) -> str:
    if override is not None:
        return override
    fmt = _FORMAT_BY_SUFFIX.get(out.suffix.lower())
    if fmt is None:
        raise ValueError(
            f"cannot infer output format from '{out.suffix}' — pass --format "
            f"({', '.join(sorted(set(_FORMAT_BY_SUFFIX.values()) | {'page'}))})"
        )
    return fmt


def _default_output_path(source: Path, fmt: str) -> Path:
    """``Outputs/<input-stem>.<ext>`` — used whenever the caller omits --out."""
    return _OUTPUT_DIR / f"{source.stem}{_SUFFIX_BY_FORMAT.get(fmt, f'.{fmt}')}"


def _page_suffix(orchestrator: PipelineOrchestrator, payload: bytes, max_pages: int | None) -> str:
    """The suffix that fits a PAGE export: one page is XML, several are a ZIP archive."""
    if max_pages is not None and max_pages <= 1:
        return ".xml"
    try:
        return ".zip" if orchestrator.count_pages(payload) > 1 else ".xml"
    except IngestError:
        return ".xml"  # a document that cannot be opened: the run reports it


def _resolve_model(explicit: str | None, script: Script | None = None) -> str:
    """Choose the Kraken model: explicit, else a promoted one for ``script``, else the manifest."""
    return resolve_kraken_model(explicit, _MODELS_DIR, script)


def _bakeoff_model(args: argparse.Namespace, document: bytes) -> str:
    """Probe every bundled Kraken model on the first page and keep the best.

    ENHANCEMENT_PLAN A6. The manifest declares one default for every document,
    but three of the bundled models span 0.038 to 0.264 CER on a single page — a
    7x spread driven purely by how well each model's training typeface matches
    the book. A Porson-face volume silently gets a model measured on Didot.

    Costly and deliberately opt-in: this runs Kraken once per candidate, which
    is roughly a minute each on CPU. Worth it on a 300-page book, absurd on a
    postcard, so it is a flag rather than the default.

    Scoring runs without ground truth, so the winner is the best *proxy*
    score, not a measurement — see `application/model_selection`. Every
    candidate's score is printed so the choice is reviewable rather than
    merely asserted.
    """
    from omniocr.application.model_selection import BakeOffSelector, lexicon_for
    from omniocr.infrastructure.ingest import DocumentPageSource
    from omniocr.infrastructure.kraken import KrakenEngine
    from omniocr.infrastructure.lexicons import lexicons_by_script
    from omniocr.infrastructure.model_manifest import ModelManifest

    candidates = sorted(_MODELS_DIR.glob("*.mlmodel"))
    if not candidates:
        raise FileNotFoundError(
            f"no Kraken model found in {_MODELS_DIR}/ — pass --model or see models/README.md"
        )
    if len(candidates) == 1:
        return str(candidates[0])

    first_page = next(iter(DocumentPageSource().stream(document)), None)
    if first_page is None:
        raise ValueError("document produced no pages to probe")

    script = Script(args.script)
    context = TenantContext(organization_id="cli", user_id="cli", subscription_tier="desktop")

    def probe(model_name: str) -> Sequence[OCRLine]:
        result = KrakenEngine(model_path=_MODELS_DIR / model_name).extract(first_page, context)
        if isinstance(result, Err):
            return ()
        # Blocks, not lines, but scoring only reads `.text` and `.confidence`,
        # which both carry. Assembling real lines would need the layout stage
        # and would make the probe cost as much as the run it is optimizing.
        return [
            OCRLine(
                id=f"probe-{index}", text=block.text, confidence=block.confidence, bbox=block.bbox
            )
            for index, block in enumerate(result.value)
        ]

    manifest_default = ModelManifest(MANIFEST_PATH).default_for("kraken")
    selector = BakeOffSelector(
        [path.name for path in candidates],
        default_model=manifest_default.name if manifest_default is not None else None,
        lexicon=lexicon_for(script, lexicons_by_script()),
    )
    outcome = selector.run(probe)
    print(f"model bake-off: {outcome.summary()}", file=sys.stderr)
    print(f"model bake-off winner: {outcome.winner}", file=sys.stderr)
    return str(_MODELS_DIR / outcome.winner)


def _select_kraken_model(args: argparse.Namespace, document: bytes) -> str:
    """Explicit `--model` wins, then the bake-off if asked for, else the manifest."""
    if args.model is not None:
        return str(args.model)
    if getattr(args, "model_select", "default") == "bakeoff":
        return _bakeoff_model(args, document)
    return _resolve_model(None, Script(args.script))


def _model_pair(value: str) -> str:
    """Check ``--proofread-models`` while parsing, before any work starts."""
    names = [name.strip() for name in value.split(",")]
    if len(names) != 2 or not all(names):
        raise argparse.ArgumentTypeError(f"{value!r} is not two model names, like A,B or A,A")
    return ",".join(names)


def _positive_int(value: str) -> int:
    """Check a count while parsing, before any work starts."""
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number of 1 or more")
    return number


def _proofread_settings(args: argparse.Namespace) -> Settings | None:
    """The settings to proofread with, or None when neither flag was given."""
    from omniocr.infrastructure.config import Settings

    named = getattr(args, "proofread_models", None)
    if not named and not getattr(args, "proofread", False):
        return None
    environ = dict(os.environ)
    if named:
        environ["OMNIOCR_PROOFREAD_MODELS"] = named
    settings = Settings.from_env(environ)
    if not settings.proofread_models:
        raise ValueError(
            "--proofread needs two models: set OMNIOCR_PROOFREAD_MODELS=A,B or use "
            "--proofread-models A,B"
        )
    return settings


def _announce_proofreading(settings: Settings, pages: int, args: argparse.Namespace) -> None:
    """Say where the pages go and how many requests that can be, before the first one."""
    from omniocr.infrastructure.vlm import DEFAULT_API_URL

    if args.max_pages is not None:
        # Parallel pages are already under way when the last wanted one is done.
        ahead = 2 * args.workers - 1 if args.workers > 1 else 0
        pages = min(pages, max(1, args.max_pages) + ahead)
    first, second = settings.proofread_models
    print(
        f"proofreading: sending up to {pages} page(s), image and text, to "
        f"{settings.vlm_api_url or DEFAULT_API_URL} (models {first} and {second}): at most "
        f"{2 * pages} requests, each repeated at most once. Pages with stored answers or an "
        "exact text layer are not sent.",
        file=sys.stderr,
        flush=True,
    )


def _proofread_counts(page: DocumentPage) -> tuple[int, int]:
    """How many lines both readings correct alike, and how many a reading doubts."""
    from omniocr.application.proofreading import PROOFREAD_AGREED, PROOFREAD_REASONS

    agreed = {s.line_id for s in page.suggestions if s.reason == PROOFREAD_AGREED}
    proofread = {s.line_id for s in page.suggestions if s.reason in PROOFREAD_REASONS}
    return len(agreed), len(proofread - agreed)


def _proofread_summary(settings: Settings, pages: Sequence[DocumentPage]) -> dict[str, Any]:
    """The ``proofread`` object of ``--json``."""
    counts = [_proofread_counts(page) for page in pages]
    reports = [(page.number, page.proofread) for page in pages if page.proofread is not None]
    return {
        "models": list(settings.proofread_models),
        "agreed": sum(agreed for agreed, _ in counts),
        "disputed": sum(disputed for _, disputed in counts),
        "pages_incomplete": [number for number, report in reports if report.errors],
        "pages_order_doubtful": [number for number, report in reports if report.order_doubtful],
    }


def _build_pipeline(args: argparse.Namespace, exporter: IExporter) -> PipelineOrchestrator:
    from omniocr.composition.desktop import (
        create_ensemble_pipeline,
        create_tesseract_pipeline,
    )

    script = Script(args.script)
    if args.engine == "tesseract":
        return create_tesseract_pipeline(
            language=args.lang,
            script=script,
            exporter=exporter,
            assemble_structure=args.structure,
            workers=args.workers,
            text_layer=not getattr(args, "no_text_layer", False),
        )
    proofread: Settings | None = getattr(args, "proofread_settings", None)
    # kraken and ensemble share the ensemble root; it routes per script and
    # falls back to Tesseract for varieties Kraken is not the best tool for.
    return create_ensemble_pipeline(
        tesseract_language=args.lang,
        kraken_model_path=_resolve_model(args.model, script),
        script=script,
        exporter=exporter,
        assemble_structure=args.structure,
        workers=args.workers,
        variants=getattr(args, "variants", 1),
        text_layer=not getattr(args, "no_text_layer", False),
        unlimited_ocr_url=getattr(args, "unlimited_ocr_url", None),
        calamari_model_glob=getattr(args, "calamari_model", None),
        # Without the flag no key is passed on, so no cloud model can be asked.
        proofread_models=proofread.proofread_models if proofread else (),
        vlm_api_key=proofread.vlm_api_key if proofread else None,
        vlm_api_url=proofread.vlm_api_url if proofread else None,
    )


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def _settings_problems() -> list[str]:
    """What is wrong with the ``OMNIOCR_*`` settings the servers would start with."""
    from omniocr.infrastructure.config import Settings

    try:
        return list(Settings.from_env().problems())
    except ValueError as exc:  # an unreadable value: say so rather than crash the check
        return [str(exc)]


def _model_findings() -> tuple[list[str], list[str]]:
    """What is wrong with the choice of Kraken model, and what to know about it."""
    problems: list[str] = []
    notes: list[str] = []
    try:
        problems, notes = kraken_promotions(_MODELS_DIR).findings()
        resolve_kraken_model(None, _MODELS_DIR)
    except FileNotFoundError:  # no model at all: _environment_problems says so
        pass
    except ManifestError as exc:
        problems.append(str(exc))
    return problems, notes


def _cmd_doctor(args: argparse.Namespace) -> int:
    env = _environment()
    model_problems, model_notes = _model_findings()
    problems = [*_environment_problems(env), *model_problems, *_settings_problems()]
    payload = {"ok": not problems, "problems": problems, "model_notes": model_notes, **env}

    if args.json:
        _emit_json(payload)
    else:
        tess = env["tesseract"]
        print(f"tesseract : {'yes' if tess['available'] else 'NO'} ({tess['path'] or '-'})")
        print(f"  langs   : {', '.join(tess['languages']) or '-'}")
        print(f"kraken    : {'yes' if env['kraken']['installed'] else 'NO'}")
        print(f"  models  : {len(env['kraken']['models'])} in {_MODELS_DIR}/")
        for note in model_notes:
            print(f"  note    : {note}")
        stack = env.get("torch_stack", {"installed": False})
        if stack["installed"]:
            state = "ok" if stack.get("coherent") else "BROKEN"
            print(f"torch     : {stack['torch']} / torchvision {stack['torchvision']} [{state}]")
        print(f"device    : {env['device']['selected']}")
        if "note" in env["device"]:
            print(f"  note    : {env['device']['note']}")
        for extra, present in sorted(env["extras"].items()):
            print(f"{extra:10}: {'yes' if present else 'NO'}")
        if problems:
            print("\nproblems:")
            for problem in problems:
                print(f"  - {problem}")
        else:
            print("\nno problems found")
    return EXIT_OK if not problems else EXIT_ENVIRONMENT


def _build_eval_engine(args: argparse.Namespace) -> Any:
    """Build a bare ``IOCREngine`` for evaluation — not a full pipeline.

    ``evaluate()`` scores one engine's raw recognition against ground truth;
    routing, reconciliation, and post-correction are pipeline concerns this
    command deliberately does not exercise, so a document's per-engine
    accuracy is not muddied by what the ensemble later does with it.
    """
    if args.engine == "tesseract":
        from omniocr.infrastructure.tesseract import TesseractEngine

        return TesseractEngine(language=args.lang)

    from omniocr.infrastructure.kraken import KrakenEngine

    script_hint = Script(args.script) if getattr(args, "script", None) else None
    return KrakenEngine(model_path=Path(_resolve_model(args.model, script_hint)))


def _load_baseline(path: Path) -> dict[str, RegressionBaseline]:
    from omniocr.application.metrics import RegressionBaseline

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("it is not a JSON object")
    baselines: dict[str, RegressionBaseline] = {}
    for script in Script:
        if script.value not in data:
            continue
        try:
            rates = [float(data[script.value][rate]) for rate in ("cer", "wer")]
        except (KeyError, TypeError, ValueError):
            rates = [math.nan]
        if not all(map(math.isfinite, rates)):  # nothing is ever above NaN
            raise ValueError(f'the entry "{script.value}" needs a number for "cer" and for "wer"')
        baselines[script.value] = RegressionBaseline(cer=rates[0], wer=rates[1])
    return baselines


def _cmd_eval(args: argparse.Namespace) -> int:
    from omniocr.application.evaluation import evaluate
    from omniocr.domain.corpus import SplitName
    from omniocr.infrastructure.corpus_repository import FileCorpusRepository

    corpus_root = Path(args.corpus)
    if not corpus_root.is_dir():
        print(f"corpus not found: {corpus_root}", file=sys.stderr)
        return EXIT_USAGE

    script_filter = Script(args.script) if args.script is not None else None
    repo = FileCorpusRepository(corpus_root)
    split = SplitName(args.split)
    pages = repo.pages(split, script_filter)
    if not pages:
        print(f"no pages found for split={args.split} under {corpus_root}", file=sys.stderr)
        return EXIT_USAGE

    # Before the evaluation: a file that cannot be used must not cost one.
    baseline_by_script: dict[str, RegressionBaseline] | None = None
    if args.baseline is not None:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_file():
            print(f"baseline not found: {baseline_path}", file=sys.stderr)
            return EXIT_USAGE
        try:
            baseline_by_script = _load_baseline(baseline_path)
        except ValueError as exc:
            print(f"cannot use the baseline {baseline_path}: {exc}", file=sys.stderr)
            return EXIT_USAGE

    try:
        engine = _build_eval_engine(args)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ENVIRONMENT

    result = evaluate(engine, pages, split)
    if isinstance(result, Err):
        print(f"evaluation failed: {result.error}", file=sys.stderr)
        return EXIT_FAILURE
    report = result.value

    regressed: list[str] = []
    not_in_baseline: list[str] = []
    if baseline_by_script is not None:
        for script, cer in report.per_script_cer.items():
            baseline = baseline_by_script.get(script.value)
            if baseline is None:
                not_in_baseline.append(script.value)
                continue
            wer = report.per_script_wer.get(script, 0.0)
            if cer > baseline.cer + args.tolerance or wer > baseline.wer + args.tolerance:
                regressed.append(script.value)

    if args.json:
        _emit_json(
            {
                "ok": not regressed and not not_in_baseline,
                "engine": engine.name,
                "split": args.split,
                "sample_count": report.sample_count,
                "per_script_cer": {s.value: v for s, v in report.per_script_cer.items()},
                "per_script_wer": {s.value: v for s, v in report.per_script_wer.items()},
                "regressed": regressed,
                "not_in_baseline": not_in_baseline,
            }
        )
    else:
        print(f"engine={engine.name} split={args.split} samples={report.sample_count}")
        for script, cer in sorted(report.per_script_cer.items(), key=lambda kv: kv[0].value):
            wer = report.per_script_wer.get(script, 0.0)
            flag = " REGRESSED" if script.value in regressed else ""
            print(f"  {script.value:10} cer={cer:.4f} wer={wer:.4f}{flag}")
        if regressed:
            print(f"\nregression exceeded baseline for: {', '.join(regressed)}")

    if not_in_baseline:
        print(
            f"not checked, no entry in {args.baseline}: {', '.join(sorted(not_in_baseline))}. "
            'The file needs one entry for each script, like {"modern": {"cer": 0.05, "wer": 0.2}}, '
            'not for each page, like "modern-1".',
            file=sys.stderr,
        )
    # A measured regression wins over an incomplete baseline; both are reported.
    if regressed:
        return EXIT_FAILURE
    return EXIT_USAGE if not_in_baseline else EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    source = Path(args.input)
    if not source.is_file():
        print(f"input not found: {source}", file=sys.stderr)
        return EXIT_USAGE

    for flag, attr in (
        ("--unlimited-ocr-url", "unlimited_ocr_url"),
        ("--calamari-model", "calamari_model"),
        ("--proofread", "proofread"),
        ("--proofread-models", "proofread_models"),
    ):
        if not getattr(args, attr, None):
            continue
        if args.engine == "tesseract":
            # The Tesseract root has no voting ensemble to add it to.
            print(f"{flag} needs --engine kraken or ensemble", file=sys.stderr)
            return EXIT_USAGE
        from omniocr.composition.desktop import ENSEMBLE_SCRIPTS

        if Script(args.script) not in ENSEMBLE_SCRIPTS:
            # Other scripts route to Tesseract alone; the voter would never be called.
            names = ", ".join(script.value for script in ENSEMBLE_SCRIPTS)
            print(f"{flag} needs --script {names}", file=sys.stderr)
            return EXIT_USAGE

    if args.drop_running_heads:
        # Older than the default it asks for; it always joined paragraphs too.
        args.structure = True

    if args.out is None:
        # No --out: land in Outputs/ under the current directory, named after
        # the input, instead of forcing every caller to compute a path.
        fmt = args.format or "txt"
        out = _default_output_path(source, fmt)
    else:
        out = Path(args.out)
        try:
            fmt = _resolve_format(out, args.format)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_USAGE

    # By file, not by name: a link or other letter case can name the input too.
    if out.exists() and os.path.samefile(source, out):
        print(f"the output would replace the input: {out}. Choose another --out", file=sys.stderr)
        return EXIT_USAGE

    payload = source.read_bytes()

    try:
        args.proofread_settings = _proofread_settings(args)
        exporter = _build_exporter(fmt, payload)
        if args.engine != "tesseract":
            # Resolve the model before wiring, so a bake-off's cost and its
            # verdict are both visible before the run starts.
            args.model = _select_kraken_model(args, payload)
        orchestrator = _build_pipeline(args, exporter)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ENVIRONMENT

    if fmt == "page":
        # Before any page is recognized: a ZIP archive named .xml, or the other
        # way round, would fail in whatever reads it.
        suffix = _page_suffix(orchestrator, payload, args.max_pages)
        if args.out is None:
            out = out.with_suffix(suffix)
        elif out.suffix.lower() in {".xml", ".zip"} - {suffix}:
            content = (
                "several pages is a ZIP archive with one file for each page"
                if suffix == ".zip"
                else "one page is an XML file"
            )
            print(
                f"a PAGE export of {content}: use --out {out.with_suffix(suffix)}", file=sys.stderr
            )
            return EXIT_USAGE

    context = TenantContext(
        organization_id=args.org, user_id=args.user, subscription_tier="desktop"
    )

    if args.proofread_settings is not None:
        try:
            total = orchestrator.count_pages(payload)
        except IngestError:
            pass  # a document that cannot be opened: the run below reports it
        else:
            _announce_proofreading(args.proofread_settings, total, args)

    # run_iteratively streams pages so progress is visible and --max-pages can
    # stop early; a per-page failure is captured on the page, not raised.
    pages: list[DocumentPage] = []
    failures: list[dict[str, str | int]] = []
    warnings: list[dict[str, str | int]] = []
    for number, page in orchestrator.run_iteratively(payload, context):
        pages.append(page)
        for failure in page.failures:
            entry: dict[str, str | int] = {
                "page": number,
                "type": failure.error_type,
                "message": failure.message,
            }
            if failure.stage is not None:  # additive: absent when the stage is unknown
                entry["stage"] = str(failure.stage)
            failures.append(entry)
        # Progress always goes to stderr, including under --json: stdout stays
        # machine-clean either way, and an unattended caller processing a long
        # book needs to see that it is still making progress.
        state = "failed" if page.failures else "ok"
        counts = f"{len(page.lines)} lines"
        if page.proofread is not None:
            agreed, disputed = _proofread_counts(page)
            counts += f", proofread: {agreed} agreed, {disputed} disputed"
        print(f"page {number}: {state} ({counts})", file=sys.stderr)
        for warning in page.warnings:
            noted: dict[str, str | int] = {
                "page": number,
                "type": str(warning.kind),
                "message": warning.message,
            }
            if warning.text:
                noted["text"] = warning.text
            warnings.append(noted)
            if warning.kind is WarningKind.ENGINE_FAILED:
                print(f"page {number}: an engine failed: {warning.message}", file=sys.stderr)
            elif warning.kind is WarningKind.UNUSABLE_CHARACTERS:
                print(f"page {number}: {warning.message}", file=sys.stderr)
        outside = [w.text for w in page.warnings if w.kind is WarningKind.UNPLACED_TEXT]
        if outside:
            print(
                f"page {number}: left out {len(outside)} words read outside every line: "
                + " ".join(outside),
                file=sys.stderr,
            )
        for error in page.proofread.errors if page.proofread is not None else ():
            print(f"page {number}: not fully proofread: {error}", file=sys.stderr)
        if args.max_pages is not None and len(pages) >= args.max_pages:
            break

    if not pages:
        print("no pages were produced from the input", file=sys.stderr)
        return EXIT_FAILURE

    assembled = orchestrator.assemble(DocumentStructure(pages=tuple(pages)), context)
    if isinstance(assembled, Err):
        print(f"structure assembly failed: {assembled.error}", file=sys.stderr)
        return EXIT_FAILURE
    document = assembled.value
    dropped: list[dict[str, str | int]] = []
    if not args.keep_running_heads:
        from omniocr.application.structure.running_heads import without_running_heads

        document, left_out = without_running_heads(document)
        dropped = [{"page": entry.page, "text": entry.line.text} for entry in left_out]
    exported = orchestrator.export(document, context)
    if isinstance(exported, Err):
        print(f"export failed: {exported.error}", file=sys.stderr)
        return EXIT_FAILURE

    # A crash or full disk mid-write must not replace a previous good output
    # with a truncated one.
    write_atomic(out, exported.value)

    if fmt in ("alto", "page", "docx"):
        from omniocr.infrastructure.exporters import xml_warnings

        for page in document.pages:
            for warning in xml_warnings(page):
                warnings.append(
                    {"page": page.number, "type": str(warning.kind), "message": warning.message}
                )
                print(f"page {page.number}: {warning.message}", file=sys.stderr)

    line_count = sum(len(page.lines) for page in pages)
    suggestion_count = sum(len(page.suggestions) for page in pages)
    # A page with no text is usually a blank page, which a book is full of, so
    # it must not fail the run on its own. It is still listed (JSON and stderr),
    # and a run that read nothing at all fails: that is a wrong model or script,
    # not a book.
    empty_pages = [f["page"] for f in failures if f["type"] == FailureKind.EMPTY_PAGE]
    real_failures = [f for f in failures if f["type"] != FailureKind.EMPTY_PAGE]
    ok = not real_failures and len(empty_pages) < len(pages)
    proofread: dict[str, Any] | None = None
    if args.proofread_settings is not None:
        proofread = _proofread_summary(args.proofread_settings, pages)
        ok = ok and not proofread["pages_incomplete"]
    if args.json:
        from omniocr.infrastructure.engine_report import describe_engines

        _emit_json(
            {
                "ok": ok,
                "engines": describe_engines(getattr(orchestrator, "engines", tuple)()),
                "input": str(source),
                "output": str(out),
                "format": fmt,
                "engine": args.engine,
                "script": args.script,
                "pages": len(pages),
                "lines": line_count,
                "suggestions": suggestion_count,
                "running_heads_dropped": len(dropped),
                "running_heads": dropped,
                "failures": real_failures,
                "empty_pages": empty_pages,
                "warnings": warnings,
                # Additive: absent when the run was not asked to proofread.
                **({"proofread": proofread} if proofread is not None else {}),
            }
        )
    else:
        print(
            f"wrote {out} ({len(pages)} pages, {line_count} lines, {suggestion_count} suggestions)"
        )
        if proofread is not None:
            print(
                f"proofread: {proofread['agreed']} lines agreed, {proofread['disputed']} "
                "disputed. These are suggestions: the exported text is unchanged. To review "
                "them, set OMNIOCR_PROOFREAD_MODELS="
                f"{','.join(args.proofread_settings.proofread_models)} and open the same file in "
                "the review UI."
            )
    if dropped and not args.json:
        print(
            f"left out {len(dropped)} running heads and page numbers "
            "(--keep-running-heads keeps them):",
            file=sys.stderr,
        )
        for entry in dropped:
            print(f"  page {entry['page']}: {entry['text']}", file=sys.stderr)
    if empty_pages and not args.json:
        print(f"{len(empty_pages)} pages had no text: {empty_pages}", file=sys.stderr)

    # Partial output is still written, but a caller must be able to detect it.
    return EXIT_OK if ok else EXIT_FAILURE


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omniocr",
        description="Faithful OCR for printed Greek. Headless, non-interactive.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser(
        "doctor", help="report engine/model availability; exit 3 if unusable"
    )
    doctor.add_argument("--json", action="store_true", help="emit JSON on stdout")
    doctor.set_defaults(func=_cmd_doctor)

    run = subparsers.add_parser("run", help="recognize a document and export it")
    run.add_argument("input", help="source PDF or image")
    run.add_argument(
        "--out",
        default=None,
        help=f"output file; extension selects the format (default: {_OUTPUT_DIR}/<input-name>.txt)",
    )
    run.add_argument(
        "--format",
        choices=sorted(set(_FORMAT_BY_SUFFIX.values()) | {"page"}),
        default=None,
        help="override the format inferred from --out; page writes one XML file for one page, "
        "and a ZIP archive with one file for each page for several",
    )
    run.add_argument(
        "--engine",
        choices=("tesseract", "kraken", "ensemble"),
        default="ensemble",
        help=(
            "recognition engine (default: ensemble). ensemble/kraken run Kraken "
            "on CPU and can take minutes PER PAGE — set process timeouts "
            "accordingly, or use --engine tesseract for a fast first pass "
            "(seconds per page)."
        ),
    )
    run.add_argument(
        "--script",
        choices=[script.value for script in Script],
        default=Script.POLYTONIC.value,
        help="script variety hint for routing and lexicons (default: polytonic)",
    )
    run.add_argument(
        "--lang",
        default=DEFAULT_TESSERACT_LANGUAGE,
        help=f"Tesseract language pack (default: {DEFAULT_TESSERACT_LANGUAGE})",
    )
    run.add_argument(
        "--model",
        default=None,
        help="Kraken .mlmodel path (default: the model flagged in models/manifest.json)",
    )
    run.add_argument(
        "--variants",
        type=int,
        choices=(1, 3, 4),
        default=1,
        metavar="N",
        help=(
            "recognize each page from N differently binarized images and offer the "
            "word-level merge for review: 1, 3 or 4 (default: 1, no extra cost; with 2 "
            "every difference is a tie, so nothing is merged). Each variant "
            "multiplies recognition time; the merge is a suggestion, never the text."
        ),
    )
    run.add_argument(
        "--model-select",
        choices=["default", "bakeoff"],
        default="default",
        help=(
            "how to pick the Kraken model: 'default' trusts models/manifest.json; "
            "'bakeoff' probes every bundled model on the first page and keeps the "
            "best scorer (costs about a minute per model, worth it on a long book). "
            "Ignored when --model is given."
        ),
    )
    run.add_argument(
        "--max-pages",
        type=_positive_int,
        default=None,
        metavar="N",
        help="stop after N pages — use this before running a full book",
    )
    run.add_argument(
        "--structure",
        action="store_true",
        help="reconstruct paragraphs, join hyphens, and mark running heads",
    )
    heads = run.add_mutually_exclusive_group()
    heads.add_argument(
        "--keep-running-heads",
        action="store_true",
        help=(
            "export running heads and page numbers too (default: leave them out; "
            "a head is recognized because it repeats on nearby pages)"
        ),
    )
    heads.add_argument(
        "--drop-running-heads",
        action="store_true",
        help="kept for older scripts: this is the default now, and the flag implies --structure",
    )
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="process N pages concurrently (default: 1, sequential)",
    )
    run.add_argument(
        "--no-text-layer",
        action="store_true",
        help=(
            "recognize every PDF page even where it carries a usable embedded "
            "text layer (default: use the layer when it covers the page)"
        ),
    )
    run.add_argument(
        "--unlimited-ocr-url",
        metavar="URL",
        help=(
            "ask Unlimited-OCR-2, served at this OpenAI-compatible endpoint, about pages "
            "where the engines disagree. Its readings are suggestions: they are counted "
            "here and shown in the review UI, never exported (kraken/ensemble engines only)"
        ),
    )
    run.add_argument(
        "--calamari-model",
        metavar="CHECKPOINT",
        help=(
            "add Calamari (GPLv3, run as a separate calamari-predict process) as an "
            "extra voter using this checkpoint (kraken/ensemble engines only)"
        ),
    )
    run.add_argument(
        "--proofread",
        action="store_true",
        help=(
            "have the two models in OMNIOCR_PROOFREAD_MODELS compare every line with the "
            "print. PAGE IMAGES AND TEXT ARE SENT to OpenRouter, or to OMNIOCR_VLM_API_URL, "
            "and a paid provider bills them; the key comes from OMNIOCR_VLM_API_KEY. "
            "Corrections are suggestions, never exported. Answers are stored in "
            "~/.omniocr/proofread and not asked for again. With --workers N and --max-pages, "
            "up to 2 x N extra pages may be sent (kraken/ensemble engines only)"
        ),
    )
    run.add_argument(
        "--proofread-models",
        type=_model_pair,
        metavar="A,B",
        help="proofread with these two models instead; A,A has one model read twice",
    )
    run.add_argument("--org", default="cli", help="tenant organization id for provenance")
    run.add_argument("--user", default="cli", help="user id for provenance")
    run.add_argument("--json", action="store_true", help="emit JSON on stdout")
    run.set_defaults(func=_cmd_run)

    ev = subparsers.add_parser(
        "eval", help="measure CER/WER for one engine against a ground-truth corpus split"
    )
    ev.add_argument(
        "--corpus",
        default="corpus",
        help="corpus root containing train/dev/test subdirectories (default: corpus)",
    )
    ev.add_argument(
        "--split",
        choices=[split.value for split in SplitName],
        default="test",
        help="corpus split to evaluate against (default: test)",
    )
    ev.add_argument(
        "--engine",
        choices=("tesseract", "kraken"),
        default="tesseract",
        help="recognition engine to evaluate (default: tesseract)",
    )
    ev.add_argument(
        "--script",
        choices=[script.value for script in Script],
        default=None,
        help="restrict to one script variety (default: all scripts in the split)",
    )
    ev.add_argument(
        "--lang",
        default=DEFAULT_TESSERACT_LANGUAGE,
        help=f"Tesseract language pack (default: {DEFAULT_TESSERACT_LANGUAGE})",
    )
    ev.add_argument(
        "--model",
        default=None,
        help="Kraken .mlmodel path (default: the model flagged in models/manifest.json)",
    )
    ev.add_argument(
        "--baseline",
        default=None,
        help=(
            "JSON file of {script: {cer, wer}} reviewed baselines. Exit 1 if one is exceeded; "
            "exit 2 if none is, but a script that was evaluated has no entry"
        ),
    )
    ev.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="allowed CER/WER drift above the baseline before it counts as a regression",
    )
    ev.add_argument("--json", action="store_true", help="emit JSON on stdout")
    ev.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Pin diagnostics to stderr before anything can log. Skipping this left
    # structlog on its default PrintLogger, which writes to stdout — pipeline
    # log lines then appeared *ahead of* the payload under --json and broke
    # the "--json | jq is safe" contract this module documents.
    try:
        from omniocr.infrastructure.logging import configure_logging

        configure_logging("omniocr-cli", stream=sys.stderr)
    except ImportError:
        pass  # structlog is a dev-only extra; a base install just logs less
    try:
        exit_code: int = args.func(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_FAILURE
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
