"""Enforce the dependency rule mechanically, so architecture can't silently drift.

Two rules, each one a violation this repo actually shipped at some point:

1. Inside the core, a layer imports only itself and the layers further in
   (``ALLOWED_LAYERS``). An application layer that reaches for a concrete
   adapter is no longer testable without it.
2. ``editions`` import only what ``ALLOWED_IN_EDITIONS`` lists. They compose via
   ``omniocr.composition``. This one is the reason the check exists: all three
   editions once hand-wired their own pipelines, which silently dropped the
   resilience wrappers and the VLM grounding guard, and left the desktop UI
   with no recognition engine at all.

Both are lists of what is allowed, so a new adapter is refused until someone
decides otherwise. Imports are read from the syntax tree, so every form counts:
``import a.b``, ``from a import b``, relative ones, and those inside functions.

Documentation asserts these rules; only a gate keeps them true.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_INNER = frozenset({"domain", "ports", "application"})
_OUTER = _INNER | {"infrastructure", "composition", "interfaces"}

ALLOWED_LAYERS: dict[str, frozenset[str]] = {
    "domain": frozenset({"domain"}),
    "ports": frozenset({"domain", "ports"}),
    "application": _INNER,
    "infrastructure": _INNER | {"infrastructure"},
    "composition": _INNER | {"infrastructure", "composition"},
    "interfaces": _OUTER,
    "testing": _OUTER | {"testing"},
}

# The infrastructure modules here are edition-level concerns (settings,
# observability, persistence choice, upload validation, output format) rather
# than recognition wiring.
ALLOWED_IN_EDITIONS = (
    "omniocr.domain",
    "omniocr.ports",
    "omniocr.composition",
    "omniocr.application.metrics",
    "omniocr.application.pipeline",
    "omniocr.application.proofreading",
    "omniocr.application.structure",
    "omniocr.infrastructure.atomic_write",
    "omniocr.infrastructure.config",
    "omniocr.infrastructure.corrections_store",
    "omniocr.infrastructure.exporters",
    "omniocr.infrastructure.logging",
    "omniocr.infrastructure.prometheus_metrics",
    "omniocr.infrastructure.review",
    "omniocr.infrastructure.security",
    "omniocr.infrastructure.session_store",
)


def imported_names(source: str, package: str) -> Iterator[tuple[int, str]]:
    """``(line, dotted name)`` for each import; ``package`` resolves relative ones.

    ``from a import b`` gives ``a.b``: ``b`` may be a module, and when it is a
    class its prefix still says which module it comes from.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parent = parts[: len(parts) - node.level + 1]
                base = ".".join([*parent, *([node.module] if node.module else [])])
            for alias in node.names:
                yield node.lineno, f"{base}.{alias.name}"


def _core_imports(folder: Path, base: Path) -> Iterator[tuple[Path, int, str]]:
    """Every import of the core under ``folder``; package names start at ``base``."""
    for path in sorted(folder.rglob("*.py")):
        package = ".".join(path.parent.relative_to(base).parts)
        for line, name in imported_names(path.read_text(encoding="utf-8"), package):
            if name.split(".")[0] == "omniocr":
                yield path, line, name


def _within(name: str, module: str) -> bool:
    return name == module or name.startswith(f"{module}.")


def find_problems(root: Path) -> list[str]:
    problems: list[str] = []

    source_root = root / "packages" / "omniocr" / "src"
    for folder in sorted(path for path in (source_root / "omniocr").iterdir() if path.is_dir()):
        allowed = ALLOWED_LAYERS.get(folder.name)
        if allowed is None:
            if any(folder.rglob("*.py")):
                problems.append(f"{folder.relative_to(root)}: not listed in ALLOWED_LAYERS")
            continue
        for path, line, name in _core_imports(folder, source_root):
            layer = name.split(".")[1] if "." in name else ""
            if layer in ALLOWED_LAYERS and layer not in allowed:
                problems.append(
                    f"dependency rule: {path.relative_to(root)}:{line}: {name}\n"
                    f"    → {folder.name} may import only {', '.join(sorted(allowed))}; "
                    "inject the rest through a port"
                )

    for path, line, name in _core_imports(root / "editions", root):
        if not any(_within(name, module) for module in ALLOWED_IN_EDITIONS):
            problems.append(
                f"edition composition: {path.relative_to(root)}:{line}: {name}\n"
                "    → compose via omniocr.composition, do not wire adapters in an edition"
            )
    return problems


def main() -> int:
    problems = find_problems(ROOT)
    if problems:
        print("Layering check FAILED:\n", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print("Layering check passed: domain pure, dependencies inward, editions composed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
