"""Locate Aadi's Hermes Agent install.

Hermes keeps its own Python and dependencies, so aadi-brain never imports it.
``hermes_worker.py`` runs under Hermes's interpreter instead.

Two layouts exist:
* current installer (v0.23+): a bare interpreter in ``<home>/tools/python-*/``
  plus ``hermes_bootstrap`` in the source folder, which selects the dependency
  environment at import time;
* older installs: a classic ``<home>/hermes-agent/venv``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_VERSION_RE = re.compile(r'^__version__\s*(?::\s*str\s*)?=\s*["\']([^"\']+)["\']', re.MULTILINE)
_TAG_RE = re.compile(r"v?(\d+\.\d+\.\d+)")


@dataclass(frozen=True, slots=True)
class HermesInstall:
    home: Path
    source_dir: Path
    python: Path
    version: str | None


def _interpreter(home: Path, source_dir: Path) -> Path | None:
    for candidate in (source_dir / "venv" / "Scripts" / "python.exe", source_dir / "venv" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    bundled = sorted((home / "tools").glob("python-*/python.exe"), reverse=True)
    return bundled[0] if bundled else None


def _version(source_dir: Path) -> str | None:
    # v0.23+ keeps the real version in the install stamp; pyproject says 0.0.0.
    stamp = source_dir / "install-stamp.json"
    if stamp.is_file():
        try:
            data = json.loads(stamp.read_text(encoding="utf-8"))
            found = data.get("displayVersion") or data.get("baseVersion")
            if found:
                return str(found)
        except (OSError, ValueError):
            pass
    init = source_dir / "hermes_cli" / "__init__.py"
    if init.is_file():
        match = _VERSION_RE.search(init.read_text(encoding="utf-8", errors="replace"))
        if match:
            return match.group(1)
    pyproject = source_dir / "pyproject.toml"
    if pyproject.is_file():
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
        if match and match.group(1) != "0.0.0":
            return match.group(1)
    head = source_dir / ".git" / "HEAD"
    if head.is_file():
        match = _TAG_RE.search(head.read_text(encoding="utf-8", errors="replace"))
        if match:
            return match.group(1)
    return None


def find_hermes(home: Path) -> HermesInstall | None:
    """Return the install inside ``home`` (Aadi's HERMES_HOME), or None."""
    source_dir = home / "hermes-agent"
    if not (source_dir / "run_agent.py").is_file():
        return None
    python = _interpreter(home, source_dir)
    if python is None:
        return None
    return HermesInstall(home=home, source_dir=source_dir, python=python, version=_version(source_dir))
