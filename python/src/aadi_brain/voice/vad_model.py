"""The Silero VAD model file that aadi-core loads.

aadi-core has no downloader of its own, so the brain fetches the model once
into ``%LOCALAPPDATA%\\aadi\\models`` and checks its SHA-256.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from ..config import Settings
from ..log import get_logger

log = get_logger("vad-model")

MODEL_FILE = "silero_vad_v6.2.3.onnx"  # must match vad::MODEL_FILE in rust/src/vad.rs
MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.3/src/silero_vad/data/silero_vad.onnx"
MODEL_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


class VadModelError(Exception):
    pass


def default_model_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "aadi" / "models" / MODEL_FILE


def model_path(settings: Settings) -> Path:
    custom = settings.vad.model.strip()
    return Path(custom) if custom else default_model_path()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_vad_model(settings: Settings) -> Path:
    """Return the model path, downloading the default model if it is missing."""
    path = model_path(settings)
    if path.is_file():
        return path
    if settings.vad.model.strip():
        raise VadModelError(f"[vad].model points to a missing file: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    log.info("downloading Silero VAD from %s", MODEL_URL)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, tmp.open("wb") as out:  # noqa: S310 (fixed https URL)
            while block := resp.read(1 << 16):
                out.write(block)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise VadModelError(f"could not download the Silero VAD model: {exc}") from exc
    got = _sha256(tmp)
    if got != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise VadModelError(f"the downloaded VAD model has the wrong checksum ({got}); not using it")
    tmp.replace(path)
    log.info("saved Silero VAD to %s", path)
    return path
