"""User speech for QA: Phonon in a different voice than Aadi's, cached as WAVs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..speech.audio import read_wav, write_wav

# A standard American voice, so the "user" doesn't sound like Aadi (Easton).
USER_VOICE = "Harper"
PAD_S = 0.2


@dataclass(frozen=True, slots=True)
class Clip:
    text: str
    path: Path
    seconds: float
    onset_s: float  # where the speech starts in the file


def frame_rms(pcm: np.ndarray, rate: int, frame_ms: int = 10) -> np.ndarray:
    n = max(1, rate * frame_ms // 1000)
    usable = len(pcm) // n * n
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = np.asarray(pcm[:usable], dtype=np.float32).reshape(-1, n)
    return np.sqrt(np.mean(frames**2, axis=1))


def speech_onset(pcm: np.ndarray, rate: int, *, level: float = 0.02) -> float:
    """Seconds until the first 10 ms frame louder than ``level``."""
    loud = np.flatnonzero(frame_rms(pcm, rate) > level)
    return float(loud[0]) * 0.01 if len(loud) else 0.0


def sound_regions(
    pcm: np.ndarray, rate: int, *, level: float = 0.01, gap_s: float = 0.4, frame_ms: int = 10
) -> list[tuple[float, float]]:
    """Stretches of sound (start, end) in seconds; shorter gaps don't split them."""
    loud = frame_rms(pcm, rate, frame_ms) > level
    step = frame_ms / 1000
    regions: list[tuple[float, float]] = []
    for i in np.flatnonzero(loud):
        t = float(i) * step
        if regions and t - regions[-1][1] <= gap_s:
            regions[-1] = (regions[-1][0], t + step)
        else:
            regions.append((t, t + step))
    return regions


class ClipMaker:
    """Makes (and caches) user utterances with a Phonon TTS instance."""

    def __init__(self, tts, cache_dir: Path) -> None:
        self.tts = tts
        self.cache_dir = cache_dir / str(getattr(tts, "voice", "voice"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def clip(self, text: str) -> Clip:
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
        slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32]
        path = self.cache_dir / f"{slug}-{key}.wav"
        if not path.is_file():
            rate = self.tts.sample_rate
            pad = np.zeros(int(PAD_S * rate), dtype=np.float32)
            write_wav(path, np.concatenate([pad, self.tts.synth(text), pad]), rate)
        pcm, rate = read_wav(path)
        return Clip(text, path, len(pcm) / rate, speech_onset(pcm, rate))
