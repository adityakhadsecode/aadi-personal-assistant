"""Small audio helpers: mono float32 WAV I/O and word error rate."""

from __future__ import annotations

import re
import wave
from pathlib import Path

import numpy as np


def write_wav(path: str | Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 PCM (-1..1) as 16-bit WAV."""
    data = np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes((data * 32767).astype("<i2").tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as mono float32. Channels are averaged."""
    with wave.open(str(path), "rb") as src:
        if src.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels = src.getnchannels()
        rate = src.getframerate()
        raw = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    pcm = raw.astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, rate


def resample(pcm: np.ndarray, src_rate: int, dst_rate: int, *, taps_per_phase: int = 24) -> np.ndarray:
    """Rational resampling with a windowed-sinc low-pass (good enough for speech
    and tests; the live audio path resamples in aadi-core)."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if src_rate == dst_rate or len(pcm) == 0:
        return pcm
    g = np.gcd(src_rate, dst_rate)
    up, down = dst_rate // g, src_rate // g
    cutoff = 0.5 / max(up, down)  # cycles per sample at the upsampled rate
    n = taps_per_phase * max(up, down)
    t = np.arange(-n, n + 1)
    taps = 2 * cutoff * np.sinc(2 * cutoff * t) * np.kaiser(len(t), 8.0) * up
    stuffed = np.zeros(len(pcm) * up, dtype=np.float32)
    stuffed[::up] = pcm
    filtered = np.convolve(stuffed, taps.astype(np.float32), mode="same")
    return filtered[::down].astype(np.float32)


_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("%", " percent"))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance divided by the reference length."""
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)
