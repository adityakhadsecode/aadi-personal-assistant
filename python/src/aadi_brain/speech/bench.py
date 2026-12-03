"""Speech round trip: Phonon speaks a sentence, Parakeet transcribes it.

Measures what the voice loop cares about: time to first audio, synthesis
speed, transcription latency, and whether the words survive (word error rate).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Settings
from .audio import word_error_rate, write_wav
from .stt_parakeet import ParakeetSTT
from .tts_phonon import PhononTTS

SENTENCES = (
    "Sure, I opened Notepad for you.",
    "Your battery is at 84 percent and charging.",
    "There are 458 files in your Downloads folder.",
    "I set a timer for ten minutes, and I will remind you when it ends.",
    "Tomorrow looks cloudy in Mumbai, with a high of 31 degrees.",
    "Should I delete the old screenshots from your desktop?",
)


@dataclass
class BenchRow:
    text: str
    heard: str
    first_audio_ms: float
    synth_s: float
    audio_s: float
    stt_ms: float
    wer: float

    @property
    def tts_rtf(self) -> float:
        return self.synth_s / self.audio_s if self.audio_s else 0.0

    @property
    def stt_rtf(self) -> float:
        return self.stt_ms / 1000 / self.audio_s if self.audio_s else 0.0


@dataclass
class BenchResult:
    tts_load_s: float
    stt_load_s: float
    warm_up_s: float
    rows: list[BenchRow]


def run_bench(settings: Settings, *, save_dir: Path | None = None, sentences=SENTENCES) -> BenchResult:
    t = time.perf_counter()
    tts = PhononTTS(settings.speech.tts)
    tts_load = time.perf_counter() - t
    t = time.perf_counter()
    stt = ParakeetSTT(settings.speech.stt)
    stt_load = time.perf_counter() - t
    t = time.perf_counter()
    tts.warm_up()
    stt.warm_up()
    warm = time.perf_counter() - t

    rows: list[BenchRow] = []
    for i, text in enumerate(sentences):
        chunks: list[np.ndarray] = []
        start = time.perf_counter()
        first = None
        for chunk in tts.stream(text):
            if first is None:
                first = time.perf_counter() - start
            chunks.append(chunk)
        synth = time.perf_counter() - start
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            write_wav(save_dir / f"bench_{i + 1}.wav", audio, tts.sample_rate)

        start = time.perf_counter()
        heard = stt.transcribe(audio, tts.sample_rate)
        stt_ms = (time.perf_counter() - start) * 1000
        rows.append(
            BenchRow(
                text=text,
                heard=heard,
                first_audio_ms=(first or 0) * 1000,
                synth_s=synth,
                audio_s=len(audio) / tts.sample_rate,
                stt_ms=stt_ms,
                wer=word_error_rate(text, heard),
            )
        )
    return BenchResult(tts_load_s=tts_load, stt_load_s=stt_load, warm_up_s=warm, rows=rows)
