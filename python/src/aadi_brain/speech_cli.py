"""`aadi-brain say | hear | voices | speech-bench`: try the speech models by hand.

Kept apart from cli.py so text chat never imports the speech packages.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .config import Settings
from .log import get_logger
from .speech import SpeechError

log = get_logger("speech")


def run(args: argparse.Namespace, settings: Settings) -> int:
    try:
        if args.command == "say":
            return _say(settings, args.text, Path(args.out) if args.out else None)
        if args.command == "hear":
            return _hear(settings, Path(args.wav))
        if args.command == "voices":
            return _voices(settings)
        return _bench(settings, Path(args.save_dir) if args.save_dir else None)
    except SpeechError as exc:
        print(f"speech error: {exc}", file=sys.stderr)
        return 1


def _say(settings: Settings, text: str, out: Path | None) -> int:
    from .speech.audio import write_wav
    from .speech.tts_phonon import PhononTTS

    t = time.perf_counter()
    tts = PhononTTS(settings.speech.tts)
    load = time.perf_counter() - t
    chunks, first = [], None
    t = time.perf_counter()
    for chunk in tts.stream(text):
        first = first if first is not None else time.perf_counter() - t
        chunks.append(chunk)
    synth = time.perf_counter() - t
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    seconds = len(audio) / tts.sample_rate
    print(
        f"voice {tts.voice} | load {load:.1f}s | first audio {(first or 0) * 1000:.0f} ms (cold) | "
        f"{seconds:.2f}s of audio in {synth:.2f}s"
    )
    if out:
        write_wav(out, audio, tts.sample_rate)
        print(f"saved {out}")
        return 0
    _play(audio, tts.sample_rate)
    return 0


def _play(audio: np.ndarray, sample_rate: int) -> None:
    """Test playback through the default device. The voice loop plays through aadi-core."""
    from .speech.audio import write_wav

    if sys.platform != "win32":
        print("(playback here is Windows-only; use --out)")
        return
    import winsound

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "say.wav"
        write_wav(path, audio, sample_rate)
        winsound.PlaySound(str(path), winsound.SND_FILENAME)


def _hear(settings: Settings, wav: Path) -> int:
    from .speech.audio import read_wav
    from .speech.stt_parakeet import ParakeetSTT

    pcm, rate = read_wav(wav)
    t = time.perf_counter()
    stt = ParakeetSTT(settings.speech.stt)
    load = time.perf_counter() - t
    stt.warm_up()
    t = time.perf_counter()
    text = stt.transcribe(pcm, rate)
    took = time.perf_counter() - t
    print(text)
    print(f"  [load {load:.1f}s | {len(pcm) / rate:.2f}s of audio in {took * 1000:.0f} ms]")
    return 0


def _voices(settings: Settings) -> int:
    from .speech.tts_phonon import english_voices

    current = settings.speech.tts.voice.lower()
    for voice in english_voices():
        mark = "*" if str(voice["name"]).lower() == current else " "
        print(f"{mark} {voice['name']:<28} {voice.get('description') or ''}")
    print("\n* = [speech.tts].voice in config.toml")
    return 0


def _bench(settings: Settings, save_dir: Path | None) -> int:
    from .speech.bench import run_bench

    print("Loading Phonon and Parakeet...", flush=True)
    result = run_bench(settings, save_dir=save_dir)
    tts, stt = settings.speech.tts, settings.speech.stt
    print(
        f"loaded: tts {result.tts_load_s:.1f}s ({tts.voice}, {tts.quant}, {tts.threads} threads) | "
        f"stt {result.stt_load_s:.1f}s ({stt.quantization}, {stt.provider}, {stt.threads} threads) | "
        f"warm-up {result.warm_up_s:.1f}s"
    )
    print(f"\n{'first audio':>11} {'tts rtf':>8} {'audio':>6} {'stt':>7} {'stt rtf':>8} {'wer':>5}  heard")
    for r in result.rows:
        print(
            f"{r.first_audio_ms:9.0f}ms {r.tts_rtf:8.2f} {r.audio_s:5.1f}s {r.stt_ms:5.0f}ms "
            f"{r.stt_rtf:8.2f} {r.wer:5.2f}  {r.heard}"
        )
    rows = result.rows
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    summary = (
        f"mean: first audio {mean([r.first_audio_ms for r in rows]):.0f} ms, tts rtf {mean([r.tts_rtf for r in rows]):.2f}, "
        f"stt {mean([r.stt_ms for r in rows]):.0f} ms (rtf {mean([r.stt_rtf for r in rows]):.2f}), "
        f"wer {mean([r.wer for r in rows]):.2f}"
    )
    print("\n" + summary)
    log.info("speech-bench %s", summary)
    if save_dir:
        print(f"WAV files in {save_dir}")
    return 0
