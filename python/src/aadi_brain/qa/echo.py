"""Open-speaker echo check on the real hardware.

Aadi says a ~15 s passage through the real speakers while aadi-core records
the real mic. Barge-in is off for the run, so the whole passage plays; the
recording is then replayed offline through Silero and the barge-in rules to
find out whether, and how often, Aadi would have cut itself off. Utterances the
core picks up after the passage (the echo tail) go through the echo guard.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..speech.audio import read_wav, resample
from ..voice.link import CoreError, CoreProcess, connect_core, find_core_binary
from ..voice.loop import ECHO_TAIL_S, is_echo
from .runner import QALink

ECHO_TEXT = (
    "This is Aadi, checking how much of my own voice the microphone picks up. "
    "I will keep talking for a few more seconds, the way I would during a longer answer, "
    "so that the echo can be measured from start to finish. "
    "Nothing needs to be done while this plays. That is all, thank you."
)
AMBIENT_S = 3.0  # also the time to read which speaker is about to be used (Ctrl+C cancels)
TAIL_S = 2.0
FOUND_CORRELATION = 0.2  # normalized cross-correlation that counts as a clear echo
QUIET_RMS = 1e-4  # -80 dBFS: below this the mic window is (near) digital silence


@dataclass
class EchoResult:
    speaker: str
    mic: str
    mic_wav: Path
    played_s: float
    volume: str = ""  # the default speaker's volume, when that is the one used
    room_db: float = -90.0
    during_db: float = -90.0
    correlation: float = 0.0
    silent_pct: float = 0.0  # exact digital silence while Aadi talked (a gated or echo-cancelled mic)
    speech_pct: float = 0.0  # share of VAD frames during the passage at or above the threshold
    barge_ins: list[float] = field(default_factory=list)  # seconds into the passage
    tail: list[tuple[str, bool]] = field(default_factory=list)  # (transcript, caught by the echo guard)

    @property
    def found(self) -> bool:
        return self.correlation >= FOUND_CORRELATION and self.during_db > self.room_db + 3


def dbfs(pcm: np.ndarray) -> float:
    if len(pcm) == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
    return max(-90.0, 20 * np.log10(rms)) if rms > 0 else -90.0


def find_echo(mic: np.ndarray, ref: np.ndarray, lo: int = 0, hi: int | None = None) -> tuple[int, float]:
    """Where ``ref`` best lines up inside ``mic`` (sample offset, searched in
    ``lo..hi``) and how well (normalized cross-correlation, 0..1). Windows of
    near digital silence score 0: dividing by their tiny energy means nothing."""
    if len(mic) < len(ref) or len(ref) == 0:
        return lo, 0.0
    n = 1 << int(np.ceil(np.log2(len(mic) + len(ref))))
    spec = np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref, n))
    xcorr = np.fft.irfft(spec, n)[: len(mic) - len(ref) + 1]
    energy = np.concatenate([[0.0], np.cumsum(np.square(mic, dtype=np.float64))])
    window_energy = energy[len(ref) :] - energy[: len(energy) - len(ref)]
    score = np.abs(xcorr) / (np.sqrt(np.maximum(window_energy, 1e-12)) * np.linalg.norm(ref))
    score[window_energy < QUIET_RMS**2 * len(ref)] = 0.0
    hi = len(score) if hi is None else min(hi, len(score))
    lo = min(max(0, lo), hi - 1)
    lag = lo + int(np.argmax(score[lo:hi]))
    return lag, float(score[lag])


def run_vad(settings: Settings, wav: Path) -> dict[str, Any]:
    """`aadi-core vad --over-reply --json`: per-frame speech probabilities and
    where a barge-in would have fired."""
    binary = find_core_binary(settings)
    if binary is None:
        raise CoreError("aadi-core is not built: run `cargo build --release` in rust/")
    out = subprocess.run(
        [str(binary), "--config", str(settings.config_path), "vad", "--over-reply", "--json", str(wav)],
        capture_output=True, text=True, timeout=120, check=True,
    )  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])


def default_speaker_volume() -> str:
    try:
        from ..tools.media import volume

        return volume({"action": "get"}).removeprefix("Volume is ").rstrip(".")
    except Exception:  # noqa: BLE001 (only for the report)
        return ""


async def run_echo(
    settings: Settings,
    *,
    tts,
    stt,
    out_dir: Path,
    speaker: str | None = None,
    mic: str | None = None,
    text: str = ECHO_TEXT,
    notice: Callable[[str], None] = print,
) -> EchoResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    mic_wav = out_dir / "echo-mic.wav"
    voice = np.concatenate([chunk for chunk in tts.stream(text)])
    args = ["--headless", "--once", "--no-barge-in", "--mode", "always_on", "--record-mic", str(mic_wav)]
    if speaker:
        args += ["--output", speaker]
    if mic:
        args += ["--input", mic]
    core = await CoreProcess.start(settings, args)
    link: QALink | None = None
    utterances: list[np.ndarray] = []
    try:
        link = await connect_core(settings, core, link_cls=QALink)
        assert isinstance(link, QALink)
        result = EchoResult(speaker=link.hello.output, mic=link.hello.input, mic_wav=mic_wav, played_s=len(voice) / tts.sample_rate)
        if not speaker:
            result.volume = default_speaker_volume()
        notice(
            f"Speaker: {result.speaker}" + (f" at {result.volume}" if result.volume else "")
            + f". Playing in {AMBIENT_S:.0f} seconds (Ctrl+C cancels)..."
        )  # fmt: skip

        async def collect() -> None:
            current: list[np.ndarray] | None = None
            async for event in link.events():
                if isinstance(event, np.ndarray):
                    if current is not None:
                        current.append(event)
                elif event.get("type") == "speech_start":
                    current = []
                elif event.get("type") == "speech_end" and current is not None:
                    utterances.append(np.concatenate(current) if current else np.zeros(0, np.float32))
                    current = None

        reader = asyncio.create_task(collect())
        await asyncio.sleep(AMBIENT_S)
        t0 = time.perf_counter()
        await link.play_start(1)
        step = tts.sample_rate // 10
        for i in range(0, len(voice), step):
            await link.send_audio(voice[i : i + step])
        await link.play_end(1)
        await link.wait_for("core", "play_done", t0, result.played_s + 15)
        await asyncio.sleep(TAIL_S)
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
    finally:
        if link is not None:
            await link.shutdown()
            with contextlib.suppress(Exception):
                await link.aclose()
        await core.stop(grace_s=3.0)

    spoken = text
    for pcm in utterances:
        heard = (await stt.atranscribe(pcm, 16000)).strip()
        if heard:
            # Utterances right after the passage: in the voice loop they fall in the echo window.
            result.tail.append((heard, is_echo(heard, spoken)))

    rec, rate = read_wav(mic_wav)
    ref = resample(voice, tts.sample_rate, rate)
    # The passage went out AMBIENT_S after the connection; the recording began a
    # little before it (core start-up), plus output and acoustic delay.
    lo = int(AMBIENT_S * rate)
    lag, corr = find_echo(rec, ref, lo, lo + 3 * rate)
    result.correlation = corr
    if corr == 0.0:
        lag = lo + rate // 2  # nothing to align: assume a typical start-up time
    room = rec[: max(0, lag - rate // 5)]
    result.room_db = dbfs(room[-int((AMBIENT_S - 0.5) * rate) :] if len(room) else room)
    during = rec[lag : lag + len(ref)]
    result.during_db = dbfs(during)
    result.silent_pct = 100.0 * float(np.mean(during == 0.0)) if len(during) else 0.0

    vad = run_vad(settings, mic_wav)
    frame_s = vad["frame_ms"] / 1000
    start_s, end_s = lag / rate, (lag + len(ref)) / rate
    probs = vad["probs"]
    inside = [p for i, p in enumerate(probs) if start_s <= i * frame_s < end_s]
    result.speech_pct = 100.0 * sum(p >= vad["threshold"] for p in inside) / max(1, len(inside))
    result.barge_ins = [
        round(ev["audio_from"] - start_s, 2)
        for ev in vad["events"]
        if ev["type"] == "start" and ev.get("barge_in") and start_s - 0.5 <= ev["audio_from"] <= end_s + ECHO_TAIL_S
    ]
    return result


def describe(result: EchoResult) -> list[str]:
    lines = [
        f"speaker: {result.speaker}" + (f" (volume {result.volume})" if result.volume else ""),
        f"mic:     {result.mic}",
        f"played {result.played_s:.1f} s of Aadi's voice; mic recording: {result.mic_wav}",
        f"room level {result.room_db:.0f} dBFS; mic level while Aadi talked {result.during_db:.0f} dBFS "
        f"({result.during_db - result.room_db:+.0f} dB)",
    ]
    if result.silent_pct >= 50:
        lines.append(
            f"the mic sent exact digital silence {result.silent_pct:.0f}% of the time while Aadi talked "
            "(its own noise gate or echo cancelling removed the speaker sound)"
        )
    if result.found:
        lines.append(f"echo: Aadi's voice is clearly in the mic signal (correlation {result.correlation:.2f})")
    else:
        lines.append(f"echo: not found in the mic signal (correlation {result.correlation:.2f})")
    lines.append(f"VAD: {result.speech_pct:.0f}% of frames during the passage look like speech")
    if result.barge_ins:
        first = result.barge_ins[0]
        lines.append(
            f"with barge-in on, Aadi would have cut itself off {first:.1f} s into the passage "
            f"({len(result.barge_ins)} trigger{'s' if len(result.barge_ins) != 1 else ''} in {result.played_s:.0f} s)"
        )
    else:
        lines.append("with barge-in on, Aadi would not have cut itself off")
    for heard, caught in result.tail:
        lines.append(f"after the passage the core picked up {heard!r}: {'dropped by the echo guard' if caught else 'NOT caught by the echo guard'}")
    if result.barge_ins:
        lines.append(
            "verdict: on this speaker, keep Aadi from hearing itself: push to talk (default), a headset, "
            "or [vad] barge_in = false for always on / wake word"
        )
    else:
        at = f" at {result.volume}" if result.volume else " at this volume"
        lines.append(f"verdict: barge-in by voice is safe on this speaker{at}; louder playback can change that")
    return lines
