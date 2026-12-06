"""Runs QA scenarios end to end: a fresh aadi-core per scenario (fake mic fed
over the socket, virtual speaker recorded), the real voice loop, STT, TTS and
agent."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..agent.backends import AgentBackend
from ..config import Settings
from ..log import get_logger
from ..speech.audio import read_wav, word_error_rate
from ..voice.link import CoreLink, CoreProcess, connect_core
from ..voice.loop import VoiceLoop
from .clips import Clip, ClipMaker, sound_regions
from .scenarios import BargeIn, Run, Scenario, Step

log = get_logger("qa")

SCENARIO_TIMEOUT_S = 150.0
IDLE_TIMEOUT_S = 90.0


class QAError(Exception):
    pass


class QALink(CoreLink):
    """A core link that timestamps the traffic the QA checks need."""

    def __init__(self, ws, hello) -> None:
        super().__init__(ws, hello)
        self.log: list[tuple[float, str, dict[str, Any]]] = []
        self.changed = asyncio.Event()

    def _note(self, who: str, msg: dict[str, Any]) -> None:
        self.log.append((time.perf_counter(), who, msg))
        self.changed.set()

    async def events(self):
        async for event in super().events():
            if isinstance(event, dict):
                self._note("core", event)
            yield event

    async def play_start(self, reply_id: int) -> None:
        self._note("brain", {"type": "play_start", "id": reply_id})
        await super().play_start(reply_id)

    async def listen(self, timeout_s: float | None = None) -> None:
        self._note("brain", {"type": "listen"})
        await super().listen(timeout_s)

    def seen(self, who: str, kind: str, since: float, **match: Any) -> float | None:
        """Time of the first message of this kind after ``since``, or None."""
        for t, w, msg in self.log:
            if t >= since and w == who and msg.get("type") == kind and all(msg.get(k) == v for k, v in match.items()):
                return t
        return None

    async def wait_for(self, who: str, kind: str, since: float, timeout: float, **match: Any) -> float:
        async with asyncio.timeout(timeout):
            while (t := self.seen(who, kind, since, **match)) is None:
                self.changed.clear()
                await self.changed.wait()
        return t


@dataclass
class _Context:
    link: QALink
    loop: VoiceLoop
    clips: dict[str, Clip]
    injected: list[tuple[float, Clip]] = field(default_factory=list)
    last_action: float = 0.0


async def _wait_idle(ctx: _Context) -> None:
    deadline = time.monotonic() + IDLE_TIMEOUT_S
    calm = 0
    while calm < 3:  # 150 ms in a row
        if time.monotonic() > deadline:
            raise QAError(f"Aadi never went quiet (state {ctx.loop.state})")
        calm = calm + 1 if ctx.loop.quiet() and ctx.loop.state == "idle" else 0
        await asyncio.sleep(0.05)


async def _wait_step(ctx: _Context, step: Step) -> None:
    if step.when == "idle":
        await _wait_idle(ctx)
    elif step.when == "speaking":
        started = await ctx.link.wait_for("brain", "play_start", ctx.last_action, IDLE_TIMEOUT_S)
        await asyncio.sleep(max(0.0, started + step.after_s - time.perf_counter()))
        return
    elif step.when == "mic_open":
        await ctx.link.wait_for("core", "mic", ctx.last_action, 15.0, open=True)
    await asyncio.sleep(step.after_s)


async def _drive(ctx: _Context, steps: tuple[Step, ...]) -> None:
    for step in steps:
        await _wait_step(ctx, step)
        if step.key:
            ctx.last_action = time.perf_counter()
            await ctx.link.test_key(step.key)
            continue
        clip = ctx.clips[step.say]
        if step.hold:
            await ctx.link.test_key("down")
            await asyncio.sleep(0.15)
        t = time.perf_counter()
        ctx.last_action = t
        await ctx.link.test_say(clip.path)
        ctx.injected.append((t, clip))
        if step.hold:
            await asyncio.sleep(clip.seconds + 0.3)
            await ctx.link.test_key("up")
        if step.heard:
            try:
                await ctx.link.wait_for("core", "speech_end", t, clip.seconds + 6.0)
            except TimeoutError as exc:
                raise QAError(f"the core never heard {step.say!r}") from exc
        else:
            await asyncio.sleep(clip.seconds + 0.5)


def _barge_ins(ctx: _Context) -> list[BargeIn]:
    out = []
    for t, who, msg in ctx.link.log:
        if who != "core" or msg.get("type") != "barge_in":
            continue
        before = [(ti, c) for ti, c in ctx.injected if ti <= t]
        if before:
            ti, clip = before[-1]
            out.append(BargeIn(reaction_ms=(t - (ti + clip.onset_s)) * 1000, played_ms=int(msg.get("played_ms") or 0)))
    return out


async def _check_heard(run: Run, stt) -> None:
    """Compare the cut turn's history with what the virtual speaker really played."""
    cut = next((t for t in run.turns if t.interrupted), None)
    if cut is None or not run.barge_ins or run.recording is None or not run.recording.is_file():
        return
    pcm, rate = read_wav(run.recording)
    regions = sound_regions(pcm, rate)
    if not regions:
        run.heard_check = (1.0, "")
        return
    start = regions[0][0]
    end = start + run.barge_ins[0].played_ms / 1000
    piece = pcm[int(start * rate) : int(end * rate)]
    said = await stt.atranscribe(piece, rate)
    run.heard_check = (word_error_rate(said, cut.heard), said)


async def run_scenario(
    scenario: Scenario,
    *,
    settings: Settings,
    backend: AgentBackend,
    stt,
    tts,
    clip_maker: ClipMaker,
    out_dir: Path,
    ui: Callable[[str], None] | None = None,
) -> Run:
    run = Run()
    started = time.perf_counter()
    clips = {step.say: clip_maker.clip(step.say) for step in scenario.steps if step.say}
    out_dir.mkdir(parents=True, exist_ok=True)
    run.recording = out_dir / f"{scenario.name}-speaker.wav"
    core_args = [
        "--headless", "--once", "--mic-feed", "--null-output",
        "--record-output", str(run.recording), "--mode", scenario.mode,
    ]  # fmt: skip
    core = await CoreProcess.start(settings, core_args)
    link: QALink | None = None

    def say(line: str) -> None:
        run.lines.append(line)
        if ui:
            ui(line)

    try:
        link = await connect_core(settings, core, link_cls=QALink)
        assert isinstance(link, QALink)
        loop = VoiceLoop(
            link, stt, tts, backend,
            name=settings.assistant.name, ui=say, max_turns=scenario.turns, mode=link.hello.mode,
            wake_word=settings.activation.wake_word, listen_timeout_s=settings.activation.listen_timeout_s,
        )  # fmt: skip
        ctx = _Context(link, loop, clips, last_action=time.perf_counter())
        loop_task = asyncio.create_task(loop.run())
        driver = asyncio.create_task(_drive(ctx, scenario.steps))
        try:
            async with asyncio.timeout(SCENARIO_TIMEOUT_S):
                done, _ = await asyncio.wait({loop_task, driver}, return_when=asyncio.FIRST_EXCEPTION)
                if driver in done and driver.exception() is not None:
                    raise driver.exception()
                if loop_task in done and loop_task.exception() is not None:
                    raise loop_task.exception()
                await loop_task  # the driver is done; wait for the last turn
        except TimeoutError:
            run.error = f"timed out after {SCENARIO_TIMEOUT_S:.0f} s ({len(loop.history)} of {scenario.turns} turns)"
        except Exception as exc:  # noqa: BLE001 (a failed scenario must not stop the others)
            run.error = f"{type(exc).__name__}: {exc}"
            log.warning("scenario %s failed", scenario.name, exc_info=True)
        finally:
            for task in (driver, loop_task):
                task.cancel()
            await asyncio.gather(driver, loop_task, return_exceptions=True)
        run.turns = list(loop.history)
        run.ignored = list(loop.ignored)
        run.listens = sum(1 for _, who, msg in link.log if who == "brain" and msg.get("type") == "listen")
        run.barge_ins = _barge_ins(ctx)
    finally:
        if link is not None:
            await link.shutdown()
            with contextlib.suppress(Exception):
                await link.aclose()
        await core.stop(grace_s=3.0)
    await _check_heard(run, stt)
    run.seconds = time.perf_counter() - started
    return run


def evaluate(scenario: Scenario, run: Run) -> list[tuple[str, bool, str]]:
    results = []
    for label, test in scenario.checks:
        try:
            ok, detail = test(run)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"check failed: {exc}"
        results.append((label, ok, detail))
    return results


def turn_timings(run: Run) -> list[str]:
    out = []
    for i, t in enumerate(run.turns, 1):
        m = t.marks
        fmt = lambda k: f"{m[k]:.0f} ms" if k in m else "-"  # noqa: E731
        out.append(
            f"turn {i}: transcript {t.stt_ms:.0f} ms{' (started early)' if t.early_stt else ''}, "
            f"first token {fmt('first_token')}, first audio {fmt('first_audio')} after end of speech"
            + (f", tools {', '.join(t.tools)}" if t.tools else "")
            + (" [cut off]" if t.interrupted else "")
        )
    for b in run.barge_ins:
        out.append(f"barge-in: speaker stopped {b.reaction_ms:.0f} ms after the user started, {b.played_ms} ms into the reply")
    return out


def as_dict(scenario: Scenario, run: Run, checks: list[tuple[str, bool, str]]) -> dict[str, Any]:
    return {
        "scenario": scenario.name,
        "mode": scenario.mode,
        "passed": not run.error and all(ok for _, ok, _ in checks),
        "error": run.error,
        "seconds": round(run.seconds, 1),
        "checks": [{"check": label, "ok": ok, "detail": detail} for label, ok, detail in checks],
        "turns": [
            {
                "request": t.text,
                "reply": t.heard,
                "source": t.source,
                "tools": t.tools,
                "interrupted": t.interrupted,
                "stt_ms": round(t.stt_ms),
                "early_stt": t.early_stt,
                **{f"{k}_ms": round(v) for k, v in t.marks.items()},
            }
            for t in run.turns
        ],
        "barge_ins": [{"reaction_ms": round(b.reaction_ms), "played_ms": b.played_ms} for b in run.barge_ins],
        "ignored": [{"why": w, "text": text} for w, text in run.ignored],
        "heard_check": None if run.heard_check is None else {"wer": round(run.heard_check[0], 3), "recording_says": run.heard_check[1]},
        "recording": str(run.recording) if run.recording else None,
    }


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")
