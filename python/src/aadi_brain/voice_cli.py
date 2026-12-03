"""`aadi-brain voice`: talk to Aadi through aadi-core (mic, VAD, speaker)."""

from __future__ import annotations

import argparse
import asyncio
import sys

from .agent.backends import AgentError, HermesBackend, make_backend
from .config import ConfigError, Settings
from .log import get_logger
from .speech import SpeechError
from .voice.link import CoreError, connect_core, start_core
from .voice.loop import VoiceLoop
from .voice.vad_model import VadModelError, ensure_vad_model

log = get_logger("voice-cli")


def run(args: argparse.Namespace, settings: Settings) -> int:
    try:
        model = ensure_vad_model(settings)
    except VadModelError as exc:
        print(f"voice error: {exc}", file=sys.stderr)
        return 1
    log.info("VAD model: %s", model)
    try:
        backend = make_backend(settings)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        return asyncio.run(_main(settings, backend, turns=args.turns, core_args=args.core_arg, spawn=not args.no_spawn))
    except KeyboardInterrupt:
        print()
        return 0


def _load_stt(settings: Settings):
    from .speech.stt_parakeet import ParakeetSTT

    stt = ParakeetSTT(settings.speech.stt)
    stt.warm_up()
    return stt


def _load_tts(settings: Settings):
    from .speech.tts_phonon import PhononTTS

    tts = PhononTTS(settings.speech.tts)
    tts.warm_up()
    return tts


async def _main(settings: Settings, backend, *, turns: int | None, core_args: list[str], spawn: bool) -> int:
    name = settings.assistant.name
    core = None
    link = None
    try:
        if spawn:
            core = await start_core(settings, core_args)
        what = "speech models and Hermes" if isinstance(backend, HermesBackend) else "speech models"
        print(f"Loading {what}...", flush=True)
        stt, tts, _ = await asyncio.gather(
            asyncio.to_thread(_load_stt, settings),
            asyncio.to_thread(_load_tts, settings),
            backend.start(),
        )
        link = await connect_core(settings, core)
        hello = link.hello
        if tts.sample_rate != hello.tts_rate:
            raise CoreError(f"Phonon makes {tts.sample_rate} Hz audio but aadi-core expects {hello.tts_rate} Hz ([audio] tts_sample_rate)")
        print(f"{name} is listening | {backend.label}")
        print(f"  mic: {hello.input} | speaker: {hello.output}")
        print(f"  barge-in: {'on' if hello.barge_in else 'off'} | Ctrl+C quits")
        if settings.activation.mode != "always_on":
            print(f"  (activation mode '{settings.activation.mode}' arrives in Phase 5; listening all the time for now)")
        loop = VoiceLoop(link, stt, tts, backend, name=name, max_turns=turns)
        await loop.run()
        return 0
    except (CoreError, AgentError, SpeechError, OSError) as exc:
        print(f"voice error: {exc}", file=sys.stderr)
        log.warning("voice stopped: %s", exc)
        return 1
    finally:
        if link is not None:
            await link.aclose()
        await backend.aclose()
        if core is not None:
            await core.stop()
