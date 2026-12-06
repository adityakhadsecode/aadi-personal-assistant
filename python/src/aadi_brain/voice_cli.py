"""`aadi-brain voice`: talk to Aadi through aadi-core (mic, VAD, speaker)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys

from .agent.backends import AgentError, DirectBackend, HermesBackend, make_backend
from .config import ConfigError, Settings, load_settings
from .log import get_logger
from .speech import SpeechError
from .voice.link import CoreError, CoreHello, connect_core, start_core
from .voice.loop import VoiceLoop
from .voice.metrics import FILE_NAME as METRICS_FILE
from .voice.metrics import MetricsLog
from .voice.vad_model import VadModelError, ensure_vad_model
from .voice.wake import WakeWord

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


def _voice_catalog(tts_model: str = "") -> list[dict[str, str]]:
    """Phonon voices for the settings window dropdown."""
    try:
        from .speech.tts_phonon import voices_for_model

        return [
            {k: str(v[k]) for k in ("name", "gender", "description") if v.get(k)}
            for v in voices_for_model(tts_model)
            if v.get("name")
        ]
    except Exception as exc:  # noqa: BLE001
        log.debug("could not load voice catalog: %s", exc)
        return []


def _speech_catalog(tts_model: str = "") -> dict[str, list[dict[str, str]]]:
    """Voices plus selectable STT and TTS models for the settings window."""
    from .speech.stt_parakeet import STT_MODELS
    from .speech.tts_phonon import TTS_MODELS

    return {
        "voices": _voice_catalog(tts_model),
        "stt_models": STT_MODELS,
        "tts_models": TTS_MODELS,
    }


async def _main(settings: Settings, backend, *, turns: int | None, core_args: list[str], spawn: bool) -> int:
    name = settings.assistant.name
    core = None
    link = None
    metrics = None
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
        catalog = await asyncio.to_thread(_speech_catalog, settings.speech.tts.model)
        with contextlib.suppress(CoreError):
            await link.ui_event("catalog", **catalog)
        print(f"{name} is ready | {backend.label}")
        print(f"  mic: {hello.input} | speaker: {hello.output}")
        print(f"  barge-in: {'on' if hello.barge_in else 'off'} | aec: {'on' if hello.aec else 'off'} | Ctrl+C quits")
        for line in activation_help(hello, settings.activation.wake_word, name):
            print(f"  {line}")
        metrics = MetricsLog(
            settings.log_dir / METRICS_FILE,
            {
                "backend": backend.label,
                "mode": hello.mode,
                "barge_in": hello.barge_in,
                "aec": hello.aec,
                "end_of_turn_ms": settings.vad.end_of_turn_silence_ms,
                "scripted": bool(core_args),
            },
        )
        current_settings = settings
        loop: VoiceLoop | None = None

        async def _send_reload_status(state: str, message: str) -> None:
            with contextlib.suppress(CoreError):
                await link.ui_event("reload_status", state=state, message=message)

        async def _reload_settings(changed: list[str]) -> None:
            nonlocal current_settings, backend
            assert loop is not None
            try:
                new_settings = load_settings(current_settings.config_path, load_env=True, override_env=True)
            except ConfigError as exc:
                await _send_reload_status("error", f"Config error: {exc}")
                return

            if "wake word" in changed:
                loop.wake = WakeWord(new_settings.activation.wake_word)
                log.info("reloaded wake word: %r", new_settings.activation.wake_word)

            if "STT model" in changed:
                stt_id = new_settings.speech.stt.model
                await _send_reload_status("loading", f"Downloading & loading STT model ({stt_id})…")
                print(f"  [settings] downloading & loading STT model: {stt_id}", flush=True)
                try:
                    new_stt = await asyncio.to_thread(_load_stt, new_settings)
                except SpeechError as exc:
                    await _send_reload_status("error", f"STT model failed: {exc}")
                    return
                loop.stt = new_stt
                print(f"  [settings] STT ready: {stt_id}", flush=True)

            if "TTS model" in changed or "voice" in changed:
                tts_id = new_settings.speech.tts.model
                msg = (
                    f"Downloading & loading TTS model ({tts_id})…"
                    if "TTS model" in changed
                    else f"Applying voice ({new_settings.speech.tts.voice})…"
                )
                await _send_reload_status("loading", msg)
                if "TTS model" in changed:
                    print(f"  [settings] downloading & loading TTS model: {tts_id}", flush=True)
                try:
                    new_tts = await asyncio.to_thread(_load_tts, new_settings)
                except SpeechError as exc:
                    await _send_reload_status("error", f"TTS failed: {exc}")
                    return
                if new_tts.sample_rate != hello.tts_rate:
                    await _send_reload_status(
                        "error",
                        f"TTS model uses {new_tts.sample_rate} Hz but core expects {hello.tts_rate} Hz.",
                    )
                    return
                loop.tts = new_tts
                if "TTS model" in changed:
                    new_cat = await asyncio.to_thread(_speech_catalog, tts_id)
                    with contextlib.suppress(CoreError):
                        await link.ui_event("catalog", **new_cat)
                    print(f"  [settings] TTS ready: {tts_id} (voice {new_tts.voice})", flush=True)

            if "model" in changed:
                await _send_reload_status(
                    "loading",
                    f"Switching AI model ({new_settings.agent.backend} / {new_settings.llm.provider})…",
                )
                try:
                    new_backend = make_backend(new_settings)
                    await new_backend.start()
                except (ConfigError, AgentError) as exc:
                    await _send_reload_status("error", f"AI model failed: {exc}")
                    return
                old_backend = loop.backend
                if isinstance(old_backend, DirectBackend) and isinstance(new_backend, DirectBackend):
                    new_backend.conversation._turns = list(old_backend.conversation.turns)
                loop.backend = new_backend
                backend = new_backend
                with contextlib.suppress(Exception):
                    await old_backend.aclose()
                print(f"  [settings] AI model ready: {new_backend.label}", flush=True)

            current_settings = new_settings
            await _send_reload_status("ok", "Applied live — no restart needed.")

        loop = VoiceLoop(
            link,
            stt,
            tts,
            backend,
            name=name,
            max_turns=turns,
            mode=hello.mode,
            wake_word=settings.activation.wake_word,
            listen_timeout_s=settings.activation.listen_timeout_s,
            metrics=metrics,
            on_reload=_reload_settings,
        )
        await loop.run()
        if loop.quit_requested:
            print(f"{name} quit from the tray.")
        return 0
    except (CoreError, AgentError, SpeechError, OSError) as exc:
        print(f"voice error: {exc}", file=sys.stderr)
        log.warning("voice stopped: %s", exc)
        return 1
    finally:
        if metrics is not None:
            metrics.close()
        if link is not None:
            if core is not None:
                await link.shutdown()  # a clean exit takes the tray icon with it
            with contextlib.suppress(Exception):
                await link.aclose()
        await backend.aclose()
        if core is not None:
            await core.stop(grace_s=3.0)


def activation_help(hello: CoreHello, wake_word: str, name: str) -> list[str]:
    """How to talk to Aadi in the core's current mode, for the start-up banner."""
    key = hello.hotkey.upper() if hello.hotkey else ""
    mute = hello.mute_hotkey.upper() if hello.mute_hotkey else ""
    lines = []
    if hello.mode == "push_to_talk":
        if key:
            lines.append(f"push to talk: hold {key} while you speak, or tap it and speak")
        else:
            lines.append("push to talk, but no talk key (headless): the mic opens only when asked")
    elif hello.mode == "wake_word":
        phrase = " ".join(w.capitalize() for w in wake_word.split()) or f"Hey {name}"
        lines.append(f'wake word: start with "{phrase}, ..." or end with "..., {name}"')
        if key:
            lines.append(f"or tap {key} to talk without the name")
    else:
        lines.append("always listening" + (f"; {key} also talks" if key else ""))
    if mute and hello.mode != "push_to_talk":
        lines.append(f"{mute} mutes and unmutes hands-free listening")
    if hello.tray:
        lines.append("tray icon: grey idle, green listening, amber thinking, blue speaking")
    return lines
