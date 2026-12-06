"""Command line entry point.

    aadi-brain doctor [--ping]   check settings, keys and installed parts
    aadi-brain chat              text chat with Aadi; Ctrl+C interrupts a reply
    aadi-brain say TEXT          speak with Phonon (--out file.wav to save)
    aadi-brain hear FILE.wav     transcribe with Parakeet
    aadi-brain voices            Phonon's English voices
    aadi-brain speech-bench      TTS -> STT round trip with timings
    aadi-brain voice             talk to Aadi (starts aadi-core for mic and speakers)
    aadi-brain tool [NAME JSON]  run one of Aadi's Windows tools by hand
    aadi-brain qa run|echo|report   end-to-end checks (scripted conversations, speaker echo, real sessions)
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import importlib.util
import os
import platform
import sys
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path

from .agent.backends import AgentBackend, AgentError, AgentEvent, HermesBackend, make_backend
from .agent.hermes_install import find_hermes
from .config import ConfigError, Settings, load_settings
from .core.context import INTERRUPT_MARK
from .llm import ChatMessage, LLMConnector, LLMError, make_connector
from .log import Stopwatch, get_logger, setup_logging

log = get_logger("cli")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aadi-brain", description="Aadi's Python sidecar.")
    parser.add_argument("--config", help="path to config.toml (default: search from the current folder)")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="check settings, API keys and installed components")
    doctor.add_argument("--ping", action="store_true", help="also send one short request to the LLM")

    chat = sub.add_parser("chat", help="text chat with Aadi (Ctrl+C interrupts a reply)")
    chat.add_argument("--provider", choices=["groq", "openai", "anthropic", "custom"])
    chat.add_argument("--model", help="override the model for this session")
    chat.add_argument("--agent", choices=["direct", "hermes"], help="override [agent].backend")

    say = sub.add_parser("say", help="speak text with Phonon (plays it, or saves a WAV with --out)")
    say.add_argument("text")
    say.add_argument("--out", help="save a WAV file here instead of playing it")
    say.add_argument("--voice", help="override [speech.tts].voice")

    hear = sub.add_parser("hear", help="transcribe a 16-bit WAV file with Parakeet")
    hear.add_argument("wav")

    sub.add_parser("voices", help="list Phonon's English voices")

    bench = sub.add_parser("speech-bench", help="TTS -> STT round trip: latency, speed, word error rate")
    bench.add_argument("--save-dir", help="also keep the synthesized WAV files here")

    voice = sub.add_parser("voice", help="talk to Aadi: mic and speakers through aadi-core")
    voice.add_argument("--agent", choices=["direct", "hermes"], help="override [agent].backend")
    voice.add_argument("--turns", type=int, help="exit after this many turns (for scripted tests)")
    voice.add_argument(
        "--core-arg",
        action="append",
        default=[],
        help="extra argument for a fresh aadi-core, e.g. --core-arg=--null-output (tests)",
    )
    voice.add_argument("--no-spawn", action="store_true", help="connect to a running aadi-core, never start one")

    tool = sub.add_parser("tool", help="run one of Aadi's Windows tools by hand (no arguments: list them)")
    tool.add_argument("name", nargs="?")
    tool.add_argument("args", nargs="?", default="{}", help='JSON arguments, e.g. \'{"action": "get"}\'')

    from . import qa_cli

    qa_cli.add_parser(sub)

    args = parser.parse_args(argv)
    _make_console_safe()

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "provider", None):
        settings.llm.provider = args.provider
    if getattr(args, "model", None):
        settings.provider_settings().model = args.model
    if getattr(args, "agent", None):
        settings.agent.backend = args.agent
    if getattr(args, "voice", None):
        settings.speech.tts.voice = args.voice

    log_file = setup_logging(settings.logging.level, settings.log_dir, console_level="warning")
    log.info("aadi-brain %s start, config=%s", args.command, settings.config_path)

    if args.command == "doctor":
        return run_doctor(settings, log_file=log_file, ping=args.ping)
    if args.command in ("say", "hear", "voices", "speech-bench"):
        from . import speech_cli

        return speech_cli.run(args, settings)
    if args.command == "voice":
        from . import voice_cli

        return voice_cli.run(args, settings)
    if args.command == "tool":
        return run_tool(args.name, args.args)
    if args.command == "qa":
        return qa_cli.run(args, settings)
    return run_chat(settings)


def run_tool(name: str | None, raw_args: str) -> int:
    """`aadi-brain tool [NAME [JSON]]`: list the tools or run one, asking first where Aadi would."""
    from .tools import ALL_TOOLS, Toolbox, ToolError

    box = Toolbox(ALL_TOOLS)
    if not name:
        for tool in box.tools.values():
            props = tool.parameters.get("properties", {})
            actions = props.get("action", {}).get("enum")
            print(f"  {tool.name:11s} {tool.description}")
            if actions:
                print(f"  {'':11s} actions: {', '.join(actions)}")
        return 0
    try:
        tool, tool_args = box.prepare(name, raw_args)
    except ToolError as exc:
        print(f"tool error: {exc}", file=sys.stderr)
        return 2
    question = box.question(tool, tool_args)
    if question:
        try:
            answer = input(f"  {question} [y/N] ")
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("  not done")
            return 1
    result = asyncio.run(box.run(tool, tool_args))
    print(result)
    return 1 if result.startswith("Error:") else 0


def _make_console_safe() -> None:
    # A redirected stdout on Windows defaults to a legacy code page that turns
    # characters like a narrow space into "?". Use UTF-8 there; never crash.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not reconfigure:
            continue
        if stream.isatty():
            reconfigure(errors="replace")
        else:
            reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------- chat


@dataclass
class _Reply:
    parts: list[str] = field(default_factory=list)
    # Text since the last tool call: the part of the reply a barge-in can cut.
    segment: list[str] = field(default_factory=list)
    stats: str = ""

    @property
    def text(self) -> str:
        return "".join(self.parts)

    @property
    def heard(self) -> str:
        return "".join(self.segment)


async def _stream_turn(backend: AgentBackend, user_text: str, reply: _Reply) -> None:
    watch = Stopwatch()
    async with aclosing(backend.turn(user_text)) as events:
        async for event in events:
            if event.kind == "text":
                watch.mark("first_token")
                reply.parts.append(event.text)
                reply.segment.append(event.text)
                print(event.text, end="", flush=True)
            elif event.kind == "tool_start":
                watch.mark("first_tool")
                reply.segment.clear()
                detail = f" {event.detail}" if event.detail else ""
                print(f"\n  [tool: {event.name}{detail[:120]}]", flush=True)
            elif event.kind == "tool_done":
                print(f"  [done: {event.name}]", flush=True)
            elif event.kind == "approval":
                reply.segment.clear()
                allow = _ask_approval(event)
                await backend.answer_approval(event.request, allow)
            elif event.kind == "notice":
                print(f"\n  [{event.text}]", flush=True)
    watch.mark("done")
    first = watch.marks.get("first_token")
    first_txt = f"first token {first:.0f} ms" if first is not None else "no text"
    reply.stats = f"{first_txt} | total {watch.marks['done']:.0f} ms | {backend.label}"
    log.info("turn %s chars=%d %s", backend.label, len(reply.text), watch.summary())


def _ask_approval(event: AgentEvent) -> bool:
    """Text-mode stand-in for the spoken "may I?". Anything but yes is a no."""
    if event.text:
        print(f"\n  [{event.name}] {event.text}")
    else:
        print(f"\n  [approval needed: {event.detail or 'flagged command'}]")
        print(f"  command: {event.name}")
    try:
        answer = input("  allow? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    return answer.strip().lower() in ("y", "yes")


def run_chat(settings: Settings) -> int:
    try:
        backend = make_backend(settings)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    name = settings.assistant.name
    with asyncio.Runner() as runner:
        try:
            if isinstance(backend, HermesBackend):
                print(f"Starting {name}'s Hermes agent (first start can take a minute)...", flush=True)
            try:
                runner.run(backend.start())
            except AgentError as exc:
                print(f"agent error: {exc}", file=sys.stderr)
                return 1
            print(f"{name} text chat | {backend.label}")
            print("Ctrl+C interrupts a reply, /reset clears history, /exit quits.")

            while True:
                try:
                    line = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if line in ("/exit", "/quit"):
                    break
                if line == "/reset":
                    runner.run(backend.reset())
                    print("(history cleared)")
                    continue

                reply = _Reply()
                print(f"{name.lower()}> ", end="", flush=True)
                try:
                    runner.run(_stream_turn(backend, line, reply))
                except KeyboardInterrupt:
                    # Text-mode barge-in: keep exactly what was printed.
                    runner.run(backend.commit(reply.heard, interrupted=True))
                    print(f"{INTERRUPT_MARK} [interrupted]")
                    log.info("turn interrupted after %d chars", len(reply.text))
                    continue
                except (LLMError, AgentError) as exc:
                    runner.run(backend.commit(reply.heard, interrupted=True))
                    print(f"\n[error] {exc}")
                    log.warning("turn failed: %s", exc)
                    continue
                runner.run(backend.commit(reply.heard, interrupted=False))
                print(f"\n  [{reply.stats}]")
        finally:
            runner.run(backend.aclose())
    return 0


# ------------------------------------------------------------------- doctor


async def _ping(connector: LLMConnector) -> tuple[str, Stopwatch]:
    watch = Stopwatch()
    parts: list[str] = []
    messages = [ChatMessage("user", "Reply with exactly one word: ready")]
    async with aclosing(connector.stream(messages)) as deltas:
        async for delta in deltas:
            watch.mark("first_token")
            parts.append(delta)
    watch.mark("done")
    return "".join(parts).strip(), watch


def run_doctor(settings: Settings, *, log_file: Path, ping: bool) -> int:
    healthy = True
    rows: list[tuple[str, str]] = []

    rows.append(("config", str(settings.config_path)))
    env_file = settings.root_dir / ".env"
    rows.append((".env", "found" if env_file.is_file() else "missing (copy .env.example to .env)"))

    prov = settings.provider_settings()
    rows.append(("llm", f"{settings.llm.provider} / {prov.model or '(model not set)'}"))
    key_set = bool(os.environ.get(prov.api_key_env, "").strip())
    rows.append(("api key", f"{prov.api_key_env} {'is set' if key_set else 'is MISSING'}"))
    if not key_set and settings.llm.provider != "custom":
        healthy = False

    rows.append(("agent backend", settings.agent.backend))
    if settings.agent.backend == "direct":
        rows.append(("aadi tools", ", ".join(settings.tools.enabled) or "none"))
    elif "aadi" in settings.agent.toolsets:
        rows.append(("aadi tools", f"{', '.join(settings.tools.enabled)} (through Hermes)"))
    hermes = find_hermes(settings.hermes_home)
    if hermes:
        rows.append(("aadi's hermes", f"v{hermes.version or '?'} at {hermes.home}"))
        rows.append(("hermes python", str(hermes.python)))
        rows.append(("hermes tools", ", ".join(settings.agent.toolsets)))
    else:
        rows.append(("aadi's hermes", f"not installed at {settings.hermes_home}"))
        if settings.agent.backend == "hermes":
            healthy = False

    tts, stt = settings.speech.tts, settings.speech.stt
    for module, dist, detail in (
        ("ptts", "ptts", f"Phonon TTS, voice {tts.voice}, {tts.quant}, {tts.threads} threads"),
        ("onnx_asr", "onnx-asr", f"Parakeet STT, {stt.quantization}, {stt.provider}, {stt.threads} threads"),
    ):
        if importlib.util.find_spec(module) is None:
            rows.append((module, "MISSING (run `uv sync` in python/)"))
            healthy = False
        else:
            rows.append((module, f"{importlib.metadata.version(dist)} ({detail})"))

    from .voice.link import find_core_binary
    from .voice.vad_model import model_path

    core = find_core_binary(settings)
    rows.append(("aadi-core", str(core) if core else "not built (run `cargo build --release` in rust/)"))
    vad = model_path(settings)
    rows.append(("vad model", str(vad) if vad.is_file() else f"downloads on the first `voice` run to {vad}"))
    barge = "on" if settings.vad.barge_in else "off (half duplex)"
    rows.append(("voice", f"barge-in {barge}, end of turn after {settings.vad.end_of_turn_silence_ms} ms of silence"))
    act = settings.activation
    keys = f"talk key {act.hotkey or '(none)'}"
    if act.mute_hotkey:
        keys += f", mute key {act.mute_hotkey}"
    wake = f', wake word "{act.wake_word}"' if act.mode == "wake_word" else ""
    rows.append(("activation", f"{act.mode.replace('_', ' ')}{wake}; {keys}; tray {'on' if settings.ui.tray else 'off'}"))

    rows.append(("python", f"{platform.python_version()} ({sys.executable})"))
    rows.append(("log file", str(log_file)))

    width = max(len(label) for label, _ in rows)
    print("Aadi doctor")
    for label, value in rows:
        print(f"  {label.ljust(width)}  {value}")

    if ping:
        print()
        try:
            connector = make_connector(settings)
        except ConfigError as exc:
            print(f"  ping skipped: {exc}")
            return 1
        with asyncio.Runner() as runner:
            try:
                text, watch = runner.run(_ping(connector))
                first = watch.marks.get("first_token", float("nan"))
                print(f"  ping ok: '{text}' | first token {first:.0f} ms | total {watch.marks['done']:.0f} ms")
            except LLMError as exc:
                print(f"  ping FAILED: {exc}")
                healthy = False
            finally:
                runner.run(connector.aclose())

    print()
    print("all good" if healthy else "fix the items marked MISSING / FAILED above")
    return 0 if healthy else 1
