"""`aadi-brain qa run | echo | report`: end-to-end checks (see aadi_brain.qa)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from .agent.backends import AgentError, HermesBackend, make_backend
from .config import ConfigError, Settings
from .log import get_logger
from .speech import SpeechError
from .voice.link import CoreError
from .voice.metrics import FILE_NAME as METRICS_FILE
from .voice.metrics import read_metrics, summarize
from .voice.vad_model import VadModelError, ensure_vad_model

log = get_logger("qa-cli")


def add_parser(sub) -> None:
    qa = sub.add_parser("qa", help="end-to-end checks: scripted conversations, speaker echo, real-session report")
    qa_sub = qa.add_subparsers(dest="qa_command", required=True)
    run = qa_sub.add_parser("run", help="scripted voice conversations through aadi-core and the real models")
    run.add_argument("scenarios", nargs="*", help="scenario names (default: all; --list shows them)")
    run.add_argument("--list", action="store_true", help="list the scenarios and exit")
    run.add_argument("--agent", choices=["direct", "hermes"], help="override [agent].backend")
    echo = qa_sub.add_parser("echo", help="play Aadi's voice on the real speakers and measure the echo in the mic")
    echo.add_argument("--speaker", help="part of a speaker name (default: [audio].output_device)")
    echo.add_argument("--mic", help="part of a microphone name (default: [audio].input_device)")
    report = qa_sub.add_parser("report", help="latency and wake word summary of your real voice sessions")
    report.add_argument("--days", type=float, help="only the last N days")
    report.add_argument("--all", action="store_true", help="include scripted test sessions")


def run(args: argparse.Namespace, settings: Settings) -> int:
    if args.qa_command == "report":
        since = time.time() - args.days * 86400 if args.days else None
        for line in summarize(read_metrics(settings.log_dir / METRICS_FILE, since=since), include_scripted=args.all):
            print(line)
        return 0
    from .qa.scenarios import SCENARIOS, by_name

    if args.qa_command == "run" and args.list:
        for s in SCENARIOS:
            print(f"  {s.name:13s} {s.description}")
        return 0
    try:
        ensure_vad_model(settings)
        if args.qa_command == "run":
            return asyncio.run(_run(settings, by_name(args.scenarios)))
        return asyncio.run(_echo(settings, speaker=args.speaker, mic=args.mic))
    except KeyError as exc:
        print(f"qa: {exc.args[0]}", file=sys.stderr)
        return 2
    except (VadModelError, CoreError, AgentError, SpeechError, ConfigError, OSError) as exc:
        print(f"qa error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


def _load_stt(settings: Settings):
    from .speech.stt_parakeet import ParakeetSTT

    stt = ParakeetSTT(settings.speech.stt)
    stt.warm_up()
    return stt


def _load_tts(tts_settings):
    from .speech.tts_phonon import PhononTTS

    tts = PhononTTS(tts_settings)
    tts.warm_up()
    return tts


async def _run(settings: Settings, scenarios) -> int:
    from .qa.clips import USER_VOICE, ClipMaker
    from .qa.runner import as_dict, evaluate, median, run_scenario, turn_timings

    out_dir = settings.log_dir / "qa" / time.strftime("run-%Y%m%d-%H%M%S")
    print("Loading speech models...", flush=True)
    user_tts_settings = settings.speech.tts.model_copy(update={"voice": USER_VOICE, "speed": 0.0})
    stt, tts = await asyncio.gather(
        asyncio.to_thread(_load_stt, settings), asyncio.to_thread(_load_tts, settings.speech.tts)
    )
    # Not in parallel with Aadi's: both would open the same cached model file.
    user_tts = await asyncio.to_thread(_load_tts, user_tts_settings)
    clips = ClipMaker(user_tts, settings.log_dir / "qa" / "clips")
    hermes = HermesBackend(settings) if settings.agent.backend == "hermes" else None
    if hermes is not None:
        print("Starting Hermes...", flush=True)
        await hermes.start()
    results = []
    try:
        for scenario in scenarios:
            backend = hermes or make_backend(settings)
            if hermes is not None:
                await hermes.reset()
            else:
                await backend.start()
            print(f"\n== {scenario.name}: {scenario.description}  [{backend.label}]", flush=True)
            try:
                result = await run_scenario(
                    scenario, settings=settings, backend=backend, stt=stt, tts=tts,
                    clip_maker=clips, out_dir=out_dir, ui=lambda line: print(f"   {line}", flush=True),
                )  # fmt: skip
            finally:
                if hermes is None:
                    await backend.aclose()
            checks = evaluate(scenario, result)
            for line in turn_timings(result):
                print(f"   {line}")
            if result.error:
                print(f"   ERROR {result.error}")
            for label, ok, detail in checks:
                print(f"   {'ok  ' if ok else 'FAIL'} {label}" + (f" ({detail})" if detail else ""))
            results.append(as_dict(scenario, result, checks))
    finally:
        if hermes is not None:
            await hermes.aclose()

    passed = sum(r["passed"] for r in results)
    plain = [t["first_audio_ms"] for r in results for t in r["turns"] if "first_audio_ms" in t and not t["tools"] and not t["interrupted"]]
    report = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": hermes.label if hermes else make_backend(settings).label,
        "passed": passed,
        "scenarios": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{passed} of {len(results)} scenarios passed.", end=" ")
    if plain:
        print(f"First audio after end of speech (complete turns, no tools): median {median(plain):.0f} ms, "
              f"slowest {max(plain):.0f} ms (n={len(plain)}).", end="")
    print(f"\nReport and recordings: {out_dir}")
    return 0 if passed == len(results) else 1


async def _echo(settings: Settings, *, speaker: str | None, mic: str | None) -> int:
    from .qa.echo import describe, run_echo

    out_dir = settings.log_dir / "qa" / time.strftime("echo-%Y%m%d-%H%M%S")
    print("Loading speech models...", flush=True)
    stt, tts = await asyncio.gather(
        asyncio.to_thread(_load_stt, settings), asyncio.to_thread(_load_tts, settings.speech.tts)
    )
    where = f'"{speaker}"' if speaker else "the default speaker"
    print(f"This plays about 15 seconds of Aadi's voice on {where} with the mic open. Please stay quiet.", flush=True)
    result = await run_echo(
        settings, tts=tts, stt=stt, out_dir=out_dir, speaker=speaker, mic=mic, notice=lambda line: print(line, flush=True)
    )
    for line in describe(result):
        print(f"  {line}")
    return 0
