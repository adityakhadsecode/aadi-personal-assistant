"""Voice metrics: one JSON line per turn, ignored utterance, barge-in or error,
in ``logs/voice-metrics.jsonl``. ``aadi-brain qa report`` summarizes them, so
real use with a real voice doubles as latency and wake word QA.

Only timings, counts and kinds are stored, never what was said.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FILE_NAME = "voice-metrics.jsonl"


class MetricsLog:
    """Appends events to the metrics file (a callable for ``VoiceLoop(metrics=...)``)."""

    def __init__(self, path: Path, session: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.session = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{secrets.token_hex(2)}"
        self._file = open(path, "a", encoding="utf-8")  # noqa: SIM115 (open for the whole session)
        self({"t": round(time.time(), 3), "kind": "session", **session})

    def __call__(self, event: dict[str, Any]) -> None:
        if self._file.closed:
            return
        self._file.write(json.dumps({**event, "session": self.session}, separators=(",", ":")) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read_metrics(path: Path, *, since: float | None = None) -> list[dict[str, Any]]:
    """Events from the metrics file (bad lines skipped), oldest first."""
    if not path.is_file():
        return []
    events = []
    with open(path, encoding="utf-8", errors="replace") as src:
        for line in src:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and (since is None or float(event.get("t") or 0) >= since):
                events.append(event)
    return events


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, round(p / 100 * len(ordered) + 0.5 - 1e-9))
    return ordered[min(rank, len(ordered)) - 1]


def _spread(values: Iterable[float | None]) -> str:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return "-"
    return f"median {percentile(vals, 50):.0f} ms, 90% under {percentile(vals, 90):.0f} ms (n={len(vals)})"


def _counts(counter: Counter) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in counter.most_common()) or "none"


def summarize(events: list[dict[str, Any]], *, include_scripted: bool = False) -> list[str]:
    """Readable summary lines for ``aadi-brain qa report``. Sessions with a
    scripted mic (test runs) are left out unless ``include_scripted``."""
    if not include_scripted:
        scripted = {e.get("session") for e in events if e.get("kind") == "session" and e.get("scripted")}
        events = [e for e in events if e.get("session") not in scripted]
    sessions = [e for e in events if e.get("kind") == "session"]
    turns = [e for e in events if e.get("kind") == "turn"]
    if not sessions and not turns:
        return ["No voice sessions recorded yet. Talk to Aadi with `aadi-brain voice`, then run this again."]
    first = min(float(e.get("t") or 0) for e in events)
    lines = [
        f"Voice sessions: {len(sessions)} since {time.strftime('%Y-%m-%d %H:%M', time.localtime(first))}, "
        f"{len(turns)} answered turns"
    ]
    backends = Counter(str(s.get("backend") or "?") for s in sessions)
    modes = Counter(str(e.get("mode") or "?") for e in turns)
    lines.append(f"  backends: {_counts(backends)}")
    lines.append(f"  turns by mode: {_counts(modes)}; by source: {_counts(Counter(str(e.get('source')) for e in turns))}")
    eot = [s.get("end_of_turn_ms") for s in sessions if s.get("end_of_turn_ms")]
    wait = f" (plus the {int(percentile(eot, 50))} ms end-of-turn wait after the last word)" if eot else ""
    lines.append(f"  first audio after end of speech{wait}:")
    lines.append(f"    all turns: {_spread(e.get('first_audio_ms') for e in turns)}")
    plain = [e for e in turns if not e.get("tools")]
    tooled = [e for e in turns if e.get("tools")]
    if plain and tooled:
        lines.append(f"    no tools: {_spread(e.get('first_audio_ms') for e in plain)}")
        lines.append(f"    with tools: {_spread(e.get('first_audio_ms') for e in tooled)}")
    lines.append(f"  first token: {_spread(e.get('first_token_ms') for e in turns)}")
    early = sum(1 for e in turns if e.get("early_stt"))
    lines.append(
        f"  transcript ready: {_spread(e.get('stt_ms') for e in turns)}"
        + (f"; started early in {early * 100 // len(turns)}%" if turns else "")
    )
    barge = [e for e in events if e.get("kind") == "barge_in"]
    cut = sum(1 for e in turns if e.get("interrupted"))
    lines.append(f"  interrupted: {cut} turns; barge-ins by voice or key: {len(barge)}")
    tools = Counter(name for e in turns for name in (e.get("tools") or []))
    lines.append(f"  tools used: {_counts(tools)}")
    ignored = Counter(str(e.get("why")) for e in events if e.get("kind") == "ignored")
    lines.append(f"  ignored utterances: {_counts(ignored)}")
    name_only = sum(1 for e in events if e.get("kind") == "listen")
    wake_turns = sum(1 for e in turns if e.get("mode") == "wake_word" and e.get("source") != "hotkey")
    if name_only or wake_turns or ignored.get("not_addressed"):
        lines.append(
            f"  wake word: {wake_turns} requests, {name_only} times the name alone, "
            f"{ignored.get('not_addressed', 0)} utterances not addressed to Aadi"
        )
    errors = Counter(str(e.get("error")) for e in events if e.get("kind") == "error")
    lines.append(f"  errors: {_counts(errors)}")
    return lines
