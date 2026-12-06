"""QA scenarios: what the fake user says and does, and what to check afterwards.

Answers come from a real LLM, so the checks look for the one fact that must be
there ("Paris"), not for exact wording. Latency budgets are loose on purpose:
they catch a regression (a second of extra delay), not normal network jitter.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..voice.loop import TurnStats

When = Literal["idle", "speaking", "mic_open", "now"]

# First audio after the core's end of speech, for turns without tools.
FIRST_AUDIO_BUDGET_MS = 2500
TOOL_FIRST_AUDIO_BUDGET_MS = 5000
# User starts talking -> Aadi's audio stops. barge_in_min_speech_ms (200 ms of
# speech, so a cough doesn't count) is most of it.
BARGE_IN_BUDGET_MS = 450
CHATTER = "I think the meeting moved to Thursday afternoon."


@dataclass(frozen=True, slots=True)
class Step:
    say: str = ""  # spoken into the fake mic
    key: str = ""  # talk/mute key: "down" | "up" | "tap" | "mute"
    hold: bool = False  # with say: hold the talk key down around the utterance
    # idle: Aadi quiet; speaking: Aadi talking for after_s; mic_open: the core
    # opened its one-shot mic (tap, listen); now: after_s after the last step.
    when: When = "idle"
    after_s: float = 0.6
    heard: bool = True  # with say: the core should pick it up (False: push to talk with the key up)


@dataclass
class BargeIn:
    reaction_ms: float  # user's speech onset -> core's barge_in (speaker already flushed)
    played_ms: int


@dataclass
class Run:
    """What happened in one scenario."""

    turns: list[TurnStats] = field(default_factory=list)
    ignored: list[tuple[str, str]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)  # the conversation as printed
    barge_ins: list[BargeIn] = field(default_factory=list)
    listens: int = 0  # times the brain opened the mic (wake word alone, questions)
    recording: Path | None = None
    heard_check: tuple[float, str] | None = None  # (word error rate, what the recording says)
    error: str = ""
    seconds: float = 0.0


Check = tuple[str, Callable[[Run], tuple[bool, str]]]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    mode: str
    steps: tuple[Step, ...]
    turns: int  # the scenario ends after this many answered turns
    checks: tuple[Check, ...]


# ---------------------------------------------------------------- check helpers


def _turn(run: Run, i: int) -> TurnStats | None:
    return run.turns[i] if i < len(run.turns) else None


def reply(i: int, pattern: str, what: str) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        if t is None:
            return False, f"no turn {i + 1}"
        return bool(re.search(pattern, t.heard, re.I)), repr(t.heard[:120])

    return f"reply {i + 1} {what}", test


def request(i: int, pattern: str, what: str) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        if t is None:
            return False, f"no turn {i + 1}"
        return bool(re.search(pattern, t.text, re.I)), repr(t.text)

    return f"request {i + 1} {what}", test


def turn_count(n: int) -> Check:
    return f"exactly {n} answered turn{'s' if n != 1 else ''}", lambda run: (len(run.turns) == n, f"{len(run.turns)}")


def complete(i: int) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        return (t is not None and not t.interrupted), "interrupted" if t and t.interrupted else ""

    return f"reply {i + 1} played to the end", test


def interrupted(i: int) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        return (t is not None and t.interrupted), f"heard {t.heard!r}" if t else "no turn"

    return f"reply {i + 1} was cut off", test


def first_audio(i: int, budget_ms: int) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        ms = t.marks.get("first_audio") if t else None
        return (ms is not None and ms <= budget_ms), f"{ms:.0f} ms" if ms is not None else "no audio"

    return f"reply {i + 1} first audio within {budget_ms} ms of end of speech", test


def used_tool(i: int, name: str) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        return (t is not None and name in t.tools), f"tools {t.tools}" if t else "no turn"

    return f"turn {i + 1} used the {name} tool", test


def source(i: int, expected: str) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        t = _turn(run, i)
        return (t is not None and t.source == expected), t.source if t else "no turn"

    return f"turn {i + 1} came through {expected.replace('_', ' ')}", test


def ignored(why: str, n: int) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        got = [text for w, text in run.ignored if w == why]
        return len(got) == n, f"{got}"

    return f"{n} utterance{'s' if n != 1 else ''} ignored as {why.replace('_', ' ')}", test


def listened(n: int) -> Check:
    return f"mic opened {n} time{'s' if n != 1 else ''} for a follow-up", lambda run: (run.listens == n, f"{run.listens}")


def barge_in_fast(budget_ms: int = BARGE_IN_BUDGET_MS) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        if not run.barge_ins:
            return False, "no barge-in"
        ms = run.barge_ins[0].reaction_ms
        return ms <= budget_ms, f"{ms:.0f} ms after the user started talking"

    return f"Aadi stopped within {budget_ms} ms of being talked over", test


def heard_matches_recording(max_wer: float = 0.35) -> Check:
    def test(run: Run) -> tuple[bool, str]:
        if run.heard_check is None:
            return False, "not checked"
        wer, said = run.heard_check
        return wer <= max_wer, f"word error {wer:.0%}; the recording says {said!r}"

    return "history holds what was actually played before the cut", test


def weekday_today(i: int) -> Check:
    day = time.strftime("%A")
    return reply(i, day, f"says it's {day}")


# -------------------------------------------------------------------- scenarios

SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "answer",
        "always on: one question, one spoken answer",
        "always_on",
        (Step(say="What is the capital of France?"),),
        1,
        (
            reply(0, r"paris", "mentions Paris"),
            complete(0),
            first_audio(0, FIRST_AUDIO_BUDGET_MS),
        ),
    ),
    Scenario(
        "follow_up",
        "always on: a follow-up that only makes sense with the first answer",
        "always_on",
        (Step(say="What's the tallest mountain in the world?"), Step(say="How tall is it, in meters?")),
        2,
        (
            reply(0, r"everest", "names Everest"),
            reply(1, r"8[,.\s]?8\d\d|eight thousand", "gives about 8,849 meters"),
            first_audio(1, FIRST_AUDIO_BUDGET_MS),
        ),
    ),
    Scenario(
        "barge_in",
        "always on: talk over a long answer; Aadi stops, remembers what was heard, answers the new question",
        "always_on",
        (
            Step(say="Tell me a long story about the first electronic computers, in about ten sentences."),
            Step(say="Wait, stop. Just tell me what year it was finished.", when="speaking", after_s=4.0),
        ),
        2,
        (
            interrupted(0),
            barge_in_fast(),
            heard_matches_recording(),
            reply(1, r"\b1[89]\d\d\b|nineteen", "gives a year"),
            complete(1),
        ),
    ),
    Scenario(
        "push_to_talk",
        "push to talk: speech with the key up is never heard; held key and tapped key are",
        "push_to_talk",
        (
            Step(say=CHATTER, heard=False),
            Step(say="What is two plus two?", hold=True),
            Step(key="tap"),
            Step(say="And what is three plus three?", when="mic_open", after_s=0.3),
        ),
        2,
        (
            turn_count(2),
            request(0, r"two plus two", "is the held-key question"),
            reply(0, r"\bfour\b|\b4\b", "says four"),
            source(0, "hotkey"),
            reply(1, r"\bsix\b|\b6\b", "says six"),
        ),
    ),
    Scenario(
        "wake_word",
        "wake word: chatter is ignored, 'Hey Aadi, ...' is answered, 'Hey Aadi' alone opens the mic",
        "wake_word",
        (
            Step(say=CHATTER),
            Step(say="Hey Aadi, what is two plus two?"),
            Step(say="Hey Aadi."),
            Step(say="What day of the week is it today?", when="mic_open", after_s=0.3),
        ),
        2,
        (
            ignored("not_addressed", 1),
            request(0, r"^what is two plus two", "has the name cut off"),
            reply(0, r"\bfour\b|\b4\b", "says four"),
            listened(1),
            source(1, "listen"),
            weekday_today(1),
        ),
    ),
    Scenario(
        "tool",
        "always on: a question that needs one of Aadi's Windows tools",
        "always_on",
        (Step(say="What's my battery level?"),),
        1,
        (
            used_tool(0, "system"),
            reply(0, r"\d|percent", "gives a number"),
            first_audio(0, TOOL_FIRST_AUDIO_BUDGET_MS),
        ),
    ),
)


def by_name(names: list[str]) -> list[Scenario]:
    known = {s.name: s for s in SCENARIOS}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise KeyError(f"unknown scenario(s): {', '.join(unknown)} (known: {', '.join(known)})")
    return [known[n] for n in names] if names else list(SCENARIOS)
