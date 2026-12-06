"""QA helpers: echo alignment, test clips, scenario checks, voice metrics."""

import json
import time

import numpy as np
import pytest

from aadi_brain.qa.clips import ClipMaker, sound_regions, speech_onset
from aadi_brain.qa.echo import EchoResult, describe, find_echo
from aadi_brain.qa.runner import evaluate
from aadi_brain.qa.scenarios import SCENARIOS, BargeIn, Run, by_name
from aadi_brain.voice.loop import TurnStats
from aadi_brain.voice.metrics import MetricsLog, percentile, read_metrics, summarize

RATE = 16000


def test_find_echo_locates_a_quiet_delayed_copy():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(RATE).astype(np.float32) * 0.3
    mic = rng.standard_normal(5 * RATE).astype(np.float32) * 0.002  # room noise
    start = int(1.7 * RATE)
    mic[start : start + RATE] += 0.05 * ref  # the speaker, 16 dB down
    lag, corr = find_echo(mic, ref, lo=RATE, hi=3 * RATE)
    assert lag == start
    assert corr > 0.9


def test_find_echo_scores_digital_silence_as_no_echo():
    ref = np.random.default_rng(2).standard_normal(RATE).astype(np.float32)
    mic = np.zeros(4 * RATE, dtype=np.float32)
    mic[::997] = 1e-5  # a gated mic: zeros with stray LSBs
    _, corr = find_echo(mic, ref)
    assert corr == 0.0


def test_echo_verdicts():
    quiet = EchoResult("Speakers", "Mic", mic_wav=None, played_s=14.6, volume="14%", room_db=-71, during_db=-87, silent_pct=92)
    lines = describe(quiet)
    assert any("digital silence 92%" in line for line in lines)
    assert any("echo: not found" in line for line in lines)
    assert lines[-1].startswith("verdict: barge-in by voice is safe on this speaker at 14%")
    loud = EchoResult("Speakers", "Mic", mic_wav=None, played_s=14.6, room_db=-70, during_db=-35, correlation=0.6,
                      barge_ins=[0.4, 3.1], tail=[("checking how much", True)])  # fmt: skip
    lines = describe(loud)
    assert loud.found
    assert any("cut itself off 0.4 s into the passage (2 triggers" in line for line in lines)
    assert any("dropped by the echo guard" in line for line in lines)
    assert "push to talk" in lines[-1]


def test_speech_onset_and_sound_regions():
    pcm = np.zeros(3 * RATE, dtype=np.float32)
    pcm[int(0.25 * RATE) : int(0.75 * RATE)] = 0.3
    pcm[int(0.9 * RATE) : int(1.2 * RATE)] = 0.3  # a 150 ms gap: same region
    pcm[int(2.0 * RATE) : int(2.5 * RATE)] = 0.3
    assert speech_onset(pcm, RATE) == pytest.approx(0.25, abs=0.011)
    regions = sound_regions(pcm, RATE)
    assert len(regions) == 2
    assert regions[0][0] == pytest.approx(0.25, abs=0.011) and regions[0][1] == pytest.approx(1.2, abs=0.011)


def test_clip_maker_caches_padded_clips(tmp_path):
    class FakeTTS:
        sample_rate = 24000
        voice = "Harper"
        calls = 0

        def synth(self, text):
            FakeTTS.calls += 1
            return np.full(12000, 0.2, dtype=np.float32)

    maker = ClipMaker(FakeTTS(), tmp_path)
    a = maker.clip("Hey Aadi.")
    b = maker.clip("Hey Aadi.")
    assert FakeTTS.calls == 1 and a == b
    assert a.path.parent.name == "Harper"
    assert a.seconds == pytest.approx(0.9, abs=0.01)  # 0.5 s of speech + 0.2 s padding each side
    assert a.onset_s == pytest.approx(0.2, abs=0.011)


def _turn(text, reply, **kw):
    return TurnStats(text=text, stt_ms=10, early_stt=True, heard=reply, **kw)


def test_scenario_checks_pass_and_fail_with_details():
    barge = by_name(["barge_in"])[0]
    run = Run(
        turns=[
            _turn("Tell me a story", "The first computers", interrupted=True, marks={"first_audio": 900}),
            _turn("What year", "It was finished in 1945.", marks={"first_audio": 600}),
        ],
        barge_ins=[BargeIn(reaction_ms=240, played_ms=4400)],
        heard_check=(0.1, "the first computers"),
    )
    assert all(ok for _, ok, _ in evaluate(barge, run))
    run.barge_ins = [BargeIn(reaction_ms=900, played_ms=4400)]
    run.turns[1].heard = "I don't know."
    failed = {label: detail for label, ok, detail in evaluate(barge, run) if not ok}
    assert set(failed) == {"Aadi stopped within 450 ms of being talked over", "reply 2 gives a year"}
    assert "900 ms" in failed["Aadi stopped within 450 ms of being talked over"]


def test_scenarios_are_well_formed():
    names = [s.name for s in SCENARIOS]
    assert len(names) == len(set(names))
    for s in SCENARIOS:
        assert s.mode in ("push_to_talk", "always_on", "wake_word")
        assert s.turns >= 1 and s.steps and s.checks
        assert any(step.say for step in s.steps)
    with pytest.raises(KeyError, match="nope"):
        by_name(["answer", "nope"])
    assert by_name([]) == list(SCENARIOS)


def test_metrics_log_and_report(tmp_path):
    path = tmp_path / "voice-metrics.jsonl"
    log = MetricsLog(path, {"backend": "groq/test", "mode": "wake_word", "end_of_turn_ms": 600, "scripted": False})
    for ms in (500, 700, 900, 1100):
        log({"t": time.time(), "kind": "turn", "mode": "wake_word", "source": "hands_free", "stt_ms": 20,
             "early_stt": True, "first_token_ms": ms - 80, "first_audio_ms": ms, "interrupted": False, "tools": []})  # fmt: skip
    log({"t": time.time(), "kind": "turn", "mode": "wake_word", "source": "hotkey", "stt_ms": 30, "early_stt": False,
         "first_token_ms": 2000, "first_audio_ms": 2100, "interrupted": True, "tools": ["system"]})  # fmt: skip
    log({"t": time.time(), "kind": "ignored", "mode": "wake_word", "why": "not_addressed", "source": "hands_free"})
    log({"t": time.time(), "kind": "listen", "mode": "wake_word", "why": "name_only"})
    log({"t": time.time(), "kind": "error", "mode": "wake_word", "error": "RateLimitedError"})
    log.close()
    scripted = MetricsLog(path, {"backend": "x", "mode": "always_on", "scripted": True})
    scripted({"t": time.time(), "kind": "turn", "mode": "always_on", "first_audio_ms": 99999, "tools": []})
    scripted.close()

    events = read_metrics(path)
    assert len(events) == 11 and all("session" in e for e in events)
    assert "never" not in json.dumps(events)
    text = "\n".join(summarize(events))
    assert "Voice sessions: 1" in text and "5 answered turns" in text
    assert "with tools: median 2100 ms" in text and "no tools: median 700 ms, 90% under 1100 ms (n=4)" in text
    assert "plus the 600 ms end-of-turn wait" in text
    assert "interrupted: 1 turns" in text and "tools used: system 1" in text
    assert "wake word: 4 requests, 1 times the name alone, 1 utterances not addressed" in text
    assert "errors: RateLimitedError 1" in text
    assert "99999" not in text, "scripted sessions are left out"
    assert "Voice sessions: 2" in "\n".join(summarize(events, include_scripted=True))
    assert read_metrics(path, since=time.time() + 60) == []
    assert summarize([])[0].startswith("No voice sessions")


def test_percentile():
    assert percentile([5.0], 90) == 5.0
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == 5
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
