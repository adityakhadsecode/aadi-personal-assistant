"""Voice loop against a fake aadi-core, fake STT/TTS and a scripted agent."""

import asyncio
from collections.abc import AsyncIterator

import numpy as np
import pytest

from aadi_brain.agent.backends import AgentBackend, AgentEvent
from aadi_brain.llm.base import LLMError, RateLimitedError
from aadi_brain.voice.cursor import SpokenCursor
from aadi_brain.voice.link import CoreError
from aadi_brain.voice.loop import APPROVAL_TIMEOUT_S, VoiceLoop, command_target, is_echo, is_yes, spoken_error
from aadi_brain.voice.wake import WakeWord

SAMPLES_PER_WORD = 100


class FakeLink:
    """Plays the core's part: records what the brain sends, and lets the test
    push events. Replies are "played" instantly unless auto_done is off."""

    def __init__(self, *, auto_done: bool = True) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[tuple] = []  # playback only
        self.listens: list[float | None] = []
        self.statuses: list[str] = []
        self.ui_events: list[dict] = []
        self.changed = asyncio.Event()
        self.auto_done = auto_done
        self.playing: int | None = None
        self.samples = 0

    async def events(self) -> AsyncIterator:
        while (item := await self.inbox.get()) is not None:
            yield item

    def _log(self, item: tuple) -> None:
        self.sent.append(item)
        self.changed.set()

    async def play_start(self, reply_id: int) -> None:
        self.playing, self.samples = reply_id, 0
        self._log(("play_start", reply_id))

    async def send_audio(self, pcm: np.ndarray) -> None:
        self.samples += len(pcm)
        self._log(("audio", len(pcm)))

    async def play_end(self, reply_id: int) -> None:
        self._log(("play_end", reply_id))
        if self.auto_done:
            self.inbox.put_nowait({"type": "play_done", "id": reply_id, "played": self.samples})
            self.playing = None

    async def stop(self) -> None:
        self._log(("stop",))
        self.inbox.put_nowait({"type": "stopped", "id": self.playing, "played": self.samples})
        self.playing = None

    async def listen(self, timeout_s: float | None = None) -> None:
        self.listens.append(timeout_s)
        self.changed.set()

    async def status(self, state: str) -> None:
        self.statuses.append(state)
        self.changed.set()

    async def ui_event(self, event: str, **fields) -> None:
        self.ui_events.append({"event": event, **fields})
        self.changed.set()

    def say(
        self, code: int, *, early: bool = False, barge_in: bool = False, source: str = "hands_free", speech_ms: int = 100
    ) -> None:
        """An utterance whose audio encodes `code` for the fake STT."""
        self.inbox.put_nowait({"type": "speech_start", "barge_in": barge_in, "source": source})
        self.inbox.put_nowait(np.full(1600, code / 100, dtype=np.float32))
        if early:
            self.inbox.put_nowait({"type": "pause"})
        self.inbox.put_nowait({"type": "speech_end", "speech_ms": speech_ms, "total_ms": 700, "forced": False})

    async def wait_until(self, pred, timeout: float = 5.0) -> None:
        async with asyncio.timeout(timeout):
            while not pred():
                self.changed.clear()
                if pred():
                    return
                await self.changed.wait()

    def count(self, kind: str) -> int:
        return sum(1 for item in self.sent if item[0] == kind)


class FakeSTT:
    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts
        self.calls = 0

    async def atranscribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        self.calls += 1
        await asyncio.sleep(0)
        return self.texts.get(round(float(pcm[0]) * 100), "")


class FakeTTS:
    sample_rate = 24000

    async def astream(self, text: str) -> AsyncIterator[np.ndarray]:
        for _ in text.split():
            await asyncio.sleep(0)
            yield np.zeros(SAMPLES_PER_WORD, dtype=np.float32)


class ScriptedBackend(AgentBackend):
    """Each turn plays the next script: a list of AgentEvents, plus "wait:<name>"
    strings that pause until the test sets ``self.gates[name]``."""

    label = "scripted"

    def __init__(self, scripts: list[list]) -> None:
        self.scripts = list(scripts)
        self.turns: list[str] = []
        self.commits: list[tuple[str, bool]] = []
        self.approvals: list[tuple[str, bool]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.closed_early = 0
        self._approved = asyncio.Event()

    def gate(self, name: str) -> asyncio.Event:
        return self.gates.setdefault(name, asyncio.Event())

    async def turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self.turns.append(user_text)
        script = self.scripts.pop(0)
        finished = False
        try:
            for step in script:
                if isinstance(step, str) and step.startswith("wait:"):
                    await self.gate(step[5:]).wait()
                    continue
                if isinstance(step, BaseException):
                    raise step
                if step.kind == "approval":
                    self._approved.clear()
                yield step
                if step.kind == "approval":
                    await self._approved.wait()
            finished = True
        finally:
            if not finished:
                self.closed_early += 1

    async def answer_approval(self, request: str, allow: bool) -> None:
        self.approvals.append((request, allow))
        self._approved.set()

    async def commit(self, heard: str, *, interrupted: bool) -> None:
        self.commits.append((heard, interrupted))


def text(t: str) -> AgentEvent:
    return AgentEvent("text", text=t)


def make_loop(link, stt_texts, scripts, **kw):
    backend = ScriptedBackend(scripts)
    loop = VoiceLoop(link, FakeSTT(stt_texts), FakeTTS(), backend, ui=lambda _l: None, **kw)
    return loop, backend


async def run_loop(loop: VoiceLoop, link: FakeLink, script) -> None:
    runner = asyncio.create_task(loop.run())
    try:
        await script()
        async with asyncio.timeout(5):
            await runner
    finally:
        runner.cancel()


def test_a_full_reply_is_spoken_and_committed_whole():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(link, {1: "Hi there"}, [[text("Hello! "), text("How are you today?")]], max_turns=1)

        async def script():
            link.say(1)

        await run_loop(loop, link, script)
        assert backend.turns == ["Hi there"]
        assert backend.commits == [("Hello! How are you today?", False)]
        assert link.sent[0] == ("play_start", 1)
        assert link.sent[-1] == ("play_end", 1)
        assert sum(n for kind, n in link.sent if kind == "audio") == 5 * SAMPLES_PER_WORD

    asyncio.run(main())


def test_barge_in_commits_only_the_heard_words_and_takes_the_new_request():
    async def main():
        link = FakeLink(auto_done=False)
        reply = "One two three four five, six seven eight nine ten, eleven twelve thirteen."
        loop, backend = make_loop(
            link,
            {1: "Count for me", 2: "Stop, what comes after three?"},
            [[text(reply)], [text("Four.")]],
            max_turns=2,
        )

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.count("play_end") == 1)
            # The core heard the user over Aadi after 3.5 words, flushed, and says so.
            link.inbox.put_nowait({"type": "barge_in", "id": 1, "played": 350, "played_ms": 14})
            link.say(2, barge_in=True)
            await link.wait_until(lambda: link.count("play_end") == 2)
            link.inbox.put_nowait({"type": "play_done", "id": 2, "played": 100})

        await run_loop(loop, link, script)
        assert backend.commits[0] == ("One two three", True)
        assert backend.commits[1] == ("Four.", False)
        assert backend.turns == ["Count for me", "Stop, what comes after three?"]
        assert loop.history[0].interrupted and not loop.history[1].interrupted

    asyncio.run(main())


def test_barge_in_while_still_generating_closes_the_agent_turn():
    async def main():
        link = FakeLink(auto_done=False)
        loop, backend = make_loop(
            link,
            {1: "Tell me a story", 2: "Never mind"},
            [[text("Once upon a time, "), "wait:never", text("the end.")], [text("Okay.")]],
            max_turns=2,
        )

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.samples >= 4 * SAMPLES_PER_WORD)
            link.inbox.put_nowait({"type": "barge_in", "id": 1, "played": 200, "played_ms": 8})
            link.say(2, barge_in=True)
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.inbox.put_nowait({"type": "play_done", "id": 2, "played": 100})

        await run_loop(loop, link, script)
        assert backend.closed_early == 1, "the agent turn must be interrupted"
        assert backend.commits[0] == ("Once upon", True)

    asyncio.run(main())


def test_noise_while_thinking_holds_then_releases_the_reply():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(link, {1: "What time is it", 9: ""}, [["wait:llm", text("It is noon.")]], max_turns=1)

        async def script():
            link.say(1)
            await asyncio.sleep(0.05)
            link.inbox.put_nowait({"type": "speech_start", "barge_in": False})  # a cough...
            await asyncio.sleep(0.05)
            backend.gate("llm").set()
            await asyncio.sleep(0.05)
            assert link.count("play_start") == 0, "Aadi must not talk while the user might be talking"
            link.inbox.put_nowait(np.full(1600, 0.09, dtype=np.float32))
            link.inbox.put_nowait({"type": "speech_end"})  # ...that transcribes to nothing

        await run_loop(loop, link, script)
        assert backend.commits == [("It is noon.", False)]

    asyncio.run(main())


def test_hesitation_utterance_never_starts_or_aborts_a_turn():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link,
            {1: "Um.", 2: "Open YouTube", 3: "Uh"},
            [["wait:llm", text("Opened YouTube.")]],
            max_turns=1,
        )

        async def script():
            link.say(1)  # idle hesitation: ignored
            await asyncio.sleep(0.05)
            assert backend.turns == []
            link.say(2)
            await asyncio.sleep(0.05)
            link.say(3)  # hesitation while thinking: must not abort turn 2
            await asyncio.sleep(0.05)
            backend.gate("llm").set()

        await run_loop(loop, link, script)
        assert backend.turns == ["Open YouTube"]
        assert backend.commits == [("Opened YouTube.", False)]
        assert ("noise", "Um.") in loop.ignored and ("noise", "Uh") in loop.ignored

    asyncio.run(main())


def test_a_new_request_while_thinking_replaces_the_turn():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link,
            {1: "Set a reminder for", 2: "tomorrow at nine"},
            [["wait:never", text("unused")], [text("Done.")]],
            max_turns=2,
        )

        async def script():
            link.say(1)
            await asyncio.sleep(0.05)
            link.say(2)

        await run_loop(loop, link, script)
        assert backend.turns == ["Set a reminder for", "tomorrow at nine"]
        assert backend.commits == [("", True), ("Done.", False)]

    asyncio.run(main())


def test_early_transcript_is_reused_at_end_of_turn():
    async def main():
        link = FakeLink()
        stt = FakeSTT({1: "Hello"})
        backend = ScriptedBackend([[text("Hi.")]])
        loop = VoiceLoop(link, stt, FakeTTS(), backend, ui=lambda _l: None, max_turns=1)

        async def script():
            link.say(1, early=True)

        await run_loop(loop, link, script)
        assert stt.calls == 1
        assert loop.history[0].early_stt

    asyncio.run(main())


@pytest.mark.parametrize("answer, allow", [("Yes, go ahead.", True), ("No, don't do that.", False)])
def test_spoken_approval(answer, allow):
    async def main():
        link = FakeLink()
        approval = AgentEvent("approval", name="rm -rf ~/old", detail="recursive delete", request="a1")
        loop, backend = make_loop(
            link,
            {1: "Delete my old folder", 2: answer},
            [[text("Let me check. "), AgentEvent("tool_start", name="terminal"), approval, text("All done.")]],
            max_turns=1,
        )

        async def script():
            link.say(1)
            # The question closes the playback segment, so the answer is not a barge-in.
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.say(2)

        await run_loop(loop, link, script)
        assert backend.approvals == [("a1", allow)]
        assert backend.commits == [("All done.", False)]
        assert [s for s in link.sent if s[0] != "audio"] == [
            ("play_start", 1), ("play_end", 1), ("play_start", 2), ("play_end", 2)
        ]
        assert link.listens == [APPROVAL_TIMEOUT_S], "push to talk needs the mic opened for the answer"
        assert "asking" in link.statuses

    asyncio.run(main())


def test_a_tool_question_is_asked_in_its_own_words():
    async def main():
        link = FakeLink()
        spoken: list[str] = []

        class RecordingTTS(FakeTTS):
            async def astream(self, text: str):
                spoken.append(text)
                async for pcm in super().astream(text):
                    yield pcm

        backend = ScriptedBackend(
            [[AgentEvent("approval", name="system", text="Should I restart the laptop?", request="t1"), text("Okay.")]]
        )
        loop = VoiceLoop(link, FakeSTT({1: "Restart", 2: "No"}), RecordingTTS(), backend, ui=lambda _l: None, max_turns=1)

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.say(2)

        await run_loop(loop, link, script)
        assert spoken[0] == "Should I restart the laptop?"
        assert backend.approvals == [("t1", False)]

    asyncio.run(main())


def test_wake_word_mode_ignores_speech_without_the_name():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link,
            {1: "Did you feed the cat?", 2: "Hey Adi, what time is it?"},
            [[text("It is noon.")]],
            max_turns=1,
            mode="wake_word",
        )

        async def script():
            link.say(1)
            link.say(2)

        await run_loop(loop, link, script)
        assert backend.turns == ["What time is it?"], "the name is cut from the request"

    asyncio.run(main())


def test_wake_word_alone_opens_the_mic_for_the_request():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link,
            {1: "Aadi.", 2: "Turn the volume down"},
            [[text("Done.")]],
            max_turns=1,
            mode="wake_word",
            listen_timeout_s=6.0,
        )

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.listens == [6.0])
            # The core opened the mic, so the request comes from "listen", not hands free.
            link.say(2, source="listen")

        await run_loop(loop, link, script)
        assert backend.turns == ["Turn the volume down"]

    asyncio.run(main())


def test_wake_word_mode_keeps_talking_over_unaddressed_speech():
    async def main():
        link = FakeLink(auto_done=False)
        loop, backend = make_loop(
            link,
            {1: "Tell me a story", 2: "Somebody else talking"},
            [[text("Once upon a time there was a fox.")]],
            max_turns=1,
            mode="wake_word",
        )

        async def script():
            link.say(1, source="hotkey")
            await link.wait_until(lambda: link.count("play_start") == 1)
            link.say(2)  # hands free, while Aadi is talking: overheard, not a barge-in
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.inbox.put_nowait({"type": "play_done", "id": 1, "played": link.samples})

        await run_loop(loop, link, script)
        assert link.count("stop") == 0
        assert backend.commits == [("Once upon a time there was a fox.", False)]

    asyncio.run(main())


def test_wake_word_mode_ignores_its_own_name_coming_back_as_echo():
    async def main():
        link = FakeLink(auto_done=False)
        loop, backend = make_loop(
            link,
            {1: "Who are you", 2: "Hi, I'm Aadi."},
            [[text("Hi, I'm Aadi, your voice assistant on this laptop.")]],
            max_turns=1,
            mode="wake_word",
        )

        async def script():
            link.say(1, source="hotkey")
            await link.wait_until(lambda: link.count("play_start") == 1)
            # Open speakers: the mic hears Aadi say its own name ("..., Aadi" would wake it).
            link.say(2)
            await link.wait_until(lambda: link.count("play_end") == 1)
            await asyncio.sleep(0.05)
            link.inbox.put_nowait({"type": "play_done", "id": 1, "played": link.samples})

        await run_loop(loop, link, script)
        assert backend.turns == ["Who are you"]
        assert link.count("stop") == 0 and link.listens == []
        assert loop.ignored == [("echo", "Hi, I'm Aadi.")]

    asyncio.run(main())


def test_echo_that_cut_aadi_off_does_not_become_a_request():
    async def main():
        link = FakeLink(auto_done=False)
        metrics: list[dict] = []
        loop, backend = make_loop(
            link,
            {1: "What's the capital of France?", 2: "the capital of France is Paris", 3: "Thanks"},
            [[text("The capital of France is Paris, a city on the Seine.")], [text("You're welcome.")]],
            max_turns=2,
            metrics=metrics.append,
        )

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.count("play_end") == 1)
            # Always on, open speakers: Aadi's own voice triggered a barge-in.
            link.inbox.put_nowait({"type": "barge_in", "id": 1, "played": 600, "played_ms": 25})
            link.say(2, barge_in=True)
            await link.wait_until(lambda: ("echo", "the capital of France is Paris") in loop.ignored)
            link.say(3)
            await link.wait_until(lambda: link.count("play_end") == 2)
            link.inbox.put_nowait({"type": "play_done", "id": 2, "played": link.samples})

        await run_loop(loop, link, script)
        assert backend.turns == ["What's the capital of France?", "Thanks"]
        assert backend.commits[0] == ("The capital of France is Paris,", True)
        # The cut turn settles in the background, so "ignored" may come before its "turn".
        assert sorted(m["kind"] for m in metrics) == ["barge_in", "ignored", "turn", "turn"]
        first = next(m for m in metrics if m["kind"] == "turn")
        ignored = next(m for m in metrics if m["kind"] == "ignored")
        assert first["interrupted"] and first["source"] == "hands_free" and first["mode"] == "always_on"
        assert first["first_audio_ms"] is not None and first["reply_words"] == 6
        assert ignored == {"t": ignored["t"], "kind": "ignored", "mode": "always_on", "why": "echo", "source": "hands_free"}

    asyncio.run(main())


@pytest.mark.parametrize("answer, allow", [("Go ahead.", True), ("No.", False)])
def test_a_quick_answer_that_repeats_the_question_is_still_an_answer(answer, allow):
    async def main():
        link = FakeLink()
        approval = AgentEvent("approval", name="system", text="Should I go ahead?", request="t1")
        loop, backend = make_loop(link, {1: "Restart the laptop", 2: answer}, [[approval, text("Okay.")]], max_turns=1)

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.say(2, source="listen")  # right after the question ended: in the echo tail

        await run_loop(loop, link, script)
        assert backend.approvals == [("t1", allow)]
        assert loop.ignored == []

    asyncio.run(main())


@pytest.mark.parametrize(
    "heard, spoken, echo",
    [
        ("The capital of France is Paris.", "The capital of France is Paris, on the Seine.", True),
        ("capital of France is", "The capital of France is Paris.", True),
        ("Aadi.", "Hi, I'm Aadi.", True),
        ("What is it?", "It is what it is, and what is more, it rains.", False),
        ("Stop, what comes after three?", "One two three four five six.", False),
        ("Hey Aadi, what's the time?", "Hi, I'm Aadi, your assistant.", False),
        ("Thanks.", "You're welcome.", False),
        ("Anything.", "", False),
    ],
)
def test_is_echo(heard, spoken, echo):
    assert is_echo(heard, spoken) is echo


def test_metrics_record_wake_word_misses_and_name_only():
    async def main():
        link = FakeLink()
        metrics: list[dict] = []
        loop, _ = make_loop(
            link, {1: "Pass the salt", 2: "Hey Aadi.", 3: "What's the time"}, [[text("Noon.")]],
            max_turns=1, mode="wake_word", metrics=metrics.append,
        )

        async def script():
            link.say(1)
            link.say(2)
            await link.wait_until(lambda: link.listens)
            link.say(3, source="listen")

        await run_loop(loop, link, script)
        assert [(m["kind"], m.get("why")) for m in metrics] == [
            ("ignored", "not_addressed"), ("listen", "name_only"), ("turn", None)
        ]
        assert metrics[-1]["source"] == "listen" and metrics[-1]["tools"] == []

    asyncio.run(main())


def test_a_hotkey_utterance_never_needs_the_name():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(link, {1: "What's the weather"}, [[text("Sunny.")]], max_turns=1, mode="wake_word")

        async def script():
            link.say(1, source="hotkey")

        await run_loop(loop, link, script)
        assert backend.turns == ["What's the weather"]

    asyncio.run(main())


def test_the_floor_is_held_while_the_talk_key_mic_is_open():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link, {1: "Remind me", 2: "to call mom"}, [["wait:llm", text("Sure.")], [text("Okay.")]], max_turns=1,
            mode="push_to_talk",
        )

        async def script():
            link.say(1, source="hotkey")
            await asyncio.sleep(0.05)
            link.inbox.put_nowait({"type": "mic", "open": True, "source": "hotkey"})  # held again
            await asyncio.sleep(0.05)
            backend.gate("llm").set()
            await asyncio.sleep(0.1)
            assert link.count("play_start") == 0, "Aadi must wait while the talk key is down"
            link.inbox.put_nowait({"type": "mic", "open": False, "source": "hotkey"})

        await run_loop(loop, link, script)
        assert backend.commits == [("Sure.", False)]

    asyncio.run(main())


def test_a_notice_is_spoken_but_not_part_of_the_reply():
    async def main():
        link = FakeLink()
        lines: list[str] = []
        backend = ScriptedBackend([[AgentEvent("notice", text="One moment."), text("It is noon.")]])
        loop = VoiceLoop(link, FakeSTT({1: "Time?"}), FakeTTS(), backend, ui=lines.append, max_turns=1)

        async def script():
            link.say(1)

        await run_loop(loop, link, script)
        assert backend.commits == [("It is noon.", False)]
        assert sum(n for kind, n in link.sent if kind == "audio") == 5 * SAMPLES_PER_WORD
        assert "  [One moment.]" in lines

    asyncio.run(main())


def test_a_failed_turn_is_announced():
    async def main():
        link = FakeLink()
        spoken: list[str] = []

        class RecordingTTS(FakeTTS):
            async def astream(self, text: str):
                spoken.append(text)
                async for pcm in super().astream(text):
                    yield pcm

        backend = ScriptedBackend([[RateLimitedError("429", retry_after_s=20.0)], [text("Hello.")]])
        loop = VoiceLoop(link, FakeSTT({1: "Hi", 2: "Hi again"}), RecordingTTS(), backend, ui=lambda _l: None, max_turns=2)

        async def script():
            link.say(1)
            await link.wait_until(lambda: link.count("play_end") == 1)
            link.say(2)

        await run_loop(loop, link, script)
        assert spoken[0] == "I've hit the language model's rate limit. Please ask me again in about 20 seconds."
        assert backend.commits == [("", True), ("Hello.", False)]

    asyncio.run(main())


def test_status_follows_the_turn_and_quit_ends_the_loop():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(link, {1: "Hi"}, [[text("Hello.")]])

        async def script():
            link.say(1)
            await link.wait_until(lambda: backend.commits)
            await link.wait_until(lambda: link.statuses[-1:] == ["idle"])
            link.inbox.put_nowait({"type": "activation", "mode": "always_on", "muted": True})
            link.inbox.put_nowait({"type": "quit"})

        await run_loop(loop, link, script)
        assert loop.quit_requested and loop.muted
        assert {"listening", "speaking"} <= set(link.statuses)

    asyncio.run(main())


@pytest.mark.parametrize(
    "said, request_",
    [
        ("Hey Adi, what time is it?", "What time is it?"),
        ("Aadi open notepad", "Open notepad"),
        ("Okay Addie, play some music.", "Play some music"),
        ("What time is it, Aadi?", "What time is it?"),
        ("Hi Aadhi.", ""),
        ("Hi Audie.", ""),
        ("Hey A.", ""),  # a clipped lone name
        ("Adi", ""),
        # Spelled as letters (seen with British and some American voices)
        ("Hey A D.", ""),
        ("Okay, R D.", ""),
        ("Hey RD, what time is it?", "What time is it?"),
        ("Hey ID.", ""),
        ("Hi R D", ""),
        ("What's the weather, A.D.?", "What's the weather?"),
        ("Hey Addy, what time is it?", "What time is it?"),
        # Real-voice transcriptions from live sessions
        ("Hello Ali, what's up?", "What's up?"),
        ("Yo bro Adi uh can you play Despacito?", "Can you play Despacito?"),
        ("Open YouTube on my Edge Rd.", "Open YouTube on my Edge"),
        (
            "Hey, are the open repositories page of my GitHub account?",
            "Open repositories page of my GitHub account?",
        ),
    ],
)
def test_wake_word_matches(said, request_):
    match = WakeWord("hey aadi").match(said)
    assert match.found
    assert match.request == request_
    assert not match.guessed


@pytest.mark.parametrize(
    "said",
    [
        "Add milk to the list", "Turn up the audio", "Eddie is here", "Andy, come here", "I told Adi about it",
        "Did you feed the cat?", "Hey Bob.", "A.", "Hey, a cat!", "", "I need a hand.", "Hey, I think so.",
        "Hey ED.", "Hey DJ.", "OK.", "I'd like a word.", "Hey there.", "Hey, are the kids home?", "Skip the ad.",
    ],
)  # fmt: skip
def test_wake_word_rejects(said):
    assert not WakeWord("hey aadi").match(said).found
    assert not WakeWord("hey aadi").match(said, speech_ms=700).found or said in ("OK.",)


@pytest.mark.parametrize(
    "said, speech_ms, found",
    [("Hey.", 640, True), ("Hey.", 480, False), ("Okay.", 700, True), ("Hey.", None, False), ("Bob.", 900, False)],
)
def test_a_long_lone_greeting_counts_as_the_name(said, speech_ms, found):
    match = WakeWord("hey aadi").match(said, speech_ms=speech_ms)
    assert match.found is found
    assert match.guessed is found and match.request == ""


def test_a_long_hey_opens_the_mic_in_wake_word_mode():
    async def main():
        link = FakeLink()
        metrics: list[dict] = []
        loop, backend = make_loop(
            link, {1: "Hey.", 2: "Hey.", 3: "What's the time"}, [[text("Noon.")]],
            max_turns=1, mode="wake_word", metrics=metrics.append,
        )  # fmt: skip

        async def script():
            link.say(1, speech_ms=400)  # a short "hey" to someone else
            link.say(2, speech_ms=640)  # "Hey Aadi" with the name lost
            await link.wait_until(lambda: link.listens)
            link.say(3, source="listen")

        await run_loop(loop, link, script)
        assert backend.turns == ["What's the time"]
        assert loop.ignored == [("not_addressed", "Hey.")]
        assert ("listen", "long_greeting") in [(m["kind"], m.get("why")) for m in metrics]

    asyncio.run(main())


@pytest.mark.parametrize(
    "exc, line",
    [
        (RateLimitedError("429"), "I've hit the language model's rate limit. Please ask me again in a minute."),
        (LLMError("Groq rejected the API key"), "The language model rejected my API key. Please check the key in the settings."),
        (CoreError("gone"), None),
    ],
)
def test_spoken_error(exc, line):
    assert spoken_error(exc) == line


@pytest.mark.parametrize(
    "said, allow",
    [
        ("Yes.", True),
        ("yeah go ahead", True),
        ("Okay, do it.", True),
        ("Sure", True),
        ("No.", False),
        ("Yes, wait, no.", False),
        ("I don't know", False),
        ("Okay but not that folder", False),
        ("", False),
        ("What is it?", False),
    ],
)
def test_is_yes(said, allow):
    assert is_yes(said) is allow


def test_cursor_partial_chunks_segments_and_tool_boundaries():
    cursor = SpokenCursor()
    a = cursor.begin(1, "Let me check that.")
    cursor.extend(a, 400)
    cursor.boundary()  # tool call
    b = cursor.begin(1, "You have twelve files")
    cursor.extend(b, 400)
    c = cursor.begin(1, "in Downloads.")
    cursor.extend(c, 200)
    # 400 samples of segment 1 = only the pre-tool text, which is not part of the reply.
    assert cursor.heard(1, 400) == ""
    assert cursor.heard(1, 700) == "You have twelve"
    assert cursor.heard(1, 900) == "You have twelve files in"
    assert cursor.heard(1, 5000) == "You have twelve files in Downloads."
    q = cursor.begin(2, "")  # approval question: spoken but not reply text
    cursor.extend(q, 300)
    d = cursor.begin(3, "Deleted.")
    cursor.extend(d, 100)
    assert cursor.heard(3, 50) == "You have twelve files in Downloads."
    assert cursor.heard(None, 0) == "You have twelve files in Downloads. Deleted."


@pytest.mark.parametrize(
    "command, target",
    [
        ('rm -rf "C:/Users/aditya/Voice Test"', "Voice Test"),
        ("rm -rf ~/old/", "old"),
        ("rm -rf ~", "your home folder"),
        ("rm -rf /", "the whole drive"),
        ("taskkill /F /IM notepad.exe", ""),
        (r"reg delete HKCU\Software\Foo /f", "Foo"),
        ("kill -9 1234", ""),
    ],
)
def test_command_target_for_the_spoken_question(command, target):
    assert command_target(command) == target


def test_notch_ui_events_and_click_approval():
    async def main():
        link = FakeLink()
        loop, backend = make_loop(
            link,
            {1: "Restart my laptop"},
            [
                [
                    AgentEvent("tool_start", name="system"),
                    AgentEvent("approval", name="system:restart", detail="restart", request="req-1", text="Restart the laptop?"),
                    text("Restarting in thirty seconds."),
                ]
            ],
            max_turns=1,
        )

        async def script():
            link.say(1)
            await link.wait_until(lambda: any(e["event"] == "ask" for e in link.ui_events))
            link.inbox.put_nowait({"type": "ui_action", "action": "approve"})

        await run_loop(loop, link, script)
        assert backend.approvals == [("req-1", True)]
        kinds = [e["event"] for e in link.ui_events]
        assert kinds == ["heard", "tool", "ask", "answered", "say"]
        assert link.ui_events[0]["text"] == "Restart my laptop"
        assert link.ui_events[1]["name"] == "system"
        assert link.ui_events[2]["question"] == "Restart the laptop?"
        assert link.ui_events[4]["text"] == "Restarting in thirty seconds."

    asyncio.run(main())


def test_reload_settings_triggers_on_reload():
    async def main():
        link = FakeLink()
        seen: list[list[str]] = []
        done = asyncio.Event()

        async def on_reload(changed: list[str]) -> None:
            seen.append(changed)
            done.set()

        loop, _ = make_loop(link, {}, [], max_turns=1)
        loop.on_reload = on_reload

        async def script():
            link.inbox.put_nowait({"type": "reload_settings", "changed": ["STT model", "TTS model"]})
            await asyncio.wait_for(done.wait(), 2.0)
            link.inbox.put_nowait({"type": "quit"})

        await run_loop(loop, link, script)
        assert seen == [["STT model", "TTS model"]]

    asyncio.run(main())
