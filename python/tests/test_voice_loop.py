"""Voice loop against a fake aadi-core, fake STT/TTS and a scripted agent."""

import asyncio
from collections.abc import AsyncIterator

import numpy as np
import pytest

from aadi_brain.agent.backends import AgentBackend, AgentEvent
from aadi_brain.voice.cursor import SpokenCursor
from aadi_brain.voice.loop import VoiceLoop, command_target, is_yes

SAMPLES_PER_WORD = 100


class FakeLink:
    """Plays the core's part: records what the brain sends, and lets the test
    push events. Replies are "played" instantly unless auto_done is off."""

    def __init__(self, *, auto_done: bool = True) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[tuple] = []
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

    def say(self, code: int, *, early: bool = False, barge_in: bool = False) -> None:
        """An utterance whose audio encodes `code` for the fake STT."""
        self.inbox.put_nowait({"type": "speech_start", "barge_in": barge_in})
        self.inbox.put_nowait(np.full(1600, code / 100, dtype=np.float32))
        if early:
            self.inbox.put_nowait({"type": "pause"})
        self.inbox.put_nowait({"type": "speech_end", "speech_ms": 100, "total_ms": 700, "forced": False})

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

    asyncio.run(main())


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
