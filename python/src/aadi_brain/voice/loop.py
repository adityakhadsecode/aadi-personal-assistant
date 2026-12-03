"""The voice loop: utterances from aadi-core -> STT -> agent -> TTS -> aadi-core.

States: idle -> listening (user talks) -> thinking (agent works) -> speaking
(TTS plays), plus asking (waiting for a spoken yes/no on a dangerous command).

Barge-in: aadi-core flushes the speaker itself the moment it hears sustained
speech over Aadi, then reports how many samples of the reply were played. The
loop cancels the turn (which interrupts the agent), maps the played samples to
the words heard with the spoken cursor, and commits only those words, so the
next turn knows exactly where Aadi was cut off.

Other rules:
* The floor: while the user is talking, Aadi does not start a new reply; if the
  utterance turns out to be noise the reply goes ahead.
* A new request while Aadi is still thinking replaces the old turn.
* Transcription starts early on the core's "pause" (silence before the end of
  turn), so most of the STT time hides inside the end-of-turn wait.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import re
import shlex
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..agent.backends import AgentBackend, AgentError, AgentEvent
from ..core.context import INTERRUPT_MARK
from ..llm import LLMError
from ..log import get_logger
from ..speech import SpeechError
from ..speech.chunker import SpeechChunker
from .cursor import SpokenCursor
from .link import CoreError

log = get_logger("voice")

APPROVAL_TIMEOUT_S = 30.0
STOP_ACK_TIMEOUT_S = 1.0
PLAY_DONE_TIMEOUT_S = 120.0

_YES = re.compile(r"^(yes|yeah|yep|yup|sure|ok|okay|allow it|allow|approved?|go ahead|do it|please do|affirmative)\b")
_NO = re.compile(r"\b(no|nope|don't|dont|do not|not|stop|wait|cancel|deny|never)\b")


def is_yes(text: str) -> bool:
    """Spoken approval. Only a clear yes counts; anything unclear is a no."""
    t = re.sub(r"[^\w' ]+", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return bool(_YES.match(t)) and not _NO.search(t)


def command_target(command: str) -> str:
    """The file or folder a flagged command acts on, for the spoken question
    ("a recursive delete of Voice Test"). Empty when there is no clear path."""
    try:
        # Not POSIX mode: keep Windows backslashes, strip the quotes ourselves.
        tokens = [t.strip("'\"") for t in shlex.split(command, posix=False)]
    except ValueError:
        tokens = command.split()
    for token in reversed(tokens):
        if token.startswith("-") or re.fullmatch(r"/[A-Za-z?]{1,3}", token):
            continue  # an option, or a Windows switch like /F
        if token in ("~", "~/", "$HOME", "$HOME/"):
            return "your home folder"
        if token in ("/", "/*", "C:/", "C:\\", "/c", "/c/"):
            return "the whole drive"
        if any(ch in token for ch in "/\\~"):
            name = re.split(r"[/\\]", token.rstrip("/\\"))[-1]
            return name if name not in ("", ".", "..") else token
    return ""


def _has_words(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class STT(Protocol):
    async def atranscribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> str: ...


class TTS(Protocol):
    sample_rate: int

    def astream(self, text: str) -> AsyncIterator[np.ndarray]: ...


class Link(Protocol):
    def events(self) -> AsyncIterator[dict[str, Any] | np.ndarray]: ...
    async def play_start(self, reply_id: int) -> None: ...
    async def send_audio(self, pcm: np.ndarray) -> None: ...
    async def play_end(self, reply_id: int) -> None: ...
    async def stop(self) -> None: ...


_BOUNDARY = object()


@dataclass
class _Question:
    text: str
    spoken: asyncio.Future


@dataclass
class TurnStats:
    text: str
    stt_ms: float
    early_stt: bool
    marks: dict[str, float] = field(default_factory=dict)
    heard: str = ""
    interrupted: bool = False


class _Turn:
    def __init__(self, loop: VoiceLoop, text: str, *, started: float, stt_ms: float, early: bool) -> None:
        self.loop = loop
        self.text = text
        self.cursor = SpokenCursor()
        self.segment: int | None = None
        self.task: asyncio.Task | None = None
        self.closing = False
        self.settled: asyncio.Task | None = None
        self.committed = False
        self.started = started
        self.stats = TurnStats(text=text, stt_ms=stt_ms, early_stt=early)
        self._printed = False

    def mark(self, name: str) -> None:
        self.stats.marks.setdefault(name, (time.perf_counter() - self.started) * 1000)

    async def run(self) -> None:
        lp = self.loop
        lp._set_state("thinking")
        queue: asyncio.Queue = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(queue))
        raw: list[str] = []  # reply text since the last tool call
        chunker = SpeechChunker()
        try:
            async with aclosing(lp.backend.turn(self.text)) as events:
                async for event in events:
                    if speaker.done():
                        speaker.result()  # surface TTS / link errors now
                    if event.kind == "text":
                        self.mark("first_token")
                        raw.append(event.text)
                        for piece in chunker.feed(event.text):
                            queue.put_nowait(piece)
                    elif event.kind == "tool_start":
                        for piece in chunker.flush():
                            queue.put_nowait(piece)
                        queue.put_nowait(_BOUNDARY)
                        raw.clear()
                        lp.ui(f"  [tool: {event.name}]")
                    elif event.kind == "approval":
                        for piece in chunker.flush():
                            queue.put_nowait(piece)
                        allow = await self._ask_approval(event, queue)
                        await lp.backend.answer_approval(event.request, allow)
            for piece in chunker.flush():
                queue.put_nowait(piece)
            queue.put_nowait(None)
            await speaker
        except BaseException:
            speaker.cancel()
            with contextlib.suppress(BaseException):
                await speaker
            raise
        if self.closing:
            return  # cut at the very end; the interrupt commits what was heard
        self.committed = True
        self.stats.heard = "".join(raw)
        await lp.backend.commit(self.stats.heard, interrupted=False)

    # -- speaking ------------------------------------------------------------

    async def _speak(self, queue: asyncio.Queue) -> None:
        while (item := await queue.get()) is not None:
            if item is _BOUNDARY:
                self.cursor.boundary()
            elif isinstance(item, _Question):
                await self._say(item.text, reply_text=False)
                await self._end_segment()
                if not item.spoken.done():
                    item.spoken.set_result(None)
            else:
                await self._say(item, reply_text=True)
        await self._end_segment()

    async def _say(self, text: str, *, reply_text: bool) -> None:
        lp = self.loop
        await lp.floor.wait()  # never start talking over the user
        if self.closing:
            return  # being interrupted: say nothing more
        if self.segment is None:
            self.segment = next(lp._segment_ids)
            await lp.link.play_start(self.segment)
            lp._set_state("speaking")
        chunk = self.cursor.begin(self.segment, text if reply_text else "")
        async with aclosing(lp.tts.astream(text)) as audio:
            async for pcm in audio:
                self.mark("first_audio")
                await lp.link.send_audio(pcm)
                self.cursor.extend(chunk, len(pcm))
        lp.ui(f"{lp.name.lower() + ':' if not self._printed else ' ' * (len(lp.name) + 1)} {text}")
        self._printed = True

    async def _end_segment(self) -> None:
        if self.segment is None or self.closing:
            return
        segment = self.segment
        done = self.loop._expect(("segment", segment))
        await self.loop.link.play_end(segment)
        await asyncio.wait_for(done, PLAY_DONE_TIMEOUT_S)
        if self.segment == segment:
            self.segment = None

    async def _ask_approval(self, event: AgentEvent, queue: asyncio.Queue) -> bool:
        lp = self.loop
        detail = event.detail or "a command that needs your permission"
        target = command_target(event.name)
        what = f"{detail}, on {target}" if target else detail
        question = _Question(
            f"Before I do that, I need your OK. It is flagged as {what}. Should I go ahead?",
            asyncio.get_running_loop().create_future(),
        )
        queue.put_nowait(question)
        await question.spoken
        lp.ui(f"  [approval needed: {detail}]  command: {event.name}  (say yes or no)")
        lp._set_state("asking")
        lp._answer = asyncio.get_running_loop().create_future()
        try:
            answer = await asyncio.wait_for(lp._answer, APPROVAL_TIMEOUT_S)
        except TimeoutError:
            answer = ""
        finally:
            lp._answer = None
        allow = is_yes(answer)
        lp.ui(f"  [{'allowed' if allow else 'denied'}]")
        lp._set_state("thinking")
        return allow


class VoiceLoop:
    def __init__(
        self,
        link: Link,
        stt: STT,
        tts: TTS,
        backend: AgentBackend,
        *,
        name: str = "Aadi",
        ui: Callable[[str], None] | None = None,
        on_state: Callable[[str], None] | None = None,
        max_turns: int | None = None,
    ) -> None:
        self.link = link
        self.stt = stt
        self.tts = tts
        self.backend = backend
        self.name = name
        self.ui = ui or (lambda line: print(line, flush=True))
        self.on_state = on_state
        self.max_turns = max_turns
        self.state = "idle"
        self.history: list[TurnStats] = []
        self.floor = asyncio.Event()
        self.floor.set()
        self.turn: _Turn | None = None
        self._utterance: list[np.ndarray] | None = None
        self._early: tuple[int, asyncio.Task] | None = None
        self._answer: asyncio.Future | None = None
        self._waiters: dict[tuple[str, Any], asyncio.Future] = {}
        self._utterance_lock = asyncio.Lock()
        self._segment_ids = itertools.count(1)
        self._done = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()

    # -- lifecycle ---------------------------------------------------------------

    async def run(self) -> None:
        reader = asyncio.create_task(self._read_events())
        finished = asyncio.create_task(self._done.wait())
        try:
            await asyncio.wait({reader, finished}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            finished.cancel()
            if self.turn is not None:
                settle = self._begin_interrupt(self.turn, None, "shutdown")
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(settle), 20)
            reader.cancel()
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(reader, *self._tasks, return_exceptions=True)
        if not self._done.is_set():
            raise CoreError("aadi-core closed the connection")

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("voice task failed", exc_info=task.exception())

    def _set_state(self, state: str) -> None:
        if state != self.state:
            log.debug("state %s -> %s", self.state, state)
            self.state = state
            if self.on_state:
                self.on_state(state)

    def _expect(self, key: tuple[str, Any]) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        self._waiters[key] = fut
        return fut

    def _resolve(self, key: tuple[str, Any], msg: dict[str, Any]) -> None:
        fut = self._waiters.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_result(msg)

    # -- events from the core ---------------------------------------------------

    async def _read_events(self) -> None:
        async for event in self.link.events():
            if isinstance(event, np.ndarray):
                if self._utterance is not None:
                    self._utterance.append(event)
                continue
            kind = event.get("type")
            if kind == "speech_start":
                self._on_speech_start(bool(event.get("barge_in")))
            elif kind == "pause":
                self._on_pause()
            elif kind == "resume":
                self._early = None
            elif kind == "speech_end":
                self._on_speech_end()
            elif kind == "barge_in":
                self._on_barge_in(event)
                self._resolve(("segment", event.get("id")), event)
            elif kind == "play_done":
                # Mark it finished now: speech queued right behind this event
                # is an answer, not a barge-in.
                if self.turn is not None and self.turn.segment == event.get("id"):
                    self.turn.segment = None
                self._resolve(("segment", event.get("id")), event)
            elif kind == "stopped":
                self._resolve(("stopped", None), event)
            elif kind == "error":
                log.warning("aadi-core: %s", event.get("message"))

    def _on_speech_start(self, barge_in: bool) -> None:
        self._utterance = []
        self._early = None
        self.floor.clear()
        turn = self.turn
        if turn is not None and turn.segment is not None and not barge_in:
            # Speech began just before Aadi's audio did, so the core did not
            # call it a barge-in. It is one: stop talking.
            self._begin_interrupt(turn, None, "talked over")
        self._set_state("listening")

    def _on_pause(self) -> None:
        if not self._utterance:
            return
        pcm = np.concatenate(self._utterance)
        task = asyncio.create_task(self.stt.atranscribe(pcm))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # never "exception was never retrieved"
        self._early = (len(pcm), task)

    def _on_speech_end(self) -> None:
        pcm = np.concatenate(self._utterance) if self._utterance else np.zeros(0, np.float32)
        self._utterance = None
        early, self._early = self._early, None
        self._spawn(self._on_utterance(pcm, early))

    def _on_barge_in(self, event: dict[str, Any]) -> None:
        turn = self.turn
        if turn is None or turn.segment != event.get("id"):
            return
        log.info("barge-in after %s ms of reply %s", event.get("played_ms"), event.get("id"))
        self._begin_interrupt(turn, int(event.get("played") or 0), "interrupted")

    # -- utterances ------------------------------------------------------------------

    async def _on_utterance(self, pcm: np.ndarray, early: tuple[int, asyncio.Task] | None) -> None:
        async with self._utterance_lock:
            t0 = time.perf_counter()
            try:
                if early is not None:
                    text = await early[1]
                else:
                    text = await self.stt.atranscribe(pcm)
            except (SpeechError, Exception) as exc:  # noqa: BLE001 (a bad clip must not end the loop)
                log.warning("transcription failed: %s", exc)
                text = ""
            stt_ms = (time.perf_counter() - t0) * 1000
            text = text.strip()
            log.info(
                "heard %r (%.1f s of audio, transcript ready %.0f ms after end of speech%s)",
                text, len(pcm) / 16000, stt_ms, ", started early" if early else "",
            )
            if not _has_words(text):
                self.floor.set()
                if self.turn is None:
                    self._set_state("idle")
                return
            self.ui(f"you: {text}")
            if self._answer is not None and not self._answer.done():
                self._answer.set_result(text)
                self.floor.set()
                return
            if self.turn is not None:
                await self._begin_interrupt(self.turn, None, "replaced by a new request")
            self.floor.set()
            turn = _Turn(self, text, started=t0, stt_ms=stt_ms, early=early is not None)
            self.turn = turn
            turn.task = self._spawn(self._run_turn(turn))

    async def _run_turn(self, turn: _Turn) -> None:
        try:
            await turn.run()
        except asyncio.CancelledError:
            raise
        except (LLMError, AgentError, CoreError, SpeechError, TimeoutError) as exc:
            log.warning("voice turn failed: %s", exc)
            self.ui(f"  [error] {exc}")
            if not turn.closing:
                turn.closing = True
                turn.settled = asyncio.current_task()  # later interrupts wait for this task
                await self._settle(turn, turn.segment, None, "error", cancel=False)
            return
        if not turn.closing:
            self._finish(turn)

    def _finish(self, turn: _Turn) -> None:
        marks = turn.stats.marks
        log.info(
            "voice turn done: stt %.0f ms%s | first token %s | first audio %s ms after end of speech | %s",
            turn.stats.stt_ms,
            " (early)" if turn.stats.early_stt else "",
            f"{marks['first_token']:.0f}" if "first_token" in marks else "-",
            f"{marks['first_audio']:.0f}" if "first_audio" in marks else "-",
            "interrupted" if turn.stats.interrupted else "complete",
        )
        self.history.append(turn.stats)
        if self.turn is turn:
            self.turn = None
            if self._utterance is None:
                self._set_state("idle")
        if self.max_turns is not None and len(self.history) >= self.max_turns:
            self._done.set()

    # -- interruption -----------------------------------------------------------------

    def _begin_interrupt(self, turn: _Turn, played: int | None, why: str) -> asyncio.Task:
        """Mark the turn as closing right away (so nothing commits it twice)
        and settle it in the background. Await the task to wait for it."""
        if turn.settled is None:
            turn.closing = True
            # Capture the playing segment now: the turn may move on before the task runs.
            segment, turn.segment = turn.segment, None
            turn.settled = self._spawn(self._settle(turn, segment, played, why, cancel=True))
        return turn.settled

    async def _settle(self, turn: _Turn, segment: int | None, played: int | None, why: str, *, cancel: bool) -> None:
        if played is None and segment is not None:
            stopped = self._expect(("stopped", None))
            try:
                await self.link.stop()
                reply = await asyncio.wait_for(stopped, STOP_ACK_TIMEOUT_S)
                played = int(reply.get("played") or 0)
                if reply.get("id") is None:
                    segment = None  # it had already finished playing: all of it was heard
            except (TimeoutError, CoreError) as exc:
                log.warning("no stop confirmation from aadi-core: %s", exc)
                played = 0
        turn.segment = None
        if cancel and turn.task is not None and not turn.task.done():
            turn.task.cancel()
            with contextlib.suppress(BaseException):
                await turn.task
        if turn.committed:
            self._finish(turn)
            return
        heard = turn.cursor.heard(segment, played or 0)
        turn.committed = True
        turn.stats.heard = heard
        turn.stats.interrupted = True
        try:
            await self.backend.commit(heard, interrupted=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not record the heard text: %s", exc)
        if heard:
            self.ui(f"  [{why}: heard \"{heard}{INTERRUPT_MARK}\"]")
        else:
            self.ui(f"  [{why} before {self.name} said anything]")
        self._finish(turn)
