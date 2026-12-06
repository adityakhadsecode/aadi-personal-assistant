"""The voice loop: utterances from aadi-core -> STT -> agent -> TTS -> aadi-core.

States: idle -> listening (user talks) -> thinking (agent works) -> speaking
(TTS plays), plus asking (waiting for a spoken yes/no on a dangerous command).

Barge-in: aadi-core flushes the speaker itself the moment it hears sustained
speech over Aadi, then reports how many samples of the reply were played. The
loop cancels the turn (which interrupts the agent), maps the played samples to
the words heard with the spoken cursor, and commits only those words, so the
next turn knows exactly where Aadi was cut off.

Other rules:
* The floor: while the user is talking, or has the mic open with the talk key,
  Aadi does not start a new reply; if the utterance turns out to be noise the
  reply goes ahead.
* A new request while Aadi is still thinking replaces the old turn.
* Transcription starts early on the core's "pause" (silence before the end of
  turn), so most of the STT time hides inside the end-of-turn wait.
* Echo guard: on open speakers the mic hears Aadi itself. A hands-free
  utterance that started while Aadi was talking (or right after) and whose
  transcript repeats Aadi's own recent words is dropped, so Aadi never answers
  its own voice (or wakes itself by saying its name).

Activation (the core's mic gate decides what reaches the brain):
* push to talk / always on: every utterance is a request.
* wake word: hands-free utterances count only when they name Aadi ("Hey Aadi,
  ..." or "..., Aadi?"); the name is cut from the request. Saying just the
  name opens the mic for one request. Voices over Aadi's reply don't stop it
  unless they name Aadi. Utterances through the talk key or after a question
  never need the name.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import re
import shlex
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..agent.backends import AgentBackend, AgentError, AgentEvent
from ..core.context import INTERRUPT_MARK
from ..llm import LLMError, RateLimitedError
from ..log import get_logger
from ..speech import SpeechError
from ..speech.audio import words
from ..speech.chunker import SpeechChunker
from .cursor import SpokenCursor
from .link import CoreError
from .wake import WakeWord

log = get_logger("voice")

APPROVAL_TIMEOUT_S = 30.0
STOP_ACK_TIMEOUT_S = 1.0
PLAY_DONE_TIMEOUT_S = 120.0
# Speech that starts this soon after Aadi's audio ends may still be its echo
# (room reverb, Bluetooth output delay, the VAD's onset time).
ECHO_TAIL_S = 0.8
# Share of the transcript's word pairs that must repeat Aadi's recent speech.
ECHO_MATCH = 0.6
ECHO_MEMORY_WORDS = 400

_YES = re.compile(r"^(yes|yeah|yep|yup|sure|ok|okay|allow it|allow|approved?|go ahead|do it|please do|affirmative)\b")
_NO = re.compile(r"\b(no|nope|don't|dont|do not|not|stop|wait|cancel|deny|never)\b")
_HESITATIONS = {"uh", "uhh", "um", "umm", "hm", "hmm", "mm", "mmm", "er", "erm", "ah", "eh"}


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


def _is_hesitation(text: str) -> bool:
    """Bare filler sounds ("uh", "um", "hmm") that should never start or abort a turn."""
    toks = words(text)
    return bool(toks) and all(t in _HESITATIONS for t in toks)


def is_echo(heard_text: str, spoken: list[str] | str) -> bool:
    """Is this transcript Aadi's own voice coming back through the mic?

    Compared by word pairs, so a user reusing a few of Aadi's words ("what is
    it?") is not mistaken for an echo; a single word counts if Aadi said it.
    """
    heard = words(heard_text)
    said = words(spoken) if isinstance(spoken, str) else spoken
    if not heard or not said:
        return False
    if len(heard) == 1:
        return heard[0] in set(said)
    said_pairs = set(zip(said, said[1:], strict=False))
    pairs = list(zip(heard, heard[1:], strict=False))
    return sum(p in said_pairs for p in pairs) / len(pairs) >= ECHO_MATCH


def spoken_error(exc: BaseException) -> str | None:
    """What Aadi says when a turn fails. None = it can't speak (audio is broken)."""
    if isinstance(exc, (CoreError, SpeechError)):
        return None
    if isinstance(exc, RateLimitedError):
        wait = exc.retry_after_s
        when = f"in about {max(1, round(wait))} seconds" if wait else "in a minute"
        return f"I've hit the language model's rate limit. Please ask me again {when}."
    if isinstance(exc, LLMError):
        if "API key" in str(exc):
            return "The language model rejected my API key. Please check the key in the settings."
        if "timed out" in str(exc):
            return "The language model took too long to answer. Please try again."
        return "Sorry, I couldn't reach the language model. Please try again."
    if isinstance(exc, TimeoutError):
        return "Sorry, that took too long."
    return "Sorry, something went wrong with that request."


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
    async def listen(self, timeout_s: float | None = None) -> None: ...
    async def status(self, state: str) -> None: ...


_BOUNDARY = object()


@dataclass
class _Question:
    text: str
    spoken: asyncio.Future


@dataclass
class _Notice:
    """Spoken but not part of the reply ("One moment, ...")."""

    text: str


@dataclass
class TurnStats:
    text: str
    stt_ms: float
    early_stt: bool
    marks: dict[str, float] = field(default_factory=dict)
    heard: str = ""
    interrupted: bool = False
    source: str = "hands_free"
    tools: list[str] = field(default_factory=list)


class _Turn:
    def __init__(
        self, loop: VoiceLoop, text: str, *, started: float, stt_ms: float, early: bool, source: str = "hands_free"
    ) -> None:
        self.loop = loop
        self.text = text
        self.cursor = SpokenCursor()
        self.segment: int | None = None
        self.task: asyncio.Task | None = None
        self.closing = False
        self.settled: asyncio.Task | None = None
        self.committed = False
        self.started = started
        self.stats = TurnStats(text=text, stt_ms=stt_ms, early_stt=early, source=source)
        self.phase = "thinking"
        self._printed = False

    def mark(self, name: str) -> None:
        self.stats.marks.setdefault(name, (time.perf_counter() - self.started) * 1000)

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self.loop._set_state(phase)

    async def run(self) -> None:
        lp = self.loop
        self.set_phase("thinking")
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
                        self.stats.tools.append(event.name)
                        lp._ui_event("tool", name=event.name)
                        lp.ui(f"  [tool: {event.name}]")
                    elif event.kind == "approval":
                        for piece in chunker.flush():
                            queue.put_nowait(piece)
                        allow = await self._ask_approval(event, queue)
                        await lp.backend.answer_approval(event.request, allow)
                    elif event.kind == "notice":
                        for piece in chunker.flush():
                            queue.put_nowait(piece)
                        queue.put_nowait(_Notice(event.text))
                        lp.ui(f"  [{event.text}]")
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
            elif isinstance(item, _Notice):
                self.loop._ui_event("notice", text=item.text)
                await self._say(item.text, reply_text=False, show=False)
            else:
                await self._say(item, reply_text=True)
        await self._end_segment()

    async def _say(self, text: str, *, reply_text: bool, show: bool = True) -> None:
        lp = self.loop
        await lp.floor.wait()  # never start talking over the user
        if self.closing:
            return  # being interrupted: say nothing more
        if self.segment is None:
            self.segment = next(lp._segment_ids)
            lp._audio_started(self.segment)
            await lp.link.play_start(self.segment)
            self.set_phase("speaking")
        lp._remember_spoken(text)
        if reply_text:
            lp._ui_event("say", text=text)
        chunk = self.cursor.begin(self.segment, text if reply_text else "")
        async with aclosing(lp.tts.astream(text)) as audio:
            async for pcm in audio:
                self.mark("first_audio")
                await lp.link.send_audio(pcm)
                self.cursor.extend(chunk, len(pcm))
        if show:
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
        if event.text:
            asked = event.text  # the tool's own question ("Should I restart the laptop? ...")
        else:
            target = command_target(event.name)
            what = f"{detail}, on {target}" if target else detail
            asked = f"Before I do that, I need your OK. It is flagged as {what}. Should I go ahead?"
        question = _Question(asked, asyncio.get_running_loop().create_future())
        queue.put_nowait(question)
        await question.spoken
        lp.ui(f"  [approval needed: {detail}]  command: {event.name}  (say yes or no)")
        lp._ui_event("ask", question=asked)
        self.set_phase("asking")
        lp._answer = asyncio.get_running_loop().create_future()
        # Push to talk keeps the mic closed: open it for the answer (with a tone).
        with contextlib.suppress(CoreError):
            await lp.link.listen(APPROVAL_TIMEOUT_S)
        try:
            answer = await asyncio.wait_for(lp._answer, APPROVAL_TIMEOUT_S)
        except TimeoutError:
            answer = ""
        finally:
            lp._answer = None
            lp._ui_event("answered")
        allow = is_yes(answer)
        lp.ui(f"  [{'allowed' if allow else 'denied'}]")
        self.set_phase("thinking")
        return allow


def _ms(value: float | None) -> int | None:
    return None if value is None else round(value)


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
        mode: str = "always_on",
        wake_word: str = "hey aadi",
        listen_timeout_s: float = 8.0,
        metrics: Callable[[dict[str, Any]], None] | None = None,
        on_reload: Callable[[list[str]], Awaitable[None]] | None = None,
    ) -> None:
        self.link = link
        self.stt = stt
        self.tts = tts
        self.backend = backend
        self.name = name
        self.ui = ui or (lambda line: print(line, flush=True))
        self.on_state = on_state
        self.max_turns = max_turns
        self.mode = mode
        self.muted = False
        self.wake = WakeWord(wake_word)
        self.listen_timeout_s = listen_timeout_s
        self.state = "idle"
        self.history: list[TurnStats] = []
        self.floor = asyncio.Event()
        self.floor.set()
        self.turn: _Turn | None = None
        self._mic_open = False  # a one-shot mic (talk key / listen) is open
        self._holding = 0  # utterances holding the floor until they are handled
        self._source = "hands_free"  # who opened the utterance in progress
        self._holds_floor = True
        self._utterance: list[np.ndarray] | None = None
        self._early: tuple[int, asyncio.Task] | None = None
        self._answer: asyncio.Future | None = None
        self._waiters: dict[tuple[str, Any], asyncio.Future] = {}
        self._utterance_lock = asyncio.Lock()
        self._segment_ids = itertools.count(1)
        self._done = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._status_dirty = asyncio.Event()
        self.quit_requested = False
        self.metrics = metrics
        self.on_reload = on_reload
        self._reload_lock = asyncio.Lock()
        self.ignored: list[tuple[str, str]] = []  # (why, transcript), for tests and QA
        # Echo guard: Aadi's recent words, the segments playing now, when audio last ended.
        self._spoken_words: deque[str] = deque(maxlen=ECHO_MEMORY_WORDS)
        self._live_segments: set[int] = set()
        self._audio_ended_at: float | None = None
        self._echo_window = ""
        self._pending_utterances = 0  # heard, not handled yet

    # -- lifecycle ---------------------------------------------------------------

    async def run(self) -> None:
        reader = asyncio.create_task(self._read_events())
        finished = asyncio.create_task(self._done.wait())
        status = asyncio.create_task(self._send_status())
        self._status_dirty.set()
        try:
            await asyncio.wait({reader, finished}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            finished.cancel()
            if self.turn is not None:
                settle = self._begin_interrupt(self.turn, None, "shutdown")
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(settle), 20)
            reader.cancel()
            status.cancel()
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(reader, status, *self._tasks, return_exceptions=True)
        if not self._done.is_set():
            raise CoreError("aadi-core closed the connection")

    async def _send_status(self) -> None:
        """Keep the tray in step with the state (latest state wins)."""
        sent = None
        while True:
            await self._status_dirty.wait()
            self._status_dirty.clear()
            if self.state != sent:
                sent = self.state
                try:
                    await self.link.status(sent)
                except CoreError:
                    return

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("voice task failed", exc_info=task.exception())

    def quiet(self) -> bool:
        """Nothing going on: no turn, no utterance in progress or waiting, no audio."""
        return (
            self.turn is None
            and self._utterance is None
            and not self._pending_utterances
            and not self._mic_open
            and not self._live_segments
        )

    def _metric(self, kind: str, **fields: Any) -> None:
        if self.metrics is None:
            return
        try:
            self.metrics({"t": round(time.time(), 3), "kind": kind, "mode": self.mode, **fields})
        except Exception as exc:  # noqa: BLE001 (metrics must never break the loop)
            log.warning("metrics failed: %s", exc)

    # -- echo guard ----------------------------------------------------------------

    def _remember_spoken(self, text: str) -> None:
        self._spoken_words.extend(words(text))

    def _audio_started(self, segment: int) -> None:
        self._live_segments.add(segment)

    def _audio_ended(self, segment: int | None) -> None:
        if segment is None:
            self._live_segments.clear()
        else:
            self._live_segments.discard(segment)
        if not self._live_segments:
            self._audio_ended_at = time.monotonic()

    def _echo_possible(self) -> str:
        """"live" while Aadi is audible, "tail" a moment after, else ""."""
        if self._live_segments:
            return "live"
        if self._audio_ended_at is not None and time.monotonic() - self._audio_ended_at < ECHO_TAIL_S:
            return "tail"
        return ""

    def _ignore(self, why: str, text: str, source: str) -> None:
        self.ignored.append((why, text))
        self._metric("ignored", why=why, source=source)

    def _ui_event(self, event: str, **fields: Any) -> None:
        """Best-effort display event to the notch (never blocks or fails the turn)."""
        fn = getattr(self.link, "ui_event", None)
        if fn is None:
            return

        async def _send() -> None:
            with contextlib.suppress(CoreError):
                await fn(event, **fields)

        self._spawn(_send())

    def _set_state(self, state: str) -> None:
        if state != self.state:
            log.debug("state %s -> %s", self.state, state)
            self.state = state
            self._status_dirty.set()
            if self.on_state:
                self.on_state(state)

    def _update_floor(self) -> None:
        talking = self._utterance is not None and self._holds_floor
        if self._mic_open or talking or self._holding:
            self.floor.clear()
        else:
            self.floor.set()

    def _settle_state(self) -> None:
        """After the user's side went quiet: back to what the turn is doing, or idle."""
        if self._utterance is not None or self._mic_open or self._holding:
            return
        self._set_state(self.turn.phase if self.turn is not None else "idle")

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
                self._on_speech_start(bool(event.get("barge_in")), str(event.get("source") or "hands_free"))
            elif kind == "pause":
                self._on_pause()
            elif kind == "resume":
                self._early = None
            elif kind == "speech_end":
                self._on_speech_end(int(event.get("speech_ms") or 0))
            elif kind == "barge_in":
                self._audio_ended(event.get("id"))
                self._on_barge_in(event)
                self._resolve(("segment", event.get("id")), event)
            elif kind == "play_done":
                self._audio_ended(event.get("id"))
                # Mark it finished now: speech queued right behind this event
                # is an answer, not a barge-in.
                if self.turn is not None and self.turn.segment == event.get("id"):
                    self.turn.segment = None
                self._resolve(("segment", event.get("id")), event)
            elif kind == "stopped":
                self._audio_ended(None)
                self._resolve(("stopped", None), event)
            elif kind == "mic":
                self._mic_open = bool(event.get("open"))
                self._update_floor()
                if self._mic_open:
                    self._set_state("listening")
                else:
                    self._settle_state()
            elif kind == "activation":
                self._on_activation(str(event.get("mode") or self.mode), bool(event.get("muted")))
            elif kind == "quit":
                log.info("quit from the tray")
                self.quit_requested = True
                self._done.set()
            elif kind == "ui_action":
                action = event.get("action")
                if action in ("approve", "deny") and self._answer is not None and not self._answer.done():
                    self.ui(f"  [notch: {action}]")
                    self._answer.set_result("yes" if action == "approve" else "no")
            elif kind == "reload_settings":
                if self.on_reload is not None:
                    changed = [str(c) for c in (event.get("changed") or [])]
                    self._spawn(self._run_reload(changed))
            elif kind == "error":
                log.warning("aadi-core: %s", event.get("message"))

    async def _run_reload(self, changed: list[str]) -> None:
        if self.on_reload is None:
            return
        async with self._reload_lock:
            try:
                await self.on_reload(changed)
            except Exception as exc:  # noqa: BLE001 (reload failure must never crash the loop)
                log.warning("live settings reload failed: %s", exc)
                self._ui_event("reload_status", state="error", message=f"Reload failed: {exc}")

    def _on_activation(self, mode: str, muted: bool) -> None:
        if mode != self.mode:
            self.ui(f"  [listening mode: {mode.replace('_', ' ')}]")
        if muted != self.muted and mode != "push_to_talk":
            self.ui(f"  [hands-free listening {'muted' if muted else 'on'}]")
        self.mode, self.muted = mode, muted

    def _overheard(self, source: str) -> bool:
        """Hands-free speech in wake word mode: maybe not meant for Aadi at all."""
        return self.mode == "wake_word" and source == "hands_free"

    def _on_speech_start(self, barge_in: bool, source: str = "hands_free") -> None:
        self._utterance = []
        self._early = None
        self._source = source
        self._echo_window = self._echo_possible()
        turn = self.turn
        speaking = turn is not None and turn.segment is not None
        # Someone talking over Aadi in wake word mode doesn't pause or stop it;
        # only the transcript (does it name Aadi?) decides.
        self._holds_floor = not (self._overheard(source) and speaking)
        self._update_floor()
        if speaking and not barge_in and not self._overheard(source):
            # Speech began just before Aadi's audio did, so the core did not
            # call it a barge-in. It is one: stop talking.
            self._begin_interrupt(turn, None, "talked over")
        if not self._overheard(source):
            self._set_state("listening")

    def _on_pause(self) -> None:
        if not self._utterance:
            return
        pcm = np.concatenate(self._utterance)
        task = asyncio.create_task(self.stt.atranscribe(pcm))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # never "exception was never retrieved"
        self._early = (len(pcm), task)

    def _on_speech_end(self, speech_ms: int = 0) -> None:
        pcm = np.concatenate(self._utterance) if self._utterance else np.zeros(0, np.float32)
        self._utterance = None
        early, self._early = self._early, None
        holds = self._holds_floor
        if holds:
            self._holding += 1
        self._update_floor()
        self._pending_utterances += 1
        self._spawn(self._on_utterance(pcm, early, self._source, holds, self._echo_window, speech_ms))

    def _on_barge_in(self, event: dict[str, Any]) -> None:
        turn = self.turn
        if turn is None or turn.segment != event.get("id"):
            return
        log.info("barge-in after %s ms of reply %s", event.get("played_ms"), event.get("id"))
        self._metric("barge_in", played_ms=event.get("played_ms"))
        self._begin_interrupt(turn, int(event.get("played") or 0), "interrupted")

    # -- utterances ------------------------------------------------------------------

    async def _on_utterance(
        self,
        pcm: np.ndarray,
        early: tuple[int, asyncio.Task] | None,
        source: str = "hands_free",
        holds: bool = True,
        echo_window: str = "",
        speech_ms: int = 0,
    ) -> None:
        try:
            async with self._utterance_lock:
                await self._handle_utterance(pcm, early, source, echo_window, speech_ms)
        finally:
            self._pending_utterances -= 1
            if holds:
                self._holding -= 1
            self._update_floor()
            self._settle_state()

    async def _handle_utterance(
        self,
        pcm: np.ndarray,
        early: tuple[int, asyncio.Task] | None,
        source: str,
        echo_window: str = "",
        speech_ms: int = 0,
    ) -> None:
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
            "heard %r (%.1f s of audio, %s, transcript ready %.0f ms after end of speech%s)",
            text, len(pcm) / 16000, source, stt_ms, ", started early" if early else "",
        )
        if not _has_words(text):
            self._ignore("noise", text, source)
            return
        if source == "hands_free" and _is_hesitation(text):
            log.info("hesitation, ignored: %r", text)
            self._ignore("noise", text, source)
            return
        answering = self._answer is not None and not self._answer.done()
        # The talk key is pressed on purpose (and cuts Aadi off at once): no echo
        # check. A quick "go ahead" right after "Should I go ahead?" is an answer,
        # so answers are only checked when they began while Aadi was still audible.
        check = echo_window == "live" or (echo_window == "tail" and not answering)
        if check and source != "hotkey" and is_echo(text, list(self._spoken_words)):
            log.info("echo of %s's own voice, ignored: %r", self.name, text)
            self._ignore("echo", text, source)
            return
        if self._answer is not None and not self._answer.done():
            self.ui(f"you: {text}")
            self._answer.set_result(text)
            return
        if self._overheard(source):
            match = self.wake.match(text, speech_ms=speech_ms or None)
            if not match.found:
                log.info("not addressed to %s, ignored: %r", self.name, text)
                self._ignore("not_addressed", text, source)
                return
            self.ui(f"you: {text}")
            if not match.request:
                # Just the name: listen for the request itself (the core plays a tone).
                self._metric("listen", why="long_greeting" if match.guessed else "name_only")
                with contextlib.suppress(CoreError):
                    await self.link.listen(self.listen_timeout_s)
                return
            text = match.request
        else:
            self.ui(f"you: {text}")
        if self.turn is not None:
            await self._begin_interrupt(self.turn, None, "replaced by a new request")
        self._ui_event("heard", text=text)
        turn = _Turn(self, text, started=t0, stt_ms=stt_ms, early=early is not None, source=source)
        self.turn = turn
        turn.task = self._spawn(self._run_turn(turn))

    async def _run_turn(self, turn: _Turn) -> None:
        try:
            await turn.run()
        except asyncio.CancelledError:
            raise
        except (LLMError, AgentError, CoreError, SpeechError, TimeoutError) as exc:
            log.warning("voice turn failed: %s", exc)
            self._metric("error", error=type(exc).__name__)
            self.ui(f"  [error] {exc}")
            if not turn.closing:
                turn.closing = True
                turn.settled = asyncio.current_task()  # later interrupts wait for this task
                await self._settle(turn, turn.segment, None, "error", cancel=False)
                if (line := spoken_error(exc)) is not None:
                    try:
                        await self._announce(line)
                    except (CoreError, SpeechError) as again:
                        log.warning("could not say the error: %s", again)
            return
        if not turn.closing:
            self._finish(turn)

    async def _announce(self, text: str) -> None:
        """Say something outside any turn (an error). Not part of the history."""
        await self.floor.wait()
        if self.turn is not None:
            return  # a new request arrived meanwhile; it matters more
        segment = next(self._segment_ids)
        done = self._expect(("segment", segment))
        self._audio_started(segment)
        await self.link.play_start(segment)
        self._set_state("speaking")
        self._remember_spoken(text)
        async with aclosing(self.tts.astream(text)) as audio:
            async for pcm in audio:
                await self.link.send_audio(pcm)
        await self.link.play_end(segment)
        self.ui(f"{self.name.lower()}: {text}")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(done, PLAY_DONE_TIMEOUT_S)
        self._settle_state()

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
        self._metric(
            "turn",
            source=turn.stats.source,
            stt_ms=round(turn.stats.stt_ms),
            early_stt=turn.stats.early_stt,
            first_token_ms=_ms(marks.get("first_token")),
            first_audio_ms=_ms(marks.get("first_audio")),
            interrupted=turn.stats.interrupted,
            tools=turn.stats.tools,
            reply_words=len(turn.stats.heard.split()),
        )
        self.history.append(turn.stats)
        if self.turn is turn:
            self.turn = None
            self._settle_state()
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
