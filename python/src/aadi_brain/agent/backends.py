"""Agent backends: what answers a user turn.

* ``DirectBackend``: LLM chat through a connector, with Aadi's Windows tools
  (``aadi_brain.tools``) called in-process.
* ``HermesBackend``: Aadi's own Hermes Agent in a worker process (terminal,
  memory, skills; plus Aadi's tools when the "aadi" toolset is on). See
  ``hermes_worker.py`` for the wire protocol.

Both share the barge-in contract used by the CLI now and the voice loop later:

1. ``turn(text)`` yields events. Closing it early (``aclosing`` + break, or
   cancelling the task) interrupts the turn and stops generation.
2. ``commit(heard, interrupted=...)`` then records what the user actually heard,
   so history never contains words that were cut off.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config import AnthropicProvider, ConfigError, Settings
from ..core.context import Conversation
from ..llm import ChatMessage, LLMConnector, RateLimitedError, ToolCall, make_connector
from ..log import get_logger
from ..prompts import agent_rules, build_system_prompt, now_line, soul_text
from ..tools import Toolbox, ToolError
from .hermes_install import HermesInstall, find_hermes

log = get_logger("agent")

WORKER_SCRIPT = Path(__file__).with_name("hermes_worker.py")

# Tool rounds per turn before the model must answer in words.
MAX_TOOL_ROUNDS = 5
# A rate limit that clears within this long is waited out (with a spoken
# "one moment"); a longer one fails the turn and Aadi says when to try again.
RATE_LIMIT_WAIT_S = 12.0
RATE_LIMIT_RETRIES = 2
RATE_LIMIT_NOTICE = "One moment, I'm being rate limited."
# Hermes waits out rate limits (and other retries) silently. If it has said
# nothing for this long, Aadi says so instead of sitting in silence. Its
# slowest normal start (the first turn after launch) is about 4 s.
HERMES_QUIET_NOTICE_S = 6.0
HERMES_QUIET_NOTICE = "One moment."
DENIED = "The user said no, so this was not done. Do not try it again in another way."


class AgentError(Exception):
    """The agent backend failed in a way the user should hear about."""


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """One thing that happened during a turn.

    ``approval``: the agent wants to do something risky (``name`` is the
    command or action, ``detail`` why it was flagged, ``text`` an optional
    ready-made yes/no question). The turn waits until the consumer calls
    ``answer_approval(event.request, allow)``; closing the turn denies it.

    ``notice``: something to tell the user that is not part of the reply
    ("One moment, I'm being rate limited.").
    """

    kind: Literal["text", "tool_start", "tool_done", "approval", "notice"]
    text: str = ""
    name: str = ""
    detail: str = ""
    request: str = ""


class AgentBackend(ABC):
    label: str = "agent"

    async def start(self) -> None:
        """Prepare the backend (spawn processes, warm up)."""

    @abstractmethod
    def turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        """Run one user turn. Closing the iterator early interrupts it."""

    @abstractmethod
    async def commit(self, heard: str, *, interrupted: bool) -> None:
        """Record what the user heard of the last reply."""

    async def answer_approval(self, request: str, allow: bool) -> None:
        """Answer an ``approval`` event from the current turn."""

    async def reset(self) -> None:
        """Forget the conversation."""

    async def aclose(self) -> None:
        """Release resources."""


# --------------------------------------------------------------------------- direct


class DirectBackend(AgentBackend):
    def __init__(self, settings: Settings, connector: LLMConnector, *, tools: Toolbox | None = None) -> None:
        self.connector = connector
        self.tools = tools if tools is not None else Toolbox(())
        self.label = connector.label + (f" + {len(self.tools)} tools" if self.tools else "")
        self.conversation = Conversation(
            build_system_prompt(settings, tools=bool(self.tools)), max_turns=settings.assistant.max_history_turns
        )
        self._approvals: dict[str, asyncio.Future] = {}
        self._approval_ids = itertools.count(1)

    async def start(self) -> None:
        if "apps" in self.tools.tools:
            from ..tools.desktop import warm_up

            # Listing Start menu apps takes about a second; do it before the first "open ...".
            asyncio.get_running_loop().run_in_executor(None, warm_up)

    async def turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self.conversation.add_user(user_text)
        specs = self.tools.specs()
        noticed = False
        for round_no in range(MAX_TOOL_ROUNDS + 1):
            # The last round offers no tools, so the model has to answer.
            offer = specs if round_no < MAX_TOOL_ROUNDS else []
            messages = self.conversation.messages(extra_system=now_line())
            text: list[str] = []
            calls: list[ToolCall] = []
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                try:
                    async with aclosing(self.connector.stream(messages, offer)) as items:
                        async for item in items:
                            if isinstance(item, ToolCall):
                                calls.append(item)
                            else:
                                text.append(item)
                                yield AgentEvent("text", text=item)
                    break
                except RateLimitedError as exc:
                    wait = exc.retry_after_s
                    if text or calls or attempt == RATE_LIMIT_RETRIES or wait is None or wait > RATE_LIMIT_WAIT_S:
                        raise
                    log.info("rate limited; retrying in %.1f s", wait)
                    if not noticed:
                        noticed = True
                        yield AgentEvent("notice", text=RATE_LIMIT_NOTICE)
                    await asyncio.sleep(wait + 0.25)
            if not calls:
                return
            results: list[ChatMessage] = []
            for call in calls:
                yield AgentEvent("tool_start", name=call.name, detail=call.arguments)
                try:
                    tool, args = self.tools.prepare(call.name, call.arguments)
                except ToolError as exc:
                    result = f"Error: {exc}"
                else:
                    question = self.tools.question(tool, args)
                    allow = True
                    if question:
                        req = f"tool{next(self._approval_ids)}"
                        self._approvals[req] = asyncio.get_running_loop().create_future()
                        try:
                            yield AgentEvent("approval", name=call.name, detail=question, request=req, text=question)
                            fut = self._approvals[req]
                            allow = fut.done() and fut.result()
                        finally:
                            self._approvals.pop(req, None)
                    result = await self.tools.run(tool, args) if allow else DENIED
                yield AgentEvent("tool_done", name=call.name, detail=result)
                results.append(ChatMessage("tool", result, tool_call_id=call.id, name=call.name))
            # A tool round enters history only once every call has its result.
            self.conversation.add_steps([ChatMessage("assistant", "".join(text), tool_calls=tuple(calls)), *results])

    async def answer_approval(self, request: str, allow: bool) -> None:
        fut = self._approvals.get(request)
        if fut is not None and not fut.done():
            fut.set_result(bool(allow))

    async def commit(self, heard: str, *, interrupted: bool) -> None:
        self.conversation.add_assistant(heard, interrupted=interrupted)

    async def reset(self) -> None:
        self.conversation.reset()

    async def aclose(self) -> None:
        await self.connector.aclose()


# --------------------------------------------------------------------------- hermes


def hermes_worker_config(settings: Settings) -> dict[str, Any]:
    """LLM + tool settings handed to the worker. Holds the *name* of the key
    variable, never the key itself."""
    prov = settings.provider_settings()
    if not prov.model:
        raise ConfigError(f"Set [llm.{settings.llm.provider}].model in config.toml.")
    if isinstance(prov, AnthropicProvider):
        provider, base_url, effort = "anthropic", None, None
    else:
        provider, base_url, effort = "custom", prov.base_url, prov.reasoning_effort
    # Hermes rewrites any reasoning level for api.groq.com to "default", which
    # Groq's gpt-oss models reject (they take low/medium/high). Send the
    # configured level verbatim, the same field the direct connector sends.
    overrides = {"reasoning_effort": effort} if effort else {}
    aadi_tools = Toolbox(settings.tools.enabled).schemas() if "aadi" in settings.agent.toolsets else []
    return {
        "provider": provider,
        "base_url": base_url,
        "model": prov.model,
        "api_key_env": prov.api_key_env,
        "reasoning_effort": effort,
        "request_overrides": overrides,
        "max_tokens": settings.llm.max_output_tokens,
        "toolsets": list(settings.agent.toolsets),
        "max_iterations": settings.agent.max_iterations,
        "system_prompt": agent_rules(settings),
        "aadi_tools": aadi_tools,
    }


def ensure_soul(home: Path, settings: Settings) -> bool:
    """Give Aadi's Hermes home Aadi's identity. Only writes when SOUL.md is
    missing or still the stock Hermes text, so user edits are kept."""
    soul = home / "SOUL.md"
    if soul.is_file():
        current = soul.read_text(encoding="utf-8", errors="replace").strip()
        if current and not current.startswith("You are Hermes Agent"):
            return False
    home.mkdir(parents=True, exist_ok=True)
    soul.write_text(soul_text(settings), encoding="utf-8")
    return True


@dataclass
class _Turn:
    id: str
    events: asyncio.Queue = field(default_factory=asyncio.Queue)


class HermesBackend(AgentBackend):
    def __init__(
        self,
        settings: Settings,
        *,
        install: HermesInstall | None = None,
        worker_cmd: list[str] | None = None,
    ) -> None:
        self.settings = settings
        self.home = settings.hermes_home
        self.install = install
        self._worker_cmd = worker_cmd  # tests substitute a fake worker
        self.config = hermes_worker_config(settings)
        self.label = f"hermes/{self.config['model']}"
        self.tools = Toolbox(settings.tools.enabled) if "aadi" in settings.agent.toolsets else Toolbox(())
        self._tool_approvals: dict[str, asyncio.Future] = {}
        self._tool_approval_ids = itertools.count(1)
        self.info: dict[str, Any] = {}
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task | None = None
        self._ready: asyncio.Future | None = None
        self._turns: dict[str, _Turn] = {}
        self._ids = itertools.count(1)
        self._last_id: str | None = None
        self._stderr_file = None
        self.quiet_notice_s = HERMES_QUIET_NOTICE_S

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        cmd, cwd = self._command()
        if self._worker_cmd is None and ensure_soul(self.home, self.settings):
            log.info("wrote Aadi identity to %s", self.home / "SOUL.md")

        env = dict(os.environ)
        env["HERMES_HOME"] = str(self.home)
        env["AADI_WORKER_CONFIG"] = json.dumps(self.config)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        # The worker runs inside the Hermes source folder (for imports); Aadi's
        # terminal commands should start in the user's home folder instead.
        env.setdefault("TERMINAL_CWD", str(Path.home()))

        log_dir = self.settings.log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_file = open(log_dir / "hermes-worker.log", "ab")  # noqa: SIM115

        log.info("starting hermes worker: %s (cwd=%s)", cmd, cwd)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._stderr_file,
            limit=4 * 1024 * 1024,
        )
        self._ready = asyncio.get_running_loop().create_future()
        self._reader = asyncio.create_task(self._read_loop())
        try:
            self.info = await asyncio.wait_for(asyncio.shield(self._ready), self.settings.agent.startup_timeout_s)
        except TimeoutError as exc:
            await self.aclose()
            raise AgentError(
                f"Hermes did not start within {self.settings.agent.startup_timeout_s:.0f}s "
                f"(see {log_dir / 'hermes-worker.log'})."
            ) from exc
        log.info("hermes ready: %s", self.info)

    def _command(self) -> tuple[list[str], str | None]:
        if self._worker_cmd is not None:
            return self._worker_cmd, None
        install = self.install or find_hermes(self.home)
        if install is None:
            raise AgentError(
                f"Aadi's Hermes is not installed at {self.home}. "
                "See docs/progress.md (Phase 2) for the install command."
            )
        self.install = install
        return [str(install.python), str(WORKER_SCRIPT)], str(install.source_dir)

    async def aclose(self) -> None:
        proc = self._proc
        if proc and proc.returncode is None:
            try:
                await self._send({"op": "shutdown"})
                await asyncio.wait_for(proc.wait(), 5)
            except (TimeoutError, ConnectionError, OSError):
                proc.kill()
                await proc.wait()
        if self._reader:
            self._reader.cancel()
            try:
                await self._reader
            except (asyncio.CancelledError, Exception):
                pass
        if self._stderr_file:
            self._stderr_file.close()
            self._stderr_file = None

    # -- wire ------------------------------------------------------------------

    async def _send(self, msg: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin or self._proc.returncode is not None:
            raise AgentError("the Hermes worker is not running")
        self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        assert self._proc and self._proc.stdout
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("hermes worker sent a non-JSON line: %r", line[:200])
                    continue
                ev = msg.get("ev")
                if ev == "ready":
                    if self._ready and not self._ready.done():
                        self._ready.set_result(msg)
                elif ev == "fatal":
                    if self._ready and not self._ready.done():
                        self._ready.set_exception(AgentError(msg.get("message") or "Hermes failed to start"))
                else:
                    turn = self._turns.get(str(msg.get("id")))
                    if turn:
                        turn.events.put_nowait(msg)
                    elif ev == "error":
                        log.warning("hermes worker error: %s", msg.get("message"))
        finally:
            code = await self._proc.wait()
            gone = {"ev": "error", "message": f"the Hermes worker exited (code {code})"}
            if self._ready and not self._ready.done():
                self._ready.set_exception(AgentError(gone["message"]))
            for turn in self._turns.values():
                turn.events.put_nowait(gone)

    # -- turns -------------------------------------------------------------------

    async def turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        turn = _Turn(id=f"t{next(self._ids)}")
        self._turns[turn.id] = turn
        self._last_id = turn.id
        finished = False
        streamed = False
        noticed = False
        try:
            await self._send({"op": "run", "id": turn.id, "text": user_text})
            while True:
                if streamed or noticed:
                    msg = await turn.events.get()
                else:
                    try:
                        msg = await asyncio.wait_for(turn.events.get(), self.quiet_notice_s)
                    except TimeoutError:
                        noticed = True
                        log.info("hermes turn %s: nothing for %.0f s, saying one moment", turn.id, self.quiet_notice_s)
                        yield AgentEvent("notice", text=HERMES_QUIET_NOTICE)
                        continue
                ev = msg.get("ev")
                if ev == "delta":
                    streamed = True
                    yield AgentEvent("text", text=msg.get("text") or "")
                elif ev == "tool":
                    kind = "tool_start" if msg.get("phase") == "start" else "tool_done"
                    yield AgentEvent(kind, name=msg.get("name") or "", detail=str(msg.get("args") or msg.get("result") or ""))
                elif ev == "approve":
                    log.info("hermes turn %s asks approval for: %s", turn.id, msg.get("command"))
                    yield AgentEvent(
                        "approval",
                        name=str(msg.get("command") or ""),
                        detail=str(msg.get("description") or ""),
                        request=str(msg.get("req") or ""),
                    )
                elif ev == "call":
                    # One of Aadi's own tools, run here (it may need a spoken yes first).
                    name, req = str(msg.get("tool") or ""), str(msg.get("req") or "")
                    try:
                        tool, args = self.tools.prepare(name, msg.get("args"))
                    except ToolError as exc:
                        result = f"Error: {exc}"
                    else:
                        question = self.tools.question(tool, args)
                        allow = True
                        if question:
                            areq = f"tool{next(self._tool_approval_ids)}"
                            self._tool_approvals[areq] = asyncio.get_running_loop().create_future()
                            try:
                                yield AgentEvent("approval", name=name, detail=question, request=areq, text=question)
                                fut = self._tool_approvals[areq]
                                allow = fut.done() and fut.result()
                            finally:
                                self._tool_approvals.pop(areq, None)
                        result = await self.tools.run(tool, args) if allow else DENIED
                    await self._send({"op": "result", "req": req, "result": result})
                elif ev == "final":
                    finished = True
                    if msg.get("usage"):
                        log.info("hermes turn %s usage %s", turn.id, msg["usage"])
                    if not streamed and msg.get("text"):
                        yield AgentEvent("text", text=msg["text"])
                    return
                elif ev == "error":
                    finished = True
                    raise AgentError(msg.get("message") or "Hermes turn failed")
        finally:
            if not finished:
                await self._stop_turn(turn)
            self._turns.pop(turn.id, None)

    async def _stop_turn(self, turn: _Turn) -> None:
        """Barge-in: interrupt the worker and wait until the turn has settled."""
        try:
            await self._send({"op": "interrupt", "id": turn.id})
            while True:
                msg = await asyncio.wait_for(turn.events.get(), 15)
                if msg.get("ev") in ("final", "error"):
                    return
        except (TimeoutError, AgentError, ConnectionError, OSError) as exc:
            log.warning("hermes turn %s did not settle after interrupt: %s", turn.id, exc)

    async def answer_approval(self, request: str, allow: bool) -> None:
        log.info("approval %s: %s", request, "allowed" if allow else "denied")
        fut = self._tool_approvals.get(request)
        if fut is not None:
            if not fut.done():
                fut.set_result(bool(allow))
            return
        await self._send({"op": "approval", "req": request, "allow": bool(allow)})

    async def commit(self, heard: str, *, interrupted: bool) -> None:
        # Uninterrupted replies are already in Hermes's history in full.
        if interrupted and self._last_id:
            await self._send({"op": "heard", "id": self._last_id, "text": heard})

    async def reset(self) -> None:
        await self._send({"op": "reset"})


def make_backend(settings: Settings) -> AgentBackend:
    """The backend [agent].backend asks for (not started yet)."""
    if settings.agent.backend == "hermes":
        return HermesBackend(settings)
    return DirectBackend(settings, make_connector(settings), tools=Toolbox(settings.tools.enabled))
