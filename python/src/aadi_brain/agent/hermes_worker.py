"""Aadi's Hermes worker.

This file runs under **Hermes's own Python** (never imported by aadi-brain), so it
may only use the standard library and Hermes itself. aadi-brain starts it with
the Hermes source folder as the working directory and talks to it with one JSON
object per line.

aadi-brain -> worker (stdin)
    {"op": "run", "id": "t1", "text": "open notepad"}
    {"op": "interrupt", "id": "t1"}                 barge-in: stop the turn now
    {"op": "heard", "id": "t1", "text": "Sure, I"}  after an interrupt: what the user heard
    {"op": "approval", "req": "a1", "allow": true}  answer to "approve"
    {"op": "result", "req": "c1", "result": "..."}  answer to "call"
    {"op": "reset"}                                 forget the conversation
    {"op": "shutdown"}

worker -> aadi-brain (stdout)
    {"ev": "ready", "hermes_version": ..., "model": ..., "tools": [...]}
    {"ev": "delta", "id": "t1", "text": "Sure"}
    {"ev": "tool", "id": "t1", "phase": "start" | "done", "name": "terminal", "args": {...}}
    {"ev": "approve", "id": "t1", "req": "a1", "command": ..., "description": ...}
    {"ev": "call", "id": "t1", "req": "c1", "tool": "volume", "args": {...}}   run one of Aadi's tools
    {"ev": "final", "id": "t1", "text": "...", "interrupted": false, "usage": {...}}
    {"ev": "error", "id": "t1", "message": "..."}

Aadi's own Windows tools (the "aadi" toolset) run in aadi-brain, not here: the
worker registers a stand-in for each (schemas arrive in the config) that sends
"call" and waits for the "result".

Settings arrive in the AADI_WORKER_CONFIG environment variable (JSON). The API
key is read from the environment variable it names, never from argv or stdin.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

# Reserve the real stdout for protocol frames *before* Hermes is imported, then
# send everything else that would print to stdout (Hermes banners, warnings,
# child processes inheriting fd 1) to stderr, which aadi-brain logs.
_PROTOCOL = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr

# Same for stdin: keep the protocol pipe private and give everyone else an
# empty stdin, so a command Aadi runs (or a Hermes input() fallback) reads
# end-of-file instead of swallowing protocol lines. A prompt that reads EOF
# fails closed.
_INBOX = os.fdopen(os.dup(sys.stdin.fileno()), "r", encoding="utf-8")
_devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(_devnull, sys.stdin.fileno())
os.close(_devnull)
sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115

# Without an interactive session Hermes auto-approves dangerous commands.
# Mark this process interactive; each turn registers an approver that asks
# aadi-brain (and so the user).
os.environ["HERMES_INTERACTIVE"] = "1"

# Import Hermes from its source folder (our working directory), not from the
# folder this script lives in.
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
sys.path.insert(0, os.getcwd())

# A package-manager install of Hermes selects its dependency environment here.
try:
    import hermes_bootstrap  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap":
        raise

INTERRUPT_MARK = "—"
APPROVAL_TIMEOUT_S = 120
# An Aadi tool may wait for a spoken yes/no before it runs.
AADI_TOOL_TIMEOUT_S = 180
_send_lock = threading.Lock()


def send(ev: str, **fields) -> None:
    line = json.dumps({"ev": ev, **fields}, ensure_ascii=False, default=str)
    with _send_lock:
        _PROTOCOL.write(line + "\n")
        _PROTOCOL.flush()


def _short(value, limit: int = 300):
    """Keep tool args/results small on the wire."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


# Hermes reports these as running totals for the agent's whole life (they keep
# growing across reset()), so the worker sends the change since the last turn.
SESSION_TOTAL_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def turn_usage(result: dict, previous_totals: dict[str, int]) -> dict:
    """This turn's usage from a ``run_conversation`` result. Updates
    ``previous_totals`` in place with the new running totals."""
    usage = {k: result[k] for k in ("api_calls", "model") if result.get(k) is not None}
    for key in SESSION_TOTAL_KEYS:
        total = result.get(key)
        if isinstance(total, int):
            before = previous_totals.get(key, 0)
            usage[key] = total - before if total >= before else total
            previous_totals[key] = total
    return usage


class Worker:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.history: list[dict] = []
        self._usage_totals: dict[str, int] = {}
        self.current_id: str | None = None
        self.turn_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._approvals: dict[str, dict] = {}
        self._approval_ids = 0
        self._calls: dict[str, dict] = {}
        self._call_ids = 0
        self.aadi_tools: list[str] = []
        self.agent = self._build_agent()

    def _register_aadi_tools(self, schemas: list) -> None:
        """Stand-ins for Aadi's tools in Hermes's registry (toolset "aadi")."""
        import tools.schemas  # noqa: F401  (registers Hermes's own tools first)
        from tools.registry import registry

        for spec in schemas:
            name = spec.get("name")
            if not name:
                continue
            # Hermes owns some names even when their toolset is off (web_search is
            # in its "web" toolset); Aadi's version then goes in as aadi_<name>.
            exposed = name if registry.get_entry(name) is None else f"aadi_{name}"
            if registry.get_entry(exposed) is not None:
                print(f"aadi tool {name!r} skipped: Hermes already has {exposed!r}", file=sys.stderr)
                continue
            schema = {"name": exposed, "description": spec.get("description", ""), "parameters": spec.get("parameters") or {}}
            registry.register(
                name=exposed,
                toolset="aadi",
                schema=schema,
                handler=lambda args, _name=name, **_kw: self._call_aadi(_name, args),
                execution_timeout=AADI_TOOL_TIMEOUT_S,
            )
            self.aadi_tools.append(exposed)

    def _call_aadi(self, name: str, args) -> str:
        with self._lock:
            self._call_ids += 1
            req = f"c{self._call_ids}"
            slot = {"done": threading.Event(), "result": None}
            self._calls[req] = slot
        send("call", id=self.current_id, req=req, tool=name, args=args if isinstance(args, dict) else {})
        answered = slot["done"].wait(AADI_TOOL_TIMEOUT_S)
        with self._lock:
            self._calls.pop(req, None)
        if not answered:
            return "Error: Aadi did not answer in time."
        return str(slot["result"] or "Error: interrupted by the user.")

    def tool_result(self, req: str, result: str) -> None:
        with self._lock:
            slot = self._calls.get(req)
        if slot:
            slot["result"] = result
            slot["done"].set()

    def _build_agent(self):
        from hermes_constants import parse_reasoning_effort
        from run_agent import AIAgent

        cfg = self.config
        if cfg.get("aadi_tools") and "aadi" in (cfg.get("toolsets") or []):
            self._register_aadi_tools(list(cfg["aadi_tools"]))
        api_key = os.environ.get(cfg.get("api_key_env") or "", "") or None
        effort = cfg.get("reasoning_effort")
        return AIAgent(
            base_url=cfg.get("base_url") or None,
            api_key=api_key,
            provider=cfg.get("provider") or "custom",
            model=cfg["model"],
            max_iterations=int(cfg.get("max_iterations") or 12),
            enabled_toolsets=list(cfg.get("toolsets") or []),
            quiet_mode=True,
            ephemeral_system_prompt=cfg.get("system_prompt") or None,
            load_soul_identity=True,
            skip_background_review=True,
            max_tokens=cfg.get("max_tokens"),
            reasoning_config=parse_reasoning_effort(effort) if effort else None,
            request_overrides=dict(cfg.get("request_overrides") or {}) or None,
            stream_delta_callback=self._on_delta,
            tool_start_callback=self._on_tool_start,
            tool_complete_callback=self._on_tool_done,
        )

    # -- Hermes callbacks (called on the turn thread) ----------------------

    def _on_delta(self, text) -> None:
        if text and self.current_id:
            send("delta", id=self.current_id, text=text)

    def _on_tool_start(self, call_id, name, args) -> None:
        send("tool", id=self.current_id, phase="start", name=name, args=_short(args))

    def _on_tool_done(self, call_id, name, args, result) -> None:
        send("tool", id=self.current_id, phase="done", name=name, result=_short(result))

    def _approve(self, command, description, *, allow_permanent=True, allow_session=True, smart_denied=False, **_):
        """Hermes's dangerous-command prompt. Asks aadi-brain and blocks until it
        answers. Silence, a barge-in or anything but a clear yes means deny."""
        with self._lock:
            self._approval_ids += 1
            req = f"a{self._approval_ids}"
            slot = {"done": threading.Event(), "allow": False}
            self._approvals[req] = slot
        send("approve", id=self.current_id, req=req, command=_short(command, 600), description=str(description or ""))
        answered = slot["done"].wait(APPROVAL_TIMEOUT_S)
        with self._lock:
            self._approvals.pop(req, None)
        if not answered:
            return "timeout"
        return "once" if slot["allow"] else "deny"

    def answer(self, req: str, allow: bool) -> None:
        with self._lock:
            slot = self._approvals.get(req)
        if slot:
            slot["allow"] = bool(allow)
            slot["done"].set()

    def _deny_pending(self) -> None:
        with self._lock:
            slots = list(self._approvals.values())
            calls = list(self._calls.values())
        for slot in slots:
            slot["allow"] = False
            slot["done"].set()
        for slot in calls:
            slot["result"] = "Error: interrupted by the user."
            slot["done"].set()

    # -- ops -----------------------------------------------------------------

    def run(self, turn_id: str, text: str) -> None:
        if self.turn_thread and self.turn_thread.is_alive():
            send("error", id=turn_id, message="a turn is already running")
            return
        self.current_id = turn_id
        self.turn_thread = threading.Thread(target=self._run_turn, args=(turn_id, text), daemon=True)
        self.turn_thread.start()

    def _run_turn(self, turn_id: str, text: str) -> None:
        try:
            # Hermes keeps the approver per thread: register it on the turn thread.
            from tools.terminal_tool import set_approval_callback

            set_approval_callback(self._approve)
            clear = getattr(self.agent, "clear_interrupt", None)
            if clear:
                clear()
            result = self.agent.run_conversation(
                user_message=text, conversation_history=list(self.history), task_id=turn_id
            )
            messages = result.get("messages")
            if isinstance(messages, list):
                self.history = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]
            usage = turn_usage(result, self._usage_totals)
            if result.get("failed") and not result.get("interrupted"):
                send("error", id=turn_id, message=str(result.get("error") or "Hermes turn failed"))
                return
            send(
                "final",
                id=turn_id,
                text=result.get("final_response") or "",
                interrupted=bool(result.get("interrupted")),
                usage=usage,
            )
        except Exception as exc:  # report, never crash the worker
            traceback.print_exc()
            send("error", id=turn_id, message=f"{type(exc).__name__}: {exc}")
        finally:
            self.current_id = None

    def interrupt(self, turn_id: str) -> None:
        if self.current_id != turn_id:
            return
        self._deny_pending()  # a barge-in during "may I?" is never a yes
        hard = getattr(self.agent, "hard_interrupt", None)
        if callable(hard):
            hard()
        else:
            self.agent.interrupt(hard_cancel=True)

    def heard(self, text: str) -> None:
        """Replace the interrupted reply with what the user actually heard."""
        while self.history and self.history[-1].get("role") == "assistant" and not self.history[-1].get("tool_calls"):
            self.history.pop()
        heard = (text or "").strip()
        if heard:
            self.history.append({"role": "assistant", "content": heard + INTERRUPT_MARK})

    def reset(self) -> None:
        self.history.clear()


def warm_terminal(worker: Worker) -> float | None:
    """Run one no-op command so the first real command does not pay for
    Hermes building its shell environment (about 20 s on Windows)."""
    if "terminal" not in (getattr(worker.agent, "valid_tool_names", None) or []):
        return None
    started = time.perf_counter()
    try:
        from tools.terminal_tool import terminal_tool

        terminal_tool(command="echo ready", timeout=90)
    except Exception:
        traceback.print_exc()
    return round((time.perf_counter() - started) * 1000)


def main() -> int:
    config = json.loads(os.environ.get("AADI_WORKER_CONFIG") or "{}")
    try:
        worker = Worker(config)
    except Exception as exc:
        traceback.print_exc()
        send("fatal", message=f"could not start Hermes: {type(exc).__name__}: {exc}")
        return 1
    warm_ms = warm_terminal(worker)

    try:
        from hermes_cli import __version__ as hermes_version
    except Exception:
        hermes_version = None
    tools = sorted(getattr(worker.agent, "valid_tool_names", None) or [])
    send(
        "ready",
        hermes_version=str(hermes_version),
        model=config.get("model"),
        tools=tools,
        aadi_tools=worker.aadi_tools,
        terminal_warm_ms=warm_ms,
    )

    for raw in _INBOX:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            send("error", id=None, message="bad json from aadi-brain")
            continue
        op = msg.get("op")
        if op == "run":
            worker.run(str(msg.get("id")), str(msg.get("text") or ""))
        elif op == "interrupt":
            worker.interrupt(str(msg.get("id")))
        elif op == "approval":
            worker.answer(str(msg.get("req")), msg.get("allow") is True)
        elif op == "result":
            worker.tool_result(str(msg.get("req")), str(msg.get("result") or ""))
        elif op == "heard":
            if worker.turn_thread:
                worker.turn_thread.join(timeout=10)
            worker.heard(str(msg.get("text") or ""))
        elif op == "reset":
            worker.reset()
        elif op == "shutdown":
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
