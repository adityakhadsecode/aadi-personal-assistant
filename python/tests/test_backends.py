import asyncio
import json
import sys
from contextlib import aclosing
from pathlib import Path

import pytest

from aadi_brain.agent.backends import AgentError, HermesBackend, ensure_soul, hermes_worker_config
from aadi_brain.config import load_settings

FAKE_WORKER = Path(__file__).with_name("fake_hermes_worker.py")


def make_settings(tmp_path: Path, text: str = ""):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_settings(path, load_env=False)


def backend(tmp_path):
    return HermesBackend(make_settings(tmp_path), worker_cmd=[sys.executable, "-u", str(FAKE_WORKER)])


async def collect(b, text, stop_after=None):
    events = []
    async with aclosing(b.turn(text)) as stream:
        async for ev in stream:
            events.append(ev)
            if stop_after and len(events) >= stop_after:
                break
    return events


def test_streams_text_and_tool_events(tmp_path):
    async def main():
        b = backend(tmp_path)
        await b.start()
        assert b.info["model"] == "fake-model"
        hi = await collect(b, "hi")
        tool = await collect(b, "tool")
        await b.aclose()
        return hi, tool

    hi, tool = asyncio.run(main())
    assert [e.text for e in hi] == ["Hel", "lo"]
    assert [(e.kind, e.name) for e in tool] == [("tool_start", "terminal"), ("tool_done", "terminal"), ("text", "")]
    assert tool[-1].text == "Done."


def test_early_close_interrupts_and_heard_text_is_committed(tmp_path):
    async def main():
        b = backend(tmp_path)
        await b.start()
        partial = await collect(b, "slow", stop_after=2)  # user barges in after "one two"
        await b.commit("one two", interrupted=True)
        history = await collect(b, "history")
        await b.aclose()
        return partial, history

    partial, history = asyncio.run(main())
    assert [e.text for e in partial] == ["one ", "two "]
    assert json.loads(history[0].text) == ["one two"]


def test_task_cancel_interrupts_too(tmp_path):
    async def main():
        b = backend(tmp_path)
        await b.start()
        task = asyncio.create_task(collect(b, "slow"))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        follow_up = await collect(b, "hi")  # worker is idle again
        await b.aclose()
        return follow_up

    assert [e.text for e in asyncio.run(main())] == ["Hel", "lo"]


def test_worker_error_becomes_agent_error(tmp_path):
    async def main():
        b = backend(tmp_path)
        await b.start()
        try:
            with pytest.raises(AgentError, match="model exploded"):
                await collect(b, "boom")
        finally:
            await b.aclose()

    asyncio.run(main())


def test_worker_config_carries_key_name_not_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    cfg = hermes_worker_config(make_settings(tmp_path))
    assert cfg["api_key_env"] == "GROQ_API_KEY"
    assert "secret-value" not in json.dumps(cfg)
    assert cfg["provider"] == "custom"
    assert cfg["base_url"] == "https://api.groq.com/openai/v1"
    assert cfg["toolsets"] == ["terminal", "memory"]
    assert cfg["request_overrides"] == {"reasoning_effort": "low"}


def test_soul_written_only_over_stock_text(tmp_path):
    settings = make_settings(tmp_path)
    home = tmp_path / "home"
    assert ensure_soul(home, settings) is True
    assert "You are Aadi" in (home / "SOUL.md").read_text(encoding="utf-8")
    (home / "SOUL.md").write_text("My own words.", encoding="utf-8")
    assert ensure_soul(home, settings) is False
    (home / "SOUL.md").write_text("You are Hermes Agent, an intelligent AI assistant...", encoding="utf-8")
    assert ensure_soul(home, settings) is True


async def run_with_answer(b, text, answer):
    """Consume a turn, answering any approval with ``answer`` (None = barge in)."""
    events = []
    async with aclosing(b.turn(text)) as stream:
        async for ev in stream:
            events.append(ev)
            if ev.kind == "approval":
                if answer is None:
                    break
                await b.answer_approval(ev.request, answer)
    return events


@pytest.mark.parametrize("answer, expected", [(True, "allowed"), (False, "denied")])
def test_dangerous_command_waits_for_the_users_answer(tmp_path, answer, expected):
    async def main():
        b = backend(tmp_path)
        await b.start()
        events = await run_with_answer(b, "danger", answer)
        await b.aclose()
        return events

    events = asyncio.run(main())
    assert events[0].kind == "approval"
    assert events[0].name == "rm -rf x" and events[0].request == "a1"
    assert events[-1].text == expected


def test_barge_in_during_approval_denies_it(tmp_path):
    async def main():
        b = backend(tmp_path)
        await b.start()
        cut = await run_with_answer(b, "danger", None)
        follow_up = await collect(b, "hi")  # the worker settled the turn and is free
        await b.aclose()
        return cut, follow_up

    cut, follow_up = asyncio.run(main())
    assert [e.kind for e in cut] == ["approval"]
    assert [e.text for e in follow_up] == ["Hel", "lo"]


def test_a_quiet_hermes_turn_says_one_moment_once(tmp_path):
    async def main():
        b = backend(tmp_path)
        b.quiet_notice_s = 0.2
        await b.start()
        sleepy = await collect(b, "sleepy")
        slow = await collect(b, "slow", stop_after=2)  # streams at once: no notice
        await b.aclose()
        return sleepy, slow

    sleepy, slow = asyncio.run(main())
    assert [(e.kind, e.text) for e in sleepy] == [("notice", "One moment."), ("text", "Awake.")]
    assert [e.kind for e in slow] == ["text", "text"]


def test_hermes_worker_reports_per_turn_usage_not_running_totals():
    # The worker rewires stdin/stdout when imported, so compile just the helper.
    import ast

    from aadi_brain.agent import backends

    tree = ast.parse(backends.WORKER_SCRIPT.read_text(encoding="utf-8"))
    wanted = [n for n in tree.body if getattr(n, "name", None) == "turn_usage"
              or any(getattr(t, "id", None) == "SESSION_TOTAL_KEYS" for t in getattr(n, "targets", []))]  # fmt: skip
    space: dict = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "hermes_worker.py", "exec"), space)
    turn_usage = space["turn_usage"]

    totals: dict[str, int] = {}
    first = turn_usage({"api_calls": 1, "prompt_tokens": 2827, "completion_tokens": 40, "total_tokens": 2867, "model": "m"}, totals)
    second = turn_usage({"api_calls": 1, "prompt_tokens": 5655, "completion_tokens": 70, "total_tokens": 5725}, totals)
    assert first == {"api_calls": 1, "model": "m", "prompt_tokens": 2827, "completion_tokens": 40, "total_tokens": 2867}
    assert second == {"api_calls": 1, "prompt_tokens": 2828, "completion_tokens": 30, "total_tokens": 2858}
    # A counter that went backwards (a new agent) is taken as it is.
    assert turn_usage({"prompt_tokens": 100}, totals) == {"prompt_tokens": 100}
