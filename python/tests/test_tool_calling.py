"""Function calling: the direct backend's tool loop, the connectors' tool
streaming, and the Hermes bridge running Aadi's tools for the worker."""

import asyncio
import json
import sys
from contextlib import aclosing
from pathlib import Path

import httpx2
import pytest

from aadi_brain.agent import backends
from aadi_brain.agent.backends import DENIED, MAX_TOOL_ROUNDS, RATE_LIMIT_NOTICE, DirectBackend, HermesBackend
from aadi_brain.config import load_settings
from aadi_brain.llm import ChatMessage, RateLimitedError, ToolCall, ToolSpec, make_connector
from aadi_brain.llm.anthropic_conn import AnthropicConnector
from aadi_brain.llm.base import LLMConnector
from aadi_brain.tools import Tool, Toolbox

FAKE_WORKER = Path(__file__).with_name("fake_hermes_worker.py")


def make_settings(tmp_path: Path, text: str = ""):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_settings(path, load_env=False)


ran: list[dict] = []


def _echo(args):
    ran.append(args)
    return f"echoed {args['word']}"


ECHO = Tool("echo", "Echo a word.", {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}, _echo)
WIPE = Tool(
    "wipe",
    "Wipe something.",
    {"type": "object", "properties": {"what": {"type": "string"}}, "required": ["what"]},
    lambda args: f"wiped {args['what']}",
    confirm=lambda args: f"Should I wipe {args['what']}?",
)
TOOLS = Toolbox(["echo", "wipe"], tools={"echo": ECHO, "wipe": WIPE})


class ScriptedConnector(LLMConnector):
    """Each stream() call plays the next round: strings, ToolCalls, or an exception."""

    provider = "fake"
    model = "scripted"

    def __init__(self, rounds: list[list]) -> None:
        self.rounds = list(rounds)
        self.calls: list[tuple[list[ChatMessage], list[ToolSpec]]] = []

    async def stream(self, messages, tools=()):
        self.calls.append((list(messages), list(tools)))
        for item in self.rounds.pop(0) if self.rounds else [ToolCall("again", "echo", '{"word": "more"}')]:
            if isinstance(item, BaseException):
                raise item
            yield item


async def run_turn(backend, text, answers=()):
    """Collect a turn's events, answering approvals in order."""
    answers = list(answers)
    events = []
    async with aclosing(backend.turn(text)) as stream:
        async for ev in stream:
            events.append(ev)
            if ev.kind == "approval":
                await backend.answer_approval(ev.request, answers.pop(0))
    return events


def direct(tmp_path, rounds):
    connector = ScriptedConnector(rounds)
    return DirectBackend(make_settings(tmp_path), connector, tools=TOOLS), connector


def test_a_tool_round_then_the_answer(tmp_path):
    ran.clear()
    b, conn = direct(tmp_path, [["Checking. ", ToolCall("c1", "echo", '{"word": "hi"}')], ["It said hi."]])
    events = asyncio.run(run_turn(b, "echo hi"))
    assert [(e.kind, e.name or e.text) for e in events] == [
        ("text", "Checking. "),
        ("tool_start", "echo"),
        ("tool_done", "echo"),
        ("text", "It said hi."),
    ]
    assert events[2].detail == "echoed hi"
    assert ran == [{"word": "hi"}]
    assert [t.name for t in conn.calls[0][1]] == ["echo", "wipe"]
    second = conn.calls[1][0]
    assert second[-2].role == "assistant" and second[-2].tool_calls == (ToolCall("c1", "echo", '{"word": "hi"}'),)
    assert (second[-1].role, second[-1].tool_call_id, second[-1].content) == ("tool", "c1", "echoed hi")
    assert "Current local time:" in second[0].content, "each request carries the date and time"
    assert "Use your tools" in second[0].content


def test_tool_steps_stay_in_history(tmp_path):
    b, conn = direct(tmp_path, [[ToolCall("c1", "echo", '{"word": "x"}')], ["Done."], ["Sure."]])

    async def main():
        await run_turn(b, "first")
        await b.commit("Done.", interrupted=False)
        await run_turn(b, "second")

    asyncio.run(main())
    roles = [(m.role, m.content) for m in conn.calls[2][0][1:]]
    assert roles == [("user", "first"), ("assistant", ""), ("tool", "echoed x"), ("assistant", "Done."), ("user", "second")]


@pytest.mark.parametrize("allow, result", [(True, "wiped cache"), (False, DENIED)])
def test_a_confirmed_tool_waits_for_the_answer(tmp_path, allow, result):
    b, conn = direct(tmp_path, [[ToolCall("c1", "wipe", '{"what": "cache"}')], ["Okay."]])
    events = asyncio.run(run_turn(b, "wipe the cache", answers=[allow]))
    approval = next(e for e in events if e.kind == "approval")
    assert approval.text == "Should I wipe cache?"
    assert next(e for e in events if e.kind == "tool_done").detail == result
    assert conn.calls[1][0][-1].content == result


def test_bad_tool_calls_are_reported_to_the_model(tmp_path):
    b, conn = direct(tmp_path, [[ToolCall("c1", "nope", "{}"), ToolCall("c2", "echo", "{}")], ["Sorry."]])
    asyncio.run(run_turn(b, "do it"))
    results = [m.content for m in conn.calls[1][0] if m.role == "tool"]
    assert results == ["Error: there is no tool called nope", "Error: missing word"]


def test_the_last_round_offers_no_tools(tmp_path):
    b, conn = direct(tmp_path, [])
    asyncio.run(run_turn(b, "loop forever"))
    assert len(conn.calls) == MAX_TOOL_ROUNDS + 1
    assert all(tools for _, tools in conn.calls[:-1])
    assert conn.calls[-1][1] == []


def test_a_short_rate_limit_is_announced_and_retried(tmp_path):
    limited = RateLimitedError("429", retry_after_s=0.01)
    b, conn = direct(tmp_path, [[limited], [limited], ["Here you go."]])
    events = asyncio.run(run_turn(b, "hi"))
    assert [(e.kind, e.text) for e in events] == [("notice", RATE_LIMIT_NOTICE), ("text", "Here you go.")]
    assert len(conn.calls) == 3


@pytest.mark.parametrize(
    "rounds",
    [
        [[RateLimitedError("429", retry_after_s=60)]],  # too long to wait
        [[RateLimitedError("429")]],  # no hint how long
        [["Half an ans", RateLimitedError("429", retry_after_s=0.01)]],  # already talking
    ],
)
def test_other_rate_limits_end_the_turn(tmp_path, rounds):
    b, _ = direct(tmp_path, rounds)
    with pytest.raises(RateLimitedError):
        asyncio.run(run_turn(b, "hi"))


def test_without_tools_the_prompt_says_so(tmp_path):
    b = DirectBackend(make_settings(tmp_path), ScriptedConnector([["Hi."]]))
    assert b.label == "fake/scripted"
    assert "cannot run commands" in b.conversation.messages()[0].content


# ------------------------------------------------------------------ connectors


def tool_sse() -> bytes:
    def chunk(delta, finish=None):
        return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    parts = [
        chunk({"content": "Let me look."}),
        chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "volume", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"action": '}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"get"}'}}]}),
        chunk({"tool_calls": [{"index": 1, "id": "call_b", "type": "function", "function": {"name": "battery", "arguments": "{}"}}]}),
        chunk({}, "tool_calls"),
    ]
    return ("".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n").encode()


def test_openai_compat_streams_tool_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=tool_sse())

    conn = make_connector(make_settings(tmp_path), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    history = [
        ChatMessage("user", "how loud?"),
        ChatMessage("assistant", "", tool_calls=(ToolCall("old", "volume", "{}"),)),
        ChatMessage("tool", "Volume is 30%.", tool_call_id="old", name="volume"),
    ]
    spec = ToolSpec("volume", "Volume.", {"type": "object", "properties": {}})

    async def main():
        out = []
        async with aclosing(conn.stream(history, [spec])) as items:
            async for item in items:
                out.append(item)
        await conn.aclose()
        return out

    out = asyncio.run(main())
    assert out == [
        "Let me look.",
        ToolCall("call_a", "volume", '{"action": "get"}'),
        ToolCall("call_b", "battery", "{}"),
    ]
    body = seen["body"]
    assert body["tools"] == [{"type": "function", "function": {"name": "volume", "description": "Volume.", "parameters": {"type": "object", "properties": {}}}}]
    assert body["tool_choice"] == "auto"
    sent = body["messages"]
    assert sent[1]["tool_calls"] == [{"id": "old", "type": "function", "function": {"name": "volume", "arguments": "{}"}}]
    assert sent[2] == {"role": "tool", "tool_call_id": "old", "content": "Volume is 30%."}


def test_anthropic_tool_blocks():
    system, turns = AnthropicConnector._to_anthropic(
        [
            ChatMessage("system", "be brief"),
            ChatMessage("user", "volume and battery?"),
            ChatMessage("assistant", "Checking.", tool_calls=(ToolCall("t1", "volume", '{"action": "get"}'), ToolCall("t2", "system", '{"action": "battery"}'))),
            ChatMessage("tool", "Volume is 30%.", tool_call_id="t1", name="volume"),
            ChatMessage("tool", "Battery 80%.", tool_call_id="t2", name="system"),
            ChatMessage("assistant", "30% and 80%."),
        ]
    )
    assert system == "be brief"
    assert turns == [
        {"role": "user", "content": "volume and battery?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "t1", "name": "volume", "input": {"action": "get"}},
                {"type": "tool_use", "id": "t2", "name": "system", "input": {"action": "battery"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "Volume is 30%."},
                {"type": "tool_result", "tool_use_id": "t2", "content": "Battery 80%."},
            ],
        },
        {"role": "assistant", "content": "30% and 80%."},
    ]


# ------------------------------------------------------------------ hermes bridge


def hermes(tmp_path):
    settings = make_settings(tmp_path, '[agent]\nbackend = "hermes"\ntoolsets = ["terminal", "aadi"]\n')
    b = HermesBackend(settings, worker_cmd=[sys.executable, "-u", str(FAKE_WORKER)])
    b.tools = TOOLS
    return b


def test_worker_config_lists_aadi_tools_only_when_asked(tmp_path):
    with_aadi = backends.hermes_worker_config(make_settings(tmp_path, '[agent]\ntoolsets = ["terminal", "aadi"]\n'))
    assert {t["name"] for t in with_aadi["aadi_tools"]} >= {"volume", "apps", "system"}
    assert "volume, media" in with_aadi["system_prompt"]
    without = backends.hermes_worker_config(make_settings(tmp_path, '[agent]\ntoolsets = ["terminal"]\n'))
    assert without["aadi_tools"] == []


def test_hermes_runs_aadi_tools_for_the_worker(tmp_path):
    ran.clear()

    async def main():
        b = hermes(tmp_path)
        await b.start()
        try:
            plain = await run_turn(b, 'aadi echo {"word": "hey"}')
            bad = await run_turn(b, "aadi echo {}")
            denied = await run_turn(b, 'aadi wipe {"what": "disk"}', answers=[False])
            allowed = await run_turn(b, 'aadi wipe {"what": "temp"}', answers=[True])
        finally:
            await b.aclose()
        return plain, bad, denied, allowed

    plain, bad, denied, allowed = asyncio.run(main())
    assert plain[-1].text == "tool said: echoed hey"
    assert ran == [{"word": "hey"}]
    assert bad[-1].text == "tool said: Error: missing word"
    assert [e.kind for e in denied] == ["approval", "text"]
    assert denied[0].text == "Should I wipe disk?"
    assert denied[-1].text == f"tool said: {DENIED}"
    assert allowed[-1].text == "tool said: wiped temp"
