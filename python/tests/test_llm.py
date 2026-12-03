import asyncio
import json
from contextlib import aclosing
from pathlib import Path

import httpx2
import pytest

from aadi_brain.config import ConfigError, load_settings
from aadi_brain.llm import ChatMessage, LLMError, RateLimitedError, make_connector
from aadi_brain.llm.anthropic_conn import AnthropicConnector


def settings_for(tmp_path: Path, text: str = ""):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_settings(path, load_env=False)


def sse(*deltas: str) -> bytes:
    events = []
    for d in deltas:
        chunk = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": None}],
        }
        events.append(f"data: {json.dumps(chunk)}\n\n")
    events.append("data: [DONE]\n\n")
    return "".join(events).encode()


def collect(connector, limit=None):
    async def run():
        out = []
        async with aclosing(connector.stream([ChatMessage("user", "hi")])) as deltas:
            async for d in deltas:
                out.append(d)
                if limit and len(out) >= limit:
                    break
        await connector.aclose()
        return out

    return asyncio.run(run())


def test_missing_key_is_a_config_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        make_connector(settings_for(tmp_path))


def test_custom_provider_needs_model_but_not_key(tmp_path, monkeypatch):
    monkeypatch.delenv("CUSTOM_LLM_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="model"):
        make_connector(settings_for(tmp_path, '[llm]\nprovider = "custom"\n'))
    conn = make_connector(
        settings_for(
            tmp_path,
            '[llm]\nprovider = "custom"\n[llm.custom]\nmodel = "qwen"\n'
            'base_url = "http://127.0.0.1:1/v1"\napi_key_env = "CUSTOM_LLM_API_KEY"\n',
        )
    )
    assert conn.label == "custom/qwen"


def test_custom_provider_omits_unset_optional_params(tmp_path, monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse("ok"))

    settings = settings_for(
        tmp_path,
        '[llm]\nprovider = "custom"\n[llm.custom]\nmodel = "qwen"\n'
        'base_url = "http://127.0.0.1:1/v1"\napi_key_env = "CUSTOM_LLM_API_KEY"\n',
    )
    conn = make_connector(settings, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    assert collect(conn) == ["ok"]
    assert seen["body"]["max_tokens"] == 1024
    assert "max_completion_tokens" not in seen["body"]
    assert "temperature" not in seen["body"]
    assert "reasoning_effort" not in seen["body"]


def test_groq_streams_deltas_and_sends_expected_request(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse("Hel", "lo", "!"))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    conn = make_connector(settings_for(tmp_path), http_client=client)
    assert collect(conn) == ["Hel", "lo", "!"]
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "openai/gpt-oss-20b"
    assert seen["body"]["stream"] is True
    assert seen["body"]["max_completion_tokens"] == 1024
    assert seen["body"]["temperature"] == 0.6
    assert seen["body"]["reasoning_effort"] == "low"


def test_consumer_can_stop_early(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def handler(request):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse("a", "b", "c", "d"))

    conn = make_connector(settings_for(tmp_path), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    assert collect(conn, limit=2) == ["a", "b"]


def test_rate_limit_maps_to_rate_limited_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def handler(request):
        return httpx2.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}})

    conn = make_connector(settings_for(tmp_path), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    with pytest.raises(RateLimitedError) as info:
        collect(conn)
    assert info.value.retry_after_s == 7


def test_bad_key_maps_to_llm_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "wrong")

    def handler(request):
        return httpx2.Response(401, json={"error": {"message": "invalid api key"}})

    conn = make_connector(settings_for(tmp_path), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    with pytest.raises(LLMError, match="401"):
        collect(conn)


def test_anthropic_merges_consecutive_roles_and_splits_system():
    system, turns = AnthropicConnector._to_anthropic(
        [
            ChatMessage("system", "be brief"),
            ChatMessage("user", "what's the time"),
            ChatMessage("user", "never mind"),
            ChatMessage("assistant", "Okay."),
        ]
    )
    assert system == "be brief"
    assert turns == [
        {"role": "user", "content": "what's the time\n\nnever mind"},
        {"role": "assistant", "content": "Okay."},
    ]
