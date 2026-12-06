"""Connector for OpenAI-compatible chat APIs: Groq, OpenAI and custom servers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

import httpx2
import openai
from openai import AsyncOpenAI

from .base import ChatMessage, LLMConnector, LLMError, RateLimitedError, ToolCall, ToolSpec, parse_retry_after

TokenParam = Literal["max_completion_tokens", "max_tokens"]


def to_openai(m: ChatMessage) -> dict[str, Any]:
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
    msg: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        msg["content"] = m.content or None
        msg["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
            for c in m.tool_calls
        ]
    return msg


def tool_param(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
        for t in tools
    ]


class OpenAICompatConnector(LLMConnector):
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        api_key: str | None,
        max_output_tokens: int,
        timeout_s: float,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        token_param: TokenParam = "max_completion_tokens",
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._base_url = base_url
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._token_param = token_param
        self._client = AsyncOpenAI(
            base_url=base_url,
            # Local servers often need no key, but the SDK insists on one.
            api_key=api_key or "not-needed",
            timeout=timeout_s,
            # No silent SDK retries: a voice turn must fail fast and say why
            # (the SDK would otherwise sleep through Retry-After on a 429).
            max_retries=0,
            http_client=http_client,
        )

    async def stream(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec] = ()) -> AsyncIterator[str | ToolCall]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [to_openai(m) for m in messages],
            "stream": True,
            self._token_param: self._max_output_tokens,
        }
        if tools:
            request["tools"] = tool_param(tools)
            request["tool_choice"] = "auto"
        calls: dict[int, dict[str, str]] = {}  # streamed in pieces, keyed by index
        if self._temperature is not None:
            request["temperature"] = self._temperature
        if self._reasoning_effort is not None:
            # Reasoning models think before the first spoken word; "low" keeps that short.
            request["reasoning_effort"] = self._reasoning_effort

        try:
            response = await self._client.chat.completions.create(**request)
            # `async with` closes the HTTP stream when the consumer stops early.
            async with response:
                async for chunk in response:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield delta.content
                    for part in delta.tool_calls or ():
                        call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                        if part.id:
                            call["id"] = part.id
                        if part.function is not None:
                            call["name"] += part.function.name or ""
                            call["arguments"] += part.function.arguments or ""
            for index in sorted(calls):
                call = calls[index]
                if call["name"]:
                    yield ToolCall(call["id"] or f"call_{index}", call["name"], call["arguments"] or "{}")
        except openai.RateLimitError as exc:
            retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
            hint = f" Try again in {retry_after:.0f}s." if retry_after else ""
            raise RateLimitedError(
                f"{self.provider} rate limit reached for {self.model}.{hint}",
                retry_after_s=retry_after,
            ) from exc
        except openai.AuthenticationError as exc:
            raise LLMError(f"{self.provider} rejected the API key (HTTP 401). Check your .env.") from exc
        except openai.APITimeoutError as exc:
            raise LLMError(f"{self.provider} timed out.") from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"Could not reach {self._base_url}: {exc}") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"{self.provider} returned HTTP {exc.status_code}: {exc.message}") from exc

    async def aclose(self) -> None:
        await self._client.close()
