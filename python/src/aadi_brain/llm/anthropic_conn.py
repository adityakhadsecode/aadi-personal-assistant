"""Connector for Anthropic's Messages API."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from .base import ChatMessage, LLMConnector, LLMError, RateLimitedError, ToolCall, ToolSpec, parse_retry_after


class AnthropicConnector(LLMConnector):
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        max_output_tokens: int,
        timeout_s: float,
        temperature: float | None = None,
    ) -> None:
        self.provider = "anthropic"
        self.model = model
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=0)

    @staticmethod
    def _to_anthropic(messages: Sequence[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
        """Split out system text, turn tool calls/results into content blocks and
        merge consecutive same-role turns.

        A barge-in before any audio played drops the assistant turn, which can
        leave two user turns in a row; merging keeps roles alternating. Tool
        results travel as a user turn of ``tool_result`` blocks.
        """
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            role = "user" if m.role == "tool" else m.role
            content: str | list[dict[str, Any]]
            if m.role == "tool":
                content = [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}]
            elif m.tool_calls:
                content = [{"type": "text", "text": m.content}] if m.content else []
                content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args()} for c in m.tool_calls]
            else:
                content = m.content
            if turns and turns[-1]["role"] == role:
                prev = turns[-1]["content"]
                if isinstance(prev, str) and isinstance(content, str):
                    turns[-1]["content"] = prev + "\n\n" + content
                else:
                    as_blocks = lambda c: [{"type": "text", "text": c}] if isinstance(c, str) else c  # noqa: E731
                    turns[-1]["content"] = as_blocks(prev) + as_blocks(content)
            else:
                turns.append({"role": role, "content": content})
        return system, turns

    async def stream(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec] = ()) -> AsyncIterator[str | ToolCall]:
        system, turns = self._to_anthropic(messages)
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_output_tokens,
            "messages": turns,
        }
        if system:
            request["system"] = system
        if self._temperature is not None:
            request["temperature"] = self._temperature
        if tools:
            request["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]

        try:
            async with self._client.messages.stream(**request) as response:
                async for text in response.text_stream:
                    if text:
                        yield text
                if tools:
                    final = await response.get_final_message()
                    for block in final.content:
                        if block.type == "tool_use":
                            yield ToolCall(block.id, block.name, json.dumps(block.input))
        except anthropic.RateLimitError as exc:
            retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
            raise RateLimitedError(
                f"anthropic rate limit reached for {self.model}.", retry_after_s=retry_after
            ) from exc
        except anthropic.AuthenticationError as exc:
            raise LLMError("anthropic rejected the API key (HTTP 401). Check your .env.") from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError("anthropic timed out.") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach Anthropic: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"anthropic returned HTTP {exc.status_code}: {exc.message}") from exc

    async def aclose(self) -> None:
        await self._client.close()
