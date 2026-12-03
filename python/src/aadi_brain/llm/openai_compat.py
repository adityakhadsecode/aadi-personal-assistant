"""Connector for OpenAI-compatible chat APIs: Groq, OpenAI and custom servers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

import httpx2
import openai
from openai import AsyncOpenAI

from .base import ChatMessage, LLMConnector, LLMError, RateLimitedError, parse_retry_after

TokenParam = Literal["max_completion_tokens", "max_tokens"]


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

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            self._token_param: self._max_output_tokens,
        }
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
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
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
