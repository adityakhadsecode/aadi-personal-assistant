"""LLM connectors: groq (default), openai, anthropic and custom OpenAI-compatible servers."""

from __future__ import annotations

import os

import httpx2

from ..config import AnthropicProvider, ConfigError, Settings
from .base import ChatMessage, LLMConnector, LLMError, RateLimitedError, ToolCall, ToolSpec

__all__ = [
    "ChatMessage",
    "LLMConnector",
    "LLMError",
    "RateLimitedError",
    "ToolCall",
    "ToolSpec",
    "make_connector",
]


def make_connector(settings: Settings, *, http_client: httpx2.AsyncClient | None = None) -> LLMConnector:
    """Build the connector selected by ``[llm].provider``."""
    name = settings.llm.provider
    prov = settings.provider_settings()

    if not prov.model:
        raise ConfigError(f"Set [llm.{name}].model in config.toml.")

    api_key = os.environ.get(prov.api_key_env, "").strip() or None
    # A custom local server may not need a key; every hosted provider does.
    if api_key is None and name != "custom":
        raise ConfigError(
            f"{prov.api_key_env} is not set. Add it to .env next to config.toml "
            f"(see .env.example)."
        )

    if isinstance(prov, AnthropicProvider):
        from .anthropic_conn import AnthropicConnector

        return AnthropicConnector(
            model=prov.model,
            api_key=api_key or "",
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_s=settings.llm.request_timeout_s,
            temperature=prov.temperature,
        )

    from .openai_compat import OpenAICompatConnector

    return OpenAICompatConnector(
        provider=name,
        model=prov.model,
        base_url=prov.base_url,
        api_key=api_key,
        max_output_tokens=settings.llm.max_output_tokens,
        timeout_s=settings.llm.request_timeout_s,
        temperature=prov.temperature,
        reasoning_effort=prov.reasoning_effort,
        # Hosted APIs use the newer parameter; many local servers only know max_tokens.
        token_param="max_tokens" if name == "custom" else "max_completion_tokens",
        http_client=http_client,
    )
