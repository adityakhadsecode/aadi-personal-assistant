"""Common types for LLM connectors."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A function call the model asked for. ``arguments`` is the model's raw JSON."""

    id: str
    name: str
    arguments: str = "{}"

    def args(self) -> dict[str, Any]:
        try:
            value = json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool offered to the model: name, description and JSON schema of its arguments."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str
    # assistant: the calls it made; tool: which call this answers.
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""
    name: str = ""


class LLMError(Exception):
    """A provider call failed in a way the user should hear about."""


class RateLimitedError(LLMError):
    """The provider rejected the call for rate limits (HTTP 429)."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LLMConnector(ABC):
    """Streams a chat completion as text deltas.

    Barge-in contract: the caller stops a reply by closing the iterator
    (``contextlib.aclosing``) or cancelling the task that consumes it. Either
    way the HTTP stream is closed and the provider stops generating.
    """

    provider: str
    model: str

    @abstractmethod
    def stream(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec] = ()) -> AsyncIterator[str | ToolCall]:
        """Yield text deltas (str) for the assistant's reply. With ``tools``, the
        calls the model makes follow the text as ``ToolCall`` items."""

    async def aclose(self) -> None:
        """Release network resources."""

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"


def parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header given in seconds. Returns None if absent or not numeric."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
