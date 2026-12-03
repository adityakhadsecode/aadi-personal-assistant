"""Common types for LLM connectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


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
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        """Yield text deltas for the assistant's reply."""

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
