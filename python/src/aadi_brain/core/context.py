"""Conversation history with barge-in context preservation.

The rule: history only ever holds what the user actually heard. When the user
interrupts, the assistant turn is cut to the heard prefix and ends with
``INTERRUPT_MARK`` so the model knows it was stopped there. If the user cut in
before hearing anything, the assistant turn is dropped entirely.

In text mode "heard" means "printed". In voice mode (Phase 4) the Rust core
reports how many audio samples were played and the spoken cursor maps that
back to text before calling ``add_assistant``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..llm.base import ChatMessage

INTERRUPT_MARK = "—"  # em dash, cheap in tokens and explained in the system prompt


@dataclass(slots=True)
class Turn:
    user: str
    assistant: str | None = None
    interrupted: bool = False


class Conversation:
    def __init__(self, system_prompt: str, *, max_turns: int) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self._turns: list[Turn] = []

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(self._turns)

    def add_user(self, text: str) -> None:
        text = text.strip()
        if not text:
            raise ValueError("user text is empty")
        self._turns.append(Turn(user=text))

    def add_assistant(self, text: str, *, interrupted: bool = False) -> None:
        """Commit the assistant reply for the latest user turn.

        ``text`` must be what the user heard: the whole reply, or on
        interruption only the prefix that was played.
        """
        if not self._turns or self._turns[-1].assistant is not None:
            raise RuntimeError("add_assistant needs a pending user turn")
        turn = self._turns[-1]
        heard = text.strip()
        turn.interrupted = interrupted
        if interrupted:
            turn.assistant = heard + INTERRUPT_MARK if heard else None
        else:
            turn.assistant = heard or None

    def messages(self) -> list[ChatMessage]:
        """System prompt plus the most recent ``max_turns`` turns."""
        out = [ChatMessage("system", self.system_prompt)]
        for turn in self._turns[-self.max_turns :]:
            out.append(ChatMessage("user", turn.user))
            if turn.assistant:
                out.append(ChatMessage("assistant", turn.assistant))
        return out

    def reset(self) -> None:
        self._turns.clear()
