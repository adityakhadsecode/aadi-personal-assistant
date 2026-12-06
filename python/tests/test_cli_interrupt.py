"""Text-mode barge-in: Ctrl+C mid-reply keeps only what was printed."""

import asyncio
import signal
import threading
from pathlib import Path

from aadi_brain import cli
from aadi_brain.agent import backends
from aadi_brain.core.context import INTERRUPT_MARK
from aadi_brain.llm.base import LLMConnector


class SlowConnector(LLMConnector):
    provider = "fake"
    model = "slow"

    def __init__(self) -> None:
        self.calls: list[list] = []
        self.stalled = threading.Event()
        self.closed_early = False

    async def stream(self, messages, tools=()):
        self.calls.append(list(messages))
        if len(self.calls) == 1:
            try:
                yield "one "
                yield "two "
                self.stalled.set()
                await asyncio.sleep(10)  # the user interrupts here
                yield "never heard"
            except asyncio.CancelledError:
                self.closed_early = True
                raise
        else:
            yield "ok"


def test_ctrl_c_mid_reply_keeps_heard_prefix(tmp_path: Path, monkeypatch, capsys):
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    settings = cli.load_settings(tmp_path / "config.toml", load_env=False)
    connector = SlowConnector()
    monkeypatch.setattr(backends, "make_connector", lambda _settings: connector)

    lines = iter(["first question", "second question", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(lines))

    def press_ctrl_c():
        if connector.stalled.wait(5):
            signal.raise_signal(signal.SIGINT)

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    assert cli.run_chat(settings) == 0

    assert connector.closed_early, "the LLM stream must be closed on interrupt"
    second = connector.calls[1]
    assert (second[-2].role, second[-2].content) == ("assistant", f"one two{INTERRUPT_MARK}")
    assert (second[-1].role, second[-1].content) == ("user", "second question")
    assert "[interrupted]" in capsys.readouterr().out
