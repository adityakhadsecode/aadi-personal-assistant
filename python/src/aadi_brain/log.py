"""Logging and latency instrumentation.

Everything goes to ``logs/aadi-brain.log``. The console only shows what the
caller asks for, so interactive modes can keep the terminal clean.
"""

from __future__ import annotations

import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "aadi"
_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def setup_logging(level: str, log_dir: Path, *, console_level: str | None = None) -> Path:
    """Configure the ``aadi`` logger tree. Returns the log file path.

    ``console_level`` defaults to ``level``; pass "warning" to keep an
    interactive terminal quiet while still logging everything to file.
    """
    file_level = getattr(logging, level.upper())
    con_level = getattr(logging, (console_level or level).upper())

    root = logging.getLogger(LOGGER_NAME)
    root.setLevel(min(file_level, con_level))
    root.propagate = False
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(con_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "aadi-brain.log"
    file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return log_file


class Stopwatch:
    """Marks named points in time relative to a start, in milliseconds.

    Used for latency budgets, e.g. time-to-first-token and total turn time.
    Only the first occurrence of a mark is kept, so calling ``mark("first_token")``
    on every token is safe.
    """

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> float:
        elapsed = (time.perf_counter() - self._start) * 1000
        self.marks.setdefault(name, elapsed)
        return self.marks[name]

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000

    def summary(self) -> str:
        return " ".join(f"{name}={ms:.0f}ms" for name, ms in self.marks.items())
