"""Aadi's own Windows tools: volume, media keys, apps and windows, clipboard,
web lookups and laptop status/power.

Each tool is one function-calling schema with an ``action`` style argument, so
the whole set stays around 1K tokens per request (Groq's free tier allows 8K
tokens per minute). Tools run in a worker thread with a timeout and return one
short line for the model. Actions that could lose work (sleep, restart, shut
down) carry a spoken yes/no question; the backend asks the user before running
them.

The direct backend calls these in-process. Hermes gets them through its worker
(``[agent].toolsets`` with "aadi"), which forwards each call back here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import ToolSpec
from ..log import get_logger

log = get_logger("tools")

ALL_TOOLS = ("volume", "media", "apps", "clipboard", "web_search", "system")


class ToolError(Exception):
    """A problem to report to the model in one sentence (bad arguments, nothing found)."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str] = field(repr=False)
    # The yes/no question to ask before running these arguments, or None.
    confirm: Callable[[dict[str, Any]], str | None] | None = field(default=None, repr=False)
    timeout_s: float = 20.0

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


def _check_type(name: str, value: Any, schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ToolError(f"{name} must be a whole number")
        try:
            value = int(float(value))
        except ValueError as exc:
            raise ToolError(f"{name} must be a whole number") from exc
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise ToolError(f"{name} must be between {lo} and {hi}")
    elif kind == "string":
        if not isinstance(value, str):
            value = str(value)
        if "enum" in schema and value not in schema["enum"]:
            raise ToolError(f"{name} must be one of: {', '.join(schema['enum'])}")
    elif kind == "boolean":
        if isinstance(value, str):
            value = value.strip().lower() in ("true", "yes", "1")
        value = bool(value)
    return value


def parse_args(tool: Tool, raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Model-supplied arguments, checked against the schema (unknown keys dropped)."""
    if isinstance(raw, dict):
        args = raw
    else:
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise ToolError("the arguments were not valid JSON") from exc
    if not isinstance(args, dict):
        raise ToolError("the arguments must be a JSON object")
    props: dict[str, Any] = tool.parameters.get("properties", {})
    clean = {k: _check_type(k, v, props[k]) for k, v in args.items() if k in props and v is not None}
    missing = [k for k in tool.parameters.get("required", []) if k not in clean]
    if missing:
        raise ToolError(f"missing {', '.join(missing)}")
    return clean


def all_tools() -> dict[str, Tool]:
    from . import desktop, media, system, web

    tools = [*media.TOOLS, *desktop.TOOLS, web.WEB_SEARCH, *system.TOOLS]
    return {t.name: t for t in tools}


class Toolbox:
    """The enabled tools, ready for a backend."""

    def __init__(self, names: Iterable[str], *, tools: dict[str, Tool] | None = None) -> None:
        available = tools if tools is not None else all_tools()
        self.tools = {name: available[name] for name in names if name in available}

    def __bool__(self) -> bool:
        return bool(self.tools)

    def __len__(self) -> int:
        return len(self.tools)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self.tools.values()]

    def schemas(self) -> list[dict[str, Any]]:
        """Plain JSON schemas (for the Hermes worker, which can't import this package)."""
        return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in self.tools.values()]

    def prepare(self, name: str, raw: str | dict[str, Any] | None) -> tuple[Tool, dict[str, Any]]:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"there is no tool called {name}")
        return tool, parse_args(tool, raw)

    @staticmethod
    def question(tool: Tool, args: dict[str, Any]) -> str | None:
        return tool.confirm(args) if tool.confirm else None

    async def run(self, tool: Tool, args: dict[str, Any]) -> str:
        """Run a prepared call; errors become a short "Error: ..." line for the model."""
        try:
            result = await asyncio.wait_for(asyncio.to_thread(tool.handler, args), tool.timeout_s)
        except ToolError as exc:
            result = f"Error: {exc}"
        except TimeoutError:
            result = f"Error: {tool.name} took longer than {tool.timeout_s:.0f} seconds"
        except Exception as exc:  # noqa: BLE001 (report, never crash the turn)
            log.warning("tool %s %s failed", tool.name, args, exc_info=True)
            result = f"Error: {type(exc).__name__}: {exc}"
        log.info("tool %s %s -> %s", tool.name, args, result[:200])
        return result

    async def call(self, name: str, raw: str | dict[str, Any] | None) -> str:
        """Prepare and run without asking anyone (callers handle confirmations)."""
        try:
            tool, args = self.prepare(name, raw)
        except ToolError as exc:
            return f"Error: {exc}"
        return await self.run(tool, args)
