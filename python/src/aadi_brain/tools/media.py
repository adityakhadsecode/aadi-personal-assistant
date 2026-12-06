"""Speaker volume and media keys."""

from __future__ import annotations

from typing import Any

from . import Tool, ToolError


def _pct(level: float) -> int:
    return round(level * 100)


def volume(args: dict[str, Any]) -> str:
    from .winapi import EndpointVolume

    action = args["action"]
    with EndpointVolume() as ep:
        before, muted = _pct(ep.level), ep.muted
        if action == "get":
            return f"Volume is {before}%{' but muted' if muted else ''}."
        if action == "mute":
            ep.muted = True
            return "Muted the speakers (the user cannot hear you until they unmute)."
        if action == "unmute":
            ep.muted = False
            return f"Unmuted; volume is {before}%."
        if action == "set":
            if "level" not in args:
                raise ToolError("set needs a level from 0 to 100")
            target = args["level"]
        else:
            step = args.get("step", 10)
            target = before + step if action == "up" else before - step
        target = max(0, min(100, target))
        ep.level = target / 100
        if muted and target > 0:
            ep.muted = False
        now = _pct(ep.level)
        return f"Volume set to {now}% (was {before}%{', unmuted' if muted and target > 0 else ''})."


_KEYS = {"play_pause": "VK_MEDIA_PLAY_PAUSE", "next": "VK_MEDIA_NEXT_TRACK", "previous": "VK_MEDIA_PREV_TRACK", "stop": "VK_MEDIA_STOP"}
_SAID = {"play_pause": "play/pause", "next": "next track", "previous": "previous track", "stop": "stop"}


def media(args: dict[str, Any]) -> str:
    from . import winapi

    action = args["action"]
    winapi.press_key(getattr(winapi, _KEYS[action]))
    return f"Pressed the {_SAID[action]} media key (it goes to whichever player is active)."


TOOLS = [
    Tool(
        "volume",
        "Speaker volume: get, set (level 0-100), up or down (step, default 10), mute, unmute.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["get", "set", "up", "down", "mute", "unmute"]},
                "level": {"type": "integer", "minimum": 0, "maximum": 100},
                "step": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["action"],
        },
        volume,
    ),
    Tool(
        "media",
        "Media keys for whatever is playing (Spotify, YouTube in the browser, ...): play_pause, next, previous, stop.",
        {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": list(_KEYS)}},
            "required": ["action"],
        },
        media,
    ),
]
