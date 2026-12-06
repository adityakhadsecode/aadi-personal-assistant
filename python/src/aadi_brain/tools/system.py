"""Battery, screen brightness, lock, sleep, restart and shut down.

Sleep, restart and shut down are asked about first (the backend speaks the
question and waits for a yes). Restart and shut down also wait 30 seconds, so
Aadi can say it is doing it and the user can still say "cancel that".
"""

from __future__ import annotations

import subprocess
import threading
from typing import Any

from . import Tool, ToolError

POWER_DELAY_S = 30
SLEEP_DELAY_S = 5

_pending_sleep: threading.Timer | None = None


def _battery() -> str:
    from .winapi import power_status

    p = power_status()
    if not p.has_battery or p.percent is None:
        return "This computer reports no battery."
    state = "plugged in" if p.plugged_in else "on battery"
    if p.plugged_in and p.percent >= 100:
        state = "plugged in and full"
    elif p.plugged_in:
        state = "plugged in and charging"
    left = ""
    if not p.plugged_in and p.seconds_left:
        h, m = divmod(p.seconds_left // 60, 60)
        left = f", about {h} h {m} min left" if h else f", about {m} min left"
    return f"Battery {p.percent}%, {state}{left}."


_BRIGHTNESS_GET = "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction Stop | Select-Object -First 1).CurrentBrightness"
_BRIGHTNESS_SET = (
    "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop | Select-Object -First 1; "
    "Invoke-CimMethod -InputObject $m -MethodName WmiSetBrightness -Arguments @{{Timeout=0; Brightness=[byte]{level}}} | Out-Null"
)


def _brightness(level: int | None) -> str:
    from .winapi import powershell

    try:
        if level is not None:
            powershell(_BRIGHTNESS_SET.format(level=level))
        current = powershell(_BRIGHTNESS_GET).strip()
    except OSError as exc:
        raise ToolError("brightness can't be controlled on this screen (an external monitor?)") from exc
    if level is not None:
        return f"Screen brightness set to {current or level}%."
    return f"Screen brightness is {current}%."


def _shutdown_exe(*args: str) -> None:
    done = subprocess.run(["shutdown.exe", *args], capture_output=True, text=True, creationflags=0x08000000)
    if done.returncode != 0:
        raise ToolError((done.stderr or done.stdout).strip() or f"shutdown.exe failed ({done.returncode})")


def _sleep_now() -> None:
    import ctypes

    ctypes.WinDLL("powrprof").SetSuspendState(False, False, False)


def system(args: dict[str, Any]) -> str:
    global _pending_sleep
    action = args["action"]
    if action == "battery":
        return _battery()
    if action == "brightness":
        return _brightness(None)
    if action == "set_brightness":
        if "level" not in args:
            raise ToolError("set_brightness needs a level from 0 to 100")
        return _brightness(args["level"])
    if action == "lock":
        from .winapi import lock_workstation

        lock_workstation()
        return "Locked the screen."
    if action == "sleep":
        _pending_sleep = threading.Timer(SLEEP_DELAY_S, _sleep_now)
        _pending_sleep.daemon = True
        _pending_sleep.start()
        return f"The laptop goes to sleep in {SLEEP_DELAY_S} seconds."
    if action == "restart":
        _shutdown_exe("/r", "/t", str(POWER_DELAY_S), "/c", "Aadi: restarting")
        return f"Restarting in {POWER_DELAY_S} seconds; cancel_shutdown stops it."
    if action == "shut_down":
        _shutdown_exe("/s", "/t", str(POWER_DELAY_S), "/c", "Aadi: shutting down")
        return f"Shutting down in {POWER_DELAY_S} seconds; cancel_shutdown stops it."
    if action == "cancel_shutdown":
        stopped = []
        if _pending_sleep is not None and _pending_sleep.is_alive():
            _pending_sleep.cancel()
            stopped.append("sleep")
        try:
            _shutdown_exe("/a")
            stopped.append("shutdown")
        except ToolError:
            pass
        return f"Cancelled the pending {' and '.join(stopped)}." if stopped else "Nothing was pending."
    raise ToolError(f"unknown action {action}")


_QUESTIONS = {
    "sleep": "Should I put the laptop to sleep now?",
    "restart": "Should I restart the laptop? Anything unsaved in open apps could be lost.",
    "shut_down": "Should I shut down the laptop? Anything unsaved in open apps could be lost.",
}


def confirm(args: dict[str, Any]) -> str | None:
    return _QUESTIONS.get(args.get("action", ""))


TOOLS = [
    Tool(
        "system",
        "Laptop status and power: battery, brightness, set_brightness (level 0-100), lock, sleep, "
        "restart, shut_down, cancel_shutdown. The user is asked before sleep, restart and shut_down.",
        {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["battery", "brightness", "set_brightness", "lock", "sleep", "restart", "shut_down", "cancel_shutdown"],
                },
                "level": {"type": "integer", "minimum": 0, "maximum": 100},
            },
            "required": ["action"],
        },
        system,
        confirm=confirm,
    ),
]
