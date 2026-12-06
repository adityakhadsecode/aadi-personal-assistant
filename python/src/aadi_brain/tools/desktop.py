"""Apps, websites, folders, settings pages, open windows and the clipboard."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from typing import Any

import httpx2

from ..log import get_logger
from . import Tool, ToolError

log = get_logger("tools")

# Windows settings pages by what people call them.
SETTINGS_PAGES = {
    "": "ms-settings:",
    "bluetooth": "ms-settings:bluetooth",
    "wifi": "ms-settings:network-wifi",
    "wi fi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "internet": "ms-settings:network-status",
    "vpn": "ms-settings:network-vpn",
    "hotspot": "ms-settings:network-mobilehotspot",
    "airplane mode": "ms-settings:network-airplanemode",
    "display": "ms-settings:display",
    "screen": "ms-settings:display",
    "night light": "ms-settings:nightlight",
    "sound": "ms-settings:sound",
    "audio": "ms-settings:sound",
    "volume mixer": "ms-settings:apps-volume",
    "battery": "ms-settings:batterysaver",
    "power": "ms-settings:powersleep",
    "windows update": "ms-settings:windowsupdate",
    "update": "ms-settings:windowsupdate",
    "updates": "ms-settings:windowsupdate",
    "notifications": "ms-settings:notifications",
    "focus": "ms-settings:quiethours",
    "do not disturb": "ms-settings:quiethours",
    "apps": "ms-settings:appsfeatures",
    "installed apps": "ms-settings:appsfeatures",
    "default apps": "ms-settings:defaultapps",
    "startup apps": "ms-settings:startupapps",
    "personalization": "ms-settings:personalization",
    "wallpaper": "ms-settings:personalization-background",
    "background": "ms-settings:personalization-background",
    "themes": "ms-settings:themes",
    "colors": "ms-settings:colors",
    "dark mode": "ms-settings:colors",
    "mouse": "ms-settings:mousetouchpad",
    "touchpad": "ms-settings:devices-touchpad",
    "keyboard": "ms-settings:keyboard",
    "printers": "ms-settings:printers",
    "privacy": "ms-settings:privacy",
    "microphone": "ms-settings:privacy-microphone",
    "camera": "ms-settings:privacy-webcam",
    "location": "ms-settings:privacy-location",
    "storage": "ms-settings:storagesense",
    "about": "ms-settings:about",
    "date and time": "ms-settings:dateandtime",
    "time": "ms-settings:dateandtime",
    "language": "ms-settings:regionlanguage",
    "accounts": "ms-settings:yourinfo",
    "accessibility": "ms-settings:easeofaccess",
}

FOLDERS = {
    "downloads": "shell:Downloads",
    "documents": "shell:Personal",
    "desktop": "shell:Desktop",
    "pictures": "shell:My Pictures",
    "photos folder": "shell:My Pictures",
    "music": "shell:My Music",
    "videos": "shell:My Video",
    "home": "shell:Profile",
    "user folder": "shell:Profile",
    "recycle bin": "shell:RecycleBinFolder",
    "trash": "shell:RecycleBinFolder",
    "this pc": "shell:MyComputerFolder",
    "my computer": "shell:MyComputerFolder",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "files": "explorer.exe",
}

# Spoken names -> Start menu names / process names.
APP_ALIASES = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "edge": "microsoft edge",
    "chrome": "google chrome",
    "word": "word",
    "excel": "excel",
    "powerpoint": "powerpoint",
    "teams": "microsoft teams",
    "cmd": "command prompt",
    "command line": "command prompt",
    "terminal": "terminal",
    "calc": "calculator",
    "paint": "paint",
    "store": "microsoft store",
    "task manager": "task manager",
}
WINDOW_EXE_ALIASES = {
    "edge": "msedge",
    "microsoft edge": "msedge",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "word": "winword",
    "powerpoint": "powerpnt",
    "terminal": "windowsterminal",
    "windows terminal": "windowsterminal",
    "file explorer": "explorer",
    "teams": "ms-teams",
    "task manager": "taskmgr",
    "settings": "systemsettings",
}
EXE_FALLBACKS = {"task manager": "taskmgr", "notepad": "notepad", "calculator": "calc", "paint": "mspaint", "control panel": "control"}
BROWSER_EXES: dict[str, tuple[str, tuple[str, ...]]] = {
    "edge": ("Microsoft Edge", ("msedge.exe",)),
    "microsoft edge": ("Microsoft Edge", ("msedge.exe",)),
    "msedge": ("Microsoft Edge", ("msedge.exe",)),
    "chrome": ("Google Chrome", ("chrome.exe",)),
    "google chrome": ("Google Chrome", ("chrome.exe",)),
    "firefox": ("Firefox", ("firefox.exe",)),
    "mozilla firefox": ("Firefox", ("firefox.exe",)),
    "brave": ("Brave", ("brave.exe",)),
    "brave browser": ("Brave", ("brave.exe",)),
    "opera": ("Opera", ("opera.exe",)),
    "vivaldi": ("Vivaldi", ("vivaldi.exe",)),
}

_URL = re.compile(r"^(https?://)?([a-z0-9-]+\.)+[a-z]{2,}(:\d+)?([/?#]\S*)?$", re.I)
_FILLER = re.compile(r"\b(the|my|app|application|program|window|folder|page|browser|please)\b")
_YT_VIDEO = re.compile(
    r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})"(?:.{0,800}?"title":\{"runs":\[\{"text":"((?:\\.|[^"\\])*)"\})?'
)
_YT_VIDEO_FALLBACK = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')
REFRESH_COOLDOWN_S = 60.0
YT_SEARCH_URL = "https://www.youtube.com/results?search_query="
YT_WATCH_URL = "https://www.youtube.com/watch?v="
YT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _norm(text: str) -> str:
    text = re.sub(r"[^\w\s.]+", " ", text.lower().replace("-", " "))
    return re.sub(r"\s+", " ", text).strip()


def _strip_filler(text: str) -> str:
    return re.sub(r"\s+", " ", _FILLER.sub(" ", text)).strip()


# ------------------------------------------------------------------ start apps

_apps: list[tuple[str, str]] | None = None
_apps_loaded_at: float = 0.0
_apps_lock = threading.Lock()


def start_apps(*, refresh: bool = False) -> list[tuple[str, str]]:
    """(name, AppID) of everything in the Start menu, desktop and Store apps alike."""
    global _apps, _apps_loaded_at
    with _apps_lock:
        if _apps is None or refresh:
            from .winapi import powershell

            raw = powershell("Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress", timeout=20)
            items = json.loads(raw or "[]")
            if isinstance(items, dict):
                items = [items]
            _apps = [(str(i.get("Name") or ""), str(i.get("AppID") or "")) for i in items if i.get("AppID")]
            _apps_loaded_at = time.monotonic()
            log.info("found %d start menu apps", len(_apps))
        return _apps


def warm_up() -> None:
    """Load the app list ahead of the first "open ..." (PowerShell takes ~1 s)."""
    try:
        start_apps()
    except Exception as exc:  # noqa: BLE001
        log.warning("could not list start menu apps: %s", exc)


def _score(query: str, name: str) -> float:
    q, n = _norm(query), _norm(name)
    if not q or not n:
        return 0
    if q == n:
        return 100
    nwords = n.split()
    if n.startswith(q + " "):
        return 92 - min(10, len(n) - len(q)) / 2
    if all(w in nwords for w in q.split()):
        return 80 - min(10, len(nwords) - len(q.split()))
    ratio = difflib.SequenceMatcher(None, q, n).ratio()
    return 50 + 20 * ratio if ratio >= 0.8 else 0


def find_app(query: str, apps: list[tuple[str, str]]) -> tuple[str, str] | None:
    q = _norm(query)
    q = APP_ALIASES.get(q, q)
    best = max(apps, key=lambda a: _score(q, a[0]), default=None)
    if best is None or _score(q, best[0]) < 60:
        return None
    return best


def resolve_open(name: str) -> tuple[str, str]:
    """What "open <name>" should launch: (label, target for os.startfile)."""
    raw = name.strip()
    if not raw:
        raise ToolError("say what to open")
    if raw.lower().startswith(("ms-settings:", "shell:")):
        return raw, raw
    if _URL.match(raw) and " " not in raw:
        url = raw if raw.lower().startswith("http") else f"https://{raw}"
        return url, url
    q = _norm(raw)
    if "settings" in q.split() or q.endswith(" setting"):
        page = _strip_filler(re.sub(r"\bsettings?\b", " ", q))
        page = re.sub(r"\s+", " ", page).strip()
        if page in SETTINGS_PAGES:
            return f"{page or 'Windows'} settings", SETTINGS_PAGES[page]
    plain = _strip_filler(q)
    if plain in FOLDERS:
        return plain, FOLDERS[plain]
    return "", ""


def _find_app_path_exe(exe_name: str) -> str | None:
    found = shutil.which(exe_name)
    if found:
        return found
    if os.name != "nt":
        return None
    import winreg

    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}") as key:
                val, _ = winreg.QueryValueEx(key, "")
                if val and os.path.isfile(str(val).strip('"')):
                    return str(val).strip('"')
        except OSError:
            continue
    return None


def _launch_url(url: str, browser: str | None = None) -> str:
    """Open ``url`` in the default browser, or in a named browser ("edge", "chrome", ...)."""
    b = _strip_filler(_norm(browser or ""))
    if not b:
        os.startfile(url)  # noqa: S606
        return ""
    entry = BROWSER_EXES.get(b)
    if entry is None:
        raise ToolError(f'unknown browser "{browser}" (try edge, chrome, firefox or brave)')
    label, exes = entry
    for exe in exes:
        exe_path = _find_app_path_exe(exe)
        if exe_path:
            subprocess.Popen([exe_path, url], close_fds=True)  # noqa: S603
            return f" in {label}"
    if label == "Microsoft Edge":
        os.startfile(f"microsoft-edge:{url}")  # noqa: S606
        return f" in {label}"
    raise ToolError(f"{label} is not installed on this laptop")


def open_target(name: str, *, browser: str | None = None) -> str:
    label, target = resolve_open(name)
    if not target:
        query = _strip_filler(_norm(name))
        match = find_app(query, start_apps())
        if match is None and time.monotonic() - _apps_loaded_at >= REFRESH_COOLDOWN_S:
            match = find_app(query, start_apps(refresh=True))  # installed since we last looked?
        if match is not None:
            label, target = match[0], f"shell:AppsFolder\\{match[1]}"
        else:
            exe = EXE_FALLBACKS.get(query) or (query if shutil.which(query) else None)
            if exe is None:
                raise ToolError(f'no app, website, folder or settings page called "{name}" was found')
            label, target = query, shutil.which(exe) or exe
    if target.lower().startswith(("http://", "https://")):
        where = _launch_url(target, browser)
        return f"Opened {label}{where}."
    os.startfile(target)  # noqa: S606 (opening what the user asked for is the point)
    return f"Opened {label}."


def first_youtube_video(html_text: str) -> tuple[str, str] | None:
    """Extract the first (video_id, title) from a YouTube search page."""
    m = _YT_VIDEO.search(html_text)
    if m:
        vid, raw_title = m.group(1), m.group(2) or ""
        try:
            title = json.loads(f'"{raw_title}"') if raw_title else ""
        except json.JSONDecodeError:
            title = raw_title
        return vid, title
    m2 = _YT_VIDEO_FALLBACK.search(html_text)
    if m2:
        return m2.group(1), ""
    return None


def play_youtube(
    query: str, *, browser: str | None = None, client: httpx2.Client | None = None
) -> str:
    """Find the top YouTube video for ``query`` and open its watch page directly."""
    q = query.strip()
    if not q:
        raise ToolError("say what song or video to play on YouTube")
    search_url = YT_SEARCH_URL + urllib.parse.quote_plus(q)
    own = client is None
    client = client or httpx2.Client(
        timeout=6, headers={"User-Agent": YT_USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}, follow_redirects=True
    )
    found: tuple[str, str] | None = None
    try:
        resp = client.get(search_url)
        if resp.status_code == 200:
            found = first_youtube_video(resp.text)
    except httpx2.HTTPError as exc:
        log.warning("YouTube lookup fell back to search page: %s", exc)
    finally:
        if own:
            client.close()
    if found is not None:
        vid, title = found
        where = _launch_url(YT_WATCH_URL + vid, browser)
        shown = f'"{title}"' if title else q
        return f"Playing {shown} on YouTube{where}."
    where = _launch_url(search_url, browser)
    return f'Opened YouTube search for "{q}"{where} (could not pick the top video automatically).'


# --------------------------------------------------------------------- windows


def find_window(query: str):
    from .winapi import list_windows

    q = _strip_filler(_norm(query))
    exe = WINDOW_EXE_ALIASES.get(q, q.replace(" ", ""))
    best, best_score = None, 0.0
    for rank, win in enumerate(list_windows()):  # front to back: ties go to the front-most
        title = _norm(win.title)
        if exe == win.exe:
            score = 100
        elif q and q in title:
            score = 85
        elif q and all(w in title.split() or w == win.exe for w in q.split()):
            score = 75
        elif win.exe and difflib.SequenceMatcher(None, exe, win.exe).ratio() >= 0.8:
            score = 60
        else:
            continue
        score -= rank * 0.01
        if score > best_score:
            best, best_score = win, score
    return best


def apps(args: dict[str, Any]) -> str:
    from . import winapi

    action, name = args["action"], str(args.get("name") or "").strip()
    browser = str(args.get("browser") or "").strip() or None
    if action == "list":
        wins = winapi.list_windows()
        if not wins:
            return "No app windows are open."
        listed = "; ".join(f"{w.title}{' (minimized)' if w.minimized else ''}" for w in wins[:12])
        return f"Open windows, front to back: {listed}."
    if action == "open":
        return open_target(name, browser=browser)
    if action == "play_youtube":
        return play_youtube(name, browser=browser)
    if not name:
        raise ToolError(f"{action} needs the app or window name")
    win = find_window(name)
    if win is None:
        raise ToolError(f'no open window matches "{name}"')
    if action == "switch":
        winapi.focus_window(win.hwnd)
        return f"Switched to {win.title}."
    if action == "minimize":
        winapi.show_window(win.hwnd, winapi.SW_MINIMIZE)
        return f"Minimized {win.title}."
    if action == "maximize":
        winapi.focus_window(win.hwnd)
        winapi.show_window(win.hwnd, winapi.SW_MAXIMIZE)
        return f"Maximized {win.title}."
    if action == "close":
        winapi.close_window(win.hwnd)
        return f"Asked {win.title} to close (it may ask to save first)."
    raise ToolError(f"unknown action {action}")


# ------------------------------------------------------------------- clipboard

CLIPBOARD_LIMIT = 1500


def clipboard(args: dict[str, Any]) -> str:
    from . import winapi

    if args["action"] == "write":
        text = str(args.get("text") or "")
        if not text:
            raise ToolError("write needs the text to put on the clipboard")
        winapi.set_clipboard_text(text)
        return f"Copied {len(text)} characters to the clipboard."
    text = winapi.get_clipboard_text()
    if text is None:
        return "The clipboard has no text (it may hold an image or files)."
    if not text.strip():
        return "The clipboard is empty."
    more = f" (first {CLIPBOARD_LIMIT} of {len(text)} characters)" if len(text) > CLIPBOARD_LIMIT else ""
    return f"Clipboard text{more}:\n{text[:CLIPBOARD_LIMIT]}"


TOOLS = [
    Tool(
        "apps",
        "Open apps, websites, folders and Windows settings pages, play YouTube videos, or manage open windows. "
        'open: name is an app ("spotify"), website ("youtube.com" or a URL), folder ("downloads") '
        'or settings page ("bluetooth settings"). play_youtube: name is the song or video to play right away '
        'on YouTube. Optional browser ("edge", "chrome", "firefox", "brave") opens a URL or YouTube in that browser. '
        "switch, minimize, maximize, close: name is the app or window title. list: the open windows.",
        {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["open", "play_youtube", "switch", "minimize", "maximize", "close", "list"],
                },
                "name": {"type": "string"},
                "browser": {"type": "string"},
            },
            "required": ["action"],
        },
        apps,
    ),
    Tool(
        "clipboard",
        "Read the clipboard text, or write (replace it with) new text.",
        {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["read", "write"]}, "text": {"type": "string"}},
            "required": ["action"],
        },
        clipboard,
    ),
]
