"""Aadi's Windows tools: argument checks, the toolbox, name matching and the
Wikipedia lookup. Nothing here touches the real laptop (volume, windows, power)."""

import asyncio
import time

import httpx2
import pytest

from aadi_brain.tools import ALL_TOOLS, Tool, Toolbox, ToolError, parse_args
from aadi_brain.tools import desktop, system, web

ECHO = Tool(
    "echo",
    "Echo the arguments.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["say", "shout"]},
            "level": {"type": "integer", "minimum": 0, "maximum": 100},
            "loud": {"type": "boolean"},
        },
        "required": ["action"],
    },
    lambda args: f"{args['action']} {args.get('level', '-')} {args.get('loud', False)}",
)


def test_parse_args_checks_and_coerces():
    assert parse_args(ECHO, '{"action": "say", "level": "40", "loud": "yes", "extra": 1}') == {
        "action": "say",
        "level": 40,
        "loud": True,
    }
    assert parse_args(ECHO, {"action": "shout", "level": 12.7}) == {"action": "shout", "level": 12}
    assert parse_args(ECHO, {"action": "say", "level": None}) == {"action": "say"}


@pytest.mark.parametrize(
    "raw, message",
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ("{}", "missing action"),
        ('{"action": "whisper"}', "action must be one of: say, shout"),
        ('{"action": "say", "level": 150}', "level must be between 0 and 100"),
        ('{"action": "say", "level": "loud"}', "level must be a whole number"),
        ('{"action": "say", "level": true}', "level must be a whole number"),
    ],
)
def test_parse_args_rejects_bad_arguments(raw, message):
    with pytest.raises(ToolError, match=message):
        parse_args(ECHO, raw)


def test_toolbox_runs_and_reports_errors_as_text():
    def broken(_args):
        raise ValueError("bad device")

    def refuses(_args):
        raise ToolError("nothing called that is open")

    def slow(_args):
        time.sleep(1)
        return "late"

    tools = {
        "echo": ECHO,
        "broken": Tool("broken", "", {"type": "object", "properties": {}}, broken),
        "refuses": Tool("refuses", "", {"type": "object", "properties": {}}, refuses),
        "slow": Tool("slow", "", {"type": "object", "properties": {}}, slow, timeout_s=0.05),
    }
    box = Toolbox(["echo", "broken", "refuses", "slow", "missing"], tools=tools)
    assert len(box) == 4

    async def main():
        return [
            await box.call("echo", '{"action": "say", "level": 3}'),
            await box.call("echo", "{}"),
            await box.call("broken", "{}"),
            await box.call("refuses", "{}"),
            await box.call("slow", "{}"),
            await box.call("missing", "{}"),
        ]

    assert asyncio.run(main()) == [
        "say 3 False",
        "Error: missing action",
        "Error: ValueError: bad device",
        "Error: nothing called that is open",
        "Error: slow took longer than 0 seconds",
        "Error: there is no tool called missing",
    ]


def test_all_tools_have_valid_schemas():
    box = Toolbox(ALL_TOOLS)
    assert set(box.tools) == set(ALL_TOOLS)
    for schema in box.schemas():
        assert schema["description"]
        assert schema["parameters"]["type"] == "object"
        for name in schema["parameters"].get("required", []):
            assert name in schema["parameters"]["properties"]


@pytest.mark.parametrize(
    "action, asks",
    [("sleep", True), ("restart", True), ("shut_down", True), ("battery", False), ("lock", False), ("cancel_shutdown", False)],
)
def test_only_power_actions_ask_first(action, asks):
    box = Toolbox(["system"])
    tool, args = box.prepare("system", {"action": action})
    assert (box.question(tool, args) is not None) is asks


START_APPS = [
    ("Visual Studio Code", "Microsoft.VisualStudioCode"),
    ("Google Chrome", "Chrome"),
    ("Notepad", "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App"),
    ("Spotify", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"),
    ("Microsoft Edge", "MSEdge"),
    ("Command Prompt", "cmd"),
]


@pytest.mark.parametrize(
    "said, name",
    [
        ("vs code", "Visual Studio Code"),
        ("chrome", "Google Chrome"),
        ("Notepad", "Notepad"),
        ("spotify", "Spotify"),
        ("spotfy", "Spotify"),
        ("edge", "Microsoft Edge"),
        ("cmd", "Command Prompt"),
        ("photoshop", None),
    ],
)
def test_find_app_matches_spoken_names(said, name):
    found = desktop.find_app(said, START_APPS)
    assert (found[0] if found else None) == name


@pytest.mark.parametrize(
    "said, target",
    [
        ("bluetooth settings", "ms-settings:bluetooth"),
        ("settings", "ms-settings:"),
        ("my downloads folder", "shell:Downloads"),
        ("github.com", "https://github.com"),
        ("https://github.com?tab=repositories", "https://github.com?tab=repositories"),
        ("https://example.org/a", "https://example.org/a"),
        ("ms-settings:display", "ms-settings:display"),
        ("notepad", ""),
    ],
)
def test_resolve_open(said, target):
    assert desktop.resolve_open(said)[1] == target


def test_open_target_prefers_settings_then_start_menu(monkeypatch):
    opened = []
    calls = []

    def fake_apps(refresh=False):
        calls.append(refresh)
        return START_APPS

    monkeypatch.setattr(desktop, "start_apps", fake_apps)
    monkeypatch.setattr(desktop, "_apps_loaded_at", time.monotonic())
    monkeypatch.setattr(desktop.os, "startfile", opened.append)
    assert desktop.open_target("the Spotify app") == "Opened Spotify."
    assert desktop.open_target("wifi settings") == "Opened wifi settings."
    with pytest.raises(ToolError, match="no app"):
        desktop.open_target("zzqx frobnicator")
    assert calls == [False, False], "fresh Start menu cache must not re-run PowerShell on a miss"
    assert opened == [r"shell:AppsFolder\SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", "ms-settings:network-wifi"]


def test_open_url_in_named_browser_and_play_youtube(monkeypatch):
    launched = []
    monkeypatch.setattr(desktop, "_find_app_path_exe", lambda exe: r"C:\Edge\msedge.exe" if exe == "msedge.exe" else None)
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda argv, **_kw: launched.append(argv))

    assert desktop.open_target("https://github.com?tab=repositories", browser="my edge browser") == (
        "Opened https://github.com?tab=repositories in Microsoft Edge."
    )
    assert launched == [[r"C:\Edge\msedge.exe", "https://github.com?tab=repositories"]]

    yt_html = (
        'var ytInitialData = {"contents":{"videoRenderer":{"videoId":"kJQP7kiw5Fk",'
        '"title":{"runs":[{"text":"Luis Fonsi - Despacito"}]}}}};'
    )
    client = httpx2.Client(transport=httpx2.MockTransport(lambda _r: httpx2.Response(200, text=yt_html)))
    launched.clear()
    msg = desktop.play_youtube("Despacito Luis Fonsi", browser="edge", client=client)
    assert msg == 'Playing "Luis Fonsi - Despacito" on YouTube in Microsoft Edge.'
    assert launched == [[r"C:\Edge\msedge.exe", "https://www.youtube.com/watch?v=kJQP7kiw5Fk"]]

    # Offline / blocked HTML falls back to opening the search results page instead of failing.
    launched.clear()
    offline = httpx2.Client(transport=httpx2.MockTransport(lambda _r: (_ for _ in ()).throw(httpx2.ConnectError("down"))))
    msg2 = desktop.play_youtube("Never Gonna Give You Up", browser="edge", client=offline)
    assert "Opened YouTube search" in msg2
    assert launched == [[r"C:\Edge\msedge.exe", "https://www.youtube.com/results?search_query=Never+Gonna+Give+You+Up"]]


def test_wikipedia_lookup_with_a_fake_server():
    seen = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/w/api.php":
            return httpx2.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "Ada Lovelace", "snippet": "English <b>mathematician</b>"},
                            {"title": "Lovelace (film)", "snippet": ""},
                        ]
                    }
                },
            )
        assert request.url.path == "/api/rest_v1/page/summary/Ada_Lovelace"
        return httpx2.Response(200, json={"extract": "Ada Lovelace was an English mathematician. " * 30})

    client = httpx2.Client(transport=httpx2.MockTransport(handler), headers={"User-Agent": web.USER_AGENT})
    result = web.wikipedia("ada lovelace", client=client)
    assert result.startswith('Wikipedia, "Ada Lovelace": Ada Lovelace was an English mathematician.')
    assert " ...\nOther matches: Lovelace (film)" in result
    assert len(result) < web.EXTRACT_LIMIT + 100
    assert seen[0].headers["user-agent"] == web.USER_AGENT


def test_wikipedia_without_results_and_offline():
    empty = httpx2.Client(transport=httpx2.MockTransport(lambda _r: httpx2.Response(200, json={"query": {"search": []}})))
    assert web.wikipedia("zzqx", client=empty) == 'Wikipedia has nothing on "zzqx".'

    def offline(_request):
        raise httpx2.ConnectError("no network")

    with pytest.raises(ToolError, match="could not be reached"):
        web.wikipedia("anything", client=httpx2.Client(transport=httpx2.MockTransport(offline)))


def test_system_tool_never_runs_unknown_actions(monkeypatch):
    calls = []
    monkeypatch.setattr(system, "_shutdown_exe", lambda *a: calls.append(a))
    box = Toolbox(["system"])
    assert asyncio.run(box.call("system", {"action": "reboot"})).startswith("Error: action must be one of")
    assert calls == []
