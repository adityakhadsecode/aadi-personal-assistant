"""Web lookups.

Without a search API key there is no general web search to read results from:
Groq's built-in browser search overflows the free tier's 8K tokens per minute,
and DuckDuckGo answers scripts with a bot check. So facts come from
Wikipedia's API (free, made for programs), and anything else (news, weather,
prices) opens a search in the browser for the user to read.
"""

from __future__ import annotations

import html
import os
import re
import urllib.parse
from typing import Any

import httpx2

from . import Tool, ToolError

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
BROWSER_SEARCH = "https://www.google.com/search?q="
# Wikipedia asks programs to name themselves; no personal details.
USER_AGENT = "AadiVoiceAssistant/0.5 (local voice assistant)"
EXTRACT_LIMIT = 700


def _plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def wikipedia(query: str, *, client: httpx2.Client | None = None) -> str:
    own = client is None
    client = client or httpx2.Client(timeout=8, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        found = client.get(
            WIKI_API,
            params={"action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json", "srprop": "snippet"},
        )
        found.raise_for_status()
        hits = found.json().get("query", {}).get("search", [])
        if not hits:
            return f'Wikipedia has nothing on "{query}".'
        title = hits[0]["title"]
        summary = client.get(WIKI_SUMMARY + urllib.parse.quote(title.replace(" ", "_"), safe=""))
        extract = ""
        if summary.status_code == 200:
            extract = (summary.json().get("extract") or "").strip()
        if not extract:
            extract = _plain(hits[0].get("snippet", ""))
        if len(extract) > EXTRACT_LIMIT:
            extract = extract[:EXTRACT_LIMIT].rsplit(" ", 1)[0] + " ..."
        others = "; ".join(h["title"] for h in hits[1:])
        return f'Wikipedia, "{title}": {extract}' + (f"\nOther matches: {others}" if others else "")
    except httpx2.HTTPError as exc:
        raise ToolError(f"Wikipedia could not be reached ({type(exc).__name__})") from exc
    finally:
        if own:
            client.close()


def web_search(args: dict[str, Any]) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolError("say what to look up")
    if args.get("show"):
        os.startfile(BROWSER_SEARCH + urllib.parse.quote_plus(query))  # noqa: S606
        return f'Opened a web search for "{query}" in the browser (you cannot read its results).'
    return wikipedia(query)


WEB_SEARCH = Tool(
    "web_search",
    "Look things up. Returns a short Wikipedia extract about people, places, things, events and "
    "concepts. For news, weather, prices or anything recent set show=true: that opens a web search "
    "in the user's browser instead (you can't read it).",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}, "show": {"type": "boolean"}},
        "required": ["query"],
    },
    web_search,
    timeout_s=12,
)
