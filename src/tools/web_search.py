"""Async web search via DuckDuckGo HTML + Lite endpoints."""

import logging
from typing import List, Tuple
from urllib.parse import quote, parse_qs, unquote, urlparse

import httpx
from httpx import RequestError
from parsel import Selector

from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

MAX_LINKS = 12
MAX_SNIPPET_LEN = 160

CLIENT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
CLIENT_TIMEOUT = 8.0


async def web_search(query: str) -> str:
    """Search the web via DuckDuckGo and return formatted results."""
    query = (query or "").strip()
    if not query:
        return "Please provide a search query."

    logger.info(f"Web search: {query!r}")

    # Run HTML and Lite endpoints in parallel, use first with results
    async with httpx.AsyncClient(
        headers=CLIENT_HEADERS,
        follow_redirects=True,
        http2=True,
        timeout=CLIENT_TIMEOUT,
    ) as client:
        html_task = _search_html(client, query)
        lite_task = _search_lite(client, query)

        import asyncio
        results = await asyncio.gather(html_task, lite_task, return_exceptions=True)

    for result in results:
        if isinstance(result, list) and result:
            relevant = [p for p in result if _is_relevant(p[0], p[1], query)]
            return _format_results(relevant or result[:5])

    return "No results found."


async def _search_html(client: httpx.AsyncClient, query: str) -> List[Tuple[str, str]]:
    url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
    try:
        resp = await client.get(url)
    except RequestError as e:
        logger.warning(f"DuckDuckGo HTML error: {e}")
        return []

    if resp.status_code != 200:
        return []

    sel = Selector(resp.text)
    _remove_kl_dropdown(sel)
    return _extract_pairs(sel)


async def _search_lite(client: httpx.AsyncClient, query: str) -> List[Tuple[str, str]]:
    url = f"https://lite.duckduckgo.com/lite/?q={quote(query)}"
    try:
        resp = await client.get(url)
    except RequestError as e:
        logger.warning(f"DuckDuckGo Lite error: {e}")
        return []

    if resp.status_code != 200:
        return []

    sel = Selector(resp.text)
    return _extract_pairs(sel)


def _remove_kl_dropdown(sel: Selector) -> None:
    for node in sel.xpath('//select[@name="kl"]'):
        parent = node.root.getparent()
        if parent is not None:
            parent.remove(node.root)


def _extract_pairs(sel: Selector) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    seen_links: set[str] = set()

    for node in sel.css(".result"):
        snippet = (
            node.css(".result__snippet, .result-snippet")
            .xpath("string()")
            .get(default="")
            .strip()
        )
        link = ""
        link_node = node.css(".result__a, .result-link")
        if link_node:
            href = link_node.attrib.get("href", "").strip()
            link = _clean_link(href)

        # Deduplicate by link
        if link and link in seen_links:
            continue
        if link:
            seen_links.add(link)

        if snippet or link:
            pairs.append((snippet[:MAX_SNIPPET_LEN], link))

        if len(pairs) >= MAX_LINKS:
            break

    return pairs


def _clean_link(link: str) -> str:
    """Extract the real destination URL from a DuckDuckGo redirect link."""
    s = link.strip()
    if not s:
        return ""

    # DuckDuckGo wraps results in redirect links like:
    #   //duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=...
    # Extract the actual URL from the 'uddg' parameter.
    if "duckduckgo.com/l/" in s or "uddg=" in s:
        try:
            parsed = urlparse(s if "://" in s else "https:" + s)
            params = parse_qs(parsed.query)
            uddg = params.get("uddg", [None])[0]
            if uddg:
                s = unquote(uddg)
            else:
                return ""
        except Exception:
            return ""

    # Skip DuckDuckGo internal pages
    if "duckduckgo.com" in s:
        return ""

    # Ensure https:// prefix
    if s.startswith("//"):
        s = "https:" + s
    elif not s.startswith(("http://", "https://")):
        s = "https://" + s

    # Strip tracking params and fragments
    if "?" in s:
        s = s.split("?", 1)[0]
    if "#" in s:
        s = s.split("#", 1)[0]

    # Skip assets
    if s.lower().endswith((".js", ".css", ".png", ".jpg", ".ico")):
        return ""

    return s


def _is_relevant(snippet: str, link: str, query: str) -> bool:
    keywords = query.lower().split()
    text = (snippet + " " + link).lower()
    return any(kw in text for kw in keywords)


def _format_results(pairs: List[Tuple[str, str]]) -> str:
    parts: List[str] = []
    for snippet, link in pairs:
        if snippet:
            parts.append(snippet.strip())
        if link:
            parts.append(f"- {link}")
        if snippet or link:
            parts.append("")
    return "\n".join(parts).strip() or "No results found."


def register():
    """Register the web search tool."""
    tool_registry.register(Tool(
        name="web_search",
        description="Search the web for current events, news, real-time information, and recent updates",
        function=web_search,
        triggers=["search", "web search", "look up", "find online", "current", "recent", "news"],
        command="web",
    ))
