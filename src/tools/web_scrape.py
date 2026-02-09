"""Async web scraper — fetches a URL and extracts clean structured content."""

import logging
import re
from typing import List, Tuple
from urllib.parse import urljoin

import httpx
from httpx import RequestError
from parsel import Selector

from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 4000
MAX_SECTIONS = 40
MAX_SNIPPET_LEN = 250

CLIENT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
CLIENT_TIMEOUT = 10.0

REMOVE_TAGS = ("script", "style", "nav", "footer", "aside", "noscript", "svg", "iframe")
HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

# Collapse all runs of whitespace (including newlines) into single spaces
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(raw: str) -> str:
    """Collapse whitespace and strip a raw text node."""
    return _WHITESPACE_RE.sub(" ", raw).strip()


_URL_RE = re.compile(
    r'https?://[^\s<>"\']+|'
    r'(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+'
    r'(?:com|org|net|io|dev|ai|co|me|info|edu|gov|uk|de|fr|ru|jp|xyz|app|page|site|news|wiki)'
    r'(?:/[^\s<>"\']*)?'
)


def _extract_url(text: str) -> str:
    """Extract the first URL from text using regex."""
    match = _URL_RE.search(text)
    if match:
        url = match.group(0)
        url = url.rstrip('.,;:!?)\'\"')
        return url
    # Fallback: first token with a dot
    for token in text.split():
        if "." in token and not token.startswith(("-", "(")):
            return token
    return text


async def web_scrape(url: str) -> str:
    """Scrape a URL and return clean structured content with inline links."""
    url = (url or "").strip()
    if not url:
        return "Please provide a URL to scrape."

    # Extract just the URL if extra text was included (e.g. "reddit.com and summarize")
    url = _extract_url(url)

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    logger.info(f"Scraping: {url}")

    async with httpx.AsyncClient(
        headers=CLIENT_HEADERS,
        follow_redirects=True,
        http2=True,
        timeout=CLIENT_TIMEOUT,
    ) as client:
        try:
            resp = await client.get(url)
        except RequestError as e:
            return f"Error fetching {url}: {e}"

    if resp.status_code != 200:
        return f"Error: status {resp.status_code} for {url}"

    base_url = str(resp.url)
    sel = Selector(text=resp.text)

    # Metadata
    title = sel.xpath("//title/text()").get(default="").strip()
    meta_desc = sel.xpath('//meta[@name="description"]/@content').get(default="").strip()

    # Remove noise
    for tag in REMOVE_TAGS:
        for node in sel.xpath(f"//{tag}"):
            parent = node.root.getparent()
            if parent is not None:
                parent.remove(node.root)

    # Try semantic containers first, fall back to all body content
    sections = _extract_from_containers(sel, base_url)
    if not sections:
        sections = _extract_flat(sel, base_url)

    # Build output
    parts: List[str] = []
    parts.append(f"Source: {base_url}")
    if title:
        parts.append(title)
    if meta_desc:
        parts.append(meta_desc)
    if sections:
        parts.append(_format_sections(sections))

    return "\n\n".join(parts) or "No content extracted."


def _extract_from_containers(sel: Selector, base_url: str) -> List[Tuple[str, List[str]]]:
    """Try to extract from <article>, <main>, <section> containers first.

    These give cleaner output because each container groups related content.
    """
    sections: List[Tuple[str, List[str]]] = []
    total = 0
    seen_text: set[str] = set()
    seen_links: set[str] = set()

    # First pass: look for high-quality containers
    containers = sel.css("article, main, section, [role='main']")
    if not containers:
        return []

    for container in containers:
        # Extract headings and paragraphs within each container
        for node in container.css("h1, h2, h3, h4, h5, h6, p, li, blockquote, pre, td"):
            entry = _process_node(node, base_url, seen_text, seen_links)
            if entry:
                sections.append(entry)
                total += len(entry[0])
                if total >= MAX_TEXT_CHARS or len(sections) >= MAX_SECTIONS:
                    return sections

    return sections


def _extract_flat(sel: Selector, base_url: str) -> List[Tuple[str, List[str]]]:
    """Flat extraction from all semantic elements in the body."""
    sections: List[Tuple[str, List[str]]] = []
    total = 0
    seen_text: set[str] = set()
    seen_links: set[str] = set()

    for node in sel.css("h1, h2, h3, h4, h5, h6, p, li, blockquote, pre"):
        entry = _process_node(node, base_url, seen_text, seen_links)
        if entry:
            sections.append(entry)
            total += len(entry[0])
            if total >= MAX_TEXT_CHARS or len(sections) >= MAX_SECTIONS:
                break

    return sections


def _process_node(
    node: Selector,
    base_url: str,
    seen_text: set[str],
    seen_links: set[str],
) -> Tuple[str, List[str]] | None:
    """Extract clean text + links from a single DOM node.

    Returns (text, [links]) or None if the node is junk.
    """
    tag_name = node.root.tag if hasattr(node.root, "tag") else ""
    raw = node.xpath("string()").get(default="")
    txt = _clean_text(raw)

    if not txt or len(txt) < 15:
        return None

    # Deduplicate on normalized text (ignore minor differences)
    dedup_key = txt[:80].lower()
    if dedup_key in seen_text:
        return None
    seen_text.add(dedup_key)

    # Truncate long blocks
    if len(txt) > MAX_SNIPPET_LEN:
        txt = txt[:MAX_SNIPPET_LEN].rsplit(" ", 1)[0] + "..."

    # Format headings
    if tag_name in HEADING_TAGS:
        txt = f"[{txt}]"

    # Collect links inside this node
    links: List[str] = []
    for a_node in node.css("a[href]"):
        href = a_node.attrib.get("href", "").strip()
        link_text = _clean_text(a_node.xpath("string()").get(default=""))
        full_url = _resolve_link(href, base_url)
        if full_url and full_url not in seen_links:
            seen_links.add(full_url)
            if link_text and len(link_text) > 3 and link_text.lower() not in txt.lower():
                links.append(f"{link_text} -> {full_url}")
            else:
                links.append(full_url)

    return (txt, links)


def _format_sections(sections: List[Tuple[str, List[str]]]) -> str:
    """Format sections: text on one line, links indented below."""
    parts: List[str] = []
    for text, links in sections:
        parts.append(text)
        for link in links[:3]:
            parts.append(f"  {link}")
    return "\n".join(parts)


def _resolve_link(href: str, base_url: str) -> str:
    """Resolve href to absolute URL, filtering junk."""
    href = href.strip()
    if not href or href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
        return ""

    full = urljoin(base_url, href)

    # Strip tracking params and fragments
    if "?" in full:
        full = full.split("?", 1)[0]
    if "#" in full:
        full = full.split("#", 1)[0]

    # Skip assets
    lower = full.lower()
    if lower.endswith((".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".woff", ".woff2", ".mp4")):
        return ""

    # Skip very short paths (just the domain)
    if full.rstrip("/") == base_url.rstrip("/"):
        return ""

    return full


def register():
    """Register the web scrape tool."""
    tool_registry.register(Tool(
        name="web_scrape",
        description="Scrape ANY website URL (including Reddit, Wikipedia, news) and extract clean content. Use this to read page content.",
        function=web_scrape,
        triggers=["scrape", "fetch page", "get url", "read website", "read page"],
        command="scrape",
    ))
