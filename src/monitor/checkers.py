"""Monitor checkers: URL change, RSS new items, journalctl patterns."""

import asyncio
import hashlib
import logging
import re

import httpx

logger = logging.getLogger(__name__)


async def check_url_change(config: dict, last_hash: str) -> tuple[str, str | None]:
    """Check if a URL's content has changed.

    Args:
        config: {"url": "..."}
        last_hash: Previous content hash.

    Returns:
        (new_hash, notification_text or None if unchanged)
    """
    url = config.get("url", "")
    if not url:
        return last_hash, None

    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url)
        content_hash = hashlib.sha256(resp.content).hexdigest()[:16]
    except Exception as e:
        logger.warning(f"URL check failed for {url}: {e}")
        return last_hash, None

    if last_hash and content_hash != last_hash:
        return content_hash, f"URL changed: {url}"

    return content_hash, None


async def check_rss_feed(config: dict, last_hash: str) -> tuple[str, str | None]:
    """Check for new items in an RSS feed.

    Args:
        config: {"feed_url": "...", "keywords": [...]}
        last_hash: Hash of last seen item titles.

    Returns:
        (new_hash, notification_text or None)
    """
    feed_url = config.get("feed_url", "")
    keywords = config.get("keywords", [])
    if not feed_url:
        return last_hash, None

    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(feed_url)
        content = resp.text
    except Exception as e:
        logger.warning(f"RSS check failed for {feed_url}: {e}")
        return last_hash, None

    # Simple XML title extraction (avoid heavy XML parsing dependency)
    titles = re.findall(r"<title[^>]*>([^<]+)</title>", content)
    if not titles:
        return last_hash, None

    # Hash current titles
    titles_str = "|".join(titles[:20])
    current_hash = hashlib.sha256(titles_str.encode()).hexdigest()[:16]

    if last_hash and current_hash != last_hash:
        # Find new items (titles not in old hash — simplified)
        new_items = titles[:5]  # Report first 5

        # Filter by keywords if specified
        if keywords:
            new_items = [
                t for t in new_items
                if any(kw.lower() in t.lower() for kw in keywords)
            ]

        if new_items:
            items_text = "\n".join(f"- {t}" for t in new_items[:3])
            return current_hash, f"New RSS items from {feed_url}:\n{items_text}"

    return current_hash, None


async def check_journal(config: dict, last_hash: str) -> tuple[str, str | None]:
    """Check journalctl for matching patterns.

    Args:
        config: {"unit": "...", "pattern": "...", "lines": 50}
        last_hash: Hash of last seen output.

    Returns:
        (new_hash, notification_text or None)
    """
    unit = config.get("unit", "")
    pattern = config.get("pattern", "error")
    lines = config.get("lines", 50)

    cmd = ["journalctl", "--no-pager", "-n", str(lines)]
    if unit:
        cmd.extend(["-u", unit])

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
        output = stdout.decode(errors="replace")
    except Exception as e:
        logger.warning(f"Journal check failed: {e}")
        return last_hash, None

    # Filter by pattern
    matching = [
        line for line in output.split("\n")
        if re.search(pattern, line, re.IGNORECASE)
    ]

    if not matching:
        return last_hash, None

    current_hash = hashlib.sha256("\n".join(matching).encode()).hexdigest()[:16]

    if last_hash and current_hash != last_hash:
        preview = "\n".join(matching[:5])
        return current_hash, f"Journal alert ({unit or 'system'}, pattern: {pattern}):\n{preview}"

    return current_hash, None
