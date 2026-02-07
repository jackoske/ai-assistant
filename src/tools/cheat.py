"""Async cheat.sh integration — fetch command help pages."""

import logging
import re

import httpx
from httpx import RequestError

from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

CHEAT_TIMEOUT = 5.0
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _clean_cheat_output(text: str) -> str:
    """Remove ANSI escape codes and normalize whitespace."""
    cleaned = ANSI_RE.sub("", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


async def fetch_cheat(command: str) -> str:
    """Fetch a cheat sheet from cheat.sh for the given command."""
    command = (command or "").strip()
    if not command:
        return "Please provide a command to look up."

    # Use only the primary binary name
    primary = command.split()[0]
    url = f"http://cheat.sh/{primary}"

    logger.info(f"Fetching cheat.sh: {primary}")

    async with httpx.AsyncClient(timeout=CHEAT_TIMEOUT) as client:
        try:
            resp = await client.get(
                url,
                headers={"User-Agent": "curl/8.0"},
            )
        except RequestError as e:
            return f"Error fetching cheat.sh for {primary}: {e}"

    if resp.status_code != 200 or not resp.text:
        return f"Error: cheat.sh returned status {resp.status_code} for {primary}"

    return _clean_cheat_output(resp.text)


def register():
    """Register the cheat.sh tool."""
    tool_registry.register(Tool(
        name="cheat",
        description="Fetch plain-text usage/help from cheat.sh",
        function=fetch_cheat,
        triggers=["cheat", "cheat.sh", "howto"],
        command="cheat",
    ))
