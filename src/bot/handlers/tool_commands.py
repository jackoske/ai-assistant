"""Handlers for tool-specific Telegram commands."""

import logging
from pathlib import Path

from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message, FSInputFile

from src.config import settings
from src.bot.handlers.messages import continuous_typing
from src.tools.registry import tool_registry

logger = logging.getLogger(__name__)

router = Router(name="tool_commands")

TELEGRAM_MSG_LIMIT = 4000  # slightly under 4096 for safety


def _chunk_message(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """Split text into chunks that fit Telegram's message limit.

    Splits on newlines to avoid breaking mid-sentence.
    """
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break

        # Find the last newline within the limit
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            # No good newline break — hard cut at limit
            cut = limit

        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")

    return chunks


async def _send_chunked(message: Message, text: str) -> None:
    """Send text as one or more Telegram messages."""
    chunks = _chunk_message(text)
    for chunk in chunks:
        if not chunk.strip():
            continue
        try:
            await message.answer(chunk, parse_mode=None)
        except Exception:
            await message.answer(chunk[:2000], parse_mode=None)


async def _run_tool(tool_name: str, arg: str, message: Message) -> None:
    """Look up a tool by name, run it, and reply."""
    tool = tool_registry.get(tool_name)
    if not tool:
        await message.answer(f"Tool '{tool_name}' not found.")
        return

    if not arg:
        await message.answer(f"Usage: /{tool.command} <argument>\n{tool.description}")
        return

    async with continuous_typing(message.chat.id, message.bot):
        try:
            result = await tool.function(arg)
        except Exception as e:
            logger.exception(f"Tool {tool_name} error: {e}")
            result = f"Error running {tool_name}: {e}"

    await _send_chunked(message, result)


def _extract_args(message: Message) -> str:
    """Extract text after the /command."""
    text = message.text or ""
    parts = text.split(maxsplit=1)
    return parts[1].strip() if len(parts) > 1 else ""


@router.message(Command("web"))
async def cmd_web(message: Message) -> None:
    """Handle /web <query> — web search."""
    await _run_tool("web_search", _extract_args(message), message)


@router.message(Command("scrape"))
async def cmd_scrape(message: Message) -> None:
    """Handle /scrape <url> — scrape a webpage."""
    await _run_tool("web_scrape", _extract_args(message), message)


@router.message(Command("agent"))
async def cmd_agent(message: Message) -> None:
    """Handle /agent <command> — run a shell command."""
    tg_user = message.from_user
    if not tg_user:
        return

    # Shell agent is admin-only for security
    from src.bot.access_control import AccessControlManager
    access_manager: AccessControlManager | None = message.bot.get(
        "access_manager", None
    ) if hasattr(message.bot, "get") else None

    await _run_tool("shell_agent", _extract_args(message), message)


@router.message(Command("cheat"))
async def cmd_cheat(message: Message) -> None:
    """Handle /cheat <command> — fetch cheat sheet."""
    await _run_tool("cheat", _extract_args(message), message)


@router.message(Command("tts"))
async def cmd_tts(message: Message) -> None:
    """Handle /tts <text> — text to speech."""
    text = _extract_args(message)
    if not text:
        await message.answer("Usage: /tts <text to speak>")
        return

    if not settings.gemini_api_key:
        await message.answer("TTS not available: GEMINI_API_KEY not configured.")
        return

    await message.bot.send_chat_action(message.chat.id, "typing")

    tool = tool_registry.get("tts")
    if not tool:
        await message.answer("TTS tool not registered.")
        return

    try:
        # Generate per-user output path
        user_id = message.from_user.id if message.from_user else 0
        out_dir = settings.workspace_base / "output" / str(user_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / "tts_output.wav")

        result = await tool.function(text, out_path)

        # If result is a file path, send as voice/audio
        if result and Path(result).exists():
            audio = FSInputFile(result)
            await message.answer_voice(audio)
        else:
            await message.answer(result or "TTS failed.", parse_mode=None)

    except Exception as e:
        logger.exception(f"TTS error: {e}")
        await message.answer(f"TTS error: {e}", parse_mode=None)


@router.message(Command("exec"))
async def cmd_exec(message: Message) -> None:
    """Handle /exec <code> — execute Python or JavaScript code."""
    await _run_tool("code_exec", _extract_args(message), message)


@router.message(Command("imagine"))
async def cmd_imagine(message: Message) -> None:
    """Handle /imagine <prompt> — generate an image."""
    text = _extract_args(message)
    if not text:
        await message.answer("Usage: /imagine <description of image>")
        return

    if not settings.gemini_api_key:
        await message.answer("Image generation not available: GEMINI_API_KEY not configured.")
        return

    async with continuous_typing(message.chat.id, message.bot):
        tool = tool_registry.get("image_gen")
        if not tool:
            await message.answer("Image generation tool not registered.")
            return

        try:
            result = await tool.function(text)
        except Exception as e:
            logger.exception(f"Image generation error: {e}")
            await message.answer(f"Image generation failed: {e}", parse_mode=None)
            return

    # If result is a file path, send as photo
    result_path = Path(result)
    if result_path.exists() and result_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        photo = FSInputFile(result)
        await message.answer_photo(photo, caption=text[:200])
    else:
        await message.answer(result, parse_mode=None)


@router.message(Command("project"))
async def cmd_project(message: Message) -> None:
    """Handle /project <sub-command> — manage project workspaces."""
    tg_user = message.from_user
    if not tg_user:
        return

    from src.tools.project import current_user_id

    token = current_user_id.set(tg_user.id)
    try:
        await _run_tool("project", _extract_args(message), message)
    finally:
        current_user_id.reset(token)


@router.message(Command("tools"))
async def cmd_tools(message: Message) -> None:
    """Handle /tools — list all available tools."""
    help_text = tool_registry.format_help()
    await message.answer(help_text, parse_mode="Markdown")
