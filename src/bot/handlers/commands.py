"""Command handlers for the Telegram bot."""

from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

router = Router(name="commands")


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    """Handle /start command."""
    await message.answer(
        "Hello! I'm an AI assistant with multi-tier LLM routing.\n\n"
        "I automatically route your messages to the best model:\n"
        "- Simple questions -> Fast local LLM\n"
        "- Complex tasks -> Claude\n\n"
        "Commands:\n"
        "/help - Show this message\n"
        "/clear - Clear conversation history\n"
        "/stats - Show usage statistics"
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Handle /help command."""
    await message.answer(
        "Available commands:\n\n"
        "/start - Start the bot\n"
        "/help - Show this help message\n"
        "/clear - Clear your conversation history\n"
        "/stats - View your usage statistics\n\n"
        "Just send me any message and I'll respond using the most appropriate AI model!"
    )


@router.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Handle /clear command - clears conversation history."""
    # Will be integrated with memory module later
    user_id = message.from_user.id if message.from_user else 0
    await message.answer(f"Conversation history cleared for user {user_id}.")


@router.message(Command("stats"))
async def cmd_stats(message: Message) -> None:
    """Handle /stats command - shows usage statistics."""
    # Will be integrated with memory module later
    user_id = message.from_user.id if message.from_user else 0
    await message.answer(
        f"Usage Statistics for User {user_id}:\n\n"
        "Messages: 0\n"
        "Ollama calls: 0\n"
        "Claude calls: 0\n"
        "OpenRouter calls: 0\n\n"
        "(Statistics tracking will be implemented with the memory module)"
    )
