"""Message handlers for the Telegram bot."""

from aiogram import F, Router
from aiogram.types import Message

router = Router(name="messages")


@router.message(F.text)
async def handle_text_message(message: Message) -> None:
    """Handle incoming text messages.

    This is a basic echo handler for connectivity testing.
    Will be replaced with LLM routing in later phases.
    """
    user_text = message.text or ""
    user_id = message.from_user.id if message.from_user else 0

    # Echo for now - will be replaced with LLM routing
    await message.answer(
        f"Received from user {user_id}: {user_text[:100]}...\n\n"
        "(LLM routing will be implemented in Phase 3)"
    )


@router.message(F.document)
async def handle_document(message: Message) -> None:
    """Handle incoming documents."""
    doc = message.document
    if doc:
        await message.answer(
            f"Received document: {doc.file_name}\n"
            f"Size: {doc.file_size} bytes\n\n"
            "(File handling will be implemented in Phase 6)"
        )


@router.message(F.photo)
async def handle_photo(message: Message) -> None:
    """Handle incoming photos."""
    await message.answer(
        "Received photo.\n\n"
        "(Image handling will be implemented in Phase 6)"
    )
