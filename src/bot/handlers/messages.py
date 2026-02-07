"""Message handlers for the Telegram bot."""

import logging

from aiogram import F, Router
from aiogram.types import Message

from src.llm.base import Message as LLMMessage
from src.llm.exceptions import LLMError
from src.llm.router import LLMRouter
from src.memory.conversation import ConversationManager
from src.memory.summarizer import ConversationSummarizer
from src.scoring.difficulty import DifficultyScorer

logger = logging.getLogger(__name__)

router = Router(name="messages")


@router.message(F.text)
async def handle_text_message(
    message: Message,
    llm_router: LLMRouter,
    conv_manager: ConversationManager,
    summarizer: ConversationSummarizer,
    scorer: DifficultyScorer,
) -> None:
    """Handle incoming text messages with full LLM routing."""
    user_text = message.text or ""
    tg_user = message.from_user
    if not tg_user:
        return

    # 1. Get or create user and conversation
    user = await conv_manager.get_or_create_user(
        telegram_id=tg_user.id,
        username=tg_user.username,
        first_name=tg_user.first_name,
    )
    conv = await conv_manager.get_or_create_conversation(user.id)

    # 2. Store user message (append-only)
    await conv_manager.add_message(conv.id, "user", user_text)

    # 3. Get conversation context
    context = await conv_manager.get_context(conv.id)

    # 4. Score difficulty
    score = scorer.score(user_text, context=context[:-1])  # Exclude current msg from context scoring
    logger.info(f"User {tg_user.id}: score={score.total:.2f} ({score})")

    # 5. Build system prompt with summary if available
    summary = await conv_manager.get_summary(conv.id)
    task_content = await conv_manager.get_task_file(user.id, "current_task.md")
    system_prompt = summarizer.build_system_context(summary, task_content)

    # 6. Send "typing" indicator
    await message.bot.send_chat_action(message.chat.id, "typing")

    # 7. Route to LLM and get response
    try:
        response, decision = await llm_router.chat_with_fallback(
            messages=context,
            system_prompt=system_prompt,
            difficulty_score=score,
        )

        logger.info(
            f"User {tg_user.id}: routed to {decision.provider.name} "
            f"({decision.reason}), tokens={response.total_tokens}"
        )

        # 8. Store assistant response (append-only, preserving provider info)
        await conv_manager.add_message(
            conv.id,
            "assistant",
            response.content,
            provider=response.provider,
            model=response.model,
            tokens_prompt=response.prompt_tokens,
            tokens_completion=response.completion_tokens,
        )

        # 9. Record usage stats
        await conv_manager.record_usage(
            user.id,
            response.provider,
            response.prompt_tokens,
            response.completion_tokens,
        )

        # 10. Reply to user
        try:
            await message.answer(response.content)
        except Exception:
            # Markdown parse failures - retry without parse mode
            await message.answer(response.content, parse_mode=None)

    except LLMError as e:
        logger.error(f"LLM error for user {tg_user.id}: {e}")

        # Store error in context (preserve failures for implicit learning)
        error_msg = f"Error: {e.message}"
        await conv_manager.add_message(
            conv.id, "assistant", error_msg, is_error=True
        )

        await message.answer(
            "Sorry, I couldn't process your message right now. "
            "Please try again in a moment."
        )

    except Exception as e:
        logger.exception(f"Unexpected error for user {tg_user.id}: {e}")
        await message.answer("An unexpected error occurred. Please try again.")

    # 11. Check if summarization is needed
    try:
        if await summarizer.should_summarize(conv.id):
            logger.info(f"Summarizing conversation {conv.id}")
            await summarizer.summarize_and_compress(conv.id)
    except Exception as e:
        logger.warning(f"Summarization failed for conv {conv.id}: {e}")


@router.message(F.document)
async def handle_document(message: Message) -> None:
    """Handle incoming documents."""
    doc = message.document
    if doc:
        await message.answer(
            f"Received document: {doc.file_name}\n"
            f"Size: {doc.file_size} bytes\n\n"
            "File processing coming soon."
        )


@router.message(F.photo)
async def handle_photo(message: Message) -> None:
    """Handle incoming photos."""
    await message.answer("Photo processing is not yet supported.")
