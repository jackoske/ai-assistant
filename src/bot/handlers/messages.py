"""Message handlers for the Telegram bot."""

import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from aiogram import F, Router
from aiogram.types import Message, FSInputFile

from src.config import settings
from src.llm.base import Message as LLMMessage
from src.llm.exceptions import LLMError
from src.llm.router import LLMRouter
from src.memory.conversation import ConversationManager
from src.memory.summarizer import ConversationSummarizer
from src.scoring.difficulty import DifficultyScorer
from src.memory.correction_tracker import CorrectionTracker
from src.memory.extractor import FactExtractor
from src.memory.knowledge import KnowledgeBase
from src.memory.preferences import PreferenceManager
from src.tools.registry import ToolRegistry, tool_registry

logger = logging.getLogger(__name__)

router = Router(name="messages")

TYPING_INTERVAL = 4  # seconds — Telegram typing expires after ~5s


@asynccontextmanager
async def continuous_typing(chat_id: int, bot):
    """Send typing action every few seconds until the block exits."""
    stop = asyncio.Event()

    async def _loop():
        while not stop.is_set():
            try:
                await bot.send_chat_action(chat_id, "typing")
            except Exception:
                pass
            try:
                await asyncio.wait_for(stop.wait(), timeout=TYPING_INTERVAL)
                return  # stop was set
            except asyncio.TimeoutError:
                pass  # send again

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        stop.set()
        await task


@router.message(F.text)
async def handle_text_message(
    message: Message,
    llm_router: LLMRouter,
    conv_manager: ConversationManager,
    summarizer: ConversationSummarizer,
    scorer: DifficultyScorer,
    embed_fn=None,
) -> None:
    """Handle incoming text messages with full LLM routing."""
    user_text = message.text or ""
    tg_user = message.from_user
    if not tg_user:
        return

    # Set user ID in contextvars for project tool access during ReAct loops
    from src.tools.project import current_user_id

    token = current_user_id.set(tg_user.id)
    try:
        return await _handle_text_inner(
            message, llm_router, conv_manager, summarizer, scorer,
            embed_fn, user_text, tg_user,
        )
    finally:
        current_user_id.reset(token)


async def _handle_text_inner(
    message: Message,
    llm_router: LLMRouter,
    conv_manager: ConversationManager,
    summarizer: ConversationSummarizer,
    scorer: DifficultyScorer,
    embed_fn,
    user_text: str,
    tg_user,
) -> None:
    """Inner handler with user ID context already set."""
    # Check for tool triggers before LLM routing (only when ReAct is disabled)
    # When ReAct is enabled, the agent handles tool selection and chaining —
    # short-circuiting here prevents multi-step tasks from working properly.
    if not settings.react_enabled:
        detected = tool_registry.detect_tool(user_text)
        if detected:
            tool, arg = detected
            if arg:
                logger.info(f"User {tg_user.id}: tool trigger '{tool.name}' with arg: {arg!r}")
                async with continuous_typing(message.chat.id, message.bot):
                    try:
                        result = await tool.function(arg)
                    except Exception as e:
                        logger.exception(f"Tool {tool.name} error: {e}")
                        result = f"Error running {tool.name}: {e}"
                from src.bot.handlers.tool_commands import _send_chunked
                await _send_chunked(message, result)
                return

    # 1. Get or create user and conversation
    user = await conv_manager.get_or_create_user(
        telegram_id=tg_user.id,
        username=tg_user.username,
        first_name=tg_user.first_name,
    )
    conv = await conv_manager.get_or_create_conversation(user.id)

    # 2. Check for corrections before storing
    correction_tracker: CorrectionTracker | None = message.bot.get("correction_tracker") if hasattr(message.bot, "get") else None
    if correction_tracker:
        prev_context = await conv_manager.get_context(conv.id, limit=2)
        prev_user = None
        prev_assistant = None
        for msg in reversed(prev_context):
            if msg.role == "assistant" and prev_assistant is None:
                prev_assistant = msg.content
            elif msg.role == "user" and prev_user is None:
                prev_user = msg.content
        try:
            await correction_tracker.check_for_correction(
                user.id, user_text, prev_user, prev_assistant
            )
        except Exception as e:
            logger.debug(f"Correction check failed: {e}")

    # 3. Store user message (append-only)
    await conv_manager.add_message(conv.id, "user", user_text)

    # 4. Get conversation context
    context = await conv_manager.get_context(conv.id)

    # 5. Score difficulty
    score = scorer.score(user_text, context=context[:-1])  # Exclude current msg from context scoring
    logger.info(f"User {tg_user.id}: score={score.total:.2f} ({score})")

    # 6. Build system prompt with summary and relevant tools
    summary = await conv_manager.get_summary(conv.id)
    task_content = await conv_manager.get_task_file(user.id, "current_task.md")

    # Select only relevant tools via embedding similarity
    if embed_fn:
        relevant_tools = await tool_registry.select_tools(user_text, embed_fn)
    else:
        relevant_tools = tool_registry.list_tools()
    tool_desc = tool_registry.tool_descriptions(relevant_tools) if relevant_tools else None

    # Retrieve relevant memories
    memories_text = None
    knowledge_base: KnowledgeBase | None = message.bot.get("knowledge_base") if hasattr(message.bot, "get") else None
    if not knowledge_base:
        # Try from dispatcher data
        pass
    if embed_fn and knowledge_base:
        try:
            query_emb = await embed_fn(user_text)
            if query_emb:
                relevant_memories = await knowledge_base.retrieve(user.id, query_emb)
                memories_text = knowledge_base.format_memories(relevant_memories) or None
        except Exception as e:
            logger.debug(f"Memory retrieval failed: {e}")

    # Retrieve user preferences
    preferences_text = None
    pref_manager: PreferenceManager | None = message.bot.get("preference_manager") if hasattr(message.bot, "get") else None
    if pref_manager:
        try:
            prefs = await pref_manager.get_preferences(user.id)
            preferences_text = pref_manager.format_preferences(prefs) or None
        except Exception as e:
            logger.debug(f"Preference retrieval failed: {e}")

    system_prompt = summarizer.build_system_context(
        summary, task_content, tool_descriptions=tool_desc,
        memories=memories_text, preferences_text=preferences_text,
    )

    # 6-10. Route to LLM (via ReAct agent or direct)
    async with continuous_typing(message.chat.id, message.bot):
        try:
            if settings.react_enabled:
                from src.agent.react import ReactAgent

                agent = ReactAgent(llm_router, tool_registry)
                agent_result = await agent.run(
                    messages=context,
                    system_prompt=system_prompt,
                    difficulty_score=score,
                )
                response_content = agent_result.answer
                llm_resp = agent_result.llm_response
                provider = llm_resp.provider if llm_resp else "agent"
                model = llm_resp.model if llm_resp else "react"
                prompt_tokens = llm_resp.prompt_tokens if llm_resp else 0
                completion_tokens = llm_resp.completion_tokens if llm_resp else 0

                logger.info(
                    f"User {tg_user.id}: ReAct agent finished in "
                    f"{agent_result.iterations} iterations, "
                    f"{len(agent_result.tool_calls)} tool calls"
                )
            else:
                response, decision = await llm_router.chat_with_fallback(
                    messages=context,
                    system_prompt=system_prompt,
                    difficulty_score=score,
                )
                response_content = response.content
                provider = response.provider
                model = response.model
                prompt_tokens = response.prompt_tokens
                completion_tokens = response.completion_tokens

                logger.info(
                    f"User {tg_user.id}: routed to {decision.provider.name} "
                    f"({decision.reason}), tokens={response.total_tokens}"
                )

            await conv_manager.add_message(
                conv.id,
                "assistant",
                response_content,
                provider=provider,
                model=model,
                tokens_prompt=prompt_tokens,
                tokens_completion=completion_tokens,
            )

            await conv_manager.record_usage(
                user.id,
                provider,
                prompt_tokens,
                completion_tokens,
            )

        except LLMError as e:
            logger.error(f"LLM error for user {tg_user.id}: {e}")
            error_msg = f"Error: {e.message}"
            await conv_manager.add_message(
                conv.id, "assistant", error_msg, is_error=True
            )
            await message.answer(
                "Sorry, I couldn't process your message right now. "
                "Please try again in a moment."
            )
            return

        except Exception as e:
            logger.exception(f"Unexpected error for user {tg_user.id}: {e}")
            await message.answer("An unexpected error occurred. Please try again.")
            return

    # Reply outside typing block so indicator stops before message arrives
    from src.bot.handlers.tool_commands import _send_chunked
    await _send_chunked(message, response_content)

    # 11. Extract facts for long-term memory (fire-and-forget)
    fact_extractor: FactExtractor | None = message.bot.get("fact_extractor") if hasattr(message.bot, "get") else None
    if not fact_extractor:
        pass  # will be None
    if fact_extractor:
        fact_extractor.fire_and_forget(user.id, user_text, response_content)

    # 12. Check if summarization is needed
    try:
        if await summarizer.should_summarize(conv.id):
            logger.info(f"Summarizing conversation {conv.id}")
            await summarizer.summarize_and_compress(conv.id)
    except Exception as e:
        logger.warning(f"Summarization failed for conv {conv.id}: {e}")


@router.message(F.voice)
async def handle_voice(
    message: Message,
    llm_router: LLMRouter,
    conv_manager: ConversationManager,
    summarizer: ConversationSummarizer,
    scorer: DifficultyScorer,
) -> None:
    """Handle voice messages — transcribe via STT, then process as text."""
    stt_tool = tool_registry.get("stt")
    if not stt_tool or not settings.gemini_api_key:
        await message.answer("Voice transcription is not available (GEMINI_API_KEY not set).")
        return

    tg_user = message.from_user
    if not tg_user or not message.voice:
        return

    # Download the voice file
    try:
        file = await message.bot.get_file(message.voice.file_id)
        user_dir = settings.workspace_base / "inbox" / str(tg_user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        voice_path = user_dir / f"voice_{message.message_id}.ogg"
        await message.bot.download_file(file.file_path, str(voice_path))
    except Exception as e:
        logger.error(f"Failed to download voice: {e}")
        await message.answer("Failed to download voice message.")
        return

    # Transcribe
    try:
        transcription = await stt_tool.function(str(voice_path))
    except Exception as e:
        logger.error(f"STT error: {e}")
        await message.answer("Failed to transcribe voice message.")
        return
    finally:
        # Clean up the voice file
        voice_path.unlink(missing_ok=True)

    if not transcription or transcription.startswith("Error"):
        await message.answer(transcription or "Could not transcribe audio.")
        return

    await message.answer(f"Heard: {transcription}\n\nProcessing...", parse_mode=None)

    # Now process the transcribed text through the normal LLM pipeline
    # Re-use the text handler logic by creating a synthetic text flow
    user = await conv_manager.get_or_create_user(
        telegram_id=tg_user.id,
        username=tg_user.username,
        first_name=tg_user.first_name,
    )
    conv = await conv_manager.get_or_create_conversation(user.id)
    await conv_manager.add_message(conv.id, "user", transcription)
    context = await conv_manager.get_context(conv.id)
    score = scorer.score(transcription, context=context[:-1])

    summary = await conv_manager.get_summary(conv.id)
    task_content = await conv_manager.get_task_file(user.id, "current_task.md")
    system_prompt = summarizer.build_system_context(summary, task_content)

    async with continuous_typing(message.chat.id, message.bot):
        try:
            response, decision = await llm_router.chat_with_fallback(
                messages=context,
                system_prompt=system_prompt,
                difficulty_score=score,
            )
            await conv_manager.add_message(
                conv.id, "assistant", response.content,
                provider=response.provider, model=response.model,
                tokens_prompt=response.prompt_tokens,
                tokens_completion=response.completion_tokens,
            )
            await conv_manager.record_usage(
                user.id, response.provider,
                response.prompt_tokens, response.completion_tokens,
            )
        except LLMError as e:
            await conv_manager.add_message(conv.id, "assistant", f"Error: {e.message}", is_error=True)
            await message.answer("Sorry, I couldn't process your message right now.")
            return
        except Exception as e:
            logger.exception(f"Unexpected error for voice message: {e}")
            await message.answer("An unexpected error occurred.")
            return

    try:
        await message.answer(response.content)
    except Exception:
        await message.answer(response.content, parse_mode=None)


@router.message(F.document)
async def handle_document(
    message: Message,
    llm_router: LLMRouter | None = None,
    conv_manager: ConversationManager | None = None,
    summarizer: ConversationSummarizer | None = None,
    scorer: DifficultyScorer | None = None,
) -> None:
    """Handle incoming documents — download, process, feed into LLM pipeline."""
    doc = message.document
    tg_user = message.from_user
    if not doc or not tg_user:
        return

    # Download file
    try:
        file = await message.bot.get_file(doc.file_id)
        user_dir = settings.workspace_base / "inbox" / str(tg_user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        file_path = user_dir / (doc.file_name or f"file_{doc.file_unique_id}")
        await message.bot.download_file(file.file_path, str(file_path))
    except Exception as e:
        logger.error(f"Failed to download document: {e}")
        await message.answer("Failed to download the file.")
        return

    # Process file
    from src.tools.file_processor import process_file

    async with continuous_typing(message.chat.id, message.bot):
        try:
            content = await process_file(str(file_path))
        except Exception as e:
            logger.error(f"File processing error: {e}")
            await message.answer(f"Error processing file: {e}")
            return

    caption = message.caption or "Please analyze this file."

    # If we have the full LLM pipeline, feed through it
    if llm_router and conv_manager and summarizer and scorer:
        user = await conv_manager.get_or_create_user(
            telegram_id=tg_user.id,
            username=tg_user.username,
            first_name=tg_user.first_name,
        )
        conv = await conv_manager.get_or_create_conversation(user.id)

        user_msg = f"{caption}\n\n[File: {doc.file_name}]\n{content}"
        await conv_manager.add_message(conv.id, "user", user_msg)
        context = await conv_manager.get_context(conv.id)
        score = scorer.score(user_msg, context=context[:-1])

        summary = await conv_manager.get_summary(conv.id)
        system_prompt = summarizer.build_system_context(summary)

        async with continuous_typing(message.chat.id, message.bot):
            try:
                if settings.react_enabled:
                    from src.agent.react import ReactAgent

                    agent = ReactAgent(llm_router, tool_registry)
                    agent_result = await agent.run(
                        messages=context,
                        system_prompt=system_prompt,
                        difficulty_score=score,
                    )
                    response_content = agent_result.answer
                else:
                    response, _ = await llm_router.chat_with_fallback(
                        messages=context,
                        system_prompt=system_prompt,
                        difficulty_score=score,
                    )
                    response_content = response.content

                await conv_manager.add_message(conv.id, "assistant", response_content)
            except Exception as e:
                logger.exception(f"LLM error processing document: {e}")
                await message.answer("Error analyzing the file. Please try again.")
                return

        try:
            await message.answer(response_content)
        except Exception:
            await message.answer(response_content, parse_mode=None)
    else:
        # Fallback: just send the processed content
        from src.bot.handlers.tool_commands import _send_chunked
        await _send_chunked(message, f"*{doc.file_name}*\n\n{content}")


@router.message(F.photo)
async def handle_photo(
    message: Message,
    llm_router: LLMRouter | None = None,
    conv_manager: ConversationManager | None = None,
    summarizer: ConversationSummarizer | None = None,
    scorer: DifficultyScorer | None = None,
) -> None:
    """Handle incoming photos — analyze via Gemini Vision, feed into LLM pipeline."""
    tg_user = message.from_user
    if not tg_user or not message.photo:
        return

    # Download largest photo
    photo = message.photo[-1]  # Last is largest
    try:
        file = await message.bot.get_file(photo.file_id)
        user_dir = settings.workspace_base / "inbox" / str(tg_user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        photo_path = user_dir / f"photo_{message.message_id}.jpg"
        await message.bot.download_file(file.file_path, str(photo_path))
    except Exception as e:
        logger.error(f"Failed to download photo: {e}")
        await message.answer("Failed to download the photo.")
        return

    # Analyze via Gemini Vision (reuse file_processor)
    from src.tools.file_processor import _process_image

    async with continuous_typing(message.chat.id, message.bot):
        try:
            analysis = await _process_image(photo_path)
        except Exception as e:
            logger.error(f"Photo analysis error: {e}")
            await message.answer(f"Error analyzing photo: {e}")
            return

    caption = message.caption or "What do you see in this image?"

    # Feed through LLM pipeline if available
    if llm_router and conv_manager and summarizer and scorer:
        user = await conv_manager.get_or_create_user(
            telegram_id=tg_user.id,
            username=tg_user.username,
            first_name=tg_user.first_name,
        )
        conv = await conv_manager.get_or_create_conversation(user.id)

        user_msg = f"{caption}\n\n[Image analysis]\n{analysis}"
        await conv_manager.add_message(conv.id, "user", user_msg)
        context = await conv_manager.get_context(conv.id)
        score = scorer.score(user_msg, context=context[:-1])

        summary = await conv_manager.get_summary(conv.id)
        system_prompt = summarizer.build_system_context(summary)

        async with continuous_typing(message.chat.id, message.bot):
            try:
                if settings.react_enabled:
                    from src.agent.react import ReactAgent

                    agent = ReactAgent(llm_router, tool_registry)
                    agent_result = await agent.run(
                        messages=context,
                        system_prompt=system_prompt,
                        difficulty_score=score,
                    )
                    response_content = agent_result.answer
                else:
                    response, _ = await llm_router.chat_with_fallback(
                        messages=context,
                        system_prompt=system_prompt,
                        difficulty_score=score,
                    )
                    response_content = response.content

                await conv_manager.add_message(conv.id, "assistant", response_content)
            except Exception as e:
                logger.exception(f"LLM error for photo: {e}")
                await message.answer("Error analyzing the photo.")
                return

        try:
            await message.answer(response_content)
        except Exception:
            await message.answer(response_content, parse_mode=None)
    else:
        from src.bot.handlers.tool_commands import _send_chunked
        await _send_chunked(message, analysis)
