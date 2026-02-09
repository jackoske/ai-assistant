"""Conversation summarizer using Ollama.

Context Engineering: Compress old context while preserving key information.
"""

import logging
from datetime import date

from src.config import settings
from src.llm.base import Message
from src.llm.ollama import OllamaProvider

from .conversation import ConversationManager

logger = logging.getLogger(__name__)


class ConversationSummarizer:
    """Summarizes conversations using Ollama for context compression."""

    SUMMARIZE_PROMPT = """You are a conversation summarizer. Create a concise summary of the following conversation that:
1. Preserves key facts, decisions, and context
2. Notes any code topics or technical details discussed
3. Captures the user's main goals or requests
4. Is written in third person (e.g., "The user asked about...")

Keep the summary under 500 words. Focus on information that would be helpful for continuing the conversation.

Conversation:
{conversation}

Summary:"""

    def __init__(
        self,
        ollama: OllamaProvider | None = None,
        conversation_manager: ConversationManager | None = None,
    ):
        """Initialize summarizer.

        Args:
            ollama: Ollama provider for summarization.
            conversation_manager: Conversation manager.
        """
        self.ollama = ollama or OllamaProvider()
        self.conversation_manager = conversation_manager

    async def should_summarize(self, conversation_id: int) -> bool:
        """Check if conversation needs summarization.

        Args:
            conversation_id: Conversation ID.

        Returns:
            True if summarization is needed.
        """
        if not self.conversation_manager:
            return False

        count = await self.conversation_manager.get_message_count(conversation_id)
        return count > settings.summarize_after_messages

    async def summarize_conversation(
        self,
        messages: list[Message],
    ) -> str:
        """Generate summary of conversation messages.

        Args:
            messages: List of messages to summarize.

        Returns:
            Summary text.
        """
        # Format conversation for summarization
        conversation_text = self._format_conversation(messages)

        prompt = self.SUMMARIZE_PROMPT.format(conversation=conversation_text)

        try:
            response = await self.ollama.chat(
                messages=[Message(role="user", content=prompt)],
                max_tokens=1024,
                temperature=0.3,  # Lower temperature for more consistent summaries
            )
            return response.content.strip()

        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            # Return a simple fallback summary
            return self._create_fallback_summary(messages)

    async def summarize_and_compress(
        self,
        conversation_id: int,
        keep_recent: int = 5,
    ) -> str | None:
        """Summarize conversation and compress old messages.

        Args:
            conversation_id: Conversation ID.
            keep_recent: Number of recent messages to keep.

        Returns:
            Generated summary or None if failed.
        """
        if not self.conversation_manager:
            return None

        # Get all messages
        messages = await self.conversation_manager.get_context(
            conversation_id,
            limit=100,  # Get more for summarization
        )

        if len(messages) <= keep_recent:
            return None

        # Summarize older messages (all except recent)
        messages_to_summarize = messages[:-keep_recent]
        summary = await self.summarize_conversation(messages_to_summarize)

        # Store summary
        await self.conversation_manager.store_summary(conversation_id, summary)

        # Delete old messages
        await self.conversation_manager.delete_old_messages(
            conversation_id,
            keep_count=keep_recent,
        )

        logger.info(
            f"Summarized {len(messages_to_summarize)} messages for conversation {conversation_id}"
        )

        return summary

    def _format_conversation(self, messages: list[Message]) -> str:
        """Format messages into readable conversation text.

        Args:
            messages: List of messages.

        Returns:
            Formatted conversation string.
        """
        lines = []
        for msg in messages:
            role = msg.role.capitalize()
            content = msg.content[:2000]  # Truncate long messages
            lines.append(f"{role}: {content}")

        return "\n\n".join(lines)

    def _create_fallback_summary(self, messages: list[Message]) -> str:
        """Create a simple fallback summary when Ollama fails.

        Args:
            messages: List of messages.

        Returns:
            Basic summary string.
        """
        user_messages = [m for m in messages if m.role == "user"]
        if not user_messages:
            return "Previous conversation with no user messages."

        # Take first and last user messages
        first = user_messages[0].content[:200]
        last = user_messages[-1].content[:200] if len(user_messages) > 1 else ""

        summary = f"Conversation started with: {first}"
        if last:
            summary += f"\n\nMost recent topic: {last}"

        summary += f"\n\nTotal messages: {len(messages)}"

        return summary

    async def get_context_with_summary(
        self,
        conversation_id: int,
    ) -> tuple[str | None, list[Message]]:
        """Get conversation context with summary prepended.

        Args:
            conversation_id: Conversation ID.

        Returns:
            Tuple of (summary, recent_messages).
        """
        if not self.conversation_manager:
            return None, []

        summary = await self.conversation_manager.get_summary(conversation_id)
        messages = await self.conversation_manager.get_context(conversation_id)

        return summary, messages

    def build_system_context(
        self,
        summary: str | None,
        task_content: str | None = None,
        tool_descriptions: str | None = None,
        memories: str | None = None,
        preferences_text: str | None = None,
    ) -> str:
        """Build system context incorporating summary, task file, tools, and memories.

        Context Engineering: Stable prefix for KV-cache, no timestamps.

        Args:
            summary: Conversation summary.
            task_content: Current task file content.
            tool_descriptions: Available tool descriptions.
            memories: Formatted user memories/facts.
            preferences_text: Formatted user preferences.

        Returns:
            System context string.
        """
        parts = []

        today = date.today().strftime("%B %d, %Y")
        parts.append(
            f"You are a helpful AI assistant with access to tools. Today is {today}. "
            f"Your training data only goes up to December 2023, so you MUST use web_search for any events, news, or information after that date."
        )

        if tool_descriptions:
            parts.append(
                f"\nYou have these tools available. When a user asks to do something "
                f"a tool can handle, tell them the command to use:\n{tool_descriptions}"
            )

        if memories:
            parts.append(f"\n{memories}")

        if preferences_text:
            parts.append(f"\n{preferences_text}")

        if summary:
            parts.append(f"\nPrevious conversation summary:\n{summary}")

        if task_content:
            parts.append(f"\nCurrent task:\n{task_content}")

        return "\n".join(parts)
