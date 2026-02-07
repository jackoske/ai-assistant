"""Conversation context management with append-only pattern.

Context Engineering Patterns (from Manus.im):
1. Append-only context: Never modify prior messages (KV-cache optimization)
2. Preserve failures: Keep error traces visible for implicit learning
3. Task file pattern: Push task summaries to recent attention
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.config import settings
from src.llm.base import Message

from .database import DatabaseManager

logger = logging.getLogger(__name__)


@dataclass
class User:
    """User model."""

    id: int
    telegram_id: int
    username: str | None
    first_name: str | None
    created_at: str
    last_active_at: str


@dataclass
class Conversation:
    """Conversation model."""

    id: int
    user_id: int
    created_at: str
    updated_at: str
    summary: str | None
    is_active: bool


@dataclass
class StoredMessage:
    """Stored message with metadata."""

    id: int
    conversation_id: int
    role: str
    content: str
    created_at: str
    is_error: bool
    provider: str | None
    model: str | None


class ConversationManager:
    """Manages conversation context with append-only pattern.

    Key principles:
    - Never modify prior messages (cache optimization)
    - Include errors in context (implicit belief updating)
    - Support task file pattern for attention focus
    """

    def __init__(self, db: DatabaseManager):
        """Initialize conversation manager.

        Args:
            db: Database manager instance.
        """
        self.db = db

    async def get_or_create_user(
        self,
        telegram_id: int,
        username: str | None = None,
        first_name: str | None = None,
    ) -> User:
        """Get existing user or create new one.

        Args:
            telegram_id: Telegram user ID.
            username: Optional username.
            first_name: Optional first name.

        Returns:
            User object.
        """
        # Try to get existing user
        row = await self.db.fetch_one(
            "SELECT * FROM users WHERE telegram_id = ?",
            (telegram_id,),
        )

        if row:
            # Update last_active_at
            await self.db.execute(
                "UPDATE users SET last_active_at = datetime('now') WHERE id = ?",
                (row["id"],),
            )
            await self.db.commit()

            return User(
                id=row["id"],
                telegram_id=row["telegram_id"],
                username=row["username"],
                first_name=row["first_name"],
                created_at=row["created_at"],
                last_active_at=datetime.now().isoformat(),
            )

        # Create new user
        cursor = await self.db.execute(
            """
            INSERT INTO users (telegram_id, username, first_name)
            VALUES (?, ?, ?)
            """,
            (telegram_id, username, first_name),
        )
        await self.db.commit()

        user_id = cursor.lastrowid
        assert user_id is not None

        logger.info(f"Created new user: telegram_id={telegram_id}")

        return User(
            id=user_id,
            telegram_id=telegram_id,
            username=username,
            first_name=first_name,
            created_at=datetime.now().isoformat(),
            last_active_at=datetime.now().isoformat(),
        )

    async def get_or_create_conversation(self, user_id: int) -> Conversation:
        """Get active conversation or create new one.

        Args:
            user_id: Internal user ID.

        Returns:
            Conversation object.
        """
        # Get active conversation
        row = await self.db.fetch_one(
            """
            SELECT * FROM conversations
            WHERE user_id = ? AND is_active = 1
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (user_id,),
        )

        if row:
            return Conversation(
                id=row["id"],
                user_id=row["user_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                summary=row["summary"],
                is_active=bool(row["is_active"]),
            )

        # Create new conversation
        cursor = await self.db.execute(
            "INSERT INTO conversations (user_id) VALUES (?)",
            (user_id,),
        )
        await self.db.commit()

        conv_id = cursor.lastrowid
        assert conv_id is not None

        logger.info(f"Created new conversation: user_id={user_id}, conv_id={conv_id}")

        return Conversation(
            id=conv_id,
            user_id=user_id,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            summary=None,
            is_active=True,
        )

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        is_error: bool = False,
        provider: str | None = None,
        model: str | None = None,
        tokens_prompt: int | None = None,
        tokens_completion: int | None = None,
    ) -> StoredMessage:
        """Add a message to conversation (append-only).

        Context Engineering: Never modify prior messages.

        Args:
            conversation_id: Conversation ID.
            role: Message role (user/assistant/system).
            content: Message content.
            is_error: Whether this is an error message.
            provider: LLM provider used.
            model: Model used.
            tokens_prompt: Prompt tokens used.
            tokens_completion: Completion tokens used.

        Returns:
            StoredMessage object.
        """
        cursor = await self.db.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content, is_error, provider, model, tokens_prompt, tokens_completion)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                1 if is_error else 0,
                provider,
                model,
                tokens_prompt,
                tokens_completion,
            ),
        )

        # Update conversation timestamp
        await self.db.execute(
            "UPDATE conversations SET updated_at = datetime('now') WHERE id = ?",
            (conversation_id,),
        )

        await self.db.commit()

        msg_id = cursor.lastrowid
        assert msg_id is not None

        return StoredMessage(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=datetime.now().isoformat(),
            is_error=is_error,
            provider=provider,
            model=model,
        )

    async def get_context(
        self,
        conversation_id: int,
        limit: int | None = None,
    ) -> list[Message]:
        """Get conversation context as Message list.

        Args:
            conversation_id: Conversation ID.
            limit: Maximum messages to return.

        Returns:
            List of Message objects for LLM context.
        """
        limit = limit or settings.max_context_messages

        rows = await self.db.fetch_all(
            """
            SELECT role, content FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, limit),
        )

        # Reverse to get chronological order
        messages = [Message(role=row["role"], content=row["content"]) for row in reversed(rows)]

        return messages

    async def get_message_count(self, conversation_id: int) -> int:
        """Get number of messages in conversation.

        Args:
            conversation_id: Conversation ID.

        Returns:
            Message count.
        """
        row = await self.db.fetch_one(
            "SELECT COUNT(*) as count FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        return row["count"] if row else 0

    async def clear_conversation(self, user_id: int) -> None:
        """Clear conversation by marking it inactive and creating new one.

        Note: We don't delete messages (preserve for analytics).

        Args:
            user_id: Internal user ID.
        """
        await self.db.execute(
            "UPDATE conversations SET is_active = 0 WHERE user_id = ? AND is_active = 1",
            (user_id,),
        )
        await self.db.commit()

        logger.info(f"Cleared conversation for user_id={user_id}")

    async def store_summary(self, conversation_id: int, summary: str) -> None:
        """Store conversation summary.

        Args:
            conversation_id: Conversation ID.
            summary: Summary text.
        """
        await self.db.execute(
            "UPDATE conversations SET summary = ? WHERE id = ?",
            (summary, conversation_id),
        )
        await self.db.commit()

    async def get_summary(self, conversation_id: int) -> str | None:
        """Get conversation summary.

        Args:
            conversation_id: Conversation ID.

        Returns:
            Summary text or None.
        """
        row = await self.db.fetch_one(
            "SELECT summary FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        return row["summary"] if row else None

    # Task file pattern (from Manus context engineering)

    async def save_task_file(
        self,
        user_id: int,
        filename: str,
        content: str,
    ) -> None:
        """Save task file for attention focus.

        Context Engineering: Write task summaries to push to recent attention.

        Args:
            user_id: Internal user ID.
            filename: File name (e.g., "current_task.md").
            content: File content.
        """
        await self.db.execute(
            """
            INSERT INTO task_files (user_id, filename, content)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id, filename) DO UPDATE SET
                content = excluded.content,
                updated_at = datetime('now')
            """,
            (user_id, filename, content),
        )
        await self.db.commit()

        # Also write to workspace filesystem
        workspace_dir = settings.workspace_path / str(user_id)
        workspace_dir.mkdir(parents=True, exist_ok=True)
        file_path = workspace_dir / filename
        file_path.write_text(content)

        logger.debug(f"Saved task file: {filename} for user_id={user_id}")

    async def get_task_file(
        self,
        user_id: int,
        filename: str,
    ) -> str | None:
        """Get task file content.

        Args:
            user_id: Internal user ID.
            filename: File name.

        Returns:
            File content or None.
        """
        row = await self.db.fetch_one(
            "SELECT content FROM task_files WHERE user_id = ? AND filename = ?",
            (user_id, filename),
        )
        return row["content"] if row else None

    async def delete_old_messages(
        self,
        conversation_id: int,
        keep_count: int,
    ) -> int:
        """Delete old messages, keeping the most recent ones.

        Used after summarization to free up space.

        Args:
            conversation_id: Conversation ID.
            keep_count: Number of recent messages to keep.

        Returns:
            Number of messages deleted.
        """
        # Get IDs to keep
        rows = await self.db.fetch_all(
            """
            SELECT id FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, keep_count),
        )

        keep_ids = [row["id"] for row in rows]

        if not keep_ids:
            return 0

        # Delete older messages
        cursor = await self.db.execute(
            f"""
            DELETE FROM messages
            WHERE conversation_id = ? AND id NOT IN ({','.join('?' * len(keep_ids))})
            """,
            (conversation_id, *keep_ids),
        )
        await self.db.commit()

        deleted = cursor.rowcount
        logger.info(f"Deleted {deleted} old messages from conversation {conversation_id}")

        return deleted

    # Usage statistics

    async def record_usage(
        self,
        user_id: int,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Record usage statistics.

        Args:
            user_id: Internal user ID.
            provider: LLM provider name.
            prompt_tokens: Tokens used in prompt.
            completion_tokens: Tokens used in completion.
        """
        today = datetime.now().strftime("%Y-%m-%d")

        await self.db.execute(
            """
            INSERT INTO usage_stats (user_id, date, provider, request_count, total_prompt_tokens, total_completion_tokens)
            VALUES (?, ?, ?, 1, ?, ?)
            ON CONFLICT (user_id, date, provider) DO UPDATE SET
                request_count = request_count + 1,
                total_prompt_tokens = total_prompt_tokens + excluded.total_prompt_tokens,
                total_completion_tokens = total_completion_tokens + excluded.total_completion_tokens
            """,
            (user_id, today, provider, prompt_tokens, completion_tokens),
        )
        await self.db.commit()

    async def get_usage_stats(self, user_id: int) -> dict:
        """Get usage statistics for user.

        Args:
            user_id: Internal user ID.

        Returns:
            Dict with usage stats by provider.
        """
        rows = await self.db.fetch_all(
            """
            SELECT provider, SUM(request_count) as requests,
                   SUM(total_prompt_tokens) as prompt_tokens,
                   SUM(total_completion_tokens) as completion_tokens
            FROM usage_stats
            WHERE user_id = ?
            GROUP BY provider
            """,
            (user_id,),
        )

        return {
            row["provider"]: {
                "requests": row["requests"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
            }
            for row in rows
        }
