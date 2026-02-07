"""Access control for allowlist-only bot access."""

import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

from src.config import settings
from src.memory.database import DatabaseManager

logger = logging.getLogger(__name__)


class AccessControlManager:
    """Manages user access permissions."""

    def __init__(self, db: DatabaseManager):
        self.db = db
        self._admin_ids = set(settings.admin_ids)

    def is_admin(self, telegram_id: int) -> bool:
        """Check if user is an admin (defined in config)."""
        return telegram_id in self._admin_ids

    async def is_allowed(self, telegram_id: int) -> bool:
        """Check if user is allowed to use the bot.

        Returns True if user is:
        - An admin (from config)
        - In the allowed_users table
        """
        if self.is_admin(telegram_id):
            return True

        row = await self.db.fetch_one(
            "SELECT 1 FROM allowed_users WHERE telegram_id = ?",
            (telegram_id,),
        )
        return row is not None

    async def add_allowed_user(
        self,
        telegram_id: int,
        added_by: int,
        reason: str | None = None,
    ) -> bool:
        """Add a user to the allowlist.

        Args:
            telegram_id: User to allow.
            added_by: Admin who is adding this user.
            reason: Optional note.

        Returns:
            True if added, False if already exists.
        """
        try:
            await self.db.execute(
                """
                INSERT INTO allowed_users (telegram_id, added_by, reason)
                VALUES (?, ?, ?)
                """,
                (telegram_id, added_by, reason),
            )
            await self.db.commit()
            logger.info(f"User {telegram_id} added to allowlist by admin {added_by}")
            return True
        except Exception as e:
            if "UNIQUE constraint" in str(e):
                return False  # Already exists
            raise

    async def remove_allowed_user(self, telegram_id: int) -> bool:
        """Remove a user from the allowlist.

        Args:
            telegram_id: User to remove.

        Returns:
            True if removed, False if not found.
        """
        cursor = await self.db.execute(
            "DELETE FROM allowed_users WHERE telegram_id = ?",
            (telegram_id,),
        )
        await self.db.commit()
        removed = cursor.rowcount > 0
        if removed:
            logger.info(f"User {telegram_id} removed from allowlist")
        return removed

    async def list_allowed_users(self) -> list[dict]:
        """Get all allowed users.

        Returns:
            List of dicts with telegram_id, added_by, reason, created_at.
        """
        rows = await self.db.fetch_all(
            """
            SELECT telegram_id, added_by, reason, created_at
            FROM allowed_users
            ORDER BY created_at DESC
            """
        )
        return [
            {
                "telegram_id": row["telegram_id"],
                "added_by": row["added_by"],
                "reason": row["reason"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_admins(self) -> list[int]:
        """Get all admin IDs from config."""
        return list(self._admin_ids)


class AllowlistMiddleware(BaseMiddleware):
    """Middleware that blocks users not on the allowlist."""

    def __init__(self, access_manager: AccessControlManager):
        self.access = access_manager

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        """Check if user is allowed before processing."""
        # Only check Message events
        if not isinstance(event, Message):
            return await handler(event, data)

        user = event.from_user
        if not user:
            return  # No user info, skip

        telegram_id = user.id

        # Check access
        if await self.access.is_allowed(telegram_id):
            # Add access manager to data for handlers to use
            data["access_manager"] = self.access
            data["is_admin"] = self.access.is_admin(telegram_id)
            return await handler(event, data)

        # User not allowed
        logger.warning(
            f"Blocked unauthorized user: {telegram_id} (@{user.username or 'no_username'})"
        )

        await event.answer(
            "Sorry, this bot is private. Contact the admin for access."
        )
        return None  # Don't process further
