"""Preference manager: stores key-value preferences per user."""

import logging

from src.memory.database import DatabaseManager

logger = logging.getLogger(__name__)


class PreferenceManager:
    """Manages per-user preferences with confidence tracking."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    async def set_preference(
        self,
        user_id: int,
        key: str,
        value: str,
        confidence: float = 0.5,
    ) -> None:
        """Set or update a preference. Confidence increases with reinforcement."""
        existing = await self.db.fetch_one(
            "SELECT confidence FROM user_preferences WHERE user_id = ? AND pref_key = ?",
            (user_id, key),
        )

        if existing:
            # Reinforcement: boost confidence
            new_conf = min(existing["confidence"] + 0.1, 1.0)
            await self.db.execute(
                """
                UPDATE user_preferences
                SET pref_value = ?, confidence = ?, updated_at = datetime('now')
                WHERE user_id = ? AND pref_key = ?
                """,
                (value, new_conf, user_id, key),
            )
        else:
            await self.db.execute(
                """
                INSERT INTO user_preferences (user_id, pref_key, pref_value, confidence)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, key, value, confidence),
            )

        await self.db.commit()

    async def get_preferences(self, user_id: int) -> list[dict]:
        """Get all preferences for a user, sorted by confidence."""
        rows = await self.db.fetch_all(
            """
            SELECT pref_key, pref_value, confidence
            FROM user_preferences
            WHERE user_id = ?
            ORDER BY confidence DESC
            """,
            (user_id,),
        )
        return [
            {
                "key": row["pref_key"],
                "value": row["pref_value"],
                "confidence": row["confidence"],
            }
            for row in rows
        ]

    async def delete_preference(self, user_id: int, key: str) -> bool:
        """Delete a preference."""
        cursor = await self.db.execute(
            "DELETE FROM user_preferences WHERE user_id = ? AND pref_key = ?",
            (user_id, key),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    def format_preferences(self, prefs: list[dict]) -> str:
        """Format preferences for system prompt injection."""
        if not prefs:
            return ""
        lines = ["User preferences:"]
        for p in prefs:
            lines.append(f"- {p['key']}: {p['value']}")
        return "\n".join(lines)
