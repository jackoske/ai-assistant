"""Monitor engine: asyncio loop checking due monitors."""

import asyncio
import json
import logging
from datetime import datetime, timedelta

from src.config import settings
from src.memory.database import DatabaseManager

from .checkers import check_journal, check_rss_feed, check_url_change
from .models import Monitor

logger = logging.getLogger(__name__)

CHECKER_MAP = {
    "url": check_url_change,
    "rss": check_rss_feed,
    "journal": check_journal,
}


class MonitorEngine:
    """Background engine that periodically checks monitors and sends notifications."""

    def __init__(self, db: DatabaseManager, bot=None):
        self.db = db
        self.bot = bot
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        if not settings.monitor_enabled:
            logger.info("Monitor engine disabled")
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Monitor engine started")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Monitor engine stopped")

    async def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self._check_due_monitors()
            except Exception as e:
                logger.error(f"Monitor engine error: {e}")

            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=settings.monitor_check_interval_seconds,
                )
                return
            except asyncio.TimeoutError:
                pass

    async def _check_due_monitors(self) -> None:
        """Find and check all due monitors."""
        rows = await self.db.fetch_all(
            """
            SELECT m.*, u.telegram_id
            FROM monitors m
            JOIN users u ON m.user_id = u.id
            WHERE m.is_active = 1
            """,
        )

        now = datetime.now()
        for row in rows:
            monitor = self._row_to_monitor(row)

            # Check if it's time to run
            last_check = datetime.fromisoformat(row["last_checked_at"]) if row["last_checked_at"] else datetime.min
            if now - last_check < timedelta(minutes=monitor.check_interval_minutes):
                continue

            await self._check_monitor(monitor)

    async def _check_monitor(self, monitor: Monitor) -> None:
        """Run a single monitor check."""
        checker = CHECKER_MAP.get(monitor.monitor_type)
        if not checker:
            logger.warning(f"Unknown monitor type: {monitor.monitor_type}")
            return

        try:
            new_hash, notification = await checker(monitor.config, monitor.last_state_hash)
        except Exception as e:
            logger.error(f"Monitor {monitor.id} check failed: {e}")
            return

        # Update last state and checked time
        await self.db.execute(
            "UPDATE monitors SET last_state_hash = ?, last_checked_at = datetime('now') WHERE id = ?",
            (new_hash, monitor.id),
        )
        await self.db.commit()

        # Send notification if triggered
        if notification and self.bot:
            try:
                await self.bot.send_message(monitor.telegram_id, f"Monitor alert:\n{notification}")
            except Exception as e:
                logger.error(f"Failed to send monitor notification: {e}")

    async def add_monitor(
        self,
        user_id: int,
        monitor_type: str,
        config: dict,
        interval_minutes: int = 60,
    ) -> Monitor:
        """Add a new monitor."""
        config_json = json.dumps(config)

        cursor = await self.db.execute(
            """
            INSERT INTO monitors (user_id, monitor_type, config, check_interval_minutes)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, monitor_type, config_json, interval_minutes),
        )
        await self.db.commit()

        monitor_id = cursor.lastrowid
        assert monitor_id is not None

        row = await self.db.fetch_one("SELECT telegram_id FROM users WHERE id = ?", (user_id,))
        telegram_id = row["telegram_id"] if row else 0

        return Monitor(
            id=monitor_id,
            user_id=user_id,
            telegram_id=telegram_id,
            monitor_type=monitor_type,
            config=config,
            check_interval_minutes=interval_minutes,
        )

    async def list_monitors(self, user_id: int) -> list[Monitor]:
        """List active monitors for a user."""
        rows = await self.db.fetch_all(
            """
            SELECT m.*, u.telegram_id
            FROM monitors m
            JOIN users u ON m.user_id = u.id
            WHERE m.user_id = ? AND m.is_active = 1
            """,
            (user_id,),
        )
        return [self._row_to_monitor(row) for row in rows]

    async def remove_monitor(self, monitor_id: int, user_id: int) -> bool:
        """Deactivate a monitor."""
        cursor = await self.db.execute(
            "UPDATE monitors SET is_active = 0 WHERE id = ? AND user_id = ?",
            (monitor_id, user_id),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    def _row_to_monitor(self, row) -> Monitor:
        config = json.loads(row["config"]) if row["config"] else {}
        return Monitor(
            id=row["id"],
            user_id=row["user_id"],
            telegram_id=row["telegram_id"],
            monitor_type=row["monitor_type"],
            config=config,
            check_interval_minutes=row["check_interval_minutes"],
            last_state_hash=row["last_state_hash"] or "",
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )
