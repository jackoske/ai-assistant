"""Task scheduler engine — asyncio background loop checking due tasks."""

import asyncio
import json
import logging
from datetime import datetime, timedelta

from src.config import settings
from src.memory.database import DatabaseManager

from .models import ScheduledTask
from .parser import parse_time_expression

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Background scheduler that checks for due tasks and executes them."""

    def __init__(self, db: DatabaseManager, bot=None):
        self.db = db
        self.bot = bot
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        """Start the scheduler background loop."""
        if not settings.scheduler_enabled:
            logger.info("Scheduler disabled")
            return

        self._stop.clear()
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Scheduler started")

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Scheduler stopped")

    async def _run_loop(self) -> None:
        """Main scheduler loop."""
        while not self._stop.is_set():
            try:
                await self._check_due_tasks()
            except Exception as e:
                logger.error(f"Scheduler error: {e}")

            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=settings.scheduler_check_interval_seconds,
                )
                return  # stop was set
            except asyncio.TimeoutError:
                pass  # continue loop

    async def _check_due_tasks(self) -> None:
        """Find and execute all due tasks."""
        now = datetime.now().isoformat()
        rows = await self.db.fetch_all(
            """
            SELECT st.*, u.telegram_id
            FROM scheduled_tasks st
            JOIN users u ON st.user_id = u.id
            WHERE st.is_active = 1 AND st.next_run_at <= ?
            ORDER BY st.next_run_at
            """,
            (now,),
        )

        for row in rows:
            task = self._row_to_task(row)
            await self._execute_task(task)

    async def _execute_task(self, task: ScheduledTask) -> None:
        """Execute a due task."""
        logger.info(f"Executing scheduled task {task.id}: {task.description}")

        # Send reminder message
        if self.bot and task.telegram_id:
            try:
                await self.bot.send_message(
                    task.telegram_id,
                    f"Reminder: {task.description}",
                )
            except Exception as e:
                logger.error(f"Failed to send reminder {task.id}: {e}")

        # Handle recurring vs one-time
        if task.is_recurring and task.schedule_cron:
            next_run = self._calculate_next_run(task.schedule_cron)
            await self.db.execute(
                "UPDATE scheduled_tasks SET next_run_at = ? WHERE id = ?",
                (next_run.isoformat(), task.id),
            )
            await self.db.commit()
        else:
            await self.db.execute(
                "UPDATE scheduled_tasks SET is_active = 0 WHERE id = ?",
                (task.id,),
            )
            await self.db.commit()

    def _calculate_next_run(self, schedule_cron: str) -> datetime:
        """Calculate next run time from a schedule string."""
        now = datetime.now()

        if schedule_cron == "daily":
            return now + timedelta(days=1)
        elif schedule_cron == "hourly":
            return now + timedelta(hours=1)

        # "every Xu" format
        import re

        match = re.match(r"every\s+(\d+)([mhd])", schedule_cron)
        if match:
            amount = int(match.group(1))
            unit = match.group(2)
            if unit == "m":
                return now + timedelta(minutes=amount)
            elif unit == "h":
                return now + timedelta(hours=amount)
            elif unit == "d":
                return now + timedelta(days=amount)

        return now + timedelta(hours=1)

    async def add_task(
        self,
        user_id: int,
        description: str,
        time_expr: str,
    ) -> ScheduledTask:
        """Add a new scheduled task.

        Args:
            user_id: Internal user ID.
            description: What to remind about.
            time_expr: Natural language time expression.

        Returns:
            The created ScheduledTask.
        """
        next_run, schedule_cron = parse_time_expression(time_expr)
        task_type = "recurring" if schedule_cron else "reminder"

        cursor = await self.db.execute(
            """
            INSERT INTO scheduled_tasks
            (user_id, task_type, description, next_run_at, schedule_cron, action_type)
            VALUES (?, ?, ?, ?, ?, 'message')
            """,
            (user_id, task_type, description, next_run.isoformat(), schedule_cron),
        )
        await self.db.commit()

        task_id = cursor.lastrowid
        assert task_id is not None

        # Fetch telegram_id
        row = await self.db.fetch_one("SELECT telegram_id FROM users WHERE id = ?", (user_id,))
        telegram_id = row["telegram_id"] if row else 0

        return ScheduledTask(
            id=task_id,
            user_id=user_id,
            telegram_id=telegram_id,
            task_type=task_type,
            description=description,
            next_run_at=next_run,
            schedule_cron=schedule_cron,
        )

    async def list_tasks(self, user_id: int) -> list[ScheduledTask]:
        """List active tasks for a user."""
        rows = await self.db.fetch_all(
            """
            SELECT st.*, u.telegram_id
            FROM scheduled_tasks st
            JOIN users u ON st.user_id = u.id
            WHERE st.user_id = ? AND st.is_active = 1
            ORDER BY st.next_run_at
            """,
            (user_id,),
        )
        return [self._row_to_task(row) for row in rows]

    async def cancel_task(self, task_id: int, user_id: int) -> bool:
        """Cancel a scheduled task."""
        cursor = await self.db.execute(
            "UPDATE scheduled_tasks SET is_active = 0 WHERE id = ? AND user_id = ?",
            (task_id, user_id),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    def _row_to_task(self, row) -> ScheduledTask:
        """Convert a database row to ScheduledTask."""
        return ScheduledTask(
            id=row["id"],
            user_id=row["user_id"],
            telegram_id=row["telegram_id"],
            task_type=row["task_type"],
            description=row["description"],
            next_run_at=datetime.fromisoformat(row["next_run_at"]),
            schedule_cron=row["schedule_cron"],
            action_type=row["action_type"],
            action_data=row["action_data"] or "",
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )
