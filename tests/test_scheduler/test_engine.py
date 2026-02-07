"""Tests for the task scheduler engine."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.scheduler.engine import TaskScheduler
from src.memory.database import DatabaseManager


@pytest.fixture
async def scheduler_db():
    db = DatabaseManager(":memory:")
    await db.run_migrations()
    yield db
    await db.close()


@pytest.fixture
async def scheduler(scheduler_db):
    return TaskScheduler(scheduler_db, bot=None)


class TestAddTask:
    async def test_add_reminder(self, scheduler, scheduler_db):
        # Create a user first
        await scheduler_db.execute(
            "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
            (12345, "testuser"),
        )
        await scheduler_db.commit()

        task = await scheduler.add_task(
            user_id=1,
            description="Buy groceries",
            time_expr="in 30 minutes",
        )
        assert task.description == "Buy groceries"
        assert task.task_type == "reminder"
        assert task.schedule_cron is None

    async def test_add_recurring(self, scheduler, scheduler_db):
        await scheduler_db.execute(
            "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
            (12345, "testuser"),
        )
        await scheduler_db.commit()

        task = await scheduler.add_task(
            user_id=1,
            description="Daily standup",
            time_expr="daily",
        )
        assert task.task_type == "recurring"
        assert task.schedule_cron == "daily"


class TestListTasks:
    async def test_list_active_tasks(self, scheduler, scheduler_db):
        await scheduler_db.execute(
            "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
            (12345, "testuser"),
        )
        await scheduler_db.commit()

        await scheduler.add_task(1, "Task 1", "in 10 minutes")
        await scheduler.add_task(1, "Task 2", "in 20 minutes")

        tasks = await scheduler.list_tasks(1)
        assert len(tasks) == 2


class TestCancelTask:
    async def test_cancel_existing(self, scheduler, scheduler_db):
        await scheduler_db.execute(
            "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
            (12345, "testuser"),
        )
        await scheduler_db.commit()

        task = await scheduler.add_task(1, "Cancel me", "in 5 minutes")
        result = await scheduler.cancel_task(task.id, 1)
        assert result is True

        tasks = await scheduler.list_tasks(1)
        assert len(tasks) == 0

    async def test_cancel_nonexistent(self, scheduler):
        result = await scheduler.cancel_task(999, 1)
        assert result is False
