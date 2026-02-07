"""Tests for the monitor engine."""

import pytest

from src.memory.database import DatabaseManager
from src.monitor.engine import MonitorEngine


@pytest.fixture
async def monitor_db():
    db = DatabaseManager(":memory:")
    await db.run_migrations()
    await db.execute(
        "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
        (12345, "testuser"),
    )
    await db.commit()
    yield db
    await db.close()


@pytest.fixture
async def engine(monitor_db):
    return MonitorEngine(monitor_db, bot=None)


class TestAddMonitor:
    async def test_add_url_monitor(self, engine):
        monitor = await engine.add_monitor(
            user_id=1,
            monitor_type="url",
            config={"url": "https://example.com"},
            interval_minutes=30,
        )
        assert monitor.monitor_type == "url"
        assert monitor.check_interval_minutes == 30
        assert monitor.config["url"] == "https://example.com"

    async def test_add_rss_monitor(self, engine):
        monitor = await engine.add_monitor(
            user_id=1,
            monitor_type="rss",
            config={"feed_url": "https://example.com/feed.xml"},
        )
        assert monitor.monitor_type == "rss"


class TestListMonitors:
    async def test_list(self, engine):
        await engine.add_monitor(1, "url", {"url": "https://a.com"})
        await engine.add_monitor(1, "url", {"url": "https://b.com"})
        monitors = await engine.list_monitors(1)
        assert len(monitors) == 2


class TestRemoveMonitor:
    async def test_remove(self, engine):
        m = await engine.add_monitor(1, "url", {"url": "https://a.com"})
        removed = await engine.remove_monitor(m.id, 1)
        assert removed is True
        monitors = await engine.list_monitors(1)
        assert len(monitors) == 0

    async def test_remove_nonexistent(self, engine):
        removed = await engine.remove_monitor(999, 1)
        assert removed is False
