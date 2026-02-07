"""Tests for the preference manager."""

import pytest

from src.memory.database import DatabaseManager
from src.memory.preferences import PreferenceManager


@pytest.fixture
async def pref_db():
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
async def pref_manager(pref_db):
    return PreferenceManager(pref_db)


class TestSetPreference:
    async def test_set_new(self, pref_manager):
        await pref_manager.set_preference(1, "tone", "casual")
        prefs = await pref_manager.get_preferences(1)
        assert len(prefs) == 1
        assert prefs[0]["key"] == "tone"
        assert prefs[0]["value"] == "casual"

    async def test_update_existing(self, pref_manager):
        await pref_manager.set_preference(1, "tone", "casual")
        await pref_manager.set_preference(1, "tone", "formal")
        prefs = await pref_manager.get_preferences(1)
        assert len(prefs) == 1
        assert prefs[0]["value"] == "formal"

    async def test_confidence_increases(self, pref_manager):
        await pref_manager.set_preference(1, "tone", "casual", confidence=0.5)
        await pref_manager.set_preference(1, "tone", "casual")  # reinforce
        prefs = await pref_manager.get_preferences(1)
        assert prefs[0]["confidence"] > 0.5


class TestGetPreferences:
    async def test_empty(self, pref_manager):
        prefs = await pref_manager.get_preferences(1)
        assert len(prefs) == 0

    async def test_multiple(self, pref_manager):
        await pref_manager.set_preference(1, "tone", "casual")
        await pref_manager.set_preference(1, "language", "English")
        prefs = await pref_manager.get_preferences(1)
        assert len(prefs) == 2


class TestDeletePreference:
    async def test_delete(self, pref_manager):
        await pref_manager.set_preference(1, "tone", "casual")
        deleted = await pref_manager.delete_preference(1, "tone")
        assert deleted is True
        prefs = await pref_manager.get_preferences(1)
        assert len(prefs) == 0

    async def test_delete_nonexistent(self, pref_manager):
        deleted = await pref_manager.delete_preference(1, "nonexistent")
        assert deleted is False


class TestFormatPreferences:
    def test_format(self):
        pm = PreferenceManager.__new__(PreferenceManager)
        prefs = [{"key": "tone", "value": "casual"}, {"key": "language", "value": "English"}]
        text = pm.format_preferences(prefs)
        assert "tone" in text
        assert "casual" in text

    def test_format_empty(self):
        pm = PreferenceManager.__new__(PreferenceManager)
        text = pm.format_preferences([])
        assert text == ""
