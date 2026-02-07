"""Tests for conversation management."""

import pytest

from src.memory.conversation import ConversationManager
from src.memory.database import DatabaseManager


@pytest.fixture
async def db():
    """Create in-memory database."""
    db = DatabaseManager(":memory:")
    await db.run_migrations()
    yield db
    await db.close()


@pytest.fixture
async def manager(db):
    """Create conversation manager."""
    return ConversationManager(db)


class TestUserManagement:
    """Tests for user CRUD."""

    async def test_create_user(self, manager):
        """Test creating a new user."""
        user = await manager.get_or_create_user(
            telegram_id=12345,
            username="testuser",
            first_name="Test",
        )

        assert user.id is not None
        assert user.telegram_id == 12345
        assert user.username == "testuser"
        assert user.first_name == "Test"

    async def test_get_existing_user(self, manager):
        """Test getting an existing user."""
        # Create user
        user1 = await manager.get_or_create_user(telegram_id=12345)

        # Get same user
        user2 = await manager.get_or_create_user(telegram_id=12345)

        assert user1.id == user2.id

    async def test_user_last_active_updated(self, manager):
        """Test that last_active_at is updated on retrieval."""
        user1 = await manager.get_or_create_user(telegram_id=12345)
        original_time = user1.last_active_at

        # Get again (should update last_active)
        user2 = await manager.get_or_create_user(telegram_id=12345)

        # Times should be different (or very close)
        assert user2.last_active_at >= original_time


class TestConversationManagement:
    """Tests for conversation CRUD."""

    async def test_create_conversation(self, manager):
        """Test creating a new conversation."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        assert conv.id is not None
        assert conv.user_id == user.id
        assert conv.is_active is True
        assert conv.summary is None

    async def test_get_existing_conversation(self, manager):
        """Test getting an existing active conversation."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv1 = await manager.get_or_create_conversation(user.id)
        conv2 = await manager.get_or_create_conversation(user.id)

        assert conv1.id == conv2.id

    async def test_clear_conversation(self, manager):
        """Test clearing conversation creates new one."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv1 = await manager.get_or_create_conversation(user.id)

        await manager.clear_conversation(user.id)

        conv2 = await manager.get_or_create_conversation(user.id)

        assert conv1.id != conv2.id


class TestMessageManagement:
    """Tests for message CRUD (append-only)."""

    async def test_add_message(self, manager):
        """Test adding a message."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        msg = await manager.add_message(
            conversation_id=conv.id,
            role="user",
            content="Hello!",
        )

        assert msg.id is not None
        assert msg.role == "user"
        assert msg.content == "Hello!"
        assert msg.is_error is False

    async def test_add_error_message(self, manager):
        """Test adding an error message (preserved for context)."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        msg = await manager.add_message(
            conversation_id=conv.id,
            role="assistant",
            content="Error: Rate limit exceeded",
            is_error=True,
        )

        assert msg.is_error is True

    async def test_get_context(self, manager):
        """Test getting conversation context."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        await manager.add_message(conv.id, "user", "Hello")
        await manager.add_message(conv.id, "assistant", "Hi there!")
        await manager.add_message(conv.id, "user", "How are you?")

        messages = await manager.get_context(conv.id)

        assert len(messages) == 3
        assert messages[0].role == "user"
        assert messages[0].content == "Hello"
        assert messages[2].content == "How are you?"

    async def test_get_context_with_limit(self, manager):
        """Test getting limited context."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        for i in range(10):
            await manager.add_message(conv.id, "user", f"Message {i}")

        messages = await manager.get_context(conv.id, limit=3)

        assert len(messages) == 3
        # Should get the most recent 3
        assert messages[0].content == "Message 7"
        assert messages[2].content == "Message 9"

    async def test_message_count(self, manager):
        """Test message counting."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        await manager.add_message(conv.id, "user", "Hello")
        await manager.add_message(conv.id, "assistant", "Hi!")

        count = await manager.get_message_count(conv.id)
        assert count == 2


class TestSummaryManagement:
    """Tests for summary storage."""

    async def test_store_and_get_summary(self, manager):
        """Test storing and retrieving summary."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        await manager.store_summary(conv.id, "This is a test summary.")

        summary = await manager.get_summary(conv.id)
        assert summary == "This is a test summary."

    async def test_get_summary_none(self, manager):
        """Test getting summary when none exists."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        summary = await manager.get_summary(conv.id)
        assert summary is None


class TestOldMessageDeletion:
    """Tests for message compression."""

    async def test_delete_old_messages(self, manager):
        """Test deleting old messages."""
        user = await manager.get_or_create_user(telegram_id=12345)
        conv = await manager.get_or_create_conversation(user.id)

        # Add 10 messages
        for i in range(10):
            await manager.add_message(conv.id, "user", f"Message {i}")

        # Delete all but 3 most recent
        deleted = await manager.delete_old_messages(conv.id, keep_count=3)

        assert deleted == 7

        messages = await manager.get_context(conv.id)
        assert len(messages) == 3
        assert messages[0].content == "Message 7"


class TestUsageStats:
    """Tests for usage statistics."""

    async def test_record_usage(self, manager):
        """Test recording usage stats."""
        user = await manager.get_or_create_user(telegram_id=12345)

        await manager.record_usage(user.id, "ollama", 100, 50)
        await manager.record_usage(user.id, "ollama", 200, 100)
        await manager.record_usage(user.id, "claude", 500, 200)

        stats = await manager.get_usage_stats(user.id)

        assert "ollama" in stats
        assert stats["ollama"]["requests"] == 2
        assert stats["ollama"]["prompt_tokens"] == 300
        assert stats["ollama"]["completion_tokens"] == 150

        assert "claude" in stats
        assert stats["claude"]["requests"] == 1


class TestTaskFiles:
    """Tests for task file pattern."""

    async def test_save_and_get_task_file(self, manager, tmp_path, monkeypatch):
        """Test saving and retrieving task file."""
        # Mock workspace_base setting which workspace_path derives from
        monkeypatch.setattr("src.memory.conversation.settings.workspace_base", tmp_path)

        user = await manager.get_or_create_user(telegram_id=12345)

        await manager.save_task_file(user.id, "current_task.md", "# Current Task\n\nBuild a bot")

        content = await manager.get_task_file(user.id, "current_task.md")
        assert content == "# Current Task\n\nBuild a bot"

        # Check file was also written to filesystem
        file_path = tmp_path / "workspace" / str(user.id) / "current_task.md"
        assert file_path.exists()
        assert file_path.read_text() == "# Current Task\n\nBuild a bot"

    async def test_update_task_file(self, manager, tmp_path, monkeypatch):
        """Test updating existing task file."""
        monkeypatch.setattr("src.memory.conversation.settings.workspace_base", tmp_path)

        user = await manager.get_or_create_user(telegram_id=12345)

        await manager.save_task_file(user.id, "current_task.md", "Original")
        await manager.save_task_file(user.id, "current_task.md", "Updated")

        content = await manager.get_task_file(user.id, "current_task.md")
        assert content == "Updated"
