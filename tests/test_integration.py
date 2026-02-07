"""Integration tests for the complete message flow."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.llm.base import LLMResponse, Message
from src.llm.router import LLMRouter, ProviderTier
from src.memory.conversation import ConversationManager
from src.memory.database import DatabaseManager
from src.scoring.difficulty import DifficultyScorer


class TestFullMessageFlow:
    """Integration tests for complete message processing flow."""

    @pytest.fixture
    async def db(self):
        """Create in-memory database."""
        db = DatabaseManager(":memory:")
        await db.run_migrations()
        yield db
        await db.close()

    @pytest.fixture
    def mock_providers(self):
        """Create mock LLM providers."""
        mock_ollama = MagicMock()
        mock_ollama.name = "ollama"
        mock_ollama.health_check = AsyncMock(return_value=True)
        mock_ollama.chat = AsyncMock(
            return_value=LLMResponse(
                content="Local response",
                model="llama3.2",
                provider="ollama",
                prompt_tokens=10,
                completion_tokens=20,
            )
        )
        mock_ollama.close = AsyncMock()

        mock_gemini = MagicMock()
        mock_gemini.name = "gemini"
        mock_gemini.health_check = AsyncMock(return_value=True)
        mock_gemini.chat = AsyncMock(
            return_value=LLMResponse(
                content="Gemini response",
                model="gemini-2.5-flash",
                provider="gemini",
                prompt_tokens=40,
                completion_tokens=80,
            )
        )
        mock_gemini.close = AsyncMock()

        mock_claude = MagicMock()
        mock_claude.name = "claude"
        mock_claude.health_check = AsyncMock(return_value=True)
        mock_claude.chat = AsyncMock(
            return_value=LLMResponse(
                content="Claude response",
                model="claude-sonnet-4-20250514",
                provider="claude",
                prompt_tokens=50,
                completion_tokens=100,
            )
        )
        mock_claude.close = AsyncMock()

        mock_openrouter = MagicMock()
        mock_openrouter.name = "openrouter"
        mock_openrouter.health_check = AsyncMock(return_value=True)
        mock_openrouter.chat = AsyncMock(
            return_value=LLMResponse(
                content="OpenRouter response",
                model="gpt-4o",
                provider="openrouter",
            )
        )
        mock_openrouter.close = AsyncMock()

        return {
            "ollama": mock_ollama,
            "gemini": mock_gemini,
            "claude": mock_claude,
            "openrouter": mock_openrouter,
        }

    async def test_simple_message_flow(self, db, mock_providers, monkeypatch):
        """Test complete flow for a simple message."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        conv_manager = ConversationManager(db)
        scorer = DifficultyScorer()
        router = LLMRouter(
            ollama=mock_providers["ollama"],
            gemini=mock_providers["gemini"],
            claude=mock_providers["claude"],
            openrouter=mock_providers["openrouter"],
        )

        # 1. Create user and conversation
        user = await conv_manager.get_or_create_user(
            telegram_id=12345,
            username="testuser",
        )
        conv = await conv_manager.get_or_create_conversation(user.id)

        # 2. Simple message
        message = "Hello!"

        # 3. Score the message
        score = scorer.score(message)
        assert score.total < 3.0  # Should be simple

        # 4. Store user message
        await conv_manager.add_message(conv.id, "user", message)

        # 5. Get context
        context = await conv_manager.get_context(conv.id)

        # 6. Route and get response
        response, decision = await router.chat_with_fallback(
            messages=context,
            difficulty_score=score,
        )

        # 7. Verify routing to Ollama (simple message)
        assert decision.tier == ProviderTier.LOCAL
        assert response.provider == "ollama"

        # 8. Store response
        await conv_manager.add_message(
            conv.id,
            "assistant",
            response.content,
            provider=response.provider,
            model=response.model,
            tokens_prompt=response.prompt_tokens,
            tokens_completion=response.completion_tokens,
        )

        # 9. Record usage
        await conv_manager.record_usage(
            user.id,
            response.provider,
            response.prompt_tokens,
            response.completion_tokens,
        )

        # 10. Verify message stored
        messages = await conv_manager.get_context(conv.id)
        assert len(messages) == 2

    async def test_complex_message_routes_to_gemini(self, db, mock_providers, monkeypatch):
        """Test that complex messages route to Gemini."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.complex_threshold", 4.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        scorer = DifficultyScorer()
        router = LLMRouter(
            ollama=mock_providers["ollama"],
            gemini=mock_providers["gemini"],
            claude=mock_providers["claude"],
            openrouter=mock_providers["openrouter"],
        )

        # Complex message with code
        message = """Explain and debug this Python code:
```python
def process(data):
    if data:
        for item in data:
            if item > 0:
                while item > 10:
                    item -= 1
    return data
```
Why might this cause issues with large datasets?"""

        score = scorer.score(message)
        assert score.total >= 4.0  # Should be complex

        response, decision = await router.chat_with_fallback(
            messages=[Message(role="user", content=message)],
            difficulty_score=score,
        )

        assert decision.tier == ProviderTier.PRIMARY
        assert response.provider == "gemini"


class TestScoringIntegration:
    """Integration tests for scoring components."""

    def test_scorer_with_context(self):
        """Test scoring considers conversation context."""
        scorer = DifficultyScorer()

        # Create substantial context (large enough to affect context_size scoring)
        sample_messages = [
            Message(role="user", content="Hello, I need help with Python. " * 50),
            Message(role="assistant", content="Of course! What do you need help with? " * 50),
            Message(role="user", content="How do I read a file? " * 50),
        ]

        # Simple message without context
        simple_score = scorer.score("What about the above?")

        # Same message with larger context
        context_score = scorer.score("What about the above?", context=sample_messages)

        # Context size scoring kicks in with larger context
        assert context_score.context_score.size_score >= simple_score.context_score.size_score

    def test_scoring_edge_cases(self):
        """Test scoring handles edge cases."""
        scorer = DifficultyScorer()

        # Empty message
        empty_score = scorer.score("")
        assert empty_score.total >= 0

        # Very long message
        long_message = "word " * 500
        long_score = scorer.score(long_message)
        assert long_score.text_score.length_score > 0

        # Only code
        code_only = "```python\nprint('hello')\n```"
        code_score = scorer.score(code_only)
        assert code_score.code_score.block_count == 1


class TestMemoryIntegration:
    """Integration tests for memory components."""

    async def test_conversation_lifecycle(self, in_memory_db):
        """Test full conversation lifecycle."""
        manager = ConversationManager(in_memory_db)

        # Create user
        user = await manager.get_or_create_user(
            telegram_id=12345,
            username="testuser",
            first_name="Test",
        )

        # Create conversation
        conv1 = await manager.get_or_create_conversation(user.id)

        # Add messages
        for i in range(5):
            await manager.add_message(conv1.id, "user", f"Message {i}")
            await manager.add_message(conv1.id, "assistant", f"Response {i}")

        # Verify
        messages = await manager.get_context(conv1.id)
        assert len(messages) == 10

        # Clear conversation
        await manager.clear_conversation(user.id)

        # New conversation
        conv2 = await manager.get_or_create_conversation(user.id)
        assert conv1.id != conv2.id

        # Old messages still accessible via old conv ID
        old_messages = await manager.get_context(conv1.id)
        assert len(old_messages) == 10

        # New conversation is empty
        new_messages = await manager.get_context(conv2.id)
        assert len(new_messages) == 0

    async def test_usage_tracking(self, in_memory_db):
        """Test usage statistics tracking."""
        manager = ConversationManager(in_memory_db)

        user = await manager.get_or_create_user(telegram_id=12345)

        # Record usage
        await manager.record_usage(user.id, "ollama", 100, 50)
        await manager.record_usage(user.id, "claude", 500, 200)
        await manager.record_usage(user.id, "ollama", 150, 75)

        # Get stats
        stats = await manager.get_usage_stats(user.id)

        assert "ollama" in stats
        assert stats["ollama"]["requests"] == 2
        assert stats["ollama"]["prompt_tokens"] == 250
        assert stats["ollama"]["completion_tokens"] == 125

        assert "claude" in stats
        assert stats["claude"]["requests"] == 1


class TestWorkspaceIntegration:
    """Integration tests for workspace components."""

    async def test_file_workflow(self, temp_workspace):
        """Test complete file handling workflow."""
        user_id = 12345

        # Save file to inbox
        content = b"# Test File\n\nThis is test content."
        path = await temp_workspace.save_file(
            user_id=user_id,
            filename="test.md",
            content=content,
            target="inbox",
        )

        assert path.exists()

        # List inbox
        inbox_files = await temp_workspace.list_files(user_id, "inbox")
        assert len(inbox_files) == 1

        # Archive file
        archive_path = await temp_workspace.archive_file(user_id, path)
        assert archive_path.exists()
        assert not path.exists()

        # List archive
        archive_files = await temp_workspace.list_files(user_id, "archive")
        assert len(archive_files) == 1

        # Get stats
        stats = await temp_workspace.get_workspace_stats(user_id)
        assert stats["inbox"]["file_count"] == 0
        assert stats["archive"]["file_count"] == 1
