"""Shared test fixtures."""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from src.config import settings
from src.llm.base import LLMResponse, Message
from src.memory.database import DatabaseManager
from src.memory.conversation import ConversationManager
from src.sandbox.manager import WorkspaceManager


@pytest.fixture(autouse=True)
def _reset_default_provider():
    """Ensure tests use auto routing regardless of .env setting."""
    original = settings.default_provider
    settings.default_provider = "auto"
    yield
    settings.default_provider = original


@pytest.fixture
async def in_memory_db():
    """Create in-memory SQLite database with migrations."""
    db = DatabaseManager(":memory:")
    await db.run_migrations()
    yield db
    await db.close()


@pytest.fixture
async def conversation_manager(in_memory_db):
    """Create conversation manager with in-memory DB."""
    return ConversationManager(in_memory_db)


@pytest.fixture
def temp_workspace(tmp_path):
    """Create temporary workspace manager."""
    return WorkspaceManager(
        base_path=tmp_path,
        max_file_size=1024 * 1024,
    )


@pytest.fixture
def mock_ollama_provider():
    """Create mock Ollama provider."""
    provider = MagicMock()
    provider.name = "ollama"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Ollama response",
            model="llama3.2",
            provider="ollama",
            prompt_tokens=10,
            completion_tokens=20,
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_claude_provider():
    """Create mock Claude provider."""
    provider = MagicMock()
    provider.name = "claude"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Claude response",
            model="claude-sonnet-4-20250514",
            provider="claude",
            prompt_tokens=50,
            completion_tokens=100,
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_gemini_provider():
    """Create mock Gemini provider."""
    provider = MagicMock()
    provider.name = "gemini"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Gemini response",
            model="gemini-2.5-flash",
            provider="gemini",
            prompt_tokens=40,
            completion_tokens=80,
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_openrouter_provider():
    """Create mock OpenRouter provider."""
    provider = MagicMock()
    provider.name = "openrouter"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="OpenRouter response",
            model="openai/gpt-4o",
            provider="openrouter",
            prompt_tokens=30,
            completion_tokens=60,
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def sample_messages():
    """Create sample conversation messages."""
    return [
        Message(role="user", content="Hello, I need help with Python"),
        Message(role="assistant", content="Of course! What do you need help with?"),
        Message(role="user", content="How do I read a file?"),
    ]


@pytest.fixture
def complex_code_message():
    """Create a complex message with code."""
    return """Can you explain and debug this code? Why doesn't it work correctly?

```python
def merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])

    return result
```

Also, can you optimize this for large arrays and analyze the time complexity?"""


@pytest.fixture
def simple_greeting():
    """Create a simple greeting message."""
    return "Hello!"
