"""Tests for LLM router."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.llm.base import LLMResponse, Message
from src.llm.exceptions import ProviderUnavailableError, RateLimitError
from src.llm.router import LLMRouter, ProviderTier


@pytest.fixture
def mock_ollama():
    """Create a mock Ollama provider."""
    provider = MagicMock()
    provider.name = "ollama"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Ollama response",
            model="llama3.2",
            provider="ollama",
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_gemini():
    """Create a mock Gemini provider."""
    provider = MagicMock()
    provider.name = "gemini"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Gemini response",
            model="gemini-2.5-flash",
            provider="gemini",
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_claude():
    """Create a mock Claude provider."""
    provider = MagicMock()
    provider.name = "claude"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="Claude response",
            model="claude-sonnet-4-20250514",
            provider="claude",
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def mock_openrouter():
    """Create a mock OpenRouter provider."""
    provider = MagicMock()
    provider.name = "openrouter"
    provider.health_check = AsyncMock(return_value=True)
    provider.chat = AsyncMock(
        return_value=LLMResponse(
            content="OpenRouter response",
            model="deepseek/deepseek-chat",
            provider="openrouter",
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def router(mock_ollama, mock_gemini, mock_claude, mock_openrouter):
    """Create a router with mock providers."""
    return LLMRouter(
        ollama=mock_ollama,
        gemini=mock_gemini,
        claude=mock_claude,
        openrouter=mock_openrouter,
    )


class TestLLMRouter:
    """Tests for LLMRouter."""

    async def test_route_simple_to_ollama(self, router, monkeypatch):
        """Test simple queries route to Ollama when available."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        mock_score = MagicMock()
        mock_score.total = 1.5  # Below simple threshold

        decision = await router.route("Hello", difficulty_score=mock_score)

        assert decision.tier == ProviderTier.LOCAL
        assert decision.provider.name == "ollama"

    async def test_route_complex_to_gemini(self, router, monkeypatch):
        """Test complex queries route to Gemini first."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.complex_threshold", 4.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        mock_score = MagicMock()
        mock_score.total = 5.0  # Above complex threshold

        decision = await router.route("Explain quantum computing", difficulty_score=mock_score)

        assert decision.tier == ProviderTier.PRIMARY
        assert decision.provider.name == "gemini"

    async def test_route_fallback_when_ollama_unavailable(self, router, mock_ollama, monkeypatch):
        """Test routing to Gemini when Ollama is unavailable."""
        mock_ollama.health_check = AsyncMock(return_value=False)
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        mock_score = MagicMock()
        mock_score.total = 1.0  # Simple query

        decision = await router.route("Hi", difficulty_score=mock_score)

        assert decision.tier == ProviderTier.PRIMARY
        assert decision.provider.name == "gemini"

    async def test_route_to_openrouter_when_no_gemini(self, router, monkeypatch):
        """Test routing to OpenRouter when Gemini not configured."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "test-key")

        # Make Ollama unavailable to force cloud routing
        router.ollama.health_check = AsyncMock(return_value=False)
        router._ollama_healthy = None

        mock_score = MagicMock()
        mock_score.total = 2.0

        decision = await router.route("Hello", difficulty_score=mock_score)

        assert decision.tier == ProviderTier.SECONDARY
        assert decision.provider.name == "openrouter"

    async def test_route_to_claude_when_no_gemini_no_openrouter(self, router, monkeypatch):
        """Test routing to Claude when Gemini and OpenRouter not configured."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "")
        monkeypatch.setattr("src.llm.router.settings.claude_api_key", "test-key")

        router.ollama.health_check = AsyncMock(return_value=False)
        router._ollama_healthy = None

        mock_score = MagicMock()
        mock_score.total = 2.0

        decision = await router.route("Hello", difficulty_score=mock_score)

        assert decision.tier == ProviderTier.FALLBACK
        assert decision.provider.name == "claude"


class TestChatWithFallback:
    """Tests for chat_with_fallback functionality."""

    async def test_successful_chat(self, router, monkeypatch):
        """Test successful chat without fallback."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        messages = [Message(role="user", content="Hello")]
        mock_score = MagicMock()
        mock_score.total = 1.0

        response, decision = await router.chat_with_fallback(
            messages, difficulty_score=mock_score
        )

        assert response.content == "Ollama response"
        assert decision.tier == ProviderTier.LOCAL

    async def test_fallback_on_rate_limit(self, router, mock_ollama, monkeypatch):
        """Test fallback when local provider is rate limited."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")

        # Make Ollama fail with rate limit
        mock_ollama.chat = AsyncMock(side_effect=RateLimitError("ollama"))

        messages = [Message(role="user", content="Hello")]
        mock_score = MagicMock()
        mock_score.total = 1.0

        response, decision = await router.chat_with_fallback(
            messages, difficulty_score=mock_score
        )

        # Should have fallen back to Gemini
        assert response.content == "Gemini response"
        assert decision.tier == ProviderTier.PRIMARY
        assert "Fallback" in decision.reason

    async def test_fallback_through_chain(
        self, router, mock_ollama, mock_gemini, monkeypatch
    ):
        """Test fallback through multiple providers."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "test-key")

        # Make both Ollama and Gemini fail
        mock_ollama.chat = AsyncMock(
            side_effect=ProviderUnavailableError("ollama", "Connection refused")
        )
        mock_gemini.chat = AsyncMock(
            side_effect=ProviderUnavailableError("gemini", "Service unavailable")
        )

        messages = [Message(role="user", content="Hello")]
        mock_score = MagicMock()
        mock_score.total = 1.0

        response, decision = await router.chat_with_fallback(
            messages, difficulty_score=mock_score
        )

        # Should have fallen back to OpenRouter
        assert response.content == "OpenRouter response"
        assert decision.tier == ProviderTier.SECONDARY

    async def test_all_providers_fail(
        self, router, mock_ollama, mock_gemini, mock_claude, mock_openrouter, monkeypatch
    ):
        """Test error when all providers fail."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.claude_api_key", "test-key")

        # Make all providers fail
        mock_ollama.chat = AsyncMock(
            side_effect=ProviderUnavailableError("ollama", "Failed")
        )
        mock_gemini.chat = AsyncMock(
            side_effect=ProviderUnavailableError("gemini", "Failed")
        )
        mock_openrouter.chat = AsyncMock(
            side_effect=ProviderUnavailableError("openrouter", "Failed")
        )
        mock_claude.chat = AsyncMock(
            side_effect=ProviderUnavailableError("claude", "Failed")
        )

        messages = [Message(role="user", content="Hello")]
        mock_score = MagicMock()
        mock_score.total = 1.0

        with pytest.raises(ProviderUnavailableError) as exc_info:
            await router.chat_with_fallback(messages, difficulty_score=mock_score)

        assert "All providers failed" in str(exc_info.value)


class TestFallbackChain:
    """Tests for fallback chain building."""

    async def test_local_fallback_chain(self, router, monkeypatch):
        """Test fallback chain starting from local tier."""
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.claude_api_key", "test-key")

        router._ollama_healthy = True

        mock_score = MagicMock()
        mock_score.total = 1.0

        decision = await router.route("Hello", difficulty_score=mock_score)
        chain = router._build_fallback_chain(decision)

        # Should be: Ollama -> Gemini -> OpenRouter -> Claude
        assert len(chain) == 4
        assert chain[0][0].name == "ollama"
        assert chain[1][0].name == "gemini"
        assert chain[2][0].name == "openrouter"
        assert chain[3][0].name == "claude"

    async def test_primary_fallback_chain(self, router, monkeypatch):
        """Test fallback chain starting from primary (Gemini) tier."""
        monkeypatch.setattr("src.llm.router.settings.simple_threshold", 3.0)
        monkeypatch.setattr("src.llm.router.settings.complex_threshold", 4.0)
        monkeypatch.setattr("src.llm.router.settings.gemini_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.openrouter_api_key", "test-key")
        monkeypatch.setattr("src.llm.router.settings.claude_api_key", "test-key")

        router._ollama_healthy = True

        mock_score = MagicMock()
        mock_score.total = 5.0  # Complex query

        decision = await router.route("Complex task", difficulty_score=mock_score)
        chain = router._build_fallback_chain(decision)

        # Should be: Gemini -> OpenRouter -> Claude -> Ollama
        assert len(chain) == 4
        assert chain[0][0].name == "gemini"
        assert chain[1][0].name == "openrouter"
        assert chain[2][0].name == "claude"
        assert chain[3][0].name == "ollama"
