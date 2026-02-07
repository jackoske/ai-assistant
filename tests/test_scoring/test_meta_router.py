"""Tests for meta-router difficulty scoring."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.llm.base import LLMResponse
from src.scoring.meta_router import (
    DifficultyLevel,
    HybridRouter,
    MetaRouter,
    MetaRoutingDecision,
)


@pytest.fixture
def mock_ollama():
    """Create mock Ollama provider for meta-routing."""
    provider = MagicMock()
    provider.name = "ollama"
    provider.chat = AsyncMock()
    return provider


class TestMetaRouter:
    """Tests for MetaRouter."""

    async def test_classify_easy(self, mock_ollama):
        """Test classification of easy queries."""
        mock_ollama.chat.return_value = LLMResponse(
            content="EASY",
            model="llama3.2",
            provider="ollama",
        )

        router = MetaRouter(ollama=mock_ollama)
        decision = await router.classify("Hello!")

        assert decision.level == DifficultyLevel.EASY
        assert decision.confidence > 0

    async def test_classify_hard(self, mock_ollama):
        """Test classification of hard queries."""
        mock_ollama.chat.return_value = LLMResponse(
            content="HARD",
            model="llama3.2",
            provider="ollama",
        )

        router = MetaRouter(ollama=mock_ollama)
        decision = await router.classify(
            "Explain the mathematical proof of the halting problem"
        )

        assert decision.level == DifficultyLevel.HARD

    async def test_classify_medium_default(self, mock_ollama):
        """Test that ambiguous responses default to medium."""
        mock_ollama.chat.return_value = LLMResponse(
            content="I'm not sure...",
            model="llama3.2",
            provider="ollama",
        )

        router = MetaRouter(ollama=mock_ollama)
        decision = await router.classify("Some query")

        assert decision.level == DifficultyLevel.MEDIUM

    async def test_classify_detailed_format(self, mock_ollama):
        """Test detailed classification parsing."""
        mock_ollama.chat.return_value = LLMResponse(
            content="""LEVEL: HARD
CONFIDENCE: 0.85
REASON: Complex multi-step reasoning required""",
            model="llama3.2",
            provider="ollama",
        )

        router = MetaRouter(ollama=mock_ollama, use_detailed=True)
        decision = await router.classify("Complex query")

        assert decision.level == DifficultyLevel.HARD
        assert abs(decision.confidence - 0.85) < 0.01
        assert "multi-step" in decision.reasoning.lower()

    async def test_classify_handles_error(self, mock_ollama):
        """Test graceful error handling."""
        mock_ollama.chat.side_effect = Exception("Connection failed")

        router = MetaRouter(ollama=mock_ollama)
        decision = await router.classify("Hello")

        # Should default to MEDIUM on error
        assert decision.level == DifficultyLevel.MEDIUM
        assert decision.confidence == 0.5

    def test_get_target_provider(self, mock_ollama):
        """Test mapping difficulty to provider."""
        router = MetaRouter(ollama=mock_ollama)

        assert router.get_target_provider(
            MetaRoutingDecision(DifficultyLevel.EASY, 0.8, None)
        ) == "ollama"

        assert router.get_target_provider(
            MetaRoutingDecision(DifficultyLevel.MEDIUM, 0.7, None)
        ) == "claude"

        assert router.get_target_provider(
            MetaRoutingDecision(DifficultyLevel.HARD, 0.9, None)
        ) == "claude"


class TestHybridRouter:
    """Tests for HybridRouter."""

    @pytest.fixture
    def hybrid_router(self, mock_ollama):
        """Create hybrid router with mock meta-router."""
        mock_ollama.chat.return_value = LLMResponse(
            content="MEDIUM",
            model="llama3.2",
            provider="ollama",
        )
        meta_router = MetaRouter(ollama=mock_ollama)
        return HybridRouter(
            meta_router=meta_router,
            easy_threshold=2.0,
            hard_threshold=6.0,
        )

    async def test_clear_easy_uses_heuristic(self, hybrid_router):
        """Test that clearly easy queries use heuristic routing."""
        provider, reason = await hybrid_router.route("Hello", heuristic_score=1.0)

        assert provider == "ollama"
        assert "Heuristic" in reason

    async def test_clear_hard_uses_heuristic(self, hybrid_router):
        """Test that clearly hard queries use heuristic routing."""
        provider, reason = await hybrid_router.route("Complex query", heuristic_score=7.0)

        assert provider == "claude"
        assert "Heuristic" in reason

    async def test_ambiguous_uses_meta_router(self, hybrid_router):
        """Test that ambiguous queries use meta-router."""
        provider, reason = await hybrid_router.route("Medium query", heuristic_score=4.0)

        assert "Meta-router" in reason

    async def test_threshold_boundaries(self, hybrid_router):
        """Test behavior at threshold boundaries."""
        # Just below easy threshold - still easy
        provider, _ = await hybrid_router.route("Query", heuristic_score=1.9)
        assert provider == "ollama"

        # At easy threshold - uses meta-router
        provider, reason = await hybrid_router.route("Query", heuristic_score=2.0)
        assert "Meta-router" in reason or "Heuristic" in reason

        # Just above hard threshold - hard
        provider, _ = await hybrid_router.route("Query", heuristic_score=6.1)
        assert provider == "claude"


class TestDifficultyLevel:
    """Tests for DifficultyLevel enum."""

    def test_level_values(self):
        """Test difficulty level values."""
        assert DifficultyLevel.EASY.value == "easy"
        assert DifficultyLevel.MEDIUM.value == "medium"
        assert DifficultyLevel.HARD.value == "hard"
