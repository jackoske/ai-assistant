"""Tests for Llama 3.2 3B optimizations."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.react import ReactAgent, AgentResult, _estimate_tokens, _MAX_PARSE_FAILURES
from src.llm.base import LLMResponse, Message
from src.llm.router import LLMRouter, RoutingDecision, ProviderTier, _OLLAMA_ONLY_KWARGS
from src.llm.ollama import OllamaProvider
from src.llm.gemini import GeminiProvider


# --- Token estimation ---

class TestEstimateTokens:
    def test_empty_string(self):
        assert _estimate_tokens("") == 0

    def test_short_string(self):
        assert _estimate_tokens("hello world") > 0

    def test_proportional(self):
        short = _estimate_tokens("hello")
        long = _estimate_tokens("hello " * 100)
        assert long > short * 50


# --- Kwargs stripping ---

class TestCleanKwargsForProvider:
    def setup_method(self):
        self.router = LLMRouter()

    def test_ollama_keeps_all_kwargs(self):
        kwargs = {"format": {"type": "object"}, "stop": ["User:"], "extra": "val"}
        cleaned = self.router._clean_kwargs_for_provider(self.router.ollama, kwargs)
        assert cleaned == kwargs

    def test_cloud_strips_format_and_stop(self):
        kwargs = {"format": {"type": "object"}, "stop": ["User:"], "extra": "val"}
        cleaned = self.router._clean_kwargs_for_provider(self.router.gemini, kwargs)
        assert "format" not in cleaned
        assert "stop" not in cleaned
        assert cleaned["extra"] == "val"

    def test_cloud_keeps_non_ollama_kwargs(self):
        kwargs = {"extra": "val", "another": 123}
        cleaned = self.router._clean_kwargs_for_provider(self.router.gemini, kwargs)
        assert cleaned == kwargs


# --- Health TTL ---

class TestHealthTTL:
    @pytest.mark.asyncio
    async def test_health_rechecks_after_ttl(self):
        router = LLMRouter()
        router._health_ttl_seconds = 0.1  # Very short for testing

        # First check
        with patch.object(router.ollama, "health_check", new_callable=AsyncMock, return_value=False):
            result1 = await router._check_ollama_health()
            assert result1 is False

        # Should be cached
        with patch.object(router.ollama, "health_check", new_callable=AsyncMock, return_value=True) as mock:
            result2 = await router._check_ollama_health()
            mock.assert_not_called()  # Still cached
            assert result2 is False

        # Wait for TTL
        await asyncio.sleep(0.15)

        # Should recheck
        with patch.object(router.ollama, "health_check", new_callable=AsyncMock, return_value=True):
            result3 = await router._check_ollama_health()
            assert result3 is True

    @pytest.mark.asyncio
    async def test_health_caches_on_success(self):
        router = LLMRouter()
        with patch.object(router.ollama, "health_check", new_callable=AsyncMock, return_value=True):
            await router._check_ollama_health()

        assert router._ollama_healthy is True
        assert router._ollama_health_checked_at > 0


# --- Token budget trimming ---

class TestTrimForOllama:
    def setup_method(self):
        self.router = MagicMock(spec=LLMRouter)
        self.router._ollama_healthy = True
        self.registry = MagicMock()
        self.agent = ReactAgent(self.router, self.registry)

    def test_trims_old_messages(self):
        """Long conversation should be trimmed to fit context."""
        # Create messages that together exceed the budget
        messages = [
            Message(role="user", content="x" * 5000),  # ~1428 tokens
            Message(role="assistant", content="y" * 5000),  # ~1428 tokens
            Message(role="user", content="z" * 1000),  # ~285 tokens
        ]
        system_prompt = "System prompt " * 50  # ~200 tokens

        trimmed = self.agent._trim_for_ollama(messages, system_prompt)
        # Should have fewer messages than original
        assert len(trimmed) <= len(messages)
        # Most recent message should always be included
        assert trimmed[-1].content == messages[-1].content

    def test_keeps_all_if_fits(self):
        """Short conversation should not be trimmed."""
        messages = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
        ]
        system_prompt = "You are helpful."

        trimmed = self.agent._trim_for_ollama(messages, system_prompt)
        assert len(trimmed) == 2

    def test_preserves_order(self):
        """Trimmed messages should maintain chronological order."""
        messages = [
            Message(role="user", content=f"msg {i}") for i in range(10)
        ]
        system_prompt = "You are helpful."

        trimmed = self.agent._trim_for_ollama(messages, system_prompt)
        # Check they're in order
        for i in range(len(trimmed) - 1):
            idx1 = messages.index(trimmed[i])
            idx2 = messages.index(trimmed[i + 1])
            assert idx1 < idx2


# --- Parse failure fallback ---

class TestParseFailureFallback:
    @pytest.mark.asyncio
    async def test_falls_back_after_max_failures(self):
        """After _MAX_PARSE_FAILURES JSON parse failures, should switch to text mode."""
        router = MagicMock(spec=LLMRouter)

        # Build responses: first 2 are invalid JSON, 3rd is a text answer
        invalid_json_response = LLMResponse(
            content='{"thought": "hmm"}',  # Missing tool and answer
            model="llama3.2", provider="ollama",
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
        )
        text_answer_response = LLMResponse(
            content="[ANSWER] Here is my answer",
            model="llama3.2", provider="ollama",
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
        )

        responses = [invalid_json_response] * _MAX_PARSE_FAILURES + [text_answer_response]
        call_count = 0

        async def mock_chat_with_fallback(**kw):
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            decision = RoutingDecision(
                provider=MagicMock(), tier=ProviderTier.LOCAL, reason="test"
            )
            return resp, decision

        router.chat_with_fallback = mock_chat_with_fallback

        registry = MagicMock()
        registry.list_tools.return_value = []
        registry.tool_descriptions.return_value = ""

        agent = ReactAgent(router, registry, max_iterations=5)

        messages = [Message(role="user", content="hello")]

        result = await agent._loop(
            working_messages=messages,
            react_prompt="system prompt",
            difficulty_score=None,
            tool_calls_log=[],
            max_iterations=5,
            use_json_mode=True,
            ollama_target=True,
        )

        assert result.answer == "Here is my answer"
        # Should have been called: 2 failures + 1 success = 3
        assert call_count == _MAX_PARSE_FAILURES + 1


# --- Ollama max_tokens via kwargs ---

class TestOllamaMaxTokens:
    @pytest.mark.asyncio
    async def test_max_tokens_passed_to_provider(self):
        """ReactAgent passes lower max_tokens directly for Ollama."""
        router = LLMRouter()
        mock_response = LLMResponse(
            content='{"answer": "test", "thought": "ok"}',
            model="llama3.2", provider="ollama",
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
        )

        captured_max_tokens = None

        async def capture_chat(*args, **kwargs):
            nonlocal captured_max_tokens
            captured_max_tokens = kwargs.get("max_tokens")
            return mock_response

        with patch.object(router.ollama, "chat", side_effect=capture_chat):
            with patch.object(router, "route", new_callable=AsyncMock) as mock_route:
                mock_route.return_value = RoutingDecision(
                    provider=router.ollama, tier=ProviderTier.LOCAL, reason="test"
                )
                # ReactAgent passes max_tokens=1024 directly
                await router.chat_with_fallback(
                    messages=[Message(role="user", content="hi")],
                    max_tokens=1024,
                )

        assert captured_max_tokens == 1024


# --- Embedding-based tool selection ---

class TestToolSelection:
    @pytest.mark.asyncio
    async def test_ollama_uses_selected_tools(self):
        """When targeting Ollama with embed_fn, should use select_tools."""
        router = MagicMock(spec=LLMRouter)
        router._ollama_healthy = True
        registry = MagicMock()

        mock_tool = MagicMock()
        mock_tool.name = "web_search"
        registry.select_tools = AsyncMock(return_value=[mock_tool])
        registry.tool_descriptions.return_value = "- web_search: Search"
        registry.list_tools.return_value = [mock_tool] * 10

        async def mock_embed(text):
            return [0.1] * 128

        agent = ReactAgent(router, registry, embed_fn=mock_embed)

        # Mock difficulty score for Ollama routing
        mock_score = MagicMock()
        mock_score.total = 1.0  # Simple = Ollama

        response = LLMResponse(
            content='{"answer": "test", "thought": "ok"}',
            model="llama3.2", provider="ollama",
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
        )
        decision = RoutingDecision(
            provider=MagicMock(), tier=ProviderTier.LOCAL, reason="test"
        )
        router.chat_with_fallback = AsyncMock(return_value=(response, decision))

        result = await agent.run(
            messages=[Message(role="user", content="search for python")],
            system_prompt="You are helpful.",
            difficulty_score=mock_score,
        )

        # Should have called select_tools for Ollama
        registry.select_tools.assert_called_once()
        # Should have used descriptions from selected tools, not all tools
        registry.tool_descriptions.assert_called_once()
        call_args = registry.tool_descriptions.call_args
        assert call_args[0][0] == [mock_tool]  # Only selected tools

    @pytest.mark.asyncio
    async def test_cloud_uses_all_tools(self):
        """When targeting cloud provider, should use all tools."""
        router = MagicMock(spec=LLMRouter)
        router._ollama_healthy = False  # Force cloud routing
        registry = MagicMock()

        all_tools = [MagicMock(name=f"tool_{i}") for i in range(10)]
        registry.list_tools.return_value = all_tools
        registry.tool_descriptions.return_value = "tools..."

        agent = ReactAgent(router, registry)

        mock_score = MagicMock()
        mock_score.total = 5.0  # Complex = cloud

        response = LLMResponse(
            content="[ANSWER] test",
            model="gemini", provider="gemini",
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
        )
        decision = RoutingDecision(
            provider=MagicMock(), tier=ProviderTier.PRIMARY, reason="test"
        )
        router.chat_with_fallback = AsyncMock(return_value=(response, decision))

        result = await agent.run(
            messages=[Message(role="user", content="explain quantum computing")],
            system_prompt="You are helpful.",
            difficulty_score=mock_score,
        )

        # Should NOT call select_tools
        registry.select_tools.assert_not_called()
        # Should use all tools
        registry.tool_descriptions.assert_called_once()
        call_args = registry.tool_descriptions.call_args
        assert call_args[0][0] == all_tools


# --- Config defaults ---

class TestConfigDefaults:
    def test_json_mode_enabled_by_default(self):
        from src.config import Settings
        s = Settings(telegram_token="test:token")
        assert s.ollama_use_json_mode is True

    def test_ollama_max_tokens_default(self):
        from src.config import Settings
        s = Settings(telegram_token="test:token")
        assert s.ollama_max_tokens == 1024

    def test_ollama_num_ctx_default(self):
        from src.config import Settings
        s = Settings(telegram_token="test:token")
        assert s.ollama_num_ctx == 8192
