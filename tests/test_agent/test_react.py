"""Tests for the ReAct agent."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.react import ReactAgent, AgentResult
from src.llm.base import LLMResponse, Message
from src.tools.registry import Tool, ToolRegistry


@pytest.fixture
def tool_registry():
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="web_search",
            description="Search the web",
            function=AsyncMock(return_value="Search result: Python is great"),
        )
    )
    registry.register(
        Tool(
            name="shell_agent",
            description="Run shell commands",
            function=AsyncMock(return_value="file1.txt\nfile2.txt"),
        )
    )
    return registry


@pytest.fixture
def mock_router():
    router = MagicMock()
    router.chat_with_fallback = AsyncMock()
    return router


class TestReactAgentDirectAnswer:
    async def test_direct_answer_no_tools(self, mock_router, tool_registry):
        """LLM immediately provides an answer without calling tools."""
        mock_router.chat_with_fallback.return_value = (
            LLMResponse(
                content="[ANSWER] Hello! How can I help?",
                model="test",
                provider="test",
            ),
            MagicMock(),
        )

        agent = ReactAgent(mock_router, tool_registry, max_iterations=3, timeout_seconds=10)
        result = await agent.run(
            messages=[Message(role="user", content="Hello")],
            system_prompt="You are helpful.",
        )

        assert result.answer == "Hello! How can I help?"
        assert result.iterations == 1
        assert len(result.tool_calls) == 0


class TestReactAgentToolUse:
    async def test_single_tool_call(self, mock_router, tool_registry):
        """LLM calls one tool then provides answer."""
        mock_router.chat_with_fallback.side_effect = [
            (
                LLMResponse(
                    content="Let me search.\n[TOOL: web_search] python tutorial",
                    model="test",
                    provider="test",
                ),
                MagicMock(),
            ),
            (
                LLMResponse(
                    content="[ANSWER] Based on my search, Python is great!",
                    model="test",
                    provider="test",
                ),
                MagicMock(),
            ),
        ]

        agent = ReactAgent(mock_router, tool_registry, max_iterations=5, timeout_seconds=10)
        result = await agent.run(
            messages=[Message(role="user", content="Tell me about Python")],
            system_prompt="You are helpful.",
        )

        assert result.answer == "Based on my search, Python is great!"
        assert result.iterations == 2
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["tool"] == "web_search"


class TestReactAgentMaxIterations:
    async def test_exhausted_iterations(self, mock_router, tool_registry):
        """Agent exhausts all iterations and is forced to answer."""
        tool_response = LLMResponse(
            content="[TOOL: web_search] more info",
            model="test",
            provider="test",
        )
        final_response = LLMResponse(
            content="[ANSWER] Here's what I found after extensive searching.",
            model="test",
            provider="test",
        )

        # max_iterations=2 means 2 tool calls, then forced answer
        mock_router.chat_with_fallback.side_effect = [
            (tool_response, MagicMock()),
            (tool_response, MagicMock()),
            (final_response, MagicMock()),  # forced final
        ]

        agent = ReactAgent(mock_router, tool_registry, max_iterations=2, timeout_seconds=10)
        result = await agent.run(
            messages=[Message(role="user", content="Search everything")],
            system_prompt="You are helpful.",
        )

        assert "found" in result.answer.lower()
        assert result.iterations == 2


class TestReactAgentToolNotFound:
    async def test_unknown_tool(self, mock_router, tool_registry):
        """Agent tries to call a tool that doesn't exist."""
        mock_router.chat_with_fallback.side_effect = [
            (
                LLMResponse(
                    content="[TOOL: nonexistent_tool] arg",
                    model="test",
                    provider="test",
                ),
                MagicMock(),
            ),
            (
                LLMResponse(
                    content="[ANSWER] Sorry, that tool isn't available.",
                    model="test",
                    provider="test",
                ),
                MagicMock(),
            ),
        ]

        agent = ReactAgent(mock_router, tool_registry, max_iterations=5, timeout_seconds=10)
        result = await agent.run(
            messages=[Message(role="user", content="Do something")],
            system_prompt="You are helpful.",
        )

        assert len(result.tool_calls) == 1
        assert "Error" in result.tool_calls[0]["result"]
