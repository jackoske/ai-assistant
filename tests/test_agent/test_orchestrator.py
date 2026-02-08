"""Tests for the Orchestrator agent."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.orchestrator import Orchestrator, OrchestratorStep, OrchestratorResult
from src.llm.base import LLMResponse, Message
from src.tools.registry import Tool, ToolRegistry


@pytest.fixture
def tool_registry():
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="web_search",
            description="Search the web",
            function=AsyncMock(return_value="Search result: found info"),
        )
    )
    return registry


@pytest.fixture
def mock_router():
    router = MagicMock()
    router.chat_with_fallback = AsyncMock()
    return router


class TestOrchestratorParsePlan:
    def test_parse_json_array(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        steps = orch._parse_plan(
            '[{"step": 1, "description": "Search", "complexity": "simple", "depends_on": []},'
            '{"step": 2, "description": "Analyze", "complexity": "complex", "depends_on": [1]}]'
        )
        assert len(steps) == 2
        assert steps[0].description == "Search"
        assert steps[0].complexity == "simple"
        assert steps[1].depends_on == [1]

    def test_parse_code_block(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        text = '```json\n[{"step": 1, "description": "Do thing", "complexity": "simple", "depends_on": []}]\n```'
        steps = orch._parse_plan(text)
        assert len(steps) == 1
        assert steps[0].description == "Do thing"

    def test_parse_fallback_single_step(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        steps = orch._parse_plan("This is not valid JSON at all")
        assert len(steps) == 1
        assert steps[0].complexity == "complex"

    def test_parse_string_array(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        steps = orch._parse_plan('["Step one", "Step two"]')
        assert len(steps) == 2
        assert steps[0].description == "Step one"
        assert steps[1].description == "Step two"

    def test_parse_max_steps_limit(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry, max_steps=2)
        steps = orch._parse_plan('["Step 1", "Step 2", "Step 3", "Step 4"]')
        assert len(steps) == 2


class TestOrchestratorBuildContext:
    def test_empty_context(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        ctx = orch._build_accumulated_context("", {})
        assert ctx == "No prior context."

    def test_with_base_and_results(self, mock_router, tool_registry):
        orch = Orchestrator(mock_router, tool_registry)
        ctx = orch._build_accumulated_context("Base info", {1: "Result 1", 2: "Result 2"})
        assert "Base info" in ctx
        assert "[Step 1 result]" in ctx
        assert "[Step 2 result]" in ctx


class TestOrchestratorRun:
    async def test_full_run(self, mock_router, tool_registry):
        """Test the full orchestration pipeline."""
        # Planning response
        plan_response = LLMResponse(
            content='[{"step": 1, "description": "Search for info", "complexity": "simple", "depends_on": []}]',
            model="test",
            provider="test",
        )
        # Agent response (for step execution via ReactAgent)
        agent_answer = LLMResponse(
            content="[ANSWER] Found the information",
            model="test",
            provider="test",
        )
        # Synthesis response
        synth_response = LLMResponse(
            content="Here is the synthesized answer.",
            model="test",
            provider="test",
        )

        mock_router.chat_with_fallback.side_effect = [
            (plan_response, MagicMock()),   # planning
            (agent_answer, MagicMock()),    # step execution
            (synth_response, MagicMock()),  # synthesis
        ]

        orch = Orchestrator(mock_router, tool_registry, timeout=30.0)
        result = await orch.run(goal="Find information", user_id=1)

        assert isinstance(result, OrchestratorResult)
        assert result.answer == "Here is the synthesized answer."
        assert result.steps_completed == 1
        assert result.steps_total == 1
        assert result.elapsed_seconds > 0

    async def test_timeout(self, mock_router, tool_registry):
        """Test that orchestration times out gracefully."""
        import asyncio

        async def slow_response(*args, **kwargs):
            await asyncio.sleep(10)
            return (
                LLMResponse(content="slow", model="test", provider="test"),
                MagicMock(),
            )

        mock_router.chat_with_fallback.side_effect = slow_response

        orch = Orchestrator(mock_router, tool_registry, timeout=0.1)
        result = await orch.run(goal="Slow task", user_id=1)

        assert "timed out" in result.answer.lower()

    async def test_progress_callback(self, mock_router, tool_registry):
        """Test that progress callback is called during orchestration."""
        plan_response = LLMResponse(
            content='[{"step": 1, "description": "Do it", "complexity": "simple", "depends_on": []}]',
            model="test",
            provider="test",
        )
        agent_answer = LLMResponse(
            content="[ANSWER] Done",
            model="test",
            provider="test",
        )
        synth_response = LLMResponse(
            content="All done.",
            model="test",
            provider="test",
        )

        mock_router.chat_with_fallback.side_effect = [
            (plan_response, MagicMock()),
            (agent_answer, MagicMock()),
            (synth_response, MagicMock()),
        ]

        progress_updates = []

        async def track_progress(msg: str) -> None:
            progress_updates.append(msg)

        orch = Orchestrator(mock_router, tool_registry, timeout=30.0)
        await orch.run(goal="Test", user_id=1, progress_callback=track_progress)

        assert len(progress_updates) >= 3  # planning, step plan, executing, step done, synthesizing


class TestOrchestratorStepDependencies:
    async def test_dependent_steps_run_in_order(self, mock_router, tool_registry):
        """Steps with dependencies wait for their deps to complete."""
        plan_response = LLMResponse(
            content=(
                '[{"step": 1, "description": "First", "complexity": "simple", "depends_on": []},'
                '{"step": 2, "description": "Second", "complexity": "complex", "depends_on": [1]}]'
            ),
            model="test",
            provider="test",
        )

        call_order = []

        async def mock_chat(*args, **kwargs):
            messages = kwargs.get("messages") or args[0]
            content = messages[-1].content if messages else ""

            if "First" in content:
                call_order.append("step1")
                return (
                    LLMResponse(content="[ANSWER] Step 1 result", model="test", provider="test"),
                    MagicMock(),
                )
            elif "Second" in content:
                call_order.append("step2")
                return (
                    LLMResponse(content="[ANSWER] Step 2 result", model="test", provider="test"),
                    MagicMock(),
                )
            elif "Synthesize" in content or "synthesize" in content or "goal" in content.lower():
                return (
                    LLMResponse(content="Final answer", model="test", provider="test"),
                    MagicMock(),
                )
            else:
                return (
                    LLMResponse(content="[ANSWER] Generic answer", model="test", provider="test"),
                    MagicMock(),
                )

        mock_router.chat_with_fallback.side_effect = [
            (plan_response, MagicMock()),  # planning
        ] + [None] * 10  # placeholder, will be overridden

        # Reset to use our custom function after the planning call
        planning_done = False
        original_side_effect = mock_router.chat_with_fallback.side_effect

        async def routing_chat(*args, **kwargs):
            nonlocal planning_done
            if not planning_done:
                planning_done = True
                return (plan_response, MagicMock())
            return await mock_chat(*args, **kwargs)

        mock_router.chat_with_fallback.side_effect = routing_chat

        orch = Orchestrator(mock_router, tool_registry, timeout=30.0)
        result = await orch.run(goal="Two step task", user_id=1)

        assert result.steps_completed == 2
        # step1 should be called before step2
        step1_idx = call_order.index("step1") if "step1" in call_order else -1
        step2_idx = call_order.index("step2") if "step2" in call_order else -1
        if step1_idx >= 0 and step2_idx >= 0:
            assert step1_idx < step2_idx


class TestOrchestratorDataModels:
    def test_orchestrator_step_defaults(self):
        step = OrchestratorStep(number=1, description="test", complexity="simple")
        assert step.status == "pending"
        assert step.result == ""
        assert step.depends_on == []

    def test_orchestrator_result(self):
        result = OrchestratorResult(
            answer="done",
            steps_completed=2,
            steps_total=3,
            total_tool_calls=5,
            elapsed_seconds=10.5,
        )
        assert result.answer == "done"
        assert result.steps_completed == 2
        assert result.elapsed_seconds == 10.5
