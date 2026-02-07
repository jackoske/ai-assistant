"""Tests for the plan manager."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.agent.planner import PlanManager
from src.agent.plan_models import Plan, PlanStep
from src.llm.base import LLMResponse, Message
from src.memory.database import DatabaseManager
from src.tools.registry import ToolRegistry


@pytest.fixture
async def plan_db():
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
def mock_router():
    router = MagicMock()
    router.chat_with_fallback = AsyncMock(
        return_value=(
            LLMResponse(
                content='["Research the topic", "Draft outline", "Write content"]',
                model="test",
                provider="test",
            ),
            MagicMock(),
        )
    )
    return router


@pytest.fixture
def mock_registry():
    registry = ToolRegistry()
    return registry


@pytest.fixture
async def plan_manager(plan_db, mock_router, mock_registry):
    return PlanManager(plan_db, mock_router, mock_registry)


class TestCreatePlan:
    async def test_create_plan(self, plan_manager):
        plan = await plan_manager.create_plan(1, "Write an article")
        assert plan.goal == "Write an article"
        assert len(plan.steps) == 3
        assert plan.steps[0].description == "Research the topic"

    async def test_plan_persists(self, plan_manager):
        await plan_manager.create_plan(1, "Build an app")
        plan = await plan_manager.get_active_plan(1)
        assert plan is not None
        assert plan.goal == "Build an app"


class TestGetActivePlan:
    async def test_no_active_plan(self, plan_manager):
        plan = await plan_manager.get_active_plan(1)
        assert plan is None


class TestCancelPlan:
    async def test_cancel(self, plan_manager):
        plan = await plan_manager.create_plan(1, "Test")
        cancelled = await plan_manager.cancel_plan(plan.id, 1)
        assert cancelled is True

        active = await plan_manager.get_active_plan(1)
        assert active is None

    async def test_cancel_nonexistent(self, plan_manager):
        cancelled = await plan_manager.cancel_plan(999, 1)
        assert cancelled is False


class TestParsePlanJSON:
    def test_parse_json_array(self, plan_manager):
        steps = plan_manager._parse_plan_json('["Step 1", "Step 2"]')
        assert steps == ["Step 1", "Step 2"]

    def test_parse_code_block(self, plan_manager):
        text = '```json\n["Step 1", "Step 2"]\n```'
        steps = plan_manager._parse_plan_json(text)
        assert steps == ["Step 1", "Step 2"]

    def test_parse_numbered_list(self, plan_manager):
        text = "1. Step one\n2. Step two\n3. Step three"
        steps = plan_manager._parse_plan_json(text)
        assert len(steps) == 3
        assert "Step one" in steps[0]


class TestPlanFormat:
    def test_format_status(self):
        plan = Plan(
            id=1,
            user_id=1,
            goal="Test goal",
            steps=[
                PlanStep(id=1, plan_id=1, step_number=1, description="Do A", status="completed"),
                PlanStep(id=2, plan_id=1, step_number=2, description="Do B", status="pending"),
            ],
        )
        status = plan.format_status()
        assert "[x]" in status
        assert "[ ]" in status
        assert "Test goal" in status
        assert plan.progress == "1/2"
