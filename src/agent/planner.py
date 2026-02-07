"""PlanManager: LLM creates structured plans and executes steps via ReactAgent."""

import json
import logging

from src.config import settings
from src.llm.base import LLMResponse, Message
from src.llm.router import LLMRouter
from src.memory.database import DatabaseManager
from src.tools.registry import ToolRegistry

from .plan_models import Plan, PlanStep
from .react import ReactAgent

logger = logging.getLogger(__name__)

PLAN_PROMPT = """Create a step-by-step plan to accomplish the following goal.
Return ONLY a JSON array of step descriptions, like:
["Step 1 description", "Step 2 description", ...]

Keep it to {max_steps} steps or fewer. Each step should be actionable.

Goal: {goal}

Plan (JSON array):"""


class PlanManager:
    """Manages multi-step plans with persistent tracking and execution."""

    def __init__(
        self,
        db: DatabaseManager,
        llm_router: LLMRouter,
        tool_registry: ToolRegistry,
    ):
        self.db = db
        self.llm_router = llm_router
        self.tool_registry = tool_registry

    async def create_plan(self, user_id: int, goal: str) -> Plan:
        """Create a new plan by asking the LLM to break down the goal."""
        if not settings.planning_enabled:
            raise RuntimeError("Planning is disabled")

        # Ask LLM to create plan steps
        prompt = PLAN_PROMPT.format(goal=goal, max_steps=settings.planning_max_steps)
        response, _ = await self.llm_router.chat_with_fallback(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,
        )

        # Parse JSON steps from response
        steps_text = self._parse_plan_json(response.content)

        # Store plan in DB
        cursor = await self.db.execute(
            "INSERT INTO plans (user_id, goal) VALUES (?, ?)",
            (user_id, goal),
        )
        await self.db.commit()
        plan_id = cursor.lastrowid
        assert plan_id is not None

        # Store steps
        steps = []
        for i, desc in enumerate(steps_text, 1):
            await self.db.execute(
                "INSERT INTO plan_steps (plan_id, step_number, description) VALUES (?, ?, ?)",
                (plan_id, i, desc),
            )
            steps.append(PlanStep(id=0, plan_id=plan_id, step_number=i, description=desc))
        await self.db.commit()

        plan = Plan(id=plan_id, user_id=user_id, goal=goal, steps=steps)
        logger.info(f"Created plan {plan_id} with {len(steps)} steps for user {user_id}")
        return plan

    async def get_active_plan(self, user_id: int) -> Plan | None:
        """Get the active plan for a user."""
        row = await self.db.fetch_one(
            "SELECT * FROM plans WHERE user_id = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
            (user_id,),
        )
        if not row:
            return None

        return await self._load_plan(row)

    async def execute_next_step(self, plan: Plan) -> PlanStep | None:
        """Execute the next pending step in a plan using ReactAgent."""
        next_step = None
        for step in plan.steps:
            if step.status == "pending":
                next_step = step
                break

        if not next_step:
            return None

        # Mark as in_progress
        await self.db.execute(
            "UPDATE plan_steps SET status = 'in_progress' WHERE plan_id = ? AND step_number = ?",
            (plan.id, next_step.step_number),
        )
        await self.db.commit()

        # Execute via ReactAgent
        agent = ReactAgent(self.llm_router, self.tool_registry)
        context_msg = (
            f"You are executing step {next_step.step_number} of a plan.\n"
            f"Overall goal: {plan.goal}\n"
            f"Current step: {next_step.description}\n\n"
            f"Execute this step and report the result."
        )

        try:
            result = await agent.run(
                messages=[Message(role="user", content=context_msg)],
                system_prompt="You are a task execution agent. Complete the given step.",
            )
            next_step.status = "completed"
            next_step.result = result.answer
        except Exception as e:
            logger.error(f"Step execution failed: {e}")
            next_step.status = "failed"
            next_step.result = f"Error: {e}"

        # Update step in DB
        await self.db.execute(
            "UPDATE plan_steps SET status = ?, result = ? WHERE plan_id = ? AND step_number = ?",
            (next_step.status, next_step.result, plan.id, next_step.step_number),
        )
        await self.db.commit()

        # Check if plan is complete
        all_done = all(s.is_done for s in plan.steps)
        if all_done:
            await self.db.execute(
                "UPDATE plans SET status = 'completed' WHERE id = ?",
                (plan.id,),
            )
            await self.db.commit()

        return next_step

    async def cancel_plan(self, plan_id: int, user_id: int) -> bool:
        """Cancel an active plan."""
        cursor = await self.db.execute(
            "UPDATE plans SET status = 'cancelled' WHERE id = ? AND user_id = ? AND status = 'active'",
            (plan_id, user_id),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    def _parse_plan_json(self, text: str) -> list[str]:
        """Parse JSON array of step descriptions from LLM output."""
        # Try to find JSON array in the response
        text = text.strip()

        # Try direct parse
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(s) for s in parsed[:settings.planning_max_steps]]
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code block
        import re

        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, list):
                    return [str(s) for s in parsed[:settings.planning_max_steps]]
            except json.JSONDecodeError:
                pass

        # Try to find array in text
        array_match = re.search(r"\[.*\]", text, re.DOTALL)
        if array_match:
            try:
                parsed = json.loads(array_match.group())
                if isinstance(parsed, list):
                    return [str(s) for s in parsed[:settings.planning_max_steps]]
            except json.JSONDecodeError:
                pass

        # Fallback: split by numbered lines
        lines = []
        for line in text.split("\n"):
            line = line.strip()
            match = re.match(r"^\d+[\.\)]\s*(.+)", line)
            if match:
                lines.append(match.group(1))

        return lines[:settings.planning_max_steps] if lines else [text[:200]]

    async def _load_plan(self, row) -> Plan:
        """Load a plan with its steps from a DB row."""
        plan_id = row["id"]
        step_rows = await self.db.fetch_all(
            "SELECT * FROM plan_steps WHERE plan_id = ? ORDER BY step_number",
            (plan_id,),
        )
        steps = [
            PlanStep(
                id=sr["id"],
                plan_id=plan_id,
                step_number=sr["step_number"],
                description=sr["description"],
                status=sr["status"],
                result=sr["result"] or "",
                created_at=sr["created_at"],
            )
            for sr in step_rows
        ]
        return Plan(
            id=plan_id,
            user_id=row["user_id"],
            goal=row["goal"],
            status=row["status"],
            steps=steps,
            created_at=row["created_at"],
        )
