"""Orchestrator: multi-step agentic mode with cloud-model planning + difficulty-based delegation."""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from src.config import settings
from src.llm.base import LLMResponse, Message
from src.llm.router import LLMRouter
from src.memory.database import DatabaseManager
from src.tools.registry import ToolRegistry

from .react import ReactAgent

logger = logging.getLogger(__name__)

PLANNING_PROMPT = """\
You are a planning agent. Break down the following goal into concrete steps.

Return ONLY a JSON array of objects, each with:
- "step": step number (integer starting at 1)
- "description": what to do in this step
- "complexity": "simple" or "complex"
- "depends_on": list of step numbers this depends on (empty list if none)

Keep to {max_steps} steps or fewer. Each step must be actionable.
Order steps so dependencies come first.

Goal: {goal}

Context: {context}

JSON:"""

SYNTHESIS_PROMPT = """\
You executed a multi-step plan. Synthesize the results into a clear, cohesive answer.

Goal: {goal}

Step results:
{step_results}

Provide a final answer that addresses the original goal. Be concise but thorough."""


@dataclass
class OrchestratorStep:
    """A single step in an orchestrated plan."""

    number: int
    description: str
    complexity: str  # "simple" | "complex"
    depends_on: list[int] = field(default_factory=list)
    status: str = "pending"
    result: str = ""


@dataclass
class OrchestratorResult:
    """Result from an orchestrator run."""

    answer: str
    steps_completed: int
    steps_total: int
    total_tool_calls: int
    elapsed_seconds: float


class Orchestrator:
    """Multi-step agentic mode with cloud-model planning and difficulty-based delegation."""

    def __init__(
        self,
        llm_router: LLMRouter,
        tool_registry: ToolRegistry,
        embed_fn: Callable[[str], Awaitable[list[float]]] | None = None,
        db: DatabaseManager | None = None,
        timeout: float | None = None,
        max_steps: int | None = None,
    ):
        self.llm_router = llm_router
        self.tool_registry = tool_registry
        self.embed_fn = embed_fn
        self.db = db
        self.timeout = timeout or settings.agentic_timeout_seconds
        self.max_steps = max_steps or settings.agentic_max_steps

    async def run(
        self,
        goal: str,
        user_id: int,
        context: str = "",
        progress_callback: Callable[[str], Awaitable[None]] | None = None,
    ) -> OrchestratorResult:
        """Run the full orchestration pipeline.

        1. Plan — cloud model creates structured steps
        2. Execute — run sub-agents with dependency awareness
        3. Synthesize — cloud model merges results

        Args:
            goal: The user's high-level goal.
            user_id: Telegram user ID for DB tracking.
            context: Optional extra context for planning.
            progress_callback: Async callable for progress updates.
        """
        start = time.monotonic()

        try:
            return await asyncio.wait_for(
                self._run_inner(goal, user_id, context, progress_callback, start),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - start
            return OrchestratorResult(
                answer=f"Orchestration timed out after {elapsed:.0f}s. Please try a simpler goal.",
                steps_completed=0,
                steps_total=0,
                total_tool_calls=0,
                elapsed_seconds=elapsed,
            )

    async def _run_inner(
        self,
        goal: str,
        user_id: int,
        context: str,
        progress_callback: Callable[[str], Awaitable[None]] | None,
        start: float,
    ) -> OrchestratorResult:
        """Inner orchestration logic."""
        # Step 1: Plan
        if progress_callback:
            await progress_callback("Planning steps...")

        steps = await self._plan(goal, context)

        if progress_callback:
            step_list = "\n".join(f"  {s.number}. {s.description}" for s in steps)
            await progress_callback(f"Plan ({len(steps)} steps):\n{step_list}")

        # Step 2: Execute
        results, total_tool_calls = await self._execute_steps(steps, context, progress_callback)

        # Step 3: Synthesize
        if progress_callback:
            await progress_callback("Synthesizing results...")

        answer = await self._synthesize(goal, steps, results)

        elapsed = time.monotonic() - start
        completed = sum(1 for s in steps if s.status == "completed")

        return OrchestratorResult(
            answer=answer,
            steps_completed=completed,
            steps_total=len(steps),
            total_tool_calls=total_tool_calls,
            elapsed_seconds=elapsed,
        )

    async def _plan(self, goal: str, context: str) -> list[OrchestratorStep]:
        """Ask a cloud model to create structured steps."""
        prompt = PLANNING_PROMPT.format(
            goal=goal,
            context=context or "No additional context.",
            max_steps=self.max_steps,
        )

        response, _ = await self.llm_router.chat_with_fallback(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,
            max_tokens=2048,
        )

        return self._parse_plan(response.content)

    def _parse_plan(self, text: str) -> list[OrchestratorStep]:
        """Parse JSON plan from LLM output."""
        text = text.strip()

        # Try direct parse
        parsed = self._try_parse_json(text)
        if parsed is None:
            # Try extracting from code block
            match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
            if match:
                parsed = self._try_parse_json(match.group(1))

        if parsed is None:
            # Try finding array in text
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                parsed = self._try_parse_json(match.group())

        if parsed is None or not isinstance(parsed, list):
            # Fallback: single step
            logger.warning("Could not parse plan JSON, using single-step fallback")
            return [OrchestratorStep(number=1, description=text[:200], complexity="complex")]

        steps = []
        for i, item in enumerate(parsed[: self.max_steps], 1):
            if isinstance(item, str):
                steps.append(OrchestratorStep(number=i, description=item, complexity="complex"))
            elif isinstance(item, dict):
                steps.append(
                    OrchestratorStep(
                        number=item.get("step", i),
                        description=item.get("description", str(item)),
                        complexity=item.get("complexity", "complex"),
                        depends_on=item.get("depends_on", []),
                    )
                )
        return steps or [OrchestratorStep(number=1, description=text[:200], complexity="complex")]

    def _try_parse_json(self, text: str):
        """Try to parse JSON, return None on failure."""
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return None

    async def _execute_steps(
        self,
        steps: list[OrchestratorStep],
        context: str,
        progress_callback: Callable[[str], Awaitable[None]] | None,
    ) -> tuple[dict[int, str], int]:
        """Execute steps with dependency awareness and parallel execution."""
        results: dict[int, str] = {}
        total_tool_calls = 0
        completed_numbers: set[int] = set()

        while True:
            # Find steps whose dependencies are satisfied
            ready = [
                s
                for s in steps
                if s.status == "pending"
                and all(d in completed_numbers for d in s.depends_on)
            ]

            if not ready:
                break  # No more steps can be executed

            # Run independent steps in parallel
            if progress_callback:
                names = ", ".join(f"step {s.number}" for s in ready)
                await progress_callback(f"Executing {names}...")

            # Build accumulated context from prior results
            accumulated = self._build_accumulated_context(context, results)

            tasks = [self._execute_step(step, accumulated) for step in ready]
            step_results = await asyncio.gather(*tasks, return_exceptions=True)

            for step, result in zip(ready, step_results):
                if isinstance(result, Exception):
                    step.status = "failed"
                    step.result = f"Error: {result}"
                    results[step.number] = step.result
                    logger.error(f"Step {step.number} failed: {result}")
                else:
                    answer, tool_calls = result
                    step.status = "completed"
                    step.result = answer
                    results[step.number] = answer
                    total_tool_calls += tool_calls

                completed_numbers.add(step.number)

                if progress_callback:
                    preview = step.result[:100] + ("..." if len(step.result) > 100 else "")
                    await progress_callback(f"Step {step.number} done: {preview}")

        return results, total_tool_calls

    async def _execute_step(
        self, step: OrchestratorStep, accumulated_context: str
    ) -> tuple[str, int]:
        """Execute a single step using a ReactAgent with difficulty-based routing."""
        from src.scoring.code_analyzer import CodeScore
        from src.scoring.context_scorer import ContextScore
        from src.scoring.difficulty import DifficultyScore
        from src.scoring.text_analyzer import TextScore

        zero_code = CodeScore(block_count=0, cyclomatic_complexity=0.0, debug_request_score=0.0, total=0.0)
        zero_ctx = ContextScore(size_score=0.0, turn_depth_score=0.0, reference_score=0.0, followup_score=0.0, total=0.0)

        # Map complexity to a synthetic difficulty score
        if step.complexity == "simple":
            text = TextScore(keyword_score=0.5, length_score=0.3, readability_score=0.1, question_depth_score=0.1, total=1.0)
            score = DifficultyScore(text_score=text, code_score=zero_code, context_score=zero_ctx, total=1.0)
        else:
            text = TextScore(keyword_score=2.0, length_score=1.0, readability_score=0.5, question_depth_score=0.5, total=4.0)
            score = DifficultyScore(text_score=text, code_score=zero_code, context_score=zero_ctx, total=4.0)

        step_prompt = (
            f"You are executing a sub-task as part of a larger goal.\n"
            f"Sub-task: {step.description}\n\n"
            f"Context from prior steps:\n{accumulated_context}\n\n"
            f"Complete this sub-task and provide the result."
        )

        agent = ReactAgent(
            self.llm_router,
            self.tool_registry,
            embed_fn=self.embed_fn,
        )

        result = await agent.run(
            messages=[Message(role="user", content=step_prompt)],
            system_prompt="You are a focused task execution agent. Complete the given sub-task thoroughly.",
            difficulty_score=score,
        )

        return result.answer, len(result.tool_calls)

    async def _synthesize(
        self, goal: str, steps: list[OrchestratorStep], results: dict[int, str]
    ) -> str:
        """Ask a cloud model to combine all step results into a final answer."""
        step_results_text = ""
        for step in steps:
            result = results.get(step.number, "(no result)")
            step_results_text += f"\nStep {step.number}: {step.description}\nResult: {result}\n"

        prompt = SYNTHESIS_PROMPT.format(goal=goal, step_results=step_results_text)

        response, _ = await self.llm_router.chat_with_fallback(
            messages=[Message(role="user", content=prompt)],
            temperature=0.5,
            max_tokens=4096,
        )

        return response.content

    def _build_accumulated_context(self, base_context: str, results: dict[int, str]) -> str:
        """Build context string from base context and prior step results."""
        parts = []
        if base_context:
            parts.append(base_context)
        for step_num in sorted(results):
            parts.append(f"[Step {step_num} result]: {results[step_num]}")
        return "\n\n".join(parts) if parts else "No prior context."
