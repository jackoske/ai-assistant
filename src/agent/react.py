"""ReactAgent: LLM-driven tool chaining with ReAct loop."""

import asyncio
import logging
from dataclasses import dataclass, field

from src.config import settings
from src.llm.base import LLMResponse, Message
from src.llm.router import LLMRouter
from src.tools.registry import ToolRegistry

from .parser import parse_llm_output
from .prompts import build_react_prompt
from .workflows import WorkflowMatcher

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    """Result from a ReAct agent run."""

    answer: str
    iterations: int
    tool_calls: list[dict] = field(default_factory=list)
    llm_response: LLMResponse | None = None
    routing_decision: object | None = None


class ReactAgent:
    """Execute an LLM-driven ReAct loop.

    The LLM outputs [TOOL: name] argument to call tools, and
    [ANSWER] to provide a final response. The agent runs up to
    max_iterations tool calls before forcing a final answer.
    """

    def __init__(
        self,
        llm_router: LLMRouter,
        tool_registry: ToolRegistry,
        max_iterations: int | None = None,
        timeout_seconds: float | None = None,
        workflow_matcher: WorkflowMatcher | None = None,
    ):
        self.llm_router = llm_router
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations or settings.react_max_iterations
        self.timeout_seconds = timeout_seconds or settings.react_timeout_seconds
        self.workflow_matcher = workflow_matcher or WorkflowMatcher()

    def _is_ollama_likely(self, difficulty_score) -> bool:
        """Check if Ollama is the likely provider based on difficulty score."""
        if difficulty_score is None:
            return False
        score_value = difficulty_score.total if difficulty_score else 0.0
        return (
            score_value < settings.simple_threshold
            and self.llm_router._ollama_healthy is not False
        )

    def _build_ollama_kwargs(self) -> dict:
        """Build Ollama-specific kwargs for structured output."""
        kwargs = {}
        if settings.ollama_use_structured_output:
            from .schemas import get_react_json_schema

            kwargs["format"] = get_react_json_schema()
        else:
            kwargs["format"] = "json"
        kwargs["stop"] = ["User:", "Assistant:"]
        kwargs["temperature"] = settings.ollama_react_temperature
        return kwargs

    async def run(
        self,
        messages: list[Message],
        system_prompt: str,
        difficulty_score=None,
    ) -> AgentResult:
        """Run the ReAct loop.

        Args:
            messages: Conversation messages (including current user message).
            system_prompt: Base system prompt (will be augmented with ReAct suffix).
            difficulty_score: Optional difficulty score for routing.

        Returns:
            AgentResult with the final answer and metadata.
        """
        # Detect workflow from the last user message
        user_message = ""
        for msg in reversed(messages):
            if msg.role == "user":
                user_message = msg.content
                break

        workflow = self.workflow_matcher.match(user_message)
        if workflow:
            logger.info(f"Workflow matched: {workflow.name}")

        # Build the tool-augmented system prompt (with optional workflow hint)
        all_tools = self.tool_registry.list_tools()
        tool_desc = self.tool_registry.tool_descriptions(all_tools, include_commands=False)
        effective_max = self.max_iterations + (workflow.extra_iterations if workflow else 0)

        # Only use JSON mode when Ollama is the expected provider
        ollama_target = self._is_ollama_likely(difficulty_score)
        use_json = settings.ollama_use_json_mode and ollama_target

        react_prompt = system_prompt + build_react_prompt(
            tool_desc,
            effective_max,
            workflow,
            json_mode=use_json,
            compact=use_json,  # Use compact prompt for small local models
        )

        # Working copy of messages — we append tool results as we go
        working_messages = list(messages)
        tool_calls_log: list[dict] = []

        try:
            return await asyncio.wait_for(
                self._loop(
                    working_messages,
                    react_prompt,
                    difficulty_score,
                    tool_calls_log,
                    effective_max,
                    use_json_mode=use_json,
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("ReAct loop timed out")
            # Return whatever we have
            if tool_calls_log:
                last_tool = tool_calls_log[-1]
                return AgentResult(
                    answer=f"I ran out of time, but here's what I found:\n{last_tool.get('result', 'No results yet.')}",
                    iterations=len(tool_calls_log),
                    tool_calls=tool_calls_log,
                )
            return AgentResult(answer="Request timed out. Please try again.", iterations=0)

    async def _loop(
        self,
        working_messages: list[Message],
        react_prompt: str,
        difficulty_score,
        tool_calls_log: list[dict],
        max_iterations: int | None = None,
        use_json_mode: bool = False,
    ) -> AgentResult:
        """Inner ReAct loop."""
        effective_max = max_iterations or self.max_iterations

        # Build provider-specific kwargs (only for Ollama)
        kwargs = {}
        if use_json_mode and self._is_ollama_likely(difficulty_score):
            kwargs = self._build_ollama_kwargs()

        for iteration in range(effective_max):
            # Call LLM
            response, decision = await self.llm_router.chat_with_fallback(
                messages=working_messages,
                system_prompt=react_prompt,
                difficulty_score=difficulty_score,
                **kwargs,
            )

            # Parse the response
            parsed = parse_llm_output(response.content)

            if parsed.is_final:
                return AgentResult(
                    answer=parsed.answer or response.content,
                    iterations=iteration + 1,
                    tool_calls=tool_calls_log,
                    llm_response=response,
                    routing_decision=decision,
                )

            if parsed.is_tool_call:
                tool_call = parsed.tool_call
                assert tool_call is not None

                logger.info(f"ReAct iteration {iteration + 1}: calling {tool_call.name}")

                # Execute tool
                result = await self.tool_registry.execute_tool(
                    tool_call.name, tool_call.argument
                )

                tool_calls_log.append({
                    "tool": tool_call.name,
                    "argument": tool_call.argument,
                    "result": result,
                    "iteration": iteration + 1,
                })

                # Add LLM output and tool result back into conversation
                working_messages.append(Message(role="assistant", content=response.content))
                working_messages.append(
                    Message(role="user", content=f"[TOOL RESULT: {tool_call.name}]\n{result}")
                )
            else:
                # No tool call and no [ANSWER] tag

                if use_json_mode:
                    # JSON didn't have 'tool' or 'answer' — ask LLM to fix
                    logger.warning(f"Invalid JSON from LLM: {response.content}")
                    working_messages.append(Message(role="assistant", content=response.content))
                    working_messages.append(
                        Message(
                            role="user",
                            content="Error: Invalid JSON format. You MUST provide either a 'tool' or an 'answer' key in your JSON object.",
                        )
                    )
                    continue

                # In text mode, treat entire output as final answer
                return AgentResult(
                    answer=parsed.answer or response.content,
                    iterations=iteration + 1,
                    tool_calls=tool_calls_log,
                    llm_response=response,
                    routing_decision=decision,
                )

        # Exhausted iterations — ask LLM for final answer
        working_messages.append(
            Message(
                role="user",
                content="You've used all available tool calls. Please provide your final answer now using [ANSWER].",
            )
        )
        response, decision = await self.llm_router.chat_with_fallback(
            messages=working_messages,
            system_prompt=react_prompt,
            difficulty_score=difficulty_score,
            **kwargs,
        )
        parsed = parse_llm_output(response.content)

        return AgentResult(
            answer=parsed.answer or response.content,
            iterations=effective_max,
            tool_calls=tool_calls_log,
            llm_response=response,
            routing_decision=decision,
        )
