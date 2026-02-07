"""ReAct system prompt suffix with tool list."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows import Workflow

REACT_SUFFIX = """

## Tool Use

You can use tools by outputting a special tag. To call a tool, write:

[TOOL: tool_name] argument

You will receive the tool's result, then you can reason further and call another tool or provide a final answer.

When you have enough information to answer, write:

[ANSWER] your final response to the user

### Available Tools:
{tool_list}
{workflow_hint}
### Rules:
- Call ONE tool at a time, then wait for the result.
- After receiving a tool result, reason about it before calling another tool or answering.
- Use at most {max_iterations} tool calls.
- If a tool fails, try a different approach or answer with what you know.
- Always end with [ANSWER] to provide your final response.
"""


def build_workflow_hint(workflow: Workflow | None) -> str:
    """Format a workflow hint for injection into the system prompt."""
    if not workflow or not workflow.prompt_hint:
        return ""
    return f"\n{workflow.prompt_hint}\n"


def build_react_prompt(
    tool_descriptions: str,
    max_iterations: int = 5,
    workflow: Workflow | None = None,
) -> str:
    """Build the ReAct suffix to append to the system prompt."""
    hint = build_workflow_hint(workflow)
    return REACT_SUFFIX.format(
        tool_list=tool_descriptions,
        max_iterations=max_iterations,
        workflow_hint=hint,
    )
