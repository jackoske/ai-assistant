"""ReAct system prompt suffix with tool list."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows import Workflow

REACT_SUFFIX = (
    "\n\n## Tool Use\n\n"
    "You have access to real tools that execute actions. "
    "To call a tool, you MUST write EXACTLY this format:\n\n"
    "[TOOL: tool_name] argument\n\n"
    "You will then receive the real result from that tool. "
    "After receiving the result, you can call another tool or provide your final answer.\n\n"
    "When you are ready to answer, write EXACTLY:\n\n"
    "[ANSWER] your final response to the user\n\n"
    "### Available Tools:\n"
    "{tool_list}\n\n"
    "### Example\n\n"
    "User: What is the weather in Tokyo?\n"
    "Assistant: I'll search for the current weather in Tokyo.\n"
    "[TOOL: web_search] current weather in Tokyo\n\n"
    "User: [TOOL RESULT: web_search]\n"
    "1. Tokyo weather today - 15C, partly cloudy\n\n"
    "Assistant: Based on the search results, I can now answer.\n"
    "[ANSWER] The current weather in Tokyo is 15C and partly cloudy.\n\n"
    "### End of Example\n\n"
    "{workflow_hint}"
    "### Rules:\n"
    "- Call ONE tool at a time, then wait for the result.\n"
    "- You MUST use the exact format: [TOOL: name] argument\n"
    "- Do NOT output /commands like /imagine or /web. Use [TOOL: name] instead.\n"
    "- NEVER make up or simulate tool results. Wait for the real result.\n"
    "- NEVER say a tool is unavailable. All listed tools above are available.\n"
    "- After receiving a tool result, reason about it before calling another tool or answering.\n"
    "- Use at most {max_iterations} tool calls.\n"
    "- If a tool fails, try a different approach or answer with what you know.\n"
    "- Do NOT output using JSON format. Use standard text.\n"
    "- Always end with [ANSWER] to provide your final response.\n"
    "- **IMPORTANT**: If a tool provides links or sources, you MUST include them in your final answer.\n"
    "- **IMPORTANT**: When summarizing content found via tools, be neutral and objective. Do not refuse to summarize medical, political, or sensitive topics if they are part of the source text.\n"
)

JSON_REACT_SUFFIX = (
    "\n\n## Tool Use (JSON Mode)\n\n"
    "You have access to real tools. You must respond with a JSON object to call a tool or answer.\n"
    "Do not output any text outside of the JSON object.\n\n"
    "### JSON Formats\n\n"
    "1. To call a tool:\n"
    '{{\n'
    '  "tool": "tool_name",\n'
    '  "argument": "argument_value",\n'
    '  "thought": "reasoning for calling this tool"\n'
    '}}\n\n'
    "2. To provide a final answer:\n"
    '{{\n'
    '  "answer": "your final response to the user",\n'
    '  "thought": "reasoning for this answer"\n'
    '}}\n\n'
    "### Available Tools:\n"
    "{tool_list}\n\n"
    "### Example\n"
    '{{\n'
    '  "thought": "I need to check the weather.",\n'
    '  "tool": "web_search",\n'
    '  "argument": "weather in Tokyo"\n'
    '}}\n\n'
    "User: [TOOL RESULT: web_search] Cloudy, 15C\n\n"
    '{{\n'
    '  "thought": "I have the weather info.",\n'
    '  "answer": "It is cloudy and 15C in Tokyo."\n'
    '}}\n\n'
    "{workflow_hint}"
    "### Rules:\n"
    "- Output valid JSON only.\n"
    "- One tool call per turn.\n"
    "- If a tool fails, try a different approach.\n"
    "- **IMPORTANT**: If a tool provides links or sources, you MUST include them in your final answer.\n"
    "- **IMPORTANT**: When summarizing content found via tools, be neutral and objective. Do not refuse to summarize medical, political, or sensitive topics if they are part of the source text.\n"
)


COMPACT_JSON_REACT_SUFFIX = (
    "\n\n## Tools\n"
    "Respond with JSON only. Call a tool or give a final answer.\n\n"
    "Tool call: {{\"tool\": \"name\", \"argument\": \"value\", \"thought\": \"why\"}}\n"
    "Final answer: {{\"answer\": \"response\", \"thought\": \"why\"}}\n\n"
    "Tools:\n{tool_list}\n\n"
    "{workflow_hint}"
    "Rules: one tool per turn, wait for results, never fabricate results, "
    "include sources in answer. Max {max_iterations} tool calls.\n"
)


def build_workflow_hint(workflow: Workflow | None) -> str:
    """Format a workflow hint for injection into the system prompt."""
    if not workflow or not workflow.prompt_hint:
        return ""
    return f"\n{workflow.prompt_hint}\n\n"


def build_react_prompt(
    tool_descriptions: str,
    max_iterations: int = 5,
    workflow: Workflow | None = None,
    json_mode: bool = False,
    compact: bool = False,
) -> str:
    """Build the ReAct suffix to append to the system prompt."""
    hint = build_workflow_hint(workflow)

    if json_mode and compact:
        return COMPACT_JSON_REACT_SUFFIX.format(
            tool_list=tool_descriptions,
            max_iterations=max_iterations,
            workflow_hint=hint,
        )

    if json_mode:
        return JSON_REACT_SUFFIX.format(
            tool_list=tool_descriptions,
            workflow_hint=hint,
        )

    return REACT_SUFFIX.format(
        tool_list=tool_descriptions,
        max_iterations=max_iterations,
        workflow_hint=hint,
    )
