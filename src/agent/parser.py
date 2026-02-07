"""Parse [TOOL:] and [ANSWER] tags from LLM output."""

import re
from dataclasses import dataclass


@dataclass
class ToolCall:
    """A parsed tool call from LLM output."""

    name: str
    argument: str


@dataclass
class ParsedResponse:
    """Result of parsing an LLM response."""

    tool_call: ToolCall | None
    answer: str | None
    reasoning: str

    @property
    def is_tool_call(self) -> bool:
        return self.tool_call is not None

    @property
    def is_final(self) -> bool:
        return self.answer is not None


# Pattern: [TOOL: name] argument (argument may span the rest of the line)
_TOOL_RE = re.compile(r"\[TOOL:\s*(\w+)\]\s*(.*)", re.DOTALL)
# Pattern: [ANSWER] final response
_ANSWER_RE = re.compile(r"\[ANSWER\]\s*(.*)", re.DOTALL)


def parse_llm_output(text: str) -> ParsedResponse:
    """Parse LLM output for tool calls or final answers.

    The LLM is expected to output one of:
    - [TOOL: tool_name] argument text
    - [ANSWER] the final response to the user

    Everything before these tags is treated as reasoning/thought.
    """
    text = text.strip()

    # Check for [ANSWER] first — if present, it's the final response
    answer_match = _ANSWER_RE.search(text)
    if answer_match:
        answer = answer_match.group(1).strip()
        reasoning = text[: answer_match.start()].strip()
        return ParsedResponse(tool_call=None, answer=answer, reasoning=reasoning)

    # Check for [TOOL: name] argument
    tool_match = _TOOL_RE.search(text)
    if tool_match:
        name = tool_match.group(1).strip()
        argument = tool_match.group(2).strip()
        reasoning = text[: tool_match.start()].strip()
        return ParsedResponse(
            tool_call=ToolCall(name=name, argument=argument),
            answer=None,
            reasoning=reasoning,
        )

    # No tags found — treat entire output as the final answer
    return ParsedResponse(tool_call=None, answer=text, reasoning="")
