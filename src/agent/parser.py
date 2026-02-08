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


import json
import logging

logger = logging.getLogger(__name__)

# Pattern: [TOOL: name] argument (argument may span the rest of the line)
_TOOL_RE = re.compile(r"\[TOOL:\s*(\w+)\]\s*(.*)", re.DOTALL)
# Pattern: [ANSWER] final response
_ANSWER_RE = re.compile(r"\[ANSWER\]\s*(.*)", re.DOTALL)


def parse_json_llm_output(text: str) -> ParsedResponse:
    """Parse JSON output from LLM."""
    try:
        # Find the first { and last }
        start = text.find("{")
        end = text.rfind("}")
        
        if start != -1 and end != -1:
            json_str = text[start : end + 1]
            data = json.loads(json_str)
            
            thought = data.get("thought", "")
            
            if data.get("tool"):
                return ParsedResponse(
                    tool_call=ToolCall(name=data["tool"], argument=data.get("argument") or ""),
                    answer=None,
                    reasoning=thought,
                )

            if data.get("answer"):
                return ParsedResponse(
                    tool_call=None,
                    answer=data["answer"],
                    reasoning=thought,
                )
            
            # JSON is valid but missing required keys
            # Return a response so we don't fall back to text parsing
            return ParsedResponse(
                tool_call=None,
                answer=None,
                reasoning=thought,
            )

    except json.JSONDecodeError:
        pass
        
    return None


def parse_llm_output_text(text: str) -> ParsedResponse:
    """Parse text-based LLM output (legacy format)."""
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


def parse_llm_output(text: str) -> ParsedResponse:
    """Parse LLM output for tool calls or final answers.

    Detects if the output is JSON-like (starts with {) and uses JSON parsing,
    otherwise uses tags parsing.
    """
    text = text.strip()
    if text.startswith("{"):
        parsed = parse_json_llm_output(text)
        if parsed is not None:
            return parsed
    return parse_llm_output_text(text)
