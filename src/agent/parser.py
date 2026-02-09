"""Parse [TOOL:] and [ANSWER] tags from LLM output."""

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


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


def _clean_extracted_value(value: str) -> str:
    """Clean up a value extracted from malformed JSON.

    Small models often embed unescaped JSON inside answer strings.
    Try to recover the readable text content.
    """
    value = value.strip()
    if not value:
        return value
    # If it contains JSON artifacts (nested braces), extract the readable text
    if '{' in value or '}' in value:
        # Find quoted substrings >=15 chars (likely actual content, not keys)
        quoted_strings = re.findall(r'"([^"]{15,})"', value)
        if quoted_strings:
            return max(quoted_strings, key=len)
    return value


def parse_json_llm_output(text: str) -> ParsedResponse:
    """Parse JSON output from LLM, with fallback for malformed JSON."""

    # helper to clean strings
    def clean(s):
        return str(s).strip() if s else ""

    json_str = ""
    data = {}
    used_regex = False

    # 1. Try strict JSON parsing
    try:
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1:
            json_str = text[start : end + 1]
            data = json.loads(json_str)
    except json.JSONDecodeError:
        # Fallback: Malformed JSON (common with Ollama or truncated output)
        # Try to extract keys via Regex from the extracted block
        pass

    # If strict parsing failed, try regex on the json candidate string or full text
    if not data:
        # We use the text block we found, or full text if brackets weren't found
        search_text = json_str if json_str else text
        used_regex = True

        # Regex to find "key": "value" pairs
        tool_match = re.search(r'"tool"\s*:\s*"([^"]+)"', search_text)
        arg_match = re.search(r'"argument"\s*:\s*"(.*?)(?<!\\)"', search_text, re.DOTALL)
        thought_match = re.search(r'"thought"\s*:\s*"(.*?)(?<!\\)"', search_text, re.DOTALL)
        # For answer: use greedy match — small models often embed unescaped
        # JSON/quotes inside answer values, and lazy matching truncates at the
        # first stray quote.
        answer_match = re.search(r'"answer"\s*:\s*"(.*)"', search_text, re.DOTALL)

        if tool_match:
            data["tool"] = tool_match.group(1)
        if arg_match:
            data["argument"] = arg_match.group(1)
        if answer_match:
            data["answer"] = answer_match.group(1)
        if thought_match:
            data["thought"] = thought_match.group(1)

    # 2. Construct response from data (whether from json or regex)
    if data:
        thought = clean(data.get("thought"))
        tool_call = None
        answer = None

        if data.get("tool"):
            tool_call = ToolCall(
                name=clean(data.get("tool")),
                argument=clean(data.get("argument"))
            )

        if data.get("answer"):
            raw_answer = clean(data.get("answer"))
            # Clean up malformed answer values from regex extraction
            answer = _clean_extracted_value(raw_answer) if used_regex else raw_answer

        # Return ParsedResponse for any recognized JSON — even if no tool/answer.
        # This prevents the text parser from treating raw JSON as a final answer,
        # which breaks the ReAct loop's parse-failure counting.
        return ParsedResponse(
            tool_call=tool_call,
            answer=answer,
            reasoning=thought,
        )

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
    # Try JSON parsing if it looks like JSON
    if text.startswith("{"):
        parsed = parse_json_llm_output(text)
        if parsed is not None:
            return parsed
            
    # Fallback to text parsing if JSON parsing returned None (totally failed)
    # or if it didn't look like JSON
    return parse_llm_output_text(text)
