import pytest
from src.agent.parser import parse_llm_output, ParsedResponse, ToolCall
from src.agent.prompts import build_react_prompt, JSON_REACT_SUFFIX, COMPACT_JSON_REACT_SUFFIX
from src.agent.schemas import ReactResponse, get_react_json_schema


def test_parse_json_llm_output_tool_call():
    json_output = """
    {
        "tool": "web_search",
        "argument": "weather in London",
        "thought": "I need to check the weather"
    }
    """
    parsed = parse_llm_output(json_output)
    assert parsed.is_tool_call
    assert parsed.tool_call.name == "web_search"
    assert parsed.tool_call.argument == "weather in London"
    assert parsed.reasoning == "I need to check the weather"

def test_parse_json_llm_output_answer():
    json_output = """
    {
        "answer": "It is raining in London.",
        "thought": "I have the answer"
    }
    """
    parsed = parse_llm_output(json_output)
    assert parsed.is_final
    assert parsed.answer == "It is raining in London."
    assert parsed.reasoning == "I have the answer"

def test_parse_json_llm_output_invalid_json_fallback():
    # If JSON is invalid, it should fall back to text parsing
    text_output = "I am not JSON."
    parsed = parse_llm_output(text_output)
    assert parsed.is_final
    assert parsed.answer == "I am not JSON."

    # If it starts with { but is invalid, it might return raw text or fail gracefully
    invalid_json = "{ invalid json"
    parsed = parse_llm_output(invalid_json)
    # The current implementation falls back to text parsing, so it treats the whole thing as answer
    assert parsed.is_final
    assert parsed.answer == "{ invalid json"

def test_build_react_prompt_json_mode():
    prompt = build_react_prompt(tool_descriptions="tools...", json_mode=True)
    assert "## Tool Use (JSON Mode)" in prompt
    assert "### JSON Formats" in prompt
    assert "tools..." in prompt

def test_build_react_prompt_legacy_mode():
    prompt = build_react_prompt(tool_descriptions="tools...", json_mode=False)
    assert "## Tool Use" in prompt
    assert "[TOOL: tool_name]" in prompt


# --- New tests for structured output & compact prompt ---

class TestReactSchema:
    def test_schema_has_required_keys(self):
        schema = get_react_json_schema()
        assert "properties" in schema
        props = schema["properties"]
        assert "thought" in props
        assert "tool" in props
        assert "argument" in props
        assert "answer" in props

    def test_schema_is_valid_json_schema(self):
        schema = get_react_json_schema()
        assert schema.get("type") == "object"
        assert "title" in schema

    def test_react_response_tool_call(self):
        resp = ReactResponse(thought="searching", tool="web_search", argument="test")
        assert resp.tool == "web_search"
        assert resp.answer is None

    def test_react_response_answer(self):
        resp = ReactResponse(thought="done", answer="the answer")
        assert resp.answer == "the answer"
        assert resp.tool is None

    def test_react_response_serializes_to_json(self):
        resp = ReactResponse(thought="test", tool="web_search", argument="query")
        data = resp.model_dump()
        assert data["tool"] == "web_search"
        assert data["argument"] == "query"


class TestCompactPrompt:
    def test_compact_json_prompt_is_shorter(self):
        compact = build_react_prompt(
            tool_descriptions="- web_search: Search the web",
            json_mode=True,
            compact=True,
        )
        full = build_react_prompt(
            tool_descriptions="- web_search: Search the web",
            json_mode=True,
            compact=False,
        )
        assert len(compact) < len(full)

    def test_compact_prompt_contains_format(self):
        prompt = build_react_prompt(
            tool_descriptions="- web_search: Search the web",
            json_mode=True,
            compact=True,
            max_iterations=5,
        )
        assert '"tool"' in prompt
        assert '"answer"' in prompt
        assert "## Tools" in prompt

    def test_compact_prompt_includes_tool_list(self):
        prompt = build_react_prompt(
            tool_descriptions="- my_tool: does things",
            json_mode=True,
            compact=True,
        )
        assert "my_tool" in prompt

    def test_non_compact_json_uses_full_prompt(self):
        prompt = build_react_prompt(
            tool_descriptions="tools",
            json_mode=True,
            compact=False,
        )
        assert "## Tool Use (JSON Mode)" in prompt

    def test_compact_flag_ignored_for_text_mode(self):
        prompt = build_react_prompt(
            tool_descriptions="tools",
            json_mode=False,
            compact=True,
        )
        # compact only applies to json_mode — text mode should use REACT_SUFFIX
        assert "[TOOL: tool_name]" in prompt


class TestStructuredOutputParsing:
    def test_parse_structured_tool_call_with_nulls(self):
        """Structured output may include explicit null values."""
        output = '{"thought": "searching", "tool": "web_search", "argument": "test", "answer": null}'
        parsed = parse_llm_output(output)
        assert parsed.is_tool_call
        assert parsed.tool_call.name == "web_search"

    def test_parse_structured_answer_with_nulls(self):
        output = '{"thought": "done", "tool": null, "argument": null, "answer": "result"}'
        parsed = parse_llm_output(output)
        assert parsed.is_final
        assert parsed.answer == "result"

    def test_parse_structured_empty_thought(self):
        output = '{"thought": "", "tool": "web_search", "argument": "query"}'
        parsed = parse_llm_output(output)
        assert parsed.is_tool_call
        assert parsed.reasoning == ""
