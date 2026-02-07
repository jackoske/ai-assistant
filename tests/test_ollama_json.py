import pytest
from src.agent.parser import parse_llm_output, ParsedResponse, ToolCall
from src.agent.prompts import build_react_prompt, JSON_REACT_SUFFIX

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
