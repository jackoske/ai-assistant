
import pytest
from src.agent.parser import parse_llm_output, parse_json_llm_output, ParsedResponse, ToolCall


def test_parse_broken_json_from_logs():
    # The string from the logs — model embedded unescaped JSON inside answer
    broken_json = '{"tool": "web_scrape", "argument": "", "answer": "{"result": "The winner of the main event at UFC Vegas 113 was Vinicius Oliveira, who defeated Mario Bautista via submission (rear naked choke) in Round 2.", "}\\n", {"}'

    parsed = parse_llm_output(broken_json)

    # We expect it to recover the answer, even if JSON is broken
    assert parsed is not None
    assert parsed.answer is not None
    assert "Vinicius Oliveira" in parsed.answer
    # It should also pick up the tool call "web_scrape"
    assert parsed.tool_call is not None
    assert parsed.tool_call.name == "web_scrape"


def test_parse_mixed_json():
    # Valid JSON with both tool and answer
    valid_json_mixed = '{"tool": "web_scrape", "argument": "http://example.com", "answer": "This is the answer", "thought": "I will try to answer directly"}'

    parsed = parse_llm_output(valid_json_mixed)

    assert parsed is not None
    # Parser extracts both — the ReAct loop decides priority
    assert parsed.answer == "This is the answer"
    assert parsed.tool_call is not None
    assert parsed.tool_call.name == "web_scrape"
    assert parsed.tool_call.argument == "http://example.com"


def test_parse_normal_json_tool():
    text = '{"tool": "search", "argument": "query", "thought": "thinking"}'
    parsed = parse_llm_output(text)
    assert parsed.tool_call.name == "search"
    assert parsed.answer is None


def test_parse_normal_json_answer():
    text = '{"answer": "42", "thought": "done"}'
    parsed = parse_llm_output(text)
    assert parsed.answer == "42"
    assert parsed.tool_call is None


def test_json_with_only_thought_returns_no_answer():
    """JSON with only 'thought' should NOT be treated as a final answer.

    This is critical for the ReAct loop's parse-failure counting to work.
    """
    text = '{"thought": "hmm"}'
    parsed = parse_llm_output(text)
    assert parsed is not None
    assert parsed.answer is None
    assert parsed.tool_call is None
    assert parsed.reasoning == "hmm"
    assert not parsed.is_final
    assert not parsed.is_tool_call


def test_text_mode_tool_call():
    text = "I need to search.\n[TOOL: web_search] latest news"
    parsed = parse_llm_output(text)
    assert parsed.tool_call.name == "web_search"
    assert parsed.tool_call.argument == "latest news"


def test_text_mode_answer():
    text = "Let me think.\n[ANSWER] The answer is 42."
    parsed = parse_llm_output(text)
    assert parsed.answer == "The answer is 42."
    assert parsed.tool_call is None
