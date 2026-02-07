"""Tests for the ReAct output parser."""

from src.agent.parser import parse_llm_output


class TestParseToolCall:
    def test_simple_tool_call(self):
        text = "I need to search for this.\n[TOOL: web_search] python asyncio tutorial"
        result = parse_llm_output(text)
        assert result.is_tool_call
        assert not result.is_final
        assert result.tool_call.name == "web_search"
        assert result.tool_call.argument == "python asyncio tutorial"
        assert "search" in result.reasoning.lower()

    def test_tool_call_no_reasoning(self):
        text = "[TOOL: shell_agent] ls -la"
        result = parse_llm_output(text)
        assert result.is_tool_call
        assert result.tool_call.name == "shell_agent"
        assert result.tool_call.argument == "ls -la"
        assert result.reasoning == ""

    def test_tool_call_multiline_argument(self):
        text = "[TOOL: code_exec] print('hello')\nprint('world')"
        result = parse_llm_output(text)
        assert result.is_tool_call
        assert result.tool_call.name == "code_exec"
        assert "print('hello')" in result.tool_call.argument
        assert "print('world')" in result.tool_call.argument


class TestParseAnswer:
    def test_simple_answer(self):
        text = "[ANSWER] The capital of France is Paris."
        result = parse_llm_output(text)
        assert result.is_final
        assert not result.is_tool_call
        assert result.answer == "The capital of France is Paris."

    def test_answer_with_reasoning(self):
        text = "Let me think about this.\n[ANSWER] Here is my response."
        result = parse_llm_output(text)
        assert result.is_final
        assert result.answer == "Here is my response."
        assert "think" in result.reasoning.lower()


class TestParseNoTags:
    def test_plain_text_treated_as_answer(self):
        text = "This is just a regular response."
        result = parse_llm_output(text)
        assert result.is_final
        assert result.answer == text

    def test_empty_string(self):
        text = ""
        result = parse_llm_output(text)
        assert result.is_final
        assert result.answer == ""


class TestPrecedence:
    def test_answer_takes_precedence_over_tool(self):
        text = "[TOOL: web_search] query\n[ANSWER] Final answer"
        result = parse_llm_output(text)
        # Answer should take precedence
        assert result.is_final
        assert result.answer == "Final answer"
