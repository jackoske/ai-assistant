"""Tests for workflow template matching and prompt injection."""

import pytest

from src.agent.prompts import build_react_prompt, build_workflow_hint
from src.agent.workflows import (
    BUILTIN_WORKFLOWS,
    MIN_KEYWORD_HITS,
    Workflow,
    WorkflowMatcher,
)


# ---------------------------------------------------------------------------
# WorkflowMatcher tests
# ---------------------------------------------------------------------------


class TestWorkflowMatcherRegex:
    """Tests for regex-based matching."""

    def setup_method(self):
        self.matcher = WorkflowMatcher()

    def test_summarize_url(self):
        wf = self.matcher.match("summarize https://example.com/article")
        assert wf is not None
        assert wf.name == "research_summarize"

    def test_url_then_summarize(self):
        wf = self.matcher.match("https://example.com please summarize")
        assert wf is not None
        assert wf.name == "research_summarize"

    def test_summarize_this_page(self):
        wf = self.matcher.match("summarize this page for me")
        assert wf is not None
        assert wf.name == "research_summarize"

    def test_tldr_url(self):
        wf = self.matcher.match("tldr https://news.ycombinator.com/item?id=123")
        assert wf is not None
        assert wf.name == "research_summarize"

    def test_research_topic(self):
        wf = self.matcher.match("research the history of programming languages")
        assert wf is not None
        assert wf.name == "web_research"

    def test_find_out_about(self):
        wf = self.matcher.match("find out about quantum computing")
        assert wf is not None
        assert wf.name == "web_research"

    def test_look_up(self):
        wf = self.matcher.match("look up the latest Python release")
        assert wf is not None
        assert wf.name == "web_research"

    def test_create_project_and_run(self):
        wf = self.matcher.match("create a python project that calculates fibonacci and run it")
        assert wf is not None
        assert wf.name == "project_build_run"

    def test_build_and_run(self):
        wf = self.matcher.match("build me a web scraper and then run it")
        assert wf is not None
        assert wf.name == "project_build_run"

    def test_write_script_and_run(self):
        wf = self.matcher.match("write a python script that sorts numbers and then run it")
        assert wf is not None
        # project_build_run matches first due to regex priority — both are valid
        assert wf.name in ("project_build_run", "code_and_run")

    def test_run_some_code(self):
        wf = self.matcher.match("run some python code for me")
        assert wf is not None
        assert wf.name == "code_and_run"

    def test_check_disk_space(self):
        wf = self.matcher.match("check my disk space")
        assert wf is not None
        assert wf.name == "shell_task"

    def test_show_memory_usage(self):
        wf = self.matcher.match("show memory usage")
        assert wf is not None
        assert wf.name == "shell_task"

    def test_list_containers(self):
        wf = self.matcher.match("list all containers")
        assert wf is not None
        assert wf.name == "shell_task"

    def test_case_insensitive(self):
        wf = self.matcher.match("SUMMARIZE https://example.com")
        assert wf is not None
        assert wf.name == "research_summarize"


class TestWorkflowMatcherKeywords:
    """Tests for keyword-based fallback matching."""

    def setup_method(self):
        self.matcher = WorkflowMatcher()

    def test_keyword_match_with_enough_hits(self):
        # "summarize" + "article" = 2 hits for research_summarize
        wf = self.matcher.match("can you give me a summary of that article?")
        assert wf is not None
        assert wf.name == "research_summarize"

    def test_keyword_match_insufficient_hits(self):
        # Only 1 keyword hit shouldn't match
        wf = self.matcher.match("the summary was good")
        # "summary" alone = 1 hit, below threshold
        assert wf is None

    def test_keyword_best_match_wins(self):
        # Multiple workflows could match — highest hit count wins
        wf = self.matcher.match("search for information and look up research on AI")
        assert wf is not None
        assert wf.name == "web_research"


class TestWorkflowMatcherNoMatch:
    """Tests for messages that shouldn't match any workflow."""

    def setup_method(self):
        self.matcher = WorkflowMatcher()

    def test_simple_greeting(self):
        assert self.matcher.match("hello") is None

    def test_empty_string(self):
        assert self.matcher.match("") is None

    def test_none_message(self):
        assert self.matcher.match(None) is None

    def test_generic_question(self):
        assert self.matcher.match("what is 2 + 2?") is None

    def test_short_what_is(self):
        # "what is X" pattern requires 10+ chars after — short ones shouldn't match
        assert self.matcher.match("what is 5?") is None


class TestWorkflowMatcherCustom:
    """Tests for custom workflow lists."""

    def test_custom_workflow(self):
        custom = Workflow(
            name="greet",
            description="Respond to greetings",
            patterns=[r"\b(hello|hi|hey)\b"],
            keywords=["hello", "hi"],
            prompt_hint="Be friendly!",
        )
        matcher = WorkflowMatcher(workflows=[custom])
        wf = matcher.match("hello there!")
        assert wf is not None
        assert wf.name == "greet"

    def test_empty_workflow_list(self):
        matcher = WorkflowMatcher(workflows=[])
        assert matcher.match("summarize this page") is None

    def test_invalid_regex_skipped(self):
        bad = Workflow(
            name="bad",
            description="Bad regex",
            patterns=[r"[invalid"],  # unclosed bracket
            keywords=["test", "bad"],
            prompt_hint="hint",
        )
        # Should not raise, just skip the bad pattern
        matcher = WorkflowMatcher(workflows=[bad])
        # Keyword match still works
        wf = matcher.match("this is a test of bad patterns")
        assert wf is not None


class TestWorkflowMatcherPriority:
    """Test that regex match takes priority over keyword match."""

    def test_regex_wins_over_keywords(self):
        matcher = WorkflowMatcher()
        # This has a URL + "summarize" (regex match for research_summarize)
        # but also mentions "research" and "information" (keywords for web_research)
        wf = matcher.match("summarize https://example.com and give me research information")
        assert wf is not None
        assert wf.name == "research_summarize"  # regex match wins


# ---------------------------------------------------------------------------
# Prompt building tests
# ---------------------------------------------------------------------------


class TestBuildWorkflowHint:
    """Tests for workflow hint formatting."""

    def test_with_workflow(self):
        wf = Workflow(
            name="test",
            description="Test",
            prompt_hint="Do step 1, then step 2.",
        )
        hint = build_workflow_hint(wf)
        assert "Do step 1" in hint
        assert "step 2" in hint

    def test_without_workflow(self):
        assert build_workflow_hint(None) == ""

    def test_empty_hint(self):
        wf = Workflow(name="empty", description="Empty", prompt_hint="")
        assert build_workflow_hint(wf) == ""


class TestBuildReactPrompt:
    """Tests for react prompt with workflow integration."""

    def test_prompt_without_workflow(self):
        prompt = build_react_prompt("tool1 - description", max_iterations=5)
        assert "tool1" in prompt
        assert "5 tool calls" in prompt
        assert "### Example" in prompt
        assert "NEVER make up" in prompt

    def test_prompt_with_workflow(self):
        wf = Workflow(
            name="test",
            description="Test",
            prompt_hint="## Suggested Workflow\nStep 1: do X\nStep 2: do Y",
        )
        prompt = build_react_prompt("tool1 - desc", max_iterations=5, workflow=wf)
        assert "Suggested Workflow" in prompt
        assert "Step 1: do X" in prompt
        assert "tool1" in prompt

    def test_prompt_preserves_rules(self):
        prompt = build_react_prompt("tools", max_iterations=3)
        assert "Call ONE tool at a time" in prompt
        assert "[ANSWER]" in prompt


# ---------------------------------------------------------------------------
# Built-in workflow sanity checks
# ---------------------------------------------------------------------------


class TestBuiltinWorkflows:
    """Sanity checks for built-in workflow definitions."""

    def test_all_have_names(self):
        for wf in BUILTIN_WORKFLOWS:
            assert wf.name
            assert wf.description
            assert wf.prompt_hint

    def test_all_have_patterns_or_keywords(self):
        for wf in BUILTIN_WORKFLOWS:
            assert wf.patterns or wf.keywords, f"{wf.name} has neither patterns nor keywords"

    def test_no_duplicate_names(self):
        names = [wf.name for wf in BUILTIN_WORKFLOWS]
        assert len(names) == len(set(names))

    def test_extra_iterations_non_negative(self):
        for wf in BUILTIN_WORKFLOWS:
            assert wf.extra_iterations >= 0
