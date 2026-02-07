"""Tests for difficulty scoring."""

import pytest

from src.llm.base import Message
from src.scoring.code_analyzer import CodeAnalyzer
from src.scoring.context_scorer import ContextScorer
from src.scoring.difficulty import DifficultyScorer
from src.scoring.text_analyzer import TextAnalyzer


class TestTextAnalyzer:
    """Tests for TextAnalyzer."""

    @pytest.fixture
    def analyzer(self):
        return TextAnalyzer()

    def test_simple_greeting(self, analyzer):
        """Simple greetings should score low."""
        score = analyzer.analyze("Hello!")
        assert score.total < 2.0

    def test_coding_keywords(self, analyzer):
        """Coding keywords should increase score."""
        score = analyzer.analyze("Can you help me debug this Python code?")
        assert score.keyword_score > 0
        assert score.total > 2.0

    def test_reasoning_keywords(self, analyzer):
        """Reasoning keywords should score higher."""
        score = analyzer.analyze("Explain the logic behind this algorithm and analyze its complexity")
        assert score.keyword_score > 4.0

    def test_word_count_scoring(self, analyzer):
        """Longer texts should score higher."""
        short = analyzer.analyze("Hi")
        long_text = analyzer.analyze("This is a much longer message " * 10)
        assert long_text.length_score > short.length_score

    def test_question_depth_why(self, analyzer):
        """Why questions should score highest."""
        score = analyzer.analyze("Why does this work?")
        assert score.question_depth_score == 3.0

    def test_question_depth_how(self, analyzer):
        """How questions should score medium."""
        score = analyzer.analyze("How does this work?")
        assert score.question_depth_score == 2.0

    def test_question_depth_what(self, analyzer):
        """What questions should score lowest."""
        score = analyzer.analyze("What is this?")
        assert score.question_depth_score == 1.0


class TestCodeAnalyzer:
    """Tests for CodeAnalyzer."""

    @pytest.fixture
    def analyzer(self):
        return CodeAnalyzer()

    def test_no_code(self, analyzer):
        """Messages without code should score low."""
        score = analyzer.analyze("Just a regular message")
        assert score.block_count == 0
        assert score.total < 1.0

    def test_code_block_detection(self, analyzer):
        """Should detect code blocks."""
        text = """Here's the code:
```python
def hello():
    print("world")
```
"""
        score = analyzer.analyze(text)
        assert score.block_count == 1

    def test_cyclomatic_complexity_simple(self, analyzer):
        """Simple code should have low complexity."""
        text = """```python
x = 1
y = 2
print(x + y)
```"""
        score = analyzer.analyze(text)
        assert score.cyclomatic_complexity < 2.0

    def test_cyclomatic_complexity_with_branches(self, analyzer):
        """Code with branches should have higher complexity."""
        text = """```python
def process(x):
    if x > 0:
        if x > 10:
            return "big"
        else:
            return "small"
    elif x < 0:
        return "negative"
    else:
        return "zero"
```"""
        score = analyzer.analyze(text)
        assert score.cyclomatic_complexity >= 2.0  # 4 branches = complexity 4, normalized to 2.0

    def test_cyclomatic_complexity_with_loops(self, analyzer):
        """Code with loops should have higher complexity."""
        text = """```python
def process(items):
    for item in items:
        while item > 0:
            item -= 1
    return True
```"""
        score = analyzer.analyze(text)
        assert score.cyclomatic_complexity > 1.0

    def test_debug_request_detection(self, analyzer):
        """Should detect debug requests."""
        text = "Can you debug this code? ```python\nprint('hi')\n```"
        score = analyzer.analyze(text)
        assert score.debug_request_score == 2.0

    def test_review_request_detection(self, analyzer):
        """Should detect review requests."""
        text = "Please review this implementation"
        score = analyzer.analyze(text)
        assert score.debug_request_score == 2.0


class TestContextScorer:
    """Tests for ContextScorer."""

    @pytest.fixture
    def scorer(self):
        return ContextScorer()

    def test_no_context(self, scorer):
        """No context should score zero."""
        score = scorer.score("Hello", context=None)
        assert score.size_score == 0.0
        assert score.turn_depth_score == 0.0

    def test_context_size_scoring(self, scorer):
        """Larger context should score higher."""
        context = [
            Message(role="user", content="x" * 3000),
            Message(role="assistant", content="y" * 3000),
        ]
        score = scorer.score("Next question", context=context)
        assert score.size_score > 0

    def test_turn_depth_scoring(self, scorer):
        """More turns should increase score."""
        context = [
            Message(role="user", content="Q1"),
            Message(role="assistant", content="A1"),
            Message(role="user", content="Q2"),
            Message(role="assistant", content="A2"),
            Message(role="user", content="Q3"),
            Message(role="assistant", content="A3"),
        ]
        score = scorer.score("Q4", context=context)
        assert score.turn_depth_score > 0

    def test_reference_detection(self, scorer):
        """Should detect references to earlier messages."""
        score = scorer.score("What about what you said earlier?")
        assert score.reference_score == 2.0

    def test_reference_detection_above(self, scorer):
        """Should detect 'above' references."""
        score = scorer.score("Can you modify the code above?")
        assert score.reference_score == 2.0

    def test_followup_detection(self, scorer):
        """Should detect follow-up patterns."""
        score = scorer.score("And what about the other case?")
        assert score.followup_score == 1.0

    def test_followup_also(self, scorer):
        """Should detect 'also' follow-ups."""
        score = scorer.score("Also, can you add error handling?")
        assert score.followup_score == 1.0


class TestDifficultyScorer:
    """Tests for the main DifficultyScorer."""

    @pytest.fixture
    def scorer(self):
        return DifficultyScorer()

    def test_simple_greeting_is_simple(self, scorer):
        """Simple greetings should be classified as simple."""
        score = scorer.score("Hello!")
        assert scorer.is_simple(score)
        assert not scorer.is_complex(score)

    def test_complex_code_request(self, scorer):
        """Complex code requests should be classified as complex."""
        text = """Can you explain and debug this code? Why doesn't it work?
```python
def complex_algorithm(data):
    if not data:
        return None
    for item in data:
        if item > 0:
            while item > 10:
                item -= 1
            if item == 5:
                continue
    return data
```
Also, can you optimize it?"""

        score = scorer.score(text)
        # This should score high due to:
        # - "explain", "debug" keywords
        # - "Why" question
        # - Code block with complexity
        # - "optimize" request
        # - "Also" follow-up
        assert score.total > 4.0

    def test_long_context_increases_score(self, scorer):
        """Long conversation context should increase score."""
        context = [
            Message(role="user", content="Help me with this large project " * 100),
            Message(role="assistant", content="Here's my response " * 100),
        ]
        score_with_context = scorer.score("What about the above?", context=context)
        score_without = scorer.score("What about the above?")

        assert score_with_context.total > score_without.total

    def test_weights_applied_correctly(self):
        """Custom weights should be applied correctly."""
        scorer = DifficultyScorer(
            text_weight=0.5,
            code_weight=0.3,
            context_weight=0.2,
        )

        score = scorer.score("Hello!")

        # Verify weights are stored
        assert scorer.text_weight == 0.5
        assert scorer.code_weight == 0.3
        assert scorer.context_weight == 0.2

    def test_edge_case_empty_message(self, scorer):
        """Empty message should not crash."""
        score = scorer.score("")
        assert score.total >= 0

    def test_edge_case_only_code(self, scorer):
        """Message with only code block should work."""
        text = "```python\nprint('hello')\n```"
        score = scorer.score(text)
        assert score.code_score.block_count == 1
