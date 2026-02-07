"""Main difficulty scorer orchestrating all analyzers."""

from dataclasses import dataclass

from src.llm.base import Message

from .code_analyzer import CodeAnalyzer, CodeScore
from .context_scorer import ContextScore, ContextScorer
from .text_analyzer import TextAnalyzer, TextScore


@dataclass
class DifficultyScore:
    """Combined difficulty score from all analyzers."""

    text_score: TextScore
    code_score: CodeScore
    context_score: ContextScore
    total: float

    def __repr__(self) -> str:
        return (
            f"DifficultyScore(\n"
            f"  text={self.text_score},\n"
            f"  code={self.code_score},\n"
            f"  context={self.context_score},\n"
            f"  total={self.total:.2f}\n"
            f")"
        )


class DifficultyScorer:
    """Orchestrates multi-dimensional difficulty scoring.

    Combines text analysis, code analysis, and context scoring
    to produce a single difficulty score for routing decisions.

    Scoring formula:
        total = text_score * 0.4 + code_score * 0.4 + context_score * 0.2

    Thresholds (configurable):
        - 0-3: Simple -> Ollama
        - 4+: Complex -> Claude
    """

    def __init__(
        self,
        text_weight: float = 0.4,
        code_weight: float = 0.4,
        context_weight: float = 0.2,
    ):
        """Initialize the difficulty scorer.

        Args:
            text_weight: Weight for text complexity score.
            code_weight: Weight for code complexity score.
            context_weight: Weight for context complexity score.
        """
        self.text_analyzer = TextAnalyzer()
        self.code_analyzer = CodeAnalyzer()
        self.context_scorer = ContextScorer()

        self.text_weight = text_weight
        self.code_weight = code_weight
        self.context_weight = context_weight

    def score(
        self,
        message: str,
        context: list[Message] | None = None,
    ) -> DifficultyScore:
        """Calculate the difficulty score for a message.

        Args:
            message: The user's message.
            context: Previous conversation messages.

        Returns:
            DifficultyScore with breakdown and total.
        """
        text_score = self.text_analyzer.analyze(message)
        code_score = self.code_analyzer.analyze(message)
        context_score = self.context_scorer.score(message, context)

        # Calculate weighted total
        total = (
            text_score.total * self.text_weight
            + code_score.total * self.code_weight
            + context_score.total * self.context_weight
        )

        return DifficultyScore(
            text_score=text_score,
            code_score=code_score,
            context_score=context_score,
            total=total,
        )

    def is_simple(self, score: DifficultyScore, threshold: float = 3.0) -> bool:
        """Check if a score indicates a simple query.

        Args:
            score: The difficulty score.
            threshold: Score below this is considered simple.

        Returns:
            True if the query is simple.
        """
        return score.total < threshold

    def is_complex(self, score: DifficultyScore, threshold: float = 4.0) -> bool:
        """Check if a score indicates a complex query.

        Args:
            score: The difficulty score.
            threshold: Score at or above this is considered complex.

        Returns:
            True if the query is complex.
        """
        return score.total >= threshold
