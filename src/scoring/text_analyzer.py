"""Text complexity analyzer with weighted keyword categories."""

import re
from dataclasses import dataclass

import textstat


@dataclass
class TextScore:
    """Result of text analysis."""

    keyword_score: float
    length_score: float
    readability_score: float
    question_depth_score: float
    total: float

    def __repr__(self) -> str:
        return (
            f"TextScore(keyword={self.keyword_score:.2f}, length={self.length_score:.2f}, "
            f"readability={self.readability_score:.2f}, question={self.question_depth_score:.2f}, "
            f"total={self.total:.2f})"
        )


class TextAnalyzer:
    """Analyzes text complexity using multiple dimensions."""

    # Weighted keyword categories (keyword -> weight)
    KEYWORD_CATEGORIES = {
        # Coding keywords (weight: 2)
        "coding": {
            "code": 2,
            "programming": 2,
            "debug": 2,
            "function": 2,
            "class": 2,
            "algorithm": 2,
            "implement": 2,
            "refactor": 2,
            "api": 2,
            "database": 2,
            "sql": 2,
            "python": 2,
            "javascript": 2,
            "typescript": 2,
            "rust": 2,
        },
        # Reasoning keywords (weight: 3)
        "reasoning": {
            "explain": 3,
            "analyze": 3,
            "compare": 3,
            "evaluate": 3,
            "reasoning": 3,
            "logic": 3,
            "proof": 3,
            "theorem": 3,
            "derive": 3,
            "deduce": 3,
        },
        # Creative keywords (weight: 2)
        "creative": {
            "write": 2,
            "create": 2,
            "design": 2,
            "imagine": 2,
            "story": 2,
            "creative": 2,
            "generate": 2,
            "compose": 2,
        },
        # Multi-step keywords (weight: 2)
        "multi_step": {
            "step by step": 2,
            "first": 2,
            "then": 2,
            "finally": 2,
            "process": 2,
            "workflow": 2,
            "pipeline": 2,
            "sequence": 2,
        },
        # Domain expertise keywords (weight: 2)
        "domain": {
            "machine learning": 2,
            "neural network": 2,
            "deep learning": 2,
            "quantum": 2,
            "cryptography": 2,
            "blockchain": 2,
            "architecture": 2,
            "distributed": 2,
            "microservices": 2,
            "kubernetes": 2,
        },
    }

    # Question depth patterns (pattern -> score)
    QUESTION_PATTERNS = [
        (r"\bwhy\b", 3),  # "Why" questions require deeper understanding
        (r"\bhow\b", 2),  # "How" questions need explanation
        (r"\bwhat\b", 1),  # "What" questions are simpler
        (r"\bwhich\b", 1),
        (r"\bwhen\b", 1),
        (r"\bwhere\b", 1),
    ]

    def __init__(self):
        # Flatten keywords for faster lookup
        self._keyword_weights: dict[str, int] = {}
        for category_keywords in self.KEYWORD_CATEGORIES.values():
            self._keyword_weights.update(category_keywords)

    def analyze(self, text: str) -> TextScore:
        """Analyze text complexity.

        Args:
            text: The text to analyze.

        Returns:
            TextScore with individual and total scores.
        """
        text_lower = text.lower()

        keyword_score = self._score_keywords(text_lower)
        length_score = self._score_length(text)
        readability_score = self._score_readability(text)
        question_score = self._score_question_depth(text_lower)

        # Weighted sum (max ~15 points realistically)
        total = keyword_score + length_score + readability_score + question_score

        return TextScore(
            keyword_score=keyword_score,
            length_score=length_score,
            readability_score=readability_score,
            question_depth_score=question_score,
            total=total,
        )

    def _score_keywords(self, text_lower: str) -> float:
        """Score based on keyword presence.

        Returns:
            Score from 0 to ~10 (capped).
        """
        score = 0.0

        for keyword, weight in self._keyword_weights.items():
            if keyword in text_lower:
                score += weight

        # Cap at 10 to prevent keyword stuffing
        return min(score, 10.0)

    def _score_length(self, text: str) -> float:
        """Score based on word count.

        Returns:
            Score from 0 to 2 points.
        """
        words = len(text.split())

        if words < 10:
            return 0.0
        elif words < 50:
            return 0.5
        elif words < 100:
            return 1.0
        elif words < 200:
            return 1.5
        else:
            return 2.0

    def _score_readability(self, text: str) -> float:
        """Score based on Flesch-Kincaid grade level.

        Higher grade level = more complex = higher score.

        Returns:
            Score from 0 to 3 points.
        """
        if len(text.split()) < 10:
            return 0.0

        try:
            grade = textstat.flesch_kincaid_grade(text)

            if grade < 6:
                return 0.0
            elif grade < 10:
                return 1.0
            elif grade < 14:
                return 2.0
            else:
                return 3.0
        except Exception:
            return 0.0

    def _score_question_depth(self, text_lower: str) -> float:
        """Score based on question type.

        Returns:
            Highest matching score from 0 to 3.
        """
        max_score = 0.0

        for pattern, score in self.QUESTION_PATTERNS:
            if re.search(pattern, text_lower):
                max_score = max(max_score, score)

        return max_score
