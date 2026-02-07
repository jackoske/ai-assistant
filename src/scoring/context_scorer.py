"""Context-aware scoring based on conversation history."""

import re
from dataclasses import dataclass

from src.llm.base import Message


@dataclass
class ContextScore:
    """Result of context analysis."""

    size_score: float
    turn_depth_score: float
    reference_score: float
    followup_score: float
    total: float

    def __repr__(self) -> str:
        return (
            f"ContextScore(size={self.size_score:.2f}, turns={self.turn_depth_score:.2f}, "
            f"reference={self.reference_score:.2f}, followup={self.followup_score:.2f}, "
            f"total={self.total:.2f})"
        )


class ContextScorer:
    """Scores messages based on conversation context."""

    # Reference patterns (referring to previous messages)
    REFERENCE_PATTERNS = [
        re.compile(r"\babove\b", re.IGNORECASE),
        re.compile(r"\bearlier\b", re.IGNORECASE),
        re.compile(r"\byou\s+said\b", re.IGNORECASE),
        re.compile(r"\byou\s+mentioned\b", re.IGNORECASE),
        re.compile(r"\bpreviously\b", re.IGNORECASE),
        re.compile(r"\bbefore\b", re.IGNORECASE),
        re.compile(r"\blast\s+(?:message|response|answer)\b", re.IGNORECASE),
        re.compile(r"\bthat\s+code\b", re.IGNORECASE),
        re.compile(r"\bthe\s+example\b", re.IGNORECASE),
    ]

    # Follow-up patterns (continuing a topic)
    FOLLOWUP_PATTERNS = [
        re.compile(r"^what\s+about\b", re.IGNORECASE),
        re.compile(r"^and\s+", re.IGNORECASE),
        re.compile(r"^but\s+", re.IGNORECASE),
        re.compile(r"^also\b", re.IGNORECASE),
        re.compile(r"^now\s+", re.IGNORECASE),
        re.compile(r"^ok(?:ay)?,?\s+", re.IGNORECASE),
        re.compile(r"^great,?\s+", re.IGNORECASE),
        re.compile(r"^thanks?,?\s+(?:now|can|could)\b", re.IGNORECASE),
        re.compile(r"^can\s+you\s+also\b", re.IGNORECASE),
    ]

    def score(
        self,
        message: str,
        context: list[Message] | None = None,
    ) -> ContextScore:
        """Score based on conversation context.

        Args:
            message: The current user message.
            context: Previous conversation messages.

        Returns:
            ContextScore with individual and total scores.
        """
        context = context or []

        size_score = self._score_context_size(context)
        turn_score = self._score_turn_depth(context)
        reference_score = self._score_references(message)
        followup_score = self._score_followup(message)

        total = size_score + turn_score + reference_score + followup_score

        return ContextScore(
            size_score=size_score,
            turn_depth_score=turn_score,
            reference_score=reference_score,
            followup_score=followup_score,
            total=total,
        )

    def _score_context_size(self, context: list[Message]) -> float:
        """Score based on total context character count.

        Larger context = more complex reasoning needed.

        Returns:
            Score from 0 to 3.
        """
        if not context:
            return 0.0

        total_chars = sum(len(msg.content) for msg in context)

        # Score: 1 point per 2000 characters, max 3
        return min(total_chars // 2000, 3)

    def _score_turn_depth(self, context: list[Message]) -> float:
        """Score based on number of user turns.

        More turns = longer conversation = more context to track.

        Returns:
            Score from 0 to 2.
        """
        user_turns = sum(1 for msg in context if msg.role == "user")

        # Score: 1 point per 3 turns, max 2
        return min(user_turns // 3, 2)

    def _score_references(self, message: str) -> float:
        """Score based on references to previous messages.

        References require understanding conversation history.

        Returns:
            Score of 0 or 2.
        """
        for pattern in self.REFERENCE_PATTERNS:
            if pattern.search(message):
                return 2.0
        return 0.0

    def _score_followup(self, message: str) -> float:
        """Score based on follow-up patterns.

        Follow-ups require maintaining conversation thread.

        Returns:
            Score of 0 or 1.
        """
        for pattern in self.FOLLOWUP_PATTERNS:
            if pattern.search(message):
                return 1.0
        return 0.0
