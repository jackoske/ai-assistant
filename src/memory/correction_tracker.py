"""Correction tracker: detects re-asks and extracts preferences."""

import logging
import re

from src.llm.base import Message
from src.llm.ollama import OllamaProvider
from src.memory.database import DatabaseManager
from src.memory.preferences import PreferenceManager

logger = logging.getLogger(__name__)

CORRECTION_PROMPT = """Analyze if the user's second message is correcting or re-asking because they were unsatisfied with the previous response.

Previous user message: {original}
Previous assistant response: {response}
Current user message: {correction}

If this IS a correction, extract what preference or instruction the user is expressing. Return in this format:
CORRECTION: yes
PREFERENCE_KEY: <short key like "tone", "format", "detail_level", "language">
PREFERENCE_VALUE: <the user's preference>

If this is NOT a correction (it's a new topic or follow-up question), return:
CORRECTION: no"""


class CorrectionTracker:
    """Detects corrections and extracts user preferences."""

    def __init__(
        self,
        db: DatabaseManager,
        preference_manager: PreferenceManager,
        ollama: OllamaProvider | None = None,
    ):
        self.db = db
        self.pref_manager = preference_manager
        self.ollama = ollama or OllamaProvider()

    async def check_for_correction(
        self,
        user_id: int,
        current_message: str,
        previous_user_message: str | None,
        previous_response: str | None,
    ) -> bool:
        """Check if the current message is a correction of the previous exchange.

        Uses word overlap heuristic first, then LLM analysis if uncertain.
        """
        if not previous_user_message or not previous_response:
            return False

        # Quick heuristic: word overlap check
        if not self._has_word_overlap(current_message, previous_user_message):
            return False

        # Correction indicator phrases
        correction_phrases = [
            "no,", "no.", "not what i", "i meant", "i said", "actually",
            "that's wrong", "that's not", "try again", "redo", "rephrase",
            "shorter", "longer", "more detail", "less detail", "simpler",
            "in english", "in code", "as a list", "don't",
        ]
        msg_lower = current_message.lower()
        has_indicator = any(phrase in msg_lower for phrase in correction_phrases)

        if not has_indicator:
            return False

        # LLM analysis for deeper understanding
        try:
            preference = await self._analyze_correction(
                current_message, previous_user_message, previous_response
            )
            if preference:
                key, value = preference
                await self.pref_manager.set_preference(user_id, key, value)

                # Store correction event
                await self.db.execute(
                    """
                    INSERT INTO correction_events
                    (user_id, original_message, correction_message, extracted_preference)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, previous_user_message, current_message, f"{key}: {value}"),
                )
                await self.db.commit()

                logger.info(f"Correction detected for user {user_id}: {key}={value}")
                return True

        except Exception as e:
            logger.debug(f"Correction analysis failed: {e}")

        return False

    def _has_word_overlap(self, current: str, previous: str) -> bool:
        """Check if there's significant word overlap between messages."""
        current_words = set(re.findall(r"\w+", current.lower()))
        previous_words = set(re.findall(r"\w+", previous.lower()))

        if not current_words or not previous_words:
            return False

        overlap = current_words & previous_words
        # Remove common stop words
        stop_words = {"the", "a", "an", "is", "it", "to", "in", "for", "of", "and", "or", "i", "me", "my"}
        meaningful_overlap = overlap - stop_words

        return len(meaningful_overlap) >= 1

    async def _analyze_correction(
        self,
        current_message: str,
        previous_user_message: str,
        previous_response: str,
    ) -> tuple[str, str] | None:
        """Use LLM to analyze if this is a correction and extract preference."""
        prompt = CORRECTION_PROMPT.format(
            original=previous_user_message[:500],
            response=previous_response[:500],
            correction=current_message[:500],
        )

        try:
            response = await self.ollama.chat(
                messages=[Message(role="user", content=prompt)],
                max_tokens=256,
                temperature=0.2,
            )
        except Exception:
            return None

        text = response.content.strip()

        # Parse response
        if "CORRECTION: no" in text:
            return None

        key_match = re.search(r"PREFERENCE_KEY:\s*(.+)", text)
        value_match = re.search(r"PREFERENCE_VALUE:\s*(.+)", text)

        if key_match and value_match:
            key = key_match.group(1).strip().lower().replace(" ", "_")
            value = value_match.group(1).strip()
            return key, value

        return None
