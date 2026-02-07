"""Fact extractor: extracts memorable facts from conversations via LLM."""

import asyncio
import logging

from src.llm.base import Message
from src.llm.ollama import OllamaProvider
from src.memory.knowledge import KnowledgeBase

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Extract any factual information about the user from this conversation exchange. Focus on:
- Personal preferences (likes, dislikes, habits)
- Technical skills or tools they use
- Projects or goals they mention
- Location, job, or role information
- Preferences about communication style

Return ONLY the facts, one per line, prefixed with "FACT: ". If no facts are found, return "NONE".

User said: {user_message}
Assistant replied: {assistant_message}

Extracted facts:"""


class FactExtractor:
    """Extracts facts from conversation exchanges and stores them."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        ollama: OllamaProvider | None = None,
    ):
        self.kb = knowledge_base
        self.ollama = ollama or OllamaProvider()

    async def extract_and_store(
        self,
        user_id: int,
        user_message: str,
        assistant_message: str,
    ) -> list[str]:
        """Extract facts from a conversation exchange and store them.

        This is designed to be called as a fire-and-forget async task.

        Returns:
            List of extracted fact strings.
        """
        try:
            facts = await self._extract_facts(user_message, assistant_message)

            for fact in facts:
                # Generate embedding for deduplication and retrieval
                try:
                    embedding = await self.ollama.embed(fact)
                except Exception:
                    embedding = None

                await self.kb.store_fact(
                    user_id=user_id,
                    fact=fact,
                    embedding=embedding,
                )

            if facts:
                logger.info(f"Extracted {len(facts)} facts for user {user_id}")

            return facts

        except Exception as e:
            logger.debug(f"Fact extraction failed: {e}")
            return []

    async def _extract_facts(
        self,
        user_message: str,
        assistant_message: str,
    ) -> list[str]:
        """Extract facts using Ollama."""
        prompt = EXTRACTION_PROMPT.format(
            user_message=user_message[:1000],
            assistant_message=assistant_message[:1000],
        )

        try:
            response = await self.ollama.chat(
                messages=[Message(role="user", content=prompt)],
                max_tokens=512,
                temperature=0.2,
            )
        except Exception as e:
            logger.debug(f"LLM fact extraction failed: {e}")
            return []

        return self._parse_facts(response.content)

    def _parse_facts(self, text: str) -> list[str]:
        """Parse FACT: lines from LLM output."""
        if "NONE" in text.upper() and len(text.strip()) < 20:
            return []

        facts = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if line.upper().startswith("FACT:"):
                fact = line[5:].strip()
                if fact and len(fact) > 5:
                    facts.append(fact)

        return facts

    def fire_and_forget(
        self,
        user_id: int,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Schedule fact extraction as a background task."""
        asyncio.create_task(
            self.extract_and_store(user_id, user_message, assistant_message)
        )
