"""Long-term memory: per-user fact storage with vector retrieval."""

import logging
import math
import struct
from typing import Callable, Awaitable

from src.config import settings
from src.memory.database import DatabaseManager

logger = logging.getLogger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _encode_embedding(emb: list[float]) -> bytes:
    """Pack a float list into a compact binary BLOB."""
    return struct.pack(f"{len(emb)}f", *emb)


def _decode_embedding(blob: bytes) -> list[float]:
    """Unpack a binary BLOB into a float list."""
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))


class KnowledgeBase:
    """Per-user fact knowledge base with embedding-based retrieval."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    async def store_fact(
        self,
        user_id: int,
        fact: str,
        category: str = "general",
        embedding: list[float] | None = None,
        confidence: float = 0.5,
    ) -> int | None:
        """Store a fact, deduplicating by similarity.

        Returns the fact ID, or None if deduplicated (merged).
        """
        # Check for duplicates via embedding similarity
        if embedding:
            existing = await self._get_all_embeddings(user_id)
            for existing_id, existing_emb in existing:
                sim = _cosine_similarity(embedding, existing_emb)
                if sim > 0.9:
                    # Duplicate — boost confidence of existing
                    await self.db.execute(
                        """
                        UPDATE user_knowledge
                        SET confidence = MIN(confidence + 0.1, 1.0),
                            updated_at = datetime('now')
                        WHERE id = ?
                        """,
                        (existing_id,),
                    )
                    await self.db.commit()
                    logger.debug(f"Deduplicated fact for user {user_id}: sim={sim:.2f}")
                    return None

        # Enforce per-user limit
        count = await self._count_facts(user_id)
        if count >= settings.memory_max_facts_per_user:
            # Remove oldest low-confidence fact
            await self.db.execute(
                """
                DELETE FROM user_knowledge
                WHERE id = (
                    SELECT id FROM user_knowledge
                    WHERE user_id = ? AND is_active = 1
                    ORDER BY confidence ASC, created_at ASC
                    LIMIT 1
                )
                """,
                (user_id,),
            )
            await self.db.commit()

        emb_blob = _encode_embedding(embedding) if embedding else None

        cursor = await self.db.execute(
            """
            INSERT INTO user_knowledge (user_id, fact, category, embedding, confidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, fact, category, emb_blob, confidence),
        )
        await self.db.commit()
        return cursor.lastrowid

    async def retrieve(
        self,
        user_id: int,
        query_embedding: list[float],
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[dict]:
        """Retrieve relevant facts by cosine similarity.

        Returns list of dicts with 'fact', 'category', 'confidence', 'similarity'.
        """
        top_k = top_k or settings.memory_retrieval_top_k
        threshold = threshold or settings.memory_similarity_threshold

        all_facts = await self.db.fetch_all(
            """
            SELECT id, fact, category, embedding, confidence
            FROM user_knowledge
            WHERE user_id = ? AND is_active = 1 AND embedding IS NOT NULL
            """,
            (user_id,),
        )

        scored = []
        for row in all_facts:
            emb = _decode_embedding(row["embedding"])
            sim = _cosine_similarity(query_embedding, emb)
            if sim >= threshold:
                scored.append({
                    "id": row["id"],
                    "fact": row["fact"],
                    "category": row["category"],
                    "confidence": row["confidence"],
                    "similarity": sim,
                })

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    async def list_facts(self, user_id: int) -> list[dict]:
        """List all active facts for a user."""
        rows = await self.db.fetch_all(
            """
            SELECT id, fact, category, confidence, created_at
            FROM user_knowledge
            WHERE user_id = ? AND is_active = 1
            ORDER BY confidence DESC, created_at DESC
            """,
            (user_id,),
        )
        return [
            {
                "id": row["id"],
                "fact": row["fact"],
                "category": row["category"],
                "confidence": row["confidence"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def delete_fact(self, fact_id: int, user_id: int) -> bool:
        """Soft-delete a fact."""
        cursor = await self.db.execute(
            "UPDATE user_knowledge SET is_active = 0 WHERE id = ? AND user_id = ?",
            (fact_id, user_id),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    async def _get_all_embeddings(self, user_id: int) -> list[tuple[int, list[float]]]:
        """Get all embeddings for a user."""
        rows = await self.db.fetch_all(
            "SELECT id, embedding FROM user_knowledge WHERE user_id = ? AND is_active = 1 AND embedding IS NOT NULL",
            (user_id,),
        )
        return [(row["id"], _decode_embedding(row["embedding"])) for row in rows]

    async def _count_facts(self, user_id: int) -> int:
        """Count active facts for a user."""
        row = await self.db.fetch_one(
            "SELECT COUNT(*) as c FROM user_knowledge WHERE user_id = ? AND is_active = 1",
            (user_id,),
        )
        return row["c"] if row else 0

    def format_memories(self, facts: list[dict]) -> str:
        """Format retrieved facts for injection into system prompt."""
        if not facts:
            return ""
        lines = ["Things I remember about you:"]
        for f in facts:
            lines.append(f"- {f['fact']}")
        return "\n".join(lines)
