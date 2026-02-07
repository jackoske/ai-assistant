"""Tests for the knowledge base."""

import pytest

from src.memory.database import DatabaseManager
from src.memory.knowledge import KnowledgeBase, _encode_embedding, _decode_embedding


@pytest.fixture
async def kb_db():
    db = DatabaseManager(":memory:")
    await db.run_migrations()
    # Create a test user
    await db.execute(
        "INSERT INTO users (telegram_id, username) VALUES (?, ?)",
        (12345, "testuser"),
    )
    await db.commit()
    yield db
    await db.close()


@pytest.fixture
async def kb(kb_db):
    return KnowledgeBase(kb_db)


def _fake_embedding(seed: float) -> list[float]:
    """Generate a deterministic fake embedding."""
    import math
    return [math.sin(seed * (i + 1)) for i in range(64)]


class TestEmbeddingEncoding:
    def test_roundtrip(self):
        original = [1.0, 2.0, 3.0, -1.5, 0.0]
        encoded = _encode_embedding(original)
        decoded = _decode_embedding(encoded)
        assert len(decoded) == len(original)
        for a, b in zip(original, decoded):
            assert abs(a - b) < 1e-6


class TestStoreFact:
    async def test_store_basic(self, kb):
        fact_id = await kb.store_fact(1, "User likes Python")
        assert fact_id is not None

    async def test_store_with_embedding(self, kb):
        emb = _fake_embedding(1.0)
        fact_id = await kb.store_fact(1, "User likes Python", embedding=emb)
        assert fact_id is not None

    async def test_deduplication(self, kb):
        emb = _fake_embedding(1.0)
        id1 = await kb.store_fact(1, "User likes Python", embedding=emb)
        # Same embedding should be deduplicated
        id2 = await kb.store_fact(1, "User likes Python a lot", embedding=emb)
        assert id1 is not None
        assert id2 is None  # deduplicated

    async def test_different_facts_stored(self, kb):
        emb1 = _fake_embedding(1.0)
        emb2 = _fake_embedding(100.0)  # very different
        id1 = await kb.store_fact(1, "User likes Python", embedding=emb1)
        id2 = await kb.store_fact(1, "User lives in NYC", embedding=emb2)
        assert id1 is not None
        assert id2 is not None


class TestRetrieve:
    async def test_retrieve_similar(self, kb):
        emb = _fake_embedding(1.0)
        await kb.store_fact(1, "User likes Python", embedding=emb)

        results = await kb.retrieve(1, emb, threshold=0.3)
        assert len(results) >= 1
        assert results[0]["fact"] == "User likes Python"

    async def test_retrieve_empty(self, kb):
        emb = _fake_embedding(1.0)
        results = await kb.retrieve(1, emb)
        assert len(results) == 0


class TestListFacts:
    async def test_list(self, kb):
        await kb.store_fact(1, "Fact 1")
        await kb.store_fact(1, "Fact 2")
        facts = await kb.list_facts(1)
        assert len(facts) == 2


class TestDeleteFact:
    async def test_delete(self, kb):
        fact_id = await kb.store_fact(1, "Delete me")
        assert fact_id is not None
        deleted = await kb.delete_fact(fact_id, 1)
        assert deleted is True
        facts = await kb.list_facts(1)
        assert len(facts) == 0

    async def test_delete_nonexistent(self, kb):
        deleted = await kb.delete_fact(999, 1)
        assert deleted is False


class TestFormatMemories:
    async def test_format(self, kb):
        facts = [{"fact": "Likes Python"}, {"fact": "Lives in NYC"}]
        text = kb.format_memories(facts)
        assert "Likes Python" in text
        assert "Lives in NYC" in text

    async def test_format_empty(self, kb):
        text = kb.format_memories([])
        assert text == ""
