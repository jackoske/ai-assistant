"""Tests for the fact extractor."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.memory.extractor import FactExtractor


class TestParseFacts:
    def test_parse_facts(self):
        extractor = FactExtractor(MagicMock())
        text = "FACT: User likes Python\nFACT: User lives in NYC\nSome other text"
        facts = extractor._parse_facts(text)
        assert len(facts) == 2
        assert "User likes Python" in facts
        assert "User lives in NYC" in facts

    def test_parse_none(self):
        extractor = FactExtractor(MagicMock())
        facts = extractor._parse_facts("NONE")
        assert len(facts) == 0

    def test_parse_empty(self):
        extractor = FactExtractor(MagicMock())
        facts = extractor._parse_facts("")
        assert len(facts) == 0

    def test_ignores_short_facts(self):
        extractor = FactExtractor(MagicMock())
        facts = extractor._parse_facts("FACT: hi\nFACT: This is a proper fact")
        assert len(facts) == 1
        assert "proper fact" in facts[0]
