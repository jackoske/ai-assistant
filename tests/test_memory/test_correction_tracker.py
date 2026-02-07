"""Tests for the correction tracker."""

import pytest
from unittest.mock import MagicMock

from src.memory.correction_tracker import CorrectionTracker


class TestWordOverlap:
    def test_overlap(self):
        tracker = CorrectionTracker.__new__(CorrectionTracker)
        assert tracker._has_word_overlap(
            "No, I meant explain Python asyncio",
            "Explain Python concurrency",
        ) is True

    def test_no_overlap(self):
        tracker = CorrectionTracker.__new__(CorrectionTracker)
        assert tracker._has_word_overlap(
            "What's the weather?",
            "How to cook pasta?",
        ) is False

    def test_stop_words_only(self):
        tracker = CorrectionTracker.__new__(CorrectionTracker)
        # Only "the" overlaps, which is a stop word
        assert tracker._has_word_overlap(
            "the cat sat",
            "the dog ran",
        ) is False

    def test_empty(self):
        tracker = CorrectionTracker.__new__(CorrectionTracker)
        assert tracker._has_word_overlap("", "hello") is False
