"""Tests for the web search tool."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.tools.web_search import web_search, _clean_link, _is_relevant, _format_results


class TestCleanLink:
    def test_normal_link(self):
        assert _clean_link("https://example.com/page") == "example.com/page"

    def test_removes_www(self):
        assert _clean_link("https://www.example.com") == "example.com"

    def test_removes_query_params(self):
        assert _clean_link("https://example.com/page?q=test") == "example.com/page"

    def test_removes_fragments(self):
        assert _clean_link("https://example.com/page#section") == "example.com/page"

    def test_rejects_js(self):
        assert _clean_link("https://cdn.example.com/bundle.js") == ""

    def test_rejects_html_root(self):
        assert _clean_link("/html/") == ""
        assert _clean_link("/html/?q=test") == ""

    def test_empty_link(self):
        assert _clean_link("") == ""


class TestIsRelevant:
    def test_relevant_match(self):
        assert _is_relevant("Python tutorial for beginners", "realpython.com", "python")

    def test_irrelevant(self):
        assert not _is_relevant("Cooking recipes", "food.com", "python programming")


class TestFormatResults:
    def test_formats_pairs(self):
        pairs = [("A snippet", "example.com"), ("Another", "test.com")]
        result = _format_results(pairs)
        assert "A snippet" in result
        assert "- example.com" in result

    def test_empty_results(self):
        assert _format_results([]) == "No results found."


class TestWebSearch:
    @pytest.mark.asyncio
    async def test_empty_query(self):
        result = await web_search("")
        assert "provide" in result.lower()
