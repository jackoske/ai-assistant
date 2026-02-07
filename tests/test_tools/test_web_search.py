"""Tests for the web search tool."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.tools.web_search import web_search, _clean_link, _is_relevant, _format_results


class TestCleanLink:
    def test_normal_link(self):
        assert _clean_link("https://example.com/page") == "https://example.com/page"

    def test_strips_query_params(self):
        assert _clean_link("https://example.com/page?q=test") == "https://example.com/page"

    def test_strips_fragments(self):
        assert _clean_link("https://example.com/page#section") == "https://example.com/page"

    def test_rejects_js(self):
        assert _clean_link("https://cdn.example.com/bundle.js") == ""

    def test_empty_link(self):
        assert _clean_link("") == ""

    def test_ddg_redirect_link(self):
        """DuckDuckGo wraps results in redirect URLs with uddg parameter."""
        ddg_link = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&rut=abc123"
        assert _clean_link(ddg_link) == "https://docs.python.org/3/library/asyncio.html"

    def test_ddg_redirect_with_www(self):
        ddg_link = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.realpython.com%2Fasync-io-python%2F&rut=xyz"
        assert _clean_link(ddg_link) == "https://www.realpython.com/async-io-python/"

    def test_ddg_internal_link_rejected(self):
        assert _clean_link("//duckduckgo.com/l/") == ""
        assert _clean_link("//duckduckgo.com/l/?kl=us-en") == ""

    def test_bare_url_gets_https(self):
        assert _clean_link("example.com/page") == "https://example.com/page"

    def test_protocol_relative(self):
        assert _clean_link("//example.com/page") == "https://example.com/page"


class TestIsRelevant:
    def test_relevant_match(self):
        assert _is_relevant("Python tutorial for beginners", "realpython.com", "python")

    def test_irrelevant(self):
        assert not _is_relevant("Cooking recipes", "food.com", "python programming")


class TestFormatResults:
    def test_formats_pairs(self):
        pairs = [("A snippet", "https://example.com"), ("Another", "https://test.com")]
        result = _format_results(pairs)
        assert "A snippet" in result
        assert "- https://example.com" in result

    def test_empty_results(self):
        assert _format_results([]) == "No results found."


class TestWebSearch:
    @pytest.mark.asyncio
    async def test_empty_query(self):
        result = await web_search("")
        assert "provide" in result.lower()
