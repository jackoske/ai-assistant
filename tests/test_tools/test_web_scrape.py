"""Tests for the web scrape tool."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.tools.web_scrape import web_scrape, _resolve_link, _clean_text, _extract_url, _format_sections


class TestCleanText:
    def test_collapses_whitespace(self):
        assert _clean_text("hello   \n\n  world") == "hello world"

    def test_strips(self):
        assert _clean_text("  foo  ") == "foo"

    def test_tabs_and_newlines(self):
        assert _clean_text("a\t\tb\n\nc") == "a b c"


class TestExtractUrl:
    def test_plain_url(self):
        assert _extract_url("reddit.com") == "reddit.com"

    def test_url_with_extra_text(self):
        assert _extract_url("reddit.com and summarize") == "reddit.com"

    def test_full_url_with_extra_text(self):
        assert _extract_url("https://reddit.com and summarize top posts") == "https://reddit.com"

    def test_url_in_middle(self):
        assert _extract_url("go to example.com please") == "example.com"

    def test_no_url(self):
        assert _extract_url("just some text") == "just some text"

    def test_ignores_dashes(self):
        assert _extract_url("-flag some.site") == "some.site"

    def test_ignores_parens(self):
        assert _extract_url("(skip) real.url") == "real.url"


class TestResolveLink:
    def test_absolute_url(self):
        assert _resolve_link("https://example.com/page", "https://example.com") == "https://example.com/page"

    def test_relative_url(self):
        result = _resolve_link("/about", "https://example.com/blog/post")
        assert result == "https://example.com/about"

    def test_strips_query(self):
        result = _resolve_link("https://example.com/page?q=1", "https://example.com")
        assert result == "https://example.com/page"

    def test_strips_javascript(self):
        assert _resolve_link("javascript:void(0)", "https://example.com") == ""

    def test_strips_mailto(self):
        assert _resolve_link("mailto:test@example.com", "https://example.com") == ""

    def test_strips_static_assets(self):
        assert _resolve_link("/style.css", "https://example.com") == ""
        assert _resolve_link("/logo.png", "https://example.com") == ""

    def test_skips_self_link(self):
        assert _resolve_link("/", "https://example.com/") == ""

    def test_empty(self):
        assert _resolve_link("", "https://example.com") == ""


class TestFormatSections:
    def test_text_with_links(self):
        sections = [
            ("A paragraph about Python", ["https://python.org"]),
            ("Another block", []),
        ]
        result = _format_sections(sections)
        assert "A paragraph about Python" in result
        assert "  https://python.org" in result
        assert "Another block" in result

    def test_caps_links_per_section(self):
        links = [f"https://example.com/{i}" for i in range(10)]
        sections = [("Text", links)]
        result = _format_sections(sections)
        assert result.count("  https://") == 3

    def test_empty(self):
        assert _format_sections([]) == ""


class TestWebScrape:
    @pytest.mark.asyncio
    async def test_empty_url(self):
        result = await web_scrape("")
        assert "provide a URL" in result

    @pytest.mark.asyncio
    async def test_clean_output(self):
        """Content should be clean single-line text, not raw HTML whitespace."""
        html = """<html><head><title>Test</title></head><body>
        <article>
            <h2>Guide
                Title</h2>
            <p>This    is   a   paragraph
               with   lots   of   whitespace   and   newlines.
               <a href="/docs">Documentation</a>
            </p>
        </article>
        </body></html>"""

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = html
        mock_resp.url = "https://example.com/"

        with patch("src.tools.web_scrape.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_cls.return_value = mock_client

            result = await web_scrape("example.com")
            # Should NOT have multi-line whitespace junk
            assert "\n\n\n" not in result
            # Links should be resolved to absolute
            assert "https://example.com/docs" in result

    @pytest.mark.asyncio
    async def test_deduplicates(self):
        """Same text appearing in multiple nodes should only show once."""
        html = """<html><head><title>Test</title></head><body>
        <main>
            <h2>Breaking News Headline Here</h2>
            <p>Breaking News Headline Here</p>
            <p>This is the actual unique article content that is long enough.</p>
        </main>
        </body></html>"""

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = html
        mock_resp.url = "https://news.example.com/"

        with patch("src.tools.web_scrape.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_cls.return_value = mock_client

            result = await web_scrape("news.example.com")
            # "Breaking News Headline" should appear only once
            assert result.count("Breaking News Headline") == 1
