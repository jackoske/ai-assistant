"""Tests for the cheat.sh tool."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from src.tools.cheat import fetch_cheat, _clean_cheat_output


class TestCleanCheatOutput:
    def test_removes_ansi(self):
        text = "\x1b[36m# curl\x1b[0m\ncurl example.com"
        cleaned = _clean_cheat_output(text)
        assert "\x1b" not in cleaned
        assert "curl" in cleaned

    def test_normalizes_whitespace(self):
        text = "curl   -X    POST   url"
        cleaned = _clean_cheat_output(text)
        assert "curl -X POST url" in cleaned

    def test_removes_empty_lines(self):
        text = "line1\n\n\nline2"
        cleaned = _clean_cheat_output(text)
        assert cleaned == "line1\nline2"


class TestFetchCheat:
    @pytest.mark.asyncio
    async def test_empty_command(self):
        result = await fetch_cheat("")
        assert "provide a command" in result.lower()

    @pytest.mark.asyncio
    async def test_extracts_primary_binary(self):
        """Should use only the first token as the command name."""
        import httpx

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "# tar cheat sheet\ntar -xvf file.tar"

        with patch("src.tools.cheat.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_client_cls.return_value = mock_client

            result = await fetch_cheat("tar xvf")
            assert "tar" in result
