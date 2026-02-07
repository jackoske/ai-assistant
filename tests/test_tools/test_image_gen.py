"""Tests for the image generation tool."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from src.tools.image_gen import image_gen


class TestImageGen:
    async def test_empty_prompt(self):
        result = await image_gen("")
        assert "provide" in result.lower()

    async def test_disabled(self):
        with patch("src.tools.image_gen.settings") as mock_settings:
            mock_settings.image_gen_enabled = False
            result = await image_gen("a cat")
            assert "disabled" in result.lower()

    async def test_no_api_key(self):
        with patch("src.tools.image_gen.settings") as mock_settings:
            mock_settings.image_gen_enabled = True
            mock_settings.gemini_api_key = ""
            result = await image_gen("a cat")
            assert "unavailable" in result.lower()
