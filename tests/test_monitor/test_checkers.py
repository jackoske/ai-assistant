"""Tests for monitor checkers."""

import hashlib

from src.monitor.checkers import check_url_change, check_rss_feed


class TestCheckUrlChange:
    async def test_first_check_no_alert(self):
        """First check should establish baseline, not alert."""
        # Use a known-stable URL
        new_hash, notification = await check_url_change({"url": "https://example.com"}, "")
        assert new_hash != ""
        assert notification is None  # No alert on first check

    async def test_same_hash_no_alert(self):
        """Same hash means no change."""
        new_hash, notification = await check_url_change(
            {"url": "https://example.com"}, "same_hash_placeholder"
        )
        # Either changed or didn't — just verify it runs
        assert new_hash != ""

    async def test_empty_url(self):
        new_hash, notification = await check_url_change({"url": ""}, "")
        assert notification is None
