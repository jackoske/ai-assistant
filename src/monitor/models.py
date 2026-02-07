"""Data models for monitors."""

import json
from dataclasses import dataclass, field


@dataclass
class Monitor:
    """A proactive monitor."""

    id: int
    user_id: int
    telegram_id: int
    monitor_type: str  # "url", "rss", "journal"
    config: dict = field(default_factory=dict)
    check_interval_minutes: int = 60
    last_state_hash: str = ""
    is_active: bool = True
    created_at: str = ""

    @property
    def target(self) -> str:
        """Get the monitored target for display."""
        if self.monitor_type == "url":
            return self.config.get("url", "?")
        elif self.monitor_type == "rss":
            return self.config.get("feed_url", "?")
        elif self.monitor_type == "journal":
            return self.config.get("unit", "system")
        return "?"

    def format_status(self) -> str:
        interval = f"every {self.check_interval_minutes}m"
        return f"[{self.monitor_type}] {self.target} ({interval})"
