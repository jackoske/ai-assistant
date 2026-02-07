"""Data models for scheduled tasks."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ScheduledTask:
    """A scheduled task or reminder."""

    id: int
    user_id: int
    telegram_id: int
    task_type: str  # "reminder", "recurring"
    description: str
    next_run_at: datetime
    schedule_cron: str | None = None  # For recurring: "daily", "hourly", interval string
    action_type: str = "message"  # "message"
    action_data: str = ""  # Additional data (JSON)
    is_active: bool = True
    created_at: str = ""

    @property
    def is_recurring(self) -> bool:
        return self.schedule_cron is not None

    def format_status(self) -> str:
        """Format task for display."""
        status = "active" if self.is_active else "inactive"
        time_str = self.next_run_at.strftime("%Y-%m-%d %H:%M")
        recurring = f" (repeats: {self.schedule_cron})" if self.schedule_cron else ""
        return f"[{status}] {self.description} — {time_str}{recurring}"
