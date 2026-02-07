"""Parse natural language time expressions for scheduling."""

import re
from datetime import datetime, timedelta


def parse_time_expression(text: str) -> tuple[datetime, str | None]:
    """Parse a time expression into a datetime and optional recurrence.

    Supports:
    - "in 5 minutes", "in 2 hours", "in 1 day"
    - "tomorrow at 3pm", "tomorrow at 15:00"
    - "daily", "hourly"
    - "1h", "30m", "2d"
    - "at 14:30", "at 3pm"

    Returns:
        Tuple of (next_run_at, schedule_cron or None for one-time).
    """
    text = text.strip().lower()
    now = datetime.now()

    # "daily" / "hourly" recurring
    if text == "daily":
        # Next occurrence: tomorrow at current time
        next_run = now + timedelta(days=1)
        return next_run.replace(second=0, microsecond=0), "daily"

    if text == "hourly":
        next_run = now + timedelta(hours=1)
        return next_run.replace(second=0, microsecond=0), "hourly"

    # "every Xm/Xh/Xd"
    every_match = re.match(r"every\s+(\d+)\s*(m|min|minutes?|h|hours?|d|days?)", text)
    if every_match:
        amount = int(every_match.group(1))
        unit = every_match.group(2)[0]
        delta = _unit_to_delta(amount, unit)
        return now + delta, f"every {amount}{unit}"

    # "in X minutes/hours/days"
    in_match = re.match(r"in\s+(\d+)\s*(m|min|minutes?|h|hours?|d|days?|s|seconds?)", text)
    if in_match:
        amount = int(in_match.group(1))
        unit = in_match.group(2)[0]
        delta = _unit_to_delta(amount, unit)
        return now + delta, None

    # Shorthand: "5m", "2h", "1d"
    short_match = re.match(r"^(\d+)\s*(m|h|d|s)$", text)
    if short_match:
        amount = int(short_match.group(1))
        unit = short_match.group(2)
        delta = _unit_to_delta(amount, unit)
        return now + delta, None

    # "tomorrow at Xpm/X:XX"
    tomorrow_match = re.match(r"tomorrow(?:\s+at\s+(.+))?", text)
    if tomorrow_match:
        tomorrow = now + timedelta(days=1)
        time_str = tomorrow_match.group(1)
        if time_str:
            hour, minute = _parse_time_str(time_str)
            return tomorrow.replace(hour=hour, minute=minute, second=0, microsecond=0), None
        return tomorrow.replace(hour=9, minute=0, second=0, microsecond=0), None

    # "at X:XX" or "at Xpm"
    at_match = re.match(r"at\s+(.+)", text)
    if at_match:
        hour, minute = _parse_time_str(at_match.group(1))
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return target, None

    raise ValueError(f"Cannot parse time expression: {text!r}")


def _unit_to_delta(amount: int, unit: str) -> timedelta:
    """Convert amount + unit character to timedelta."""
    if unit == "s":
        return timedelta(seconds=amount)
    elif unit == "m":
        return timedelta(minutes=amount)
    elif unit == "h":
        return timedelta(hours=amount)
    elif unit == "d":
        return timedelta(days=amount)
    raise ValueError(f"Unknown unit: {unit}")


def _parse_time_str(time_str: str) -> tuple[int, int]:
    """Parse a time string like '3pm', '15:00', '3:30pm' into (hour, minute)."""
    time_str = time_str.strip().lower()

    # "3pm", "3am", "12pm"
    ampm_match = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", time_str)
    if ampm_match:
        hour = int(ampm_match.group(1))
        minute = int(ampm_match.group(2) or 0)
        if ampm_match.group(3) == "pm" and hour != 12:
            hour += 12
        elif ampm_match.group(3) == "am" and hour == 12:
            hour = 0
        return hour, minute

    # "15:00", "3:30"
    time_match = re.match(r"(\d{1,2}):(\d{2})", time_str)
    if time_match:
        return int(time_match.group(1)), int(time_match.group(2))

    # Just an hour number
    hour_match = re.match(r"^(\d{1,2})$", time_str)
    if hour_match:
        return int(hour_match.group(1)), 0

    raise ValueError(f"Cannot parse time: {time_str!r}")
