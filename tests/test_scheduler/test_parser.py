"""Tests for the schedule time parser."""

from datetime import datetime, timedelta

import pytest

from src.scheduler.parser import parse_time_expression


class TestParseRelative:
    def test_in_5_minutes(self):
        dt, cron = parse_time_expression("in 5 minutes")
        assert cron is None
        assert abs((dt - datetime.now()).total_seconds() - 300) < 5

    def test_in_2_hours(self):
        dt, cron = parse_time_expression("in 2 hours")
        assert cron is None
        assert abs((dt - datetime.now()).total_seconds() - 7200) < 5

    def test_in_1_day(self):
        dt, cron = parse_time_expression("in 1 day")
        assert cron is None
        assert abs((dt - datetime.now()).total_seconds() - 86400) < 5


class TestParseShorthand:
    def test_5m(self):
        dt, cron = parse_time_expression("5m")
        assert cron is None
        assert abs((dt - datetime.now()).total_seconds() - 300) < 5

    def test_2h(self):
        dt, cron = parse_time_expression("2h")
        assert cron is None
        assert abs((dt - datetime.now()).total_seconds() - 7200) < 5

    def test_1d(self):
        dt, cron = parse_time_expression("1d")
        assert cron is None


class TestParseRecurring:
    def test_daily(self):
        dt, cron = parse_time_expression("daily")
        assert cron == "daily"

    def test_hourly(self):
        dt, cron = parse_time_expression("hourly")
        assert cron == "hourly"

    def test_every_30m(self):
        dt, cron = parse_time_expression("every 30 minutes")
        assert cron is not None
        assert "30" in cron


class TestParseTomorrow:
    def test_tomorrow(self):
        dt, cron = parse_time_expression("tomorrow")
        assert cron is None
        assert dt.date() == (datetime.now() + timedelta(days=1)).date()

    def test_tomorrow_at_3pm(self):
        dt, cron = parse_time_expression("tomorrow at 3pm")
        assert cron is None
        assert dt.hour == 15


class TestParseAt:
    def test_at_14_30(self):
        dt, cron = parse_time_expression("at 14:30")
        assert cron is None
        assert dt.hour == 14
        assert dt.minute == 30


class TestParseInvalid:
    def test_garbage(self):
        with pytest.raises(ValueError):
            parse_time_expression("not a time")
