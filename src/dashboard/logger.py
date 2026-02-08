
import logging
import collections
import json
from datetime import datetime
from typing import Deque, Dict, Any, List

class DashboardHandler(logging.Handler):
    """
    A logging handler that stores the last N log records in memory
    for display on the dashboard.
    """
    def __init__(self, capacity: int = 100):
        super().__init__()
        self.capacity = capacity
        # Use a deque with a fixed maxlen to automatically discard old logs
        self.logs: Deque[Dict[str, Any]] = collections.deque(maxlen=capacity)
        
        # Keep track of some basic stats
        self.stats = {
            "error_count": 0,
            "warning_count": 0,
            "info_count": 0,
            "start_time": datetime.now().isoformat()
        }

    def emit(self, record: logging.LogRecord) -> None:
        try:
            log_entry = self.format_record(record)
            self.logs.append(log_entry)
            self._update_stats(record.levelno)
        except Exception:
            self.handleError(record)

    def format_record(self, record: logging.LogRecord) -> Dict[str, Any]:
        """Format the log record into a dictionary."""
        return {
            "timestamp": datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno
        }

    def _update_stats(self, level: int) -> None:
        if level >= logging.ERROR:
            self.stats["error_count"] += 1
        elif level >= logging.WARNING:
            self.stats["warning_count"] += 1
        elif level >= logging.INFO:
            self.stats["info_count"] += 1

    def get_logs(self) -> List[Dict[str, Any]]:
        """Return a list of recent logs (newest first)."""
        return list(reversed(self.logs))

    def get_stats(self) -> Dict[str, Any]:
        """Return current statistics."""
        return {
            **self.stats,
            "uptime_seconds": (datetime.now() - datetime.fromisoformat(self.stats["start_time"])).total_seconds()
        }
