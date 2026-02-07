"""Sandbox module for secure file handling."""

from .file_handler import TelegramFileHandler
from .manager import WorkspaceManager

__all__ = [
    "WorkspaceManager",
    "TelegramFileHandler",
]
