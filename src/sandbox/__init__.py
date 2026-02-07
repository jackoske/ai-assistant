"""Sandbox module for secure file handling and project workspaces."""

from .bwrap import bwrap_exec, check_bwrap_available
from .file_handler import TelegramFileHandler
from .manager import WorkspaceManager
from .project_manager import ProjectManager

__all__ = [
    "ProjectManager",
    "TelegramFileHandler",
    "WorkspaceManager",
    "bwrap_exec",
    "check_bwrap_available",
]
