"""Workspace security manager."""

import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from src.config import settings

logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """Raised when a security violation is detected."""

    pass


class WorkspaceManager:
    """Manages secure user workspaces with path validation.

    Directory structure:
        ~/telegram-ai-workspace/
        ├── inbox/{user_id}/      # Uploaded files
        ├── workspace/{user_id}/  # Active work + current_task.md
        ├── output/{user_id}/     # Results
        └── archive/{user_id}/    # Old files
    """

    ALLOWED_EXTENSIONS = {
        # Code
        ".py",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".lua",
        ".r",
        ".jl",
        # Markup/Config
        ".html",
        ".css",
        ".scss",
        ".less",
        ".xml",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        # Documents
        ".txt",
        ".md",
        ".rst",
        ".tex",
        ".csv",
        ".log",
        # Media
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".pdf",
        # Shell/Scripts
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".ps1",
        ".bat",
        ".cmd",
        # Data
        ".sql",
        ".graphql",
        ".proto",
        # Web
        ".vue",
        ".svelte",
        ".astro",
    }

    DANGEROUS_PATTERNS = [
        r"\.\.(/|\\)",  # Path traversal
        r"^(/|\\)",  # Absolute paths
        r"^~",  # Home directory reference
        r"\x00",  # Null byte injection
    ]

    def __init__(
        self,
        base_path: Path | None = None,
        max_file_size: int | None = None,
    ):
        """Initialize workspace manager.

        Args:
            base_path: Base path for workspaces.
            max_file_size: Maximum file size in bytes.
        """
        self.base_path = base_path or settings.workspace_base
        self.max_file_size = max_file_size or settings.max_file_size_bytes

        # Ensure base directories exist
        self._ensure_base_directories()

    def _ensure_base_directories(self) -> None:
        """Create base workspace directories."""
        for subdir in ["inbox", "workspace", "output", "archive"]:
            path = self.base_path / subdir
            path.mkdir(parents=True, exist_ok=True)

    def get_user_inbox(self, user_id: int) -> Path:
        """Get user's inbox directory."""
        path = self.base_path / "inbox" / str(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_user_workspace(self, user_id: int) -> Path:
        """Get user's workspace directory."""
        path = self.base_path / "workspace" / str(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_user_output(self, user_id: int) -> Path:
        """Get user's output directory."""
        path = self.base_path / "output" / str(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_user_archive(self, user_id: int) -> Path:
        """Get user's archive directory."""
        path = self.base_path / "archive" / str(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_filename(self, filename: str) -> bool:
        """Validate filename for security.

        Args:
            filename: The filename to validate.

        Returns:
            True if the filename is safe.

        Raises:
            SecurityError: If the filename is dangerous.
        """
        if not filename:
            raise SecurityError("Empty filename")

        # Check for dangerous patterns
        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, filename):
                raise SecurityError(f"Dangerous filename pattern detected: {filename}")

        # Normalize and check for path traversal
        normalized = os.path.normpath(filename)
        if normalized != os.path.basename(normalized):
            raise SecurityError(f"Path traversal detected: {filename}")

        # Check for hidden files (optional, may want to allow)
        if filename.startswith(".") and filename not in {".env.example", ".gitignore"}:
            logger.warning(f"Hidden file: {filename}")

        return True

    def validate_extension(self, filename: str) -> bool:
        """Validate file extension is allowed.

        Args:
            filename: The filename to check.

        Returns:
            True if the extension is allowed.

        Raises:
            SecurityError: If the extension is not allowed.
        """
        ext = Path(filename).suffix.lower()
        if not ext:
            raise SecurityError(f"No file extension: {filename}")

        if ext not in self.ALLOWED_EXTENSIONS:
            raise SecurityError(f"Extension not allowed: {ext}")

        return True

    def validate_size(self, size: int) -> bool:
        """Validate file size is within limits.

        Args:
            size: File size in bytes.

        Returns:
            True if size is acceptable.

        Raises:
            SecurityError: If the file is too large.
        """
        if size > self.max_file_size:
            raise SecurityError(
                f"File too large: {size} bytes (max: {self.max_file_size} bytes)"
            )
        return True

    def validate_path(self, path: Path, user_id: int) -> bool:
        """Validate a path is within user's allowed directories.

        Args:
            path: The path to validate.
            user_id: The user ID.

        Returns:
            True if path is within allowed boundaries.

        Raises:
            SecurityError: If path is outside allowed directories.
        """
        # Resolve to absolute path
        resolved = path.resolve()
        user_str = str(user_id)

        # Check if path is within any allowed user directory
        allowed_dirs = [
            self.base_path / "inbox" / user_str,
            self.base_path / "workspace" / user_str,
            self.base_path / "output" / user_str,
            self.base_path / "archive" / user_str,
        ]

        for allowed in allowed_dirs:
            try:
                resolved.relative_to(allowed.resolve())
                return True
            except ValueError:
                continue

        raise SecurityError(f"Path outside allowed directories: {path}")

    async def save_file(
        self,
        user_id: int,
        filename: str,
        content: bytes,
        target: str = "inbox",
    ) -> Path:
        """Save file to user's directory with validation.

        Args:
            user_id: User ID.
            filename: Original filename.
            content: File content.
            target: Target directory ("inbox", "workspace", "output").

        Returns:
            Path to saved file.

        Raises:
            SecurityError: If validation fails.
        """
        # Validate
        self.validate_filename(filename)
        self.validate_extension(filename)
        self.validate_size(len(content))

        # Get target directory
        if target == "inbox":
            target_dir = self.get_user_inbox(user_id)
        elif target == "workspace":
            target_dir = self.get_user_workspace(user_id)
        elif target == "output":
            target_dir = self.get_user_output(user_id)
        else:
            raise SecurityError(f"Invalid target directory: {target}")

        # Generate safe filename (add timestamp to prevent overwrites)
        safe_name = self._make_safe_filename(filename)
        file_path = target_dir / safe_name

        # Validate final path
        self.validate_path(file_path, user_id)

        # Write file
        file_path.write_bytes(content)
        logger.info(f"Saved file: {file_path} ({len(content)} bytes)")

        return file_path

    def _make_safe_filename(self, filename: str) -> str:
        """Generate a safe filename with timestamp.

        Args:
            filename: Original filename.

        Returns:
            Safe filename with timestamp prefix.
        """
        # Get base name and extension
        path = Path(filename)
        base = path.stem
        ext = path.suffix

        # Sanitize base name
        safe_base = re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:50]

        # Add timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        return f"{timestamp}_{safe_base}{ext}"

    async def read_file(self, user_id: int, file_path: Path) -> bytes:
        """Read file from user's directory with validation.

        Args:
            user_id: User ID.
            file_path: Path to file.

        Returns:
            File content.

        Raises:
            SecurityError: If path validation fails.
            FileNotFoundError: If file doesn't exist.
        """
        self.validate_path(file_path, user_id)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        return file_path.read_bytes()

    async def list_files(self, user_id: int, target: str = "workspace") -> list[Path]:
        """List files in user's directory.

        Args:
            user_id: User ID.
            target: Directory to list ("inbox", "workspace", "output", "archive").

        Returns:
            List of file paths.
        """
        if target == "inbox":
            target_dir = self.get_user_inbox(user_id)
        elif target == "workspace":
            target_dir = self.get_user_workspace(user_id)
        elif target == "output":
            target_dir = self.get_user_output(user_id)
        elif target == "archive":
            target_dir = self.get_user_archive(user_id)
        else:
            return []

        if not target_dir.exists():
            return []

        return sorted(target_dir.iterdir())

    async def archive_file(self, user_id: int, file_path: Path) -> Path:
        """Move file to archive.

        Args:
            user_id: User ID.
            file_path: Path to file.

        Returns:
            New path in archive.
        """
        self.validate_path(file_path, user_id)

        archive_dir = self.get_user_archive(user_id)
        archive_path = archive_dir / file_path.name

        # Handle name conflicts
        if archive_path.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_path = archive_dir / f"{timestamp}_{file_path.name}"

        shutil.move(str(file_path), str(archive_path))
        logger.info(f"Archived file: {file_path} -> {archive_path}")

        return archive_path

    async def delete_file(self, user_id: int, file_path: Path) -> bool:
        """Delete file from user's directory.

        Args:
            user_id: User ID.
            file_path: Path to file.

        Returns:
            True if deleted.
        """
        self.validate_path(file_path, user_id)

        if file_path.exists():
            file_path.unlink()
            logger.info(f"Deleted file: {file_path}")
            return True

        return False

    async def get_workspace_stats(self, user_id: int) -> dict:
        """Get workspace statistics for user.

        Args:
            user_id: User ID.

        Returns:
            Dict with file counts and sizes.
        """
        stats = {}

        for target in ["inbox", "workspace", "output", "archive"]:
            files = await self.list_files(user_id, target)
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            stats[target] = {
                "file_count": len(files),
                "total_size": total_size,
            }

        return stats
