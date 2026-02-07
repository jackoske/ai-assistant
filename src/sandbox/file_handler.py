"""Telegram file handler for downloading and processing files."""

import logging
from pathlib import Path

from aiogram import Bot
from aiogram.types import Document, Message, PhotoSize

from .manager import SecurityError, WorkspaceManager

logger = logging.getLogger(__name__)


class TelegramFileHandler:
    """Handles file downloads from Telegram with security validation."""

    def __init__(
        self,
        bot: Bot,
        workspace_manager: WorkspaceManager | None = None,
    ):
        """Initialize file handler.

        Args:
            bot: Aiogram Bot instance.
            workspace_manager: Workspace manager for file storage.
        """
        self.bot = bot
        self.workspace = workspace_manager or WorkspaceManager()

    async def download_document(
        self,
        message: Message,
        target: str = "inbox",
    ) -> Path | None:
        """Download document from Telegram message.

        Args:
            message: Telegram message with document.
            target: Target directory.

        Returns:
            Path to saved file, or None if failed.
        """
        if not message.document:
            return None

        doc = message.document
        user_id = message.from_user.id if message.from_user else 0

        if not user_id:
            logger.warning("Cannot download document: no user ID")
            return None

        try:
            return await self._download_and_save(
                file_id=doc.file_id,
                filename=doc.file_name or "document.txt",
                file_size=doc.file_size or 0,
                user_id=user_id,
                target=target,
            )
        except SecurityError as e:
            logger.warning(f"Security error downloading document: {e}")
            return None
        except Exception as e:
            logger.error(f"Error downloading document: {e}")
            return None

    async def download_photo(
        self,
        message: Message,
        target: str = "inbox",
    ) -> Path | None:
        """Download photo from Telegram message.

        Note: Photos are not in ALLOWED_EXTENSIONS by default.
        This method is for future extension if images are needed.

        Args:
            message: Telegram message with photo.
            target: Target directory.

        Returns:
            Path to saved file, or None if failed.
        """
        if not message.photo:
            return None

        # Get largest photo size
        photo = max(message.photo, key=lambda p: p.width * p.height)
        user_id = message.from_user.id if message.from_user else 0

        if not user_id:
            return None

        # Photos don't have filenames, generate one
        filename = f"photo_{photo.file_unique_id}.jpg"

        try:
            # Note: .jpg is not in ALLOWED_EXTENSIONS
            # This will fail unless extensions are updated
            return await self._download_and_save(
                file_id=photo.file_id,
                filename=filename,
                file_size=photo.file_size or 0,
                user_id=user_id,
                target=target,
            )
        except SecurityError:
            logger.info("Photo downloads not enabled (extension not allowed)")
            return None
        except Exception as e:
            logger.error(f"Error downloading photo: {e}")
            return None

    async def _download_and_save(
        self,
        file_id: str,
        filename: str,
        file_size: int,
        user_id: int,
        target: str,
    ) -> Path:
        """Download file from Telegram and save to workspace.

        Args:
            file_id: Telegram file ID.
            filename: Original filename.
            file_size: File size in bytes (from Telegram).
            user_id: User ID.
            target: Target directory.

        Returns:
            Path to saved file.
        """
        # Pre-validate before downloading
        self.workspace.validate_filename(filename)
        self.workspace.validate_extension(filename)

        if file_size:
            self.workspace.validate_size(file_size)

        # Download from Telegram
        file = await self.bot.get_file(file_id)
        if not file.file_path:
            raise ValueError("Telegram returned no file path")

        # Download file content
        file_bytes = await self.bot.download_file(file.file_path)
        if file_bytes is None:
            raise ValueError("Failed to download file content")

        # Read all bytes
        content = file_bytes.read()

        # Validate actual size
        self.workspace.validate_size(len(content))

        # Save to workspace
        saved_path = await self.workspace.save_file(
            user_id=user_id,
            filename=filename,
            content=content,
            target=target,
        )

        logger.info(f"Downloaded file from Telegram: {filename} -> {saved_path}")

        return saved_path

    async def extract_text_content(
        self,
        file_path: Path,
        user_id: int,
        max_chars: int = 10000,
    ) -> str | None:
        """Extract text content from file for LLM context.

        Args:
            file_path: Path to file.
            user_id: User ID for validation.
            max_chars: Maximum characters to extract.

        Returns:
            Text content or None if not extractable.
        """
        # Validate path
        self.workspace.validate_path(file_path, user_id)

        ext = file_path.suffix.lower()

        # Text-based files we can read directly
        text_extensions = {
            ".txt",
            ".md",
            ".py",
            ".js",
            ".ts",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".xml",
            ".html",
            ".css",
            ".sql",
            ".sh",
            ".bash",
            ".csv",
            ".log",
            ".rst",
            ".c",
            ".cpp",
            ".h",
            ".go",
            ".rs",
            ".java",
            ".rb",
            ".php",
        }

        if ext not in text_extensions:
            return None

        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            if len(content) > max_chars:
                content = content[:max_chars] + "\n\n[... truncated ...]"
            return content
        except Exception as e:
            logger.warning(f"Could not extract text from {file_path}: {e}")
            return None

    async def get_file_info(
        self,
        file_path: Path,
        user_id: int,
    ) -> dict | None:
        """Get file information.

        Args:
            file_path: Path to file.
            user_id: User ID for validation.

        Returns:
            Dict with file info or None.
        """
        try:
            self.workspace.validate_path(file_path, user_id)

            if not file_path.exists():
                return None

            stat = file_path.stat()

            return {
                "name": file_path.name,
                "extension": file_path.suffix,
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "path": str(file_path),
            }
        except (SecurityError, Exception) as e:
            logger.warning(f"Could not get file info: {e}")
            return None
