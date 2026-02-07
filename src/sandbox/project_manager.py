"""Project workspace manager — CRUD + file operations for sandboxed projects."""

import logging
import os
import re
import shutil
from pathlib import Path

from src.config import settings
from src.memory.database import DatabaseManager
from src.sandbox.manager import SecurityError, WorkspaceManager

logger = logging.getLogger(__name__)

# Reuse security constants from WorkspaceManager
ALLOWED_EXTENSIONS = WorkspaceManager.ALLOWED_EXTENSIONS
DANGEROUS_PATTERNS = WorkspaceManager.DANGEROUS_PATTERNS

PROJECT_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,50}$")


class ProjectManager:
    """Manages project workspaces with database tracking and file operations.

    Directory layout:
        ~/telegram-ai-workspace/projects/{user_id}/{project_name}/
    """

    def __init__(
        self,
        db: DatabaseManager,
        base_path: Path | None = None,
        max_projects: int | None = None,
        max_files: int | None = None,
        max_file_size: int | None = None,
    ):
        self.db = db
        self.base_path = base_path or settings.projects_path
        self.max_projects = max_projects or settings.project_max_projects_per_user
        self.max_files = max_files or settings.project_max_files_per_project
        self.max_file_size = max_file_size or settings.project_max_file_size_bytes

    def _user_dir(self, user_id: int) -> Path:
        return self.base_path / str(user_id)

    def _project_dir(self, user_id: int, name: str) -> Path:
        return self._user_dir(user_id) / name

    def _validate_name(self, name: str) -> None:
        """Validate project name."""
        if not PROJECT_NAME_RE.match(name):
            raise ValueError(
                f"Invalid project name: {name!r}. "
                "Use 1-50 chars: letters, digits, hyphens, underscores."
            )

    def _validate_file_path(self, filename: str, project_dir: Path) -> Path:
        """Validate and resolve a file path within a project.

        Supports subdirectories (e.g. 'src/main.py').
        Returns the resolved absolute path.
        """
        if not filename:
            raise SecurityError("Empty filename")

        # Check for dangerous patterns
        for pattern in DANGEROUS_PATTERNS:
            if re.search(pattern, filename):
                raise SecurityError(f"Dangerous path pattern: {filename}")

        # Check extension
        ext = Path(filename).suffix.lower()
        if not ext:
            raise SecurityError(f"No file extension: {filename}")
        if ext not in ALLOWED_EXTENSIONS:
            raise SecurityError(f"Extension not allowed: {ext}")

        # Resolve and ensure it stays within project
        resolved = (project_dir / filename).resolve()
        try:
            resolved.relative_to(project_dir.resolve())
        except ValueError:
            raise SecurityError(f"Path traversal detected: {filename}")

        return resolved

    async def create_project(
        self, user_id: int, name: str, description: str = ""
    ) -> dict:
        """Create a new project and set it as active."""
        self._validate_name(name)

        # Check project limit
        existing = await self._count_projects(user_id)
        if existing >= self.max_projects:
            raise ValueError(
                f"Project limit reached ({self.max_projects}). "
                "Delete an existing project first."
            )

        # Create directory
        project_dir = self._project_dir(user_id, name)
        project_dir.mkdir(parents=True, exist_ok=True)

        # Insert DB row
        try:
            await self.db.execute(
                "INSERT INTO projects (user_id, name, description, is_active) "
                "VALUES (?, ?, ?, 0)",
                (user_id, name, description),
            )
            await self.db.commit()
        except Exception as e:
            if "UNIQUE constraint" in str(e):
                raise ValueError(f"Project '{name}' already exists.")
            raise

        # Set as active
        await self.switch_project(user_id, name)

        return {"name": name, "description": description, "is_active": True}

    async def delete_project(self, user_id: int, name: str) -> bool:
        """Delete a project and its files."""
        self._validate_name(name)

        project_dir = self._project_dir(user_id, name)
        if project_dir.exists():
            shutil.rmtree(project_dir)

        cursor = await self.db.execute(
            "DELETE FROM projects WHERE user_id = ? AND name = ?",
            (user_id, name),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    async def list_projects(self, user_id: int) -> list[dict]:
        """List all projects for a user, with file counts."""
        rows = await self.db.fetch_all(
            "SELECT id, name, description, is_active, created_at, updated_at "
            "FROM projects WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        )

        projects = []
        for row in rows:
            project_dir = self._project_dir(user_id, row["name"])
            file_count = 0
            if project_dir.exists():
                file_count = sum(1 for _ in project_dir.rglob("*") if _.is_file())

            projects.append({
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "is_active": bool(row["is_active"]),
                "file_count": file_count,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            })

        return projects

    async def switch_project(self, user_id: int, name: str) -> None:
        """Set a project as the active project for a user."""
        self._validate_name(name)

        # Verify project exists
        row = await self.db.fetch_one(
            "SELECT id FROM projects WHERE user_id = ? AND name = ?",
            (user_id, name),
        )
        if not row:
            raise ValueError(f"Project '{name}' not found.")

        # Clear all active flags for user, then set target
        await self.db.execute(
            "UPDATE projects SET is_active = 0 WHERE user_id = ?",
            (user_id,),
        )
        await self.db.execute(
            "UPDATE projects SET is_active = 1, updated_at = datetime('now') "
            "WHERE user_id = ? AND name = ?",
            (user_id, name),
        )
        await self.db.commit()

    async def get_active_project(self, user_id: int) -> dict | None:
        """Return the active project for a user, or None."""
        row = await self.db.fetch_one(
            "SELECT id, name, description, created_at, updated_at "
            "FROM projects WHERE user_id = ? AND is_active = 1",
            (user_id,),
        )
        if not row:
            return None

        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    async def get_project_path(
        self, user_id: int, name: str | None = None
    ) -> Path:
        """Resolve filesystem path for a project.

        If name is None, uses the active project.
        """
        if name is None:
            active = await self.get_active_project(user_id)
            if not active:
                raise ValueError("No active project. Create or switch to one first.")
            name = active["name"]

        self._validate_name(name)
        project_dir = self._project_dir(user_id, name)
        if not project_dir.exists():
            raise ValueError(f"Project directory not found: {name}")

        return project_dir

    async def write_file(
        self,
        user_id: int,
        filename: str,
        content: str,
        project_name: str | None = None,
    ) -> Path:
        """Write a file to a project, creating subdirectories as needed."""
        project_dir = await self.get_project_path(user_id, project_name)
        resolved = self._validate_file_path(filename, project_dir)

        # Check size limit
        content_bytes = content.encode("utf-8")
        if len(content_bytes) > self.max_file_size:
            raise SecurityError(
                f"File too large: {len(content_bytes)} bytes "
                f"(max: {self.max_file_size})"
            )

        # Check file count limit (only count new files)
        if not resolved.exists():
            current_count = sum(
                1 for _ in project_dir.rglob("*") if _.is_file()
            )
            if current_count >= self.max_files:
                raise SecurityError(
                    f"File limit reached ({self.max_files}). "
                    "Delete some files first."
                )

        # Create parent directories
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")

        # Update project timestamp
        if project_name:
            name = project_name
        else:
            active = await self.get_active_project(user_id)
            name = active["name"] if active else None

        if name:
            await self.db.execute(
                "UPDATE projects SET updated_at = datetime('now') "
                "WHERE user_id = ? AND name = ?",
                (user_id, name),
            )
            await self.db.commit()

        return resolved

    async def read_file(
        self,
        user_id: int,
        filename: str,
        project_name: str | None = None,
    ) -> str:
        """Read a file from a project."""
        project_dir = await self.get_project_path(user_id, project_name)
        resolved = self._validate_file_path(filename, project_dir)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {filename}")

        return resolved.read_text(encoding="utf-8")

    async def list_files(
        self,
        user_id: int,
        project_name: str | None = None,
    ) -> list[str]:
        """List all files in a project (relative paths)."""
        project_dir = await self.get_project_path(user_id, project_name)

        if not project_dir.exists():
            return []

        files = []
        for path in sorted(project_dir.rglob("*")):
            if path.is_file():
                files.append(str(path.relative_to(project_dir)))

        return files

    async def delete_file(
        self,
        user_id: int,
        filename: str,
        project_name: str | None = None,
    ) -> bool:
        """Delete a file from a project."""
        project_dir = await self.get_project_path(user_id, project_name)
        resolved = self._validate_file_path(filename, project_dir)

        if resolved.exists():
            resolved.unlink()
            # Clean up empty parent directories
            parent = resolved.parent
            while parent != project_dir:
                if not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
                else:
                    break
            return True

        return False

    async def _count_projects(self, user_id: int) -> int:
        """Count projects for a user."""
        row = await self.db.fetch_one(
            "SELECT COUNT(*) as cnt FROM projects WHERE user_id = ?",
            (user_id,),
        )
        return row["cnt"] if row else 0
