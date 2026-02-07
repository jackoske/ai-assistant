"""SQLite database manager with async support."""

import logging
from pathlib import Path

import aiosqlite

from src.config import settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Async SQLite database manager with migration support."""

    MIGRATIONS_DIR = Path(__file__).parent / "migrations"

    def __init__(self, db_path: Path | str | None = None):
        """Initialize database manager.

        Args:
            db_path: Path to database file. Use ":memory:" for in-memory.
        """
        if db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = str(db_path or settings.database_path)
        self._connection: aiosqlite.Connection | None = None

    async def connect(self) -> aiosqlite.Connection:
        """Get or create database connection."""
        if self._connection is None:
            # Ensure parent directory exists for file-based DB
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

            self._connection = await aiosqlite.connect(self.db_path)

            # Enable foreign keys
            await self._connection.execute("PRAGMA foreign_keys = ON")

            # Use WAL mode for better concurrency (only for file-based)
            if self.db_path != ":memory:":
                await self._connection.execute("PRAGMA journal_mode = WAL")

            # Row factory for dict-like access
            self._connection.row_factory = aiosqlite.Row

            logger.info(f"Connected to database: {self.db_path}")

        return self._connection

    async def close(self) -> None:
        """Close database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None
            logger.info("Database connection closed")

    async def run_migrations(self) -> None:
        """Run all pending migrations."""
        conn = await self.connect()

        # Create migrations tracking table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS _migrations (
                id INTEGER PRIMARY KEY,
                filename TEXT UNIQUE NOT NULL,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        await conn.commit()

        # Get applied migrations
        cursor = await conn.execute("SELECT filename FROM _migrations")
        applied = {row[0] for row in await cursor.fetchall()}

        # Find and apply new migrations
        migration_files = sorted(self.MIGRATIONS_DIR.glob("*.sql"))

        for migration_file in migration_files:
            if migration_file.name not in applied:
                logger.info(f"Applying migration: {migration_file.name}")

                sql = migration_file.read_text()
                await conn.executescript(sql)

                await conn.execute(
                    "INSERT INTO _migrations (filename) VALUES (?)",
                    (migration_file.name,),
                )
                await conn.commit()

                logger.info(f"Migration applied: {migration_file.name}")

    async def execute(
        self,
        sql: str,
        params: tuple | None = None,
    ) -> aiosqlite.Cursor:
        """Execute SQL statement.

        Args:
            sql: SQL statement.
            params: Query parameters.

        Returns:
            Cursor with results.
        """
        conn = await self.connect()
        return await conn.execute(sql, params or ())

    async def execute_many(
        self,
        sql: str,
        params_list: list[tuple],
    ) -> aiosqlite.Cursor:
        """Execute SQL statement with multiple parameter sets.

        Args:
            sql: SQL statement.
            params_list: List of parameter tuples.

        Returns:
            Cursor.
        """
        conn = await self.connect()
        return await conn.executemany(sql, params_list)

    async def fetch_one(
        self,
        sql: str,
        params: tuple | None = None,
    ) -> aiosqlite.Row | None:
        """Fetch single row.

        Args:
            sql: SQL statement.
            params: Query parameters.

        Returns:
            Row or None.
        """
        cursor = await self.execute(sql, params)
        return await cursor.fetchone()

    async def fetch_all(
        self,
        sql: str,
        params: tuple | None = None,
    ) -> list[aiosqlite.Row]:
        """Fetch all rows.

        Args:
            sql: SQL statement.
            params: Query parameters.

        Returns:
            List of rows.
        """
        cursor = await self.execute(sql, params)
        return await cursor.fetchall()

    async def commit(self) -> None:
        """Commit current transaction."""
        if self._connection:
            await self._connection.commit()

    async def __aenter__(self) -> "DatabaseManager":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()
