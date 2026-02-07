"""Tests for the project workspace tool."""

from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from src.sandbox.project_manager import ProjectManager
from src.tools.project import (
    current_user_id,
    init_project_tool,
    project_tool,
    _detect_language,
)


@pytest.fixture
async def pm(in_memory_db, tmp_path):
    """Create a ProjectManager with in-memory DB and temp directory."""
    return ProjectManager(
        db=in_memory_db,
        base_path=tmp_path / "projects",
    )


@pytest.fixture
async def user_id(in_memory_db):
    """Create a test user and return its internal ID."""
    await in_memory_db.execute(
        "INSERT INTO users (telegram_id, username, first_name) VALUES (?, ?, ?)",
        (12345, "testuser", "Test"),
    )
    await in_memory_db.commit()
    row = await in_memory_db.fetch_one(
        "SELECT id FROM users WHERE telegram_id = ?", (12345,)
    )
    return row["id"]


@pytest.fixture
def setup_tool(pm, user_id):
    """Initialize the project tool and set user context."""
    init_project_tool(pm)
    token = current_user_id.set(user_id)
    yield
    current_user_id.reset(token)


class TestDetectLanguage:
    """Tests for language detection from filename."""

    def test_python(self):
        assert _detect_language("main.py") == "python"

    def test_javascript(self):
        assert _detect_language("index.js") == "javascript"

    def test_mjs(self):
        assert _detect_language("module.mjs") == "javascript"

    def test_default_python(self):
        assert _detect_language("unknown.txt") == "python"


class TestSubCommandRouting:
    """Tests for sub-command dispatch."""

    async def test_empty_argument(self, setup_tool):
        result = await project_tool("")
        assert "Usage:" in result

    async def test_unknown_subcommand(self, setup_tool):
        result = await project_tool("foobar")
        assert "Unknown sub-command" in result

    async def test_create(self, setup_tool):
        result = await project_tool("create myapp A test project")
        assert "created" in result
        assert "myapp" in result

    async def test_create_no_name(self, setup_tool):
        result = await project_tool("create")
        assert "Usage:" in result

    async def test_delete(self, setup_tool):
        await project_tool("create myapp")
        result = await project_tool("delete myapp")
        assert "deleted" in result

    async def test_delete_no_name(self, setup_tool):
        result = await project_tool("delete")
        assert "Usage:" in result

    async def test_list_empty(self, setup_tool):
        result = await project_tool("list")
        assert "No projects" in result

    async def test_list_with_projects(self, setup_tool):
        await project_tool("create alpha")
        await project_tool("create beta")
        result = await project_tool("list")
        assert "alpha" in result
        assert "beta" in result

    async def test_switch(self, setup_tool):
        await project_tool("create alpha")
        await project_tool("create beta")
        result = await project_tool("switch alpha")
        assert "Switched" in result
        assert "alpha" in result

    async def test_switch_no_name(self, setup_tool):
        result = await project_tool("switch")
        assert "Usage:" in result

    async def test_files_empty(self, setup_tool):
        await project_tool("create myapp")
        result = await project_tool("files")
        assert "No files" in result

    async def test_write_and_read(self, setup_tool):
        await project_tool("create myapp")
        result = await project_tool("write main.py\nprint('hello')")
        assert "written" in result
        assert "main.py" in result

        result = await project_tool("read main.py")
        assert "print('hello')" in result

    async def test_write_no_newline(self, setup_tool):
        await project_tool("create myapp")
        result = await project_tool("write main.py")
        assert "Usage:" in result

    async def test_read_no_filename(self, setup_tool):
        result = await project_tool("read")
        assert "Usage:" in result

    async def test_files_after_write(self, setup_tool):
        await project_tool("create myapp")
        await project_tool("write main.py\nprint('hi')")
        result = await project_tool("files")
        assert "main.py" in result

    async def test_run_no_filename(self, setup_tool):
        result = await project_tool("run")
        assert "Usage:" in result

    async def test_exec_no_code(self, setup_tool):
        result = await project_tool("exec")
        assert "Usage:" in result


class TestRunCommand:
    """Tests for run sub-command with mocked bwrap."""

    async def test_run_calls_bwrap(self, setup_tool):
        await project_tool("create myapp")
        await project_tool("write main.py\nprint('hi')")

        with patch("src.tools.project.bwrap_exec", new_callable=AsyncMock) as mock_bwrap:
            mock_bwrap.return_value = "hi"
            result = await project_tool("run main.py")
            assert result == "hi"
            mock_bwrap.assert_called_once()
            args = mock_bwrap.call_args
            assert args[0][1] == "main.py"
            assert args[0][2] == "python"

    async def test_run_javascript(self, setup_tool):
        await project_tool("create myapp")
        await project_tool("write index.js\nconsole.log('hi')")

        with patch("src.tools.project.bwrap_exec", new_callable=AsyncMock) as mock_bwrap:
            mock_bwrap.return_value = "hi"
            result = await project_tool("run index.js")
            args = mock_bwrap.call_args
            assert args[0][2] == "javascript"


class TestExecCommand:
    """Tests for exec sub-command with mocked bwrap."""

    async def test_exec_creates_temp_and_cleans_up(self, setup_tool, pm, user_id):
        await project_tool("create myapp")
        project_dir = await pm.get_project_path(user_id)

        with patch("src.tools.project.bwrap_exec", new_callable=AsyncMock) as mock_bwrap:
            mock_bwrap.return_value = "42"
            result = await project_tool("exec print(42)")
            assert result == "42"

        # Temp file should be cleaned up
        temp_files = list(project_dir.glob("_exec_tmp*"))
        assert len(temp_files) == 0


class TestErrorHandling:
    """Tests for error handling in the project tool."""

    async def test_no_project_manager(self):
        init_project_tool(None)
        token = current_user_id.set(1)
        try:
            with pytest.raises(RuntimeError, match="not initialized"):
                await project_tool("list")
        finally:
            current_user_id.reset(token)

    async def test_invalid_project_name(self, setup_tool):
        result = await project_tool("create bad/name")
        assert "Error" in result

    async def test_create_error_messages(self, setup_tool):
        """Test that error messages are user-friendly."""
        result = await project_tool("create ../escape")
        assert "Error" in result
