"""Tests for project workspace manager."""

import pytest

from src.sandbox.manager import SecurityError
from src.sandbox.project_manager import ProjectManager


@pytest.fixture
async def pm(in_memory_db, tmp_path):
    """Create a ProjectManager with in-memory DB and temp directory."""
    return ProjectManager(
        db=in_memory_db,
        base_path=tmp_path / "projects",
        max_projects=3,
        max_files=5,
        max_file_size=1024,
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


class TestProjectNameValidation:
    """Tests for project name validation."""

    async def test_valid_names(self, pm, user_id):
        await pm.create_project(user_id, "my-project")
        await pm.create_project(user_id, "test_123")

    async def test_invalid_name_spaces(self, pm, user_id):
        with pytest.raises(ValueError, match="Invalid project name"):
            await pm.create_project(user_id, "my project")

    async def test_invalid_name_special_chars(self, pm, user_id):
        with pytest.raises(ValueError, match="Invalid project name"):
            await pm.create_project(user_id, "my/project")

    async def test_invalid_name_dots(self, pm, user_id):
        with pytest.raises(ValueError, match="Invalid project name"):
            await pm.create_project(user_id, "../escape")

    async def test_empty_name(self, pm, user_id):
        with pytest.raises(ValueError, match="Invalid project name"):
            await pm.create_project(user_id, "")

    async def test_name_too_long(self, pm, user_id):
        with pytest.raises(ValueError, match="Invalid project name"):
            await pm.create_project(user_id, "a" * 51)


class TestProjectCRUD:
    """Tests for project create/read/update/delete."""

    async def test_create_project(self, pm, user_id, tmp_path):
        result = await pm.create_project(user_id, "myapp", "A test app")
        assert result["name"] == "myapp"
        assert result["description"] == "A test app"
        assert result["is_active"] is True

        # Verify directory was created
        project_dir = tmp_path / "projects" / str(user_id) / "myapp"
        assert project_dir.exists()

    async def test_create_duplicate(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(ValueError, match="already exists"):
            await pm.create_project(user_id, "myapp")

    async def test_project_limit(self, pm, user_id):
        for i in range(3):
            await pm.create_project(user_id, f"project{i}")
        with pytest.raises(ValueError, match="limit reached"):
            await pm.create_project(user_id, "one-too-many")

    async def test_delete_project(self, pm, user_id, tmp_path):
        await pm.create_project(user_id, "myapp")
        project_dir = tmp_path / "projects" / str(user_id) / "myapp"
        assert project_dir.exists()

        deleted = await pm.delete_project(user_id, "myapp")
        assert deleted is True
        assert not project_dir.exists()

    async def test_delete_nonexistent(self, pm, user_id):
        deleted = await pm.delete_project(user_id, "nope")
        assert deleted is False

    async def test_list_projects(self, pm, user_id):
        await pm.create_project(user_id, "alpha", "First")
        await pm.create_project(user_id, "beta", "Second")

        projects = await pm.list_projects(user_id)
        assert len(projects) == 2
        names = {p["name"] for p in projects}
        assert names == {"alpha", "beta"}

    async def test_list_empty(self, pm, user_id):
        projects = await pm.list_projects(user_id)
        assert projects == []

    async def test_list_includes_file_count(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "main.py", "print('hi')")
        await pm.write_file(user_id, "lib.py", "x = 1")

        projects = await pm.list_projects(user_id)
        assert projects[0]["file_count"] == 2


class TestProjectSwitching:
    """Tests for active project management."""

    async def test_switch_project(self, pm, user_id):
        await pm.create_project(user_id, "alpha")
        await pm.create_project(user_id, "beta")

        # beta should be active (last created)
        active = await pm.get_active_project(user_id)
        assert active["name"] == "beta"

        # Switch to alpha
        await pm.switch_project(user_id, "alpha")
        active = await pm.get_active_project(user_id)
        assert active["name"] == "alpha"

    async def test_switch_nonexistent(self, pm, user_id):
        with pytest.raises(ValueError, match="not found"):
            await pm.switch_project(user_id, "nope")

    async def test_no_active_project(self, pm, user_id):
        active = await pm.get_active_project(user_id)
        assert active is None

    async def test_only_one_active(self, pm, user_id):
        await pm.create_project(user_id, "alpha")
        await pm.create_project(user_id, "beta")

        projects = await pm.list_projects(user_id)
        active_count = sum(1 for p in projects if p["is_active"])
        assert active_count == 1


class TestFileOperations:
    """Tests for project file CRUD."""

    async def test_write_and_read(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "main.py", "print('hello')")

        content = await pm.read_file(user_id, "main.py")
        assert content == "print('hello')"

    async def test_write_with_subdirs(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "src/main.py", "# main")

        content = await pm.read_file(user_id, "src/main.py")
        assert content == "# main"

    async def test_write_overwrite(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "main.py", "v1")
        await pm.write_file(user_id, "main.py", "v2")

        content = await pm.read_file(user_id, "main.py")
        assert content == "v2"

    async def test_write_file_size_limit(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="too large"):
            await pm.write_file(user_id, "big.py", "x" * 2000)

    async def test_write_file_count_limit(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        for i in range(5):
            await pm.write_file(user_id, f"file{i}.py", f"# {i}")
        with pytest.raises(SecurityError, match="File limit"):
            await pm.write_file(user_id, "one_too_many.py", "# nope")

    async def test_read_nonexistent(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(FileNotFoundError):
            await pm.read_file(user_id, "nope.py")

    async def test_list_files(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "main.py", "# main")
        await pm.write_file(user_id, "src/lib.py", "# lib")

        files = await pm.list_files(user_id)
        assert "main.py" in files
        assert "src/lib.py" in files

    async def test_list_files_empty(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        files = await pm.list_files(user_id)
        assert files == []

    async def test_delete_file(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "main.py", "# delete me")

        deleted = await pm.delete_file(user_id, "main.py")
        assert deleted is True

        with pytest.raises(FileNotFoundError):
            await pm.read_file(user_id, "main.py")

    async def test_delete_nonexistent_file(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        deleted = await pm.delete_file(user_id, "nope.py")
        assert deleted is False

    async def test_delete_file_cleans_empty_dirs(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        await pm.write_file(user_id, "src/deep/file.py", "# deep")

        await pm.delete_file(user_id, "src/deep/file.py")

        project_dir = await pm.get_project_path(user_id)
        assert not (project_dir / "src" / "deep").exists()


class TestPathTraversal:
    """Tests for path traversal prevention."""

    async def test_dotdot_traversal(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="Dangerous"):
            await pm.write_file(user_id, "../../../etc/passwd", "pwned")

    async def test_absolute_path(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="Dangerous"):
            await pm.write_file(user_id, "/etc/passwd", "pwned")

    async def test_null_byte(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="Dangerous"):
            await pm.write_file(user_id, "file.py\x00.sh", "pwned")

    async def test_disallowed_extension(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="Extension not allowed"):
            await pm.write_file(user_id, "payload.exe", "pwned")

    async def test_no_extension(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="No file extension"):
            await pm.write_file(user_id, "Makefile", "pwned")

    async def test_home_reference(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        with pytest.raises(SecurityError, match="Dangerous"):
            await pm.write_file(user_id, "~/.bashrc", "pwned")


class TestProjectPath:
    """Tests for get_project_path."""

    async def test_get_active_path(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        path = await pm.get_project_path(user_id)
        assert path.name == "myapp"
        assert path.exists()

    async def test_get_named_path(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        path = await pm.get_project_path(user_id, "myapp")
        assert path.name == "myapp"

    async def test_no_active_project(self, pm, user_id):
        with pytest.raises(ValueError, match="No active project"):
            await pm.get_project_path(user_id)

    async def test_nonexistent_project_dir(self, pm, user_id):
        await pm.create_project(user_id, "myapp")
        # Manually remove the directory
        import shutil
        project_dir = pm._project_dir(user_id, "myapp")
        shutil.rmtree(project_dir)

        with pytest.raises(ValueError, match="not found"):
            await pm.get_project_path(user_id, "myapp")
