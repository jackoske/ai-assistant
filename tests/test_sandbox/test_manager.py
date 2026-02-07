"""Tests for workspace manager security."""

import pytest

from src.sandbox.manager import SecurityError, WorkspaceManager


@pytest.fixture
def workspace(tmp_path):
    """Create workspace manager with temp directory."""
    return WorkspaceManager(base_path=tmp_path, max_file_size=1024 * 1024)


class TestFilenameValidation:
    """Tests for filename security validation."""

    def test_valid_filename(self, workspace):
        """Valid filenames should pass."""
        assert workspace.validate_filename("test.py") is True
        assert workspace.validate_filename("my_file.txt") is True
        assert workspace.validate_filename("file-name.md") is True

    def test_empty_filename(self, workspace):
        """Empty filename should fail."""
        with pytest.raises(SecurityError, match="Empty filename"):
            workspace.validate_filename("")

    def test_path_traversal_dotdot(self, workspace):
        """Path traversal with .. should fail."""
        with pytest.raises(SecurityError, match="Dangerous"):
            workspace.validate_filename("../../../etc/passwd")

    def test_path_traversal_backslash(self, workspace):
        """Path traversal with backslash should fail."""
        with pytest.raises(SecurityError, match="Dangerous"):
            workspace.validate_filename("..\\..\\file.txt")

    def test_absolute_path(self, workspace):
        """Absolute paths should fail."""
        with pytest.raises(SecurityError, match="Dangerous"):
            workspace.validate_filename("/etc/passwd")

    def test_home_reference(self, workspace):
        """Home directory reference should fail."""
        with pytest.raises(SecurityError, match="Dangerous"):
            workspace.validate_filename("~/file.txt")

    def test_null_byte_injection(self, workspace):
        """Null byte injection should fail."""
        with pytest.raises(SecurityError, match="Dangerous"):
            workspace.validate_filename("file.txt\x00.sh")

    def test_subdirectory_in_name(self, workspace):
        """Subdirectory in filename should fail."""
        with pytest.raises(SecurityError, match="Path traversal"):
            workspace.validate_filename("subdir/file.txt")


class TestExtensionValidation:
    """Tests for file extension validation."""

    def test_allowed_extensions(self, workspace):
        """Allowed extensions should pass."""
        for ext in [".py", ".js", ".md", ".txt", ".json", ".yaml"]:
            assert workspace.validate_extension(f"file{ext}") is True

    def test_disallowed_extension(self, workspace):
        """Disallowed extensions should fail."""
        with pytest.raises(SecurityError, match="Extension not allowed"):
            workspace.validate_extension("file.exe")

    def test_no_extension(self, workspace):
        """Files without extension should fail."""
        with pytest.raises(SecurityError, match="No file extension"):
            workspace.validate_extension("Makefile")

    def test_case_insensitive(self, workspace):
        """Extension check should be case insensitive."""
        assert workspace.validate_extension("file.PY") is True
        assert workspace.validate_extension("file.JSON") is True


class TestSizeValidation:
    """Tests for file size validation."""

    def test_valid_size(self, workspace):
        """Valid file sizes should pass."""
        assert workspace.validate_size(1000) is True
        assert workspace.validate_size(1024 * 1024) is True  # Max size

    def test_oversized_file(self, workspace):
        """Oversized files should fail."""
        with pytest.raises(SecurityError, match="too large"):
            workspace.validate_size(1024 * 1024 + 1)


class TestPathValidation:
    """Tests for path security validation."""

    async def test_valid_path_inbox(self, workspace, tmp_path):
        """Valid inbox path should pass."""
        user_id = 12345
        valid_path = tmp_path / "inbox" / str(user_id) / "file.txt"
        valid_path.parent.mkdir(parents=True, exist_ok=True)
        valid_path.touch()

        assert workspace.validate_path(valid_path, user_id) is True

    async def test_valid_path_workspace(self, workspace, tmp_path):
        """Valid workspace path should pass."""
        user_id = 12345
        valid_path = tmp_path / "workspace" / str(user_id) / "file.txt"
        valid_path.parent.mkdir(parents=True, exist_ok=True)
        valid_path.touch()

        assert workspace.validate_path(valid_path, user_id) is True

    async def test_path_outside_allowed(self, workspace, tmp_path):
        """Path outside allowed directories should fail."""
        with pytest.raises(SecurityError, match="outside allowed"):
            workspace.validate_path(tmp_path / "other" / "file.txt", 12345)

    async def test_path_different_user(self, workspace, tmp_path):
        """Path from different user should fail."""
        other_user_path = tmp_path / "inbox" / "99999" / "file.txt"
        with pytest.raises(SecurityError, match="outside allowed"):
            workspace.validate_path(other_user_path, 12345)


class TestFileOperations:
    """Tests for file save/read operations."""

    async def test_save_file(self, workspace, tmp_path):
        """Test saving a file."""
        content = b"Hello, World!"
        path = await workspace.save_file(
            user_id=12345,
            filename="test.txt",
            content=content,
            target="inbox",
        )

        assert path.exists()
        assert path.read_bytes() == content
        assert path.parent == tmp_path / "inbox" / "12345"

    async def test_save_file_invalid_extension(self, workspace):
        """Saving file with invalid extension should fail."""
        with pytest.raises(SecurityError, match="Extension not allowed"):
            await workspace.save_file(
                user_id=12345,
                filename="malware.exe",
                content=b"bad stuff",
                target="inbox",
            )

    async def test_save_file_oversized(self, workspace):
        """Saving oversized file should fail."""
        large_content = b"x" * (1024 * 1024 + 1)
        with pytest.raises(SecurityError, match="too large"):
            await workspace.save_file(
                user_id=12345,
                filename="large.txt",
                content=large_content,
                target="inbox",
            )

    async def test_read_file(self, workspace, tmp_path):
        """Test reading a file."""
        # First save a file
        content = b"Test content"
        path = await workspace.save_file(
            user_id=12345,
            filename="test.txt",
            content=content,
            target="workspace",
        )

        # Read it back
        read_content = await workspace.read_file(12345, path)
        assert read_content == content

    async def test_list_files(self, workspace, tmp_path):
        """Test listing files."""
        # Save some files
        for i in range(3):
            await workspace.save_file(
                user_id=12345,
                filename=f"file{i}.txt",
                content=f"Content {i}".encode(),
                target="workspace",
            )

        files = await workspace.list_files(12345, "workspace")
        assert len(files) == 3

    async def test_archive_file(self, workspace, tmp_path):
        """Test archiving a file."""
        # Save a file
        path = await workspace.save_file(
            user_id=12345,
            filename="to_archive.txt",
            content=b"Archive me",
            target="workspace",
        )

        # Archive it
        archive_path = await workspace.archive_file(12345, path)

        assert not path.exists()
        assert archive_path.exists()
        assert archive_path.parent == tmp_path / "archive" / "12345"

    async def test_delete_file(self, workspace, tmp_path):
        """Test deleting a file."""
        # Save a file
        path = await workspace.save_file(
            user_id=12345,
            filename="to_delete.txt",
            content=b"Delete me",
            target="inbox",
        )

        # Delete it
        result = await workspace.delete_file(12345, path)

        assert result is True
        assert not path.exists()


class TestWorkspaceStats:
    """Tests for workspace statistics."""

    async def test_get_stats(self, workspace, tmp_path):
        """Test getting workspace statistics."""
        # Save some files
        await workspace.save_file(12345, "file1.txt", b"a" * 100, "inbox")
        await workspace.save_file(12345, "file2.txt", b"b" * 200, "workspace")

        stats = await workspace.get_workspace_stats(12345)

        assert "inbox" in stats
        assert "workspace" in stats
        assert stats["inbox"]["file_count"] == 1
        assert stats["workspace"]["file_count"] == 1
