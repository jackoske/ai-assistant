"""Tests for bubblewrap sandbox execution."""

import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from src.sandbox.bwrap import (
    MAX_OUTPUT_CHARS,
    _build_bwrap_command,
    _format_output,
    _validate_javascript,
    _validate_python,
    bwrap_exec,
    check_bwrap_available,
)


class TestCheckBwrapAvailable:
    """Tests for bwrap availability check."""

    def test_available(self):
        with patch("src.sandbox.bwrap.shutil.which", return_value="/usr/bin/bwrap"):
            assert check_bwrap_available() is True

    def test_not_available(self):
        with patch("src.sandbox.bwrap.shutil.which", return_value=None):
            assert check_bwrap_available() is False


class TestBuildBwrapCommand:
    """Tests for bwrap command construction."""

    def test_python_command(self):
        cmd = _build_bwrap_command("/projects/1/myapp", "main.py", "python")
        assert "bwrap" == cmd[0]
        assert "--unshare-all" in cmd
        assert "--die-with-parent" in cmd
        assert "--new-session" in cmd
        assert "--clearenv" in cmd
        assert "--bind" in cmd
        # Check project dir binding
        bind_idx = cmd.index("--bind")
        assert cmd[bind_idx + 1] == "/projects/1/myapp"
        assert cmd[bind_idx + 2] == "/workspace"
        # Check chdir
        chdir_idx = cmd.index("--chdir")
        assert cmd[chdir_idx + 1] == "/workspace"
        # Check execution command
        assert cmd[-3] == "python3"
        assert cmd[-2] == "-u"
        assert cmd[-1] == "main.py"

    def test_javascript_command(self):
        cmd = _build_bwrap_command("/projects/1/myapp", "index.js", "javascript")
        assert cmd[-2] == "node"
        assert cmd[-1] == "index.js"

    def test_unsupported_language(self):
        with pytest.raises(ValueError, match="Unsupported language"):
            _build_bwrap_command("/projects/1/myapp", "main.rb", "ruby")

    def test_env_isolation(self):
        cmd = _build_bwrap_command("/projects/1/myapp", "main.py", "python")
        # Verify HOME is set to /tmp, not real home
        setenv_indices = [i for i, x in enumerate(cmd) if x == "--setenv"]
        env_vars = {}
        for idx in setenv_indices:
            env_vars[cmd[idx + 1]] = cmd[idx + 2]
        assert env_vars["HOME"] == "/tmp"
        assert "PATH" in env_vars
        assert "LANG" in env_vars

    def test_ro_bind_usr(self):
        cmd = _build_bwrap_command("/projects/1/myapp", "main.py", "python")
        ro_idx = cmd.index("--ro-bind")
        assert cmd[ro_idx + 1] == "/usr"
        assert cmd[ro_idx + 2] == "/usr"


class TestValidation:
    """Tests for fallback code validation."""

    def test_python_forbidden_import(self):
        assert _validate_python("import os") is not None
        assert _validate_python("import subprocess") is not None
        assert _validate_python("from sys import exit") is not None

    def test_python_allowed(self):
        assert _validate_python("print('hello')") is None
        assert _validate_python("x = 1 + 2") is None

    def test_python_forbidden_builtins(self):
        assert _validate_python("eval('1+1')") is not None
        assert _validate_python("exec('pass')") is not None
        assert _validate_python("open('file.txt')") is not None

    def test_js_forbidden(self):
        assert _validate_javascript("require('fs')") is not None
        assert _validate_javascript("eval('code')") is not None

    def test_js_allowed(self):
        assert _validate_javascript("console.log('hi')") is None
        assert _validate_javascript("const x = 42;") is None


class TestFormatOutput:
    """Tests for output formatting."""

    def test_stdout_only(self):
        result = _format_output(b"hello world", b"", 0)
        assert result == "hello world"

    def test_stderr_only(self):
        result = _format_output(b"", b"error!", 1)
        assert "STDERR:" in result
        assert "error!" in result
        assert "Exit code: 1" in result

    def test_both_streams(self):
        result = _format_output(b"output", b"warning", 0)
        assert "output" in result
        assert "STDERR:" in result
        assert "warning" in result

    def test_no_output(self):
        result = _format_output(b"", b"", 0)
        assert result == "(no output)"

    def test_truncation(self):
        long_output = b"x" * (MAX_OUTPUT_CHARS + 1000)
        result = _format_output(long_output, b"", 0)
        assert len(result) <= MAX_OUTPUT_CHARS + 50  # Allow for truncation message
        assert "truncated" in result


class TestBwrapExec:
    """Tests for the main bwrap_exec function."""

    @pytest.mark.asyncio
    async def test_fallback_with_valid_python(self, tmp_path):
        """Test fallback execution with valid Python code."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "main.py").write_text("print('hello from fallback')")

        with patch("src.sandbox.bwrap.check_bwrap_available", return_value=False):
            result = await bwrap_exec(str(project_dir), "main.py", "python", timeout=10)

        assert "[Warning: bwrap not available" in result
        assert "hello from fallback" in result

    @pytest.mark.asyncio
    async def test_fallback_rejects_forbidden_code(self, tmp_path):
        """Test that fallback validates code patterns."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "main.py").write_text("import os\nos.system('whoami')")

        with patch("src.sandbox.bwrap.check_bwrap_available", return_value=False):
            result = await bwrap_exec(str(project_dir), "main.py", "python", timeout=10)

        assert "Security violation" in result

    @pytest.mark.asyncio
    async def test_fallback_file_not_found(self, tmp_path):
        """Test fallback with missing file."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()

        with patch("src.sandbox.bwrap.check_bwrap_available", return_value=False):
            result = await bwrap_exec(str(project_dir), "missing.py", "python", timeout=10)

        assert "File not found" in result

    @pytest.mark.asyncio
    async def test_fallback_timeout(self, tmp_path):
        """Test fallback timeout handling."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "slow.py").write_text("import time\ntime.sleep(60)")

        with patch("src.sandbox.bwrap.check_bwrap_available", return_value=False), \
             patch("src.sandbox.bwrap._validate_python", return_value=None):
            result = await bwrap_exec(str(project_dir), "slow.py", "python", timeout=1)

        assert "timed out" in result

    @pytest.mark.asyncio
    @pytest.mark.skipif(not shutil.which("bwrap"), reason="bwrap not installed")
    async def test_bwrap_real_python(self, tmp_path):
        """Integration test with real bwrap (skipped if not installed)."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "main.py").write_text("print('sandboxed!')")

        result = await bwrap_exec(str(project_dir), "main.py", "python", timeout=10)
        assert "sandboxed!" in result
        assert "Warning" not in result

    @pytest.mark.asyncio
    @pytest.mark.skipif(not shutil.which("bwrap"), reason="bwrap not installed")
    async def test_bwrap_no_network(self, tmp_path):
        """Integration test: network should be isolated."""
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "net.py").write_text(
            "import urllib.request\n"
            "try:\n"
            "    urllib.request.urlopen('http://example.com', timeout=2)\n"
            "    print('NETWORK_OK')\n"
            "except Exception as e:\n"
            "    print(f'NETWORK_BLOCKED: {e}')\n"
        )

        result = await bwrap_exec(str(project_dir), "net.py", "python", timeout=10)
        assert "NETWORK_BLOCKED" in result
