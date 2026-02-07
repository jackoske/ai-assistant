"""Tests for the shell agent tool — command sanitization and execution."""

import pytest

from src.tools.shell_agent import sanitize_command, shell_agent


class TestSanitizeCommand:
    def test_simple_command(self):
        cmd, err = sanitize_command("ls -la")
        assert cmd == "ls -la"
        assert err is None

    def test_piped_command(self):
        cmd, err = sanitize_command("ps aux | grep python")
        assert cmd == "ps aux | grep python"
        assert err is None

    def test_chained_commands(self):
        cmd, err = sanitize_command("echo hello && echo world")
        assert cmd is not None
        assert err is None

    def test_reject_empty(self):
        cmd, err = sanitize_command("")
        assert cmd is None
        assert err == "empty command"

    def test_reject_sudo(self):
        cmd, err = sanitize_command("sudo rm -rf /")
        assert cmd is None
        assert "sudo" in err

    def test_reject_unknown_binary(self):
        cmd, err = sanitize_command("evil_binary --flag")
        assert cmd is None
        assert "unknown binary" in err

    def test_reject_rm_root(self):
        cmd, err = sanitize_command("rm /")
        assert cmd is None
        assert "not allowed" in err

    def test_strip_code_fences(self):
        cmd, err = sanitize_command("```bash\nls -la\n```")
        assert cmd == "ls -la"
        assert err is None

    def test_strip_backticks(self):
        cmd, err = sanitize_command("`pwd`")
        assert cmd == "pwd"
        assert err is None

    def test_strip_quotes(self):
        cmd, err = sanitize_command('"whoami"')
        assert cmd == "whoami"
        assert err is None

    def test_reject_sensitive_redirect(self):
        cmd, err = sanitize_command("echo bad > /etc/passwd")
        assert cmd is None
        assert "sensitive path" in err

    def test_allows_git(self):
        cmd, err = sanitize_command("git status")
        assert cmd == "git status"
        assert err is None

    def test_allows_docker(self):
        cmd, err = sanitize_command("docker ps")
        assert cmd == "docker ps"
        assert err is None


class TestShellAgent:
    @pytest.mark.asyncio
    async def test_simple_command(self):
        result = await shell_agent("echo hello")
        assert "hello" in result
        assert "$ echo hello" in result

    @pytest.mark.asyncio
    async def test_rejected_command(self):
        result = await shell_agent("sudo rm -rf /")
        assert "rejected" in result.lower()

    @pytest.mark.asyncio
    async def test_empty_command(self):
        result = await shell_agent("")
        assert "No command" in result

    @pytest.mark.asyncio
    async def test_pwd(self):
        result = await shell_agent("pwd")
        assert "$ pwd" in result
        assert "/" in result

    @pytest.mark.asyncio
    async def test_pipe(self):
        result = await shell_agent("echo 'line1\nline2' | wc -l")
        assert "$ echo" in result
