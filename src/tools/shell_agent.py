"""Async shell agent with integrated command sanitization."""

import asyncio
import logging
import re
import shlex
from typing import Optional

from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

ALLOWED_COMMANDS = frozenset({
    "awk", "bash", "bc", "cat", "cd", "chmod", "chown", "cp", "curl", "cut",
    "date", "df", "diff", "dig", "docker", "du", "echo", "env", "fd", "file",
    "find", "free", "git", "grep", "head", "hostname", "htop", "hyprctl",
    "ifconfig", "iostat", "ip", "journalctl", "jq", "kill", "less", "ls",
    "lsblk", "lscpu", "man", "mkdir", "mount", "mv", "netstat", "node",
    "npm", "ping", "pip", "playerctl", "printenv", "ps", "pwd", "python",
    "python3", "rg", "rm", "sed", "sensors", "service", "sleep", "sort",
    "ss", "stat", "systemctl", "tail", "tar", "test", "top", "touch",
    "traceroute", "tree", "umount", "uname", "uniq", "unzip", "uptime",
    "vmstat", "wc", "wget", "which", "whoami", "xargs", "zip",
})

# Operators that separate commands in a pipeline
PIPE_OPERATORS = frozenset({"|", "||", "&", "&&", ";", ";;"})

# Dangerous root-level operations
DANGEROUS_ROOT_OPS = frozenset({"rm", "cp", "mv", "chmod", "chown"})

TIMEOUT_SECONDS = 20
MAX_OUTPUT_CHARS = 4000


def sanitize_command(command: str) -> tuple[Optional[str], Optional[str]]:
    """Validate and sanitize a shell command.

    Returns (sanitized_command, error_reason). If command is rejected,
    sanitized_command is None and error_reason explains why.
    """
    command = (command or "").strip()
    if not command:
        return None, "empty command"

    # Strip code fences
    if command.startswith("```") and command.endswith("```"):
        inner = command[3:-3].strip()
        parts = inner.split("\n", 1)
        if len(parts) == 2 and re.match(r"^[a-zA-Z0-9_+-]+$", parts[0].strip()):
            command = parts[1].strip()
        else:
            command = inner
    elif (
        (command.startswith("`") and command.endswith("`"))
        or (command.startswith('"') and command.endswith('"'))
        or (command.startswith("'") and command.endswith("'"))
    ):
        command = command[1:-1].strip()

    if not command:
        return None, "empty after stripping"

    # Reject sudo
    if command.lower().startswith("sudo"):
        return None, "sudo is not allowed"

    # Reject redirections to sensitive paths
    if re.search(r">\s*/etc/|>\s*/dev/|>\s*~/\.", command):
        return None, "redirection to sensitive path"

    try:
        tokens = shlex.split(command)
    except ValueError as e:
        return None, f"parse error: {e}"

    if not tokens:
        return None, "no tokens"

    need_binary = True
    for i, token in enumerate(tokens):
        if token in PIPE_OPERATORS:
            need_binary = True
            continue

        if need_binary:
            if token not in ALLOWED_COMMANDS:
                return None, f"unknown binary: {token!r}"
            # Block destructive root ops like `rm /`
            if token in DANGEROUS_ROOT_OPS and i + 1 < len(tokens) and tokens[i + 1] == "/":
                return None, f"{token} / is not allowed"
            need_binary = False

    return command, None


async def shell_agent(prompt: str) -> str:
    """Execute a sanitized shell command asynchronously."""
    prompt = (prompt or "").strip()
    if not prompt:
        return "No command provided."

    sanitized, error = sanitize_command(prompt)
    if not sanitized:
        return f"Command rejected: {error}"

    logger.info(f"Shell agent executing: {sanitized!r}")

    try:
        proc = await asyncio.create_subprocess_shell(
            sanitized,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        proc.kill()
        return f"Command timed out after {TIMEOUT_SECONDS}s:\n`{sanitized}`"
    except Exception as e:
        return f"Execution error: {e}"

    out = (stdout or b"").decode(errors="replace").strip()
    err = (stderr or b"").decode(errors="replace").strip()

    # Truncate long output
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + "\n... (truncated)"

    parts = [f"$ {sanitized}"]
    if out:
        parts.append(out)
    if err:
        parts.append(f"stderr: {err}")
    if proc.returncode and proc.returncode != 0:
        parts.append(f"exit code: {proc.returncode}")

    return "\n".join(parts)


def register():
    """Register the shell agent tool."""
    tool_registry.register(Tool(
        name="shell_agent",
        description="Execute shell commands safely and return output",
        function=shell_agent,
        triggers=["cmd:", "shell", "run command", "execute"],
        command="agent",
    ))
