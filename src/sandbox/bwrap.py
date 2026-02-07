"""Bubblewrap (bwrap) sandbox for secure code execution."""

import asyncio
import logging
import re
import shutil

from src.config import settings

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 4000

# Forbidden patterns for fallback (non-bwrap) execution
PYTHON_FORBIDDEN = [
    r"\bimport\s+(os|subprocess|shutil|sys|socket)\b",
    r"\bfrom\s+(os|subprocess|shutil|sys|socket)\b",
    r"\b__import__\s*\(",
    r"\bopen\s*\(",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bcompile\s*\(",
    r"\bgetattr\s*\(",
    r"\bglobals\s*\(",
    r"\bbreakpoint\s*\(",
]

JS_FORBIDDEN = [
    r"\brequire\s*\(",
    r"\bprocess\b",
    r"\bchild_process\b",
    r"\bfs\b\.",
    r"\beval\s*\(",
    r"\bFunction\s*\(",
    r"\bimport\s*\(",
]


def _validate_python(code: str) -> str | None:
    """Validate Python code against forbidden patterns. Returns error or None."""
    for pattern in PYTHON_FORBIDDEN:
        match = re.search(pattern, code)
        if match:
            return f"Forbidden pattern: {match.group()}"
    return None


def _validate_javascript(code: str) -> str | None:
    """Validate JavaScript code against forbidden patterns. Returns error or None."""
    for pattern in JS_FORBIDDEN:
        match = re.search(pattern, code)
        if match:
            return f"Forbidden pattern: {match.group()}"
    return None


def check_bwrap_available() -> bool:
    """Check if bubblewrap (bwrap) is installed."""
    return shutil.which("bwrap") is not None


def _build_bwrap_command(
    project_dir: str,
    entrypoint: str,
    language: str,
) -> list[str]:
    """Build the bwrap command with namespace isolation."""
    cmd = [
        "bwrap",
        # Read-only bind system directories
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        # Minimal filesystems
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        # Bind project directory as /workspace
        "--bind", project_dir, "/workspace",
        "--chdir", "/workspace",
        # Namespace isolation
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        # Clean environment — no API keys leak
        "--clearenv",
        "--setenv", "HOME", "/tmp",
        "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8",
    ]

    # Add the actual execution command
    if language == "python":
        cmd.extend(["python3", "-u", entrypoint])
    elif language == "javascript":
        cmd.extend(["node", entrypoint])
    else:
        raise ValueError(f"Unsupported language: {language}")

    return cmd


async def bwrap_exec(
    project_dir: str,
    entrypoint: str,
    language: str,
    timeout: float | None = None,
) -> str:
    """Execute code in a bubblewrap sandbox.

    If bwrap is not available, falls back to direct subprocess execution
    with Python-level validation.

    Args:
        project_dir: Path to the project directory.
        entrypoint: Filename to execute (relative to project_dir).
        language: "python" or "javascript".
        timeout: Execution timeout in seconds.

    Returns:
        Execution output (stdout + stderr), truncated to MAX_OUTPUT_CHARS.
    """
    if timeout is None:
        timeout = settings.project_exec_timeout_seconds

    use_bwrap = settings.bwrap_enabled and check_bwrap_available()

    if use_bwrap:
        return await _run_with_bwrap(project_dir, entrypoint, language, timeout)
    else:
        return await _run_fallback(project_dir, entrypoint, language, timeout)


async def _run_with_bwrap(
    project_dir: str,
    entrypoint: str,
    language: str,
    timeout: float,
) -> str:
    """Run code inside bwrap sandbox."""
    cmd = _build_bwrap_command(project_dir, entrypoint, language)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return f"Execution timed out after {timeout}s"

        return _format_output(stdout, stderr, proc.returncode)

    except FileNotFoundError:
        return "Error: bwrap binary not found"
    except Exception as e:
        return f"Sandbox execution error: {e}"


async def _run_fallback(
    project_dir: str,
    entrypoint: str,
    language: str,
    timeout: float,
) -> str:
    """Run code without bwrap — apply Python-level validation."""
    from pathlib import Path

    code_path = Path(project_dir) / entrypoint
    if not code_path.exists():
        return f"File not found: {entrypoint}"

    code = code_path.read_text()

    # Validate code since we don't have sandbox isolation
    if language == "python":
        error = _validate_python(code)
        if error:
            return f"Security violation: {error}"
        cmd = ["python3", "-u", entrypoint]
    elif language == "javascript":
        error = _validate_javascript(code)
        if error:
            return f"Security violation: {error}"
        cmd = ["node", entrypoint]
    else:
        return f"Unsupported language: {language}"

    warning = "[Warning: bwrap not available, running without sandbox]\n"

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=project_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return warning + f"Execution timed out after {timeout}s"

        return warning + _format_output(stdout, stderr, proc.returncode)

    except Exception as e:
        return warning + f"Execution error: {e}"


def _format_output(stdout: bytes, stderr: bytes, returncode: int | None) -> str:
    """Format subprocess output."""
    out = stdout.decode(errors="replace").strip()
    err = stderr.decode(errors="replace").strip()

    parts: list[str] = []
    if out:
        parts.append(out)
    if err:
        parts.append(f"STDERR:\n{err}")
    if returncode and returncode != 0:
        parts.append(f"Exit code: {returncode}")

    result = "\n".join(parts) if parts else "(no output)"

    # Truncate to limit
    if len(result) > MAX_OUTPUT_CHARS:
        result = result[:MAX_OUTPUT_CHARS] + "\n... (truncated)"

    return result
