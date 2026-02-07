"""Sandboxed code execution tool for Python and JavaScript."""

import asyncio
import logging
import re
import tempfile
from pathlib import Path

from src.config import settings
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

# Forbidden patterns for Python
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

# Forbidden patterns for JavaScript
JS_FORBIDDEN = [
    r"\brequire\s*\(",
    r"\bprocess\b",
    r"\bchild_process\b",
    r"\bfs\b\.",
    r"\beval\s*\(",
    r"\bFunction\s*\(",
    r"\bimport\s*\(",
]


def _detect_language(code: str) -> str:
    """Detect whether code is Python or JavaScript."""
    code_stripped = code.strip()

    # Check for explicit language markers (```python or ```js)
    if code_stripped.startswith("```"):
        first_line = code_stripped.split("\n")[0].lower()
        if "python" in first_line or "py" in first_line:
            return "python"
        if "javascript" in first_line or "js" in first_line or "node" in first_line:
            return "javascript"

    # Heuristic: JS keywords
    js_indicators = ["const ", "let ", "var ", "console.log", "function ", "=>", "==="]
    py_indicators = ["def ", "print(", "import ", "class ", "elif ", "self."]

    js_count = sum(1 for ind in js_indicators if ind in code)
    py_count = sum(1 for ind in py_indicators if ind in code)

    if js_count > py_count:
        return "javascript"
    return "python"


def _strip_code_fences(code: str) -> str:
    """Remove markdown code fences if present."""
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        # Remove first line (```lang)
        lines = lines[1:]
        # Remove last line if it's ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)
    return code.strip()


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


async def code_exec(code: str) -> str:
    """Execute code in a sandboxed environment.

    Supports Python and JavaScript. Validates against forbidden patterns
    and runs with a timeout.
    """
    if not settings.code_exec_enabled:
        return "Code execution is disabled."

    code = _strip_code_fences(code)
    if not code.strip():
        return "No code provided."

    language = _detect_language(code)
    timeout = settings.code_exec_timeout_seconds

    # Validate
    if language == "python":
        error = _validate_python(code)
        if error:
            return f"Security violation: {error}"
        return await _run_python(code, timeout)
    elif language == "javascript":
        error = _validate_javascript(code)
        if error:
            return f"Security violation: {error}"
        return await _run_javascript(code, timeout)
    else:
        return f"Unsupported language: {language}"


async def _run_python(code: str, timeout: float) -> str:
    """Run Python code via subprocess with timeout."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        tmp_path = f.name

    try:
        proc = await asyncio.create_subprocess_exec(
            "python", "-u", tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return f"Execution timed out after {timeout}s"

        output = stdout.decode(errors="replace")
        errors = stderr.decode(errors="replace")

        result_parts = []
        if output.strip():
            result_parts.append(output.strip())
        if errors.strip():
            result_parts.append(f"STDERR:\n{errors.strip()}")
        if proc.returncode != 0:
            result_parts.append(f"Exit code: {proc.returncode}")

        return "\n".join(result_parts) if result_parts else "(no output)"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


async def _run_javascript(code: str, timeout: float) -> str:
    """Run JavaScript code via node with timeout."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", delete=False) as f:
        f.write(code)
        f.flush()
        tmp_path = f.name

    try:
        proc = await asyncio.create_subprocess_exec(
            "node", tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return f"Execution timed out after {timeout}s"

        output = stdout.decode(errors="replace")
        errors = stderr.decode(errors="replace")

        result_parts = []
        if output.strip():
            result_parts.append(output.strip())
        if errors.strip():
            result_parts.append(f"STDERR:\n{errors.strip()}")
        if proc.returncode != 0:
            result_parts.append(f"Exit code: {proc.returncode}")

        return "\n".join(result_parts) if result_parts else "(no output)"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def register():
    """Register the code execution tool."""
    tool_registry.register(
        Tool(
            name="code_exec",
            description="Execute Python or JavaScript code in a sandbox",
            function=code_exec,
            triggers=["run code", "execute code", "run this"],
            command="exec",
        )
    )
