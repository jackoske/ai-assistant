"""Project workspace tool — ReAct-compatible sub-command dispatch."""

import contextvars
import logging
import tempfile
from pathlib import Path

from src.sandbox.bwrap import bwrap_exec
from src.sandbox.project_manager import ProjectManager
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

# ContextVar for user ID propagation from message handlers
current_user_id: contextvars.ContextVar[int] = contextvars.ContextVar("current_user_id")

# Lazy-initialized project manager
_pm: ProjectManager | None = None


def init_project_tool(pm: ProjectManager) -> None:
    """Inject the ProjectManager instance. Called from main.py."""
    global _pm
    _pm = pm


def _get_pm() -> ProjectManager:
    if _pm is None:
        raise RuntimeError("ProjectManager not initialized. Call init_project_tool() first.")
    return _pm


def _get_user_id() -> int:
    try:
        return current_user_id.get()
    except LookupError:
        raise RuntimeError("No user ID in context. Set current_user_id before calling project tool.")


def _detect_language(filename: str) -> str:
    """Detect language from file extension."""
    ext = Path(filename).suffix.lower()
    if ext in (".py",):
        return "python"
    elif ext in (".js", ".mjs"):
        return "javascript"
    else:
        return "python"  # Default


async def project_tool(argument: str) -> str:
    """Project workspace tool with sub-command dispatch.

    Sub-commands:
        create <name> [description]  — Create and activate a project
        delete <name>                — Delete a project and its files
        list                         — List all projects
        switch <name>                — Set active project
        files                        — List files in active project
        write <filename>\\n<content>  — Write a file (split on first newline)
        read <filename>              — Read a file
        run <filename>               — Execute a file via sandbox
        exec <code>                  — Write temp file, run, delete
    """
    pm = _get_pm()
    user_id = _get_user_id()

    argument = (argument or "").strip()
    if not argument:
        return (
            "Usage: project <sub-command>\n\n"
            "Sub-commands:\n"
            "  create <name> [desc] — Create a project\n"
            "  delete <name>        — Delete a project\n"
            "  list                 — List projects\n"
            "  switch <name>        — Switch active project\n"
            "  files                — List files in active project\n"
            "  write <file>\\n<code> — Write a file\n"
            "  read <file>          — Read a file\n"
            "  run <file>           — Execute a file\n"
            "  exec <code>          — Execute inline code"
        )

    # Parse sub-command
    parts = argument.split(None, 1)
    sub_cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""

    try:
        if sub_cmd == "create":
            return await _cmd_create(pm, user_id, rest)
        elif sub_cmd == "delete":
            return await _cmd_delete(pm, user_id, rest)
        elif sub_cmd == "list":
            return await _cmd_list(pm, user_id)
        elif sub_cmd == "switch":
            return await _cmd_switch(pm, user_id, rest)
        elif sub_cmd == "files":
            return await _cmd_files(pm, user_id)
        elif sub_cmd == "write":
            return await _cmd_write(pm, user_id, rest)
        elif sub_cmd == "read":
            return await _cmd_read(pm, user_id, rest)
        elif sub_cmd == "run":
            return await _cmd_run(pm, user_id, rest)
        elif sub_cmd == "exec":
            return await _cmd_exec(pm, user_id, rest)
        else:
            return f"Unknown sub-command: {sub_cmd}"
    except (ValueError, FileNotFoundError) as e:
        return f"Error: {e}"
    except Exception as e:
        logger.exception(f"Project tool error: {e}")
        return f"Error: {e}"


async def _cmd_create(pm: ProjectManager, user_id: int, rest: str) -> str:
    parts = rest.split(None, 1)
    if not parts:
        return "Usage: create <name> [description]"
    name = parts[0]
    desc = parts[1] if len(parts) > 1 else ""
    await pm.create_project(user_id, name, desc)
    return f"Project '{name}' created and set as active."


async def _cmd_delete(pm: ProjectManager, user_id: int, rest: str) -> str:
    name = rest.strip()
    if not name:
        return "Usage: delete <name>"
    deleted = await pm.delete_project(user_id, name)
    if deleted:
        return f"Project '{name}' deleted."
    return f"Project '{name}' not found."


async def _cmd_list(pm: ProjectManager, user_id: int) -> str:
    projects = await pm.list_projects(user_id)
    if not projects:
        return "No projects. Create one with: project create <name>"
    lines = []
    for p in projects:
        active = " (active)" if p["is_active"] else ""
        lines.append(f"  {p['name']}{active} — {p['file_count']} files")
    return "Projects:\n" + "\n".join(lines)


async def _cmd_switch(pm: ProjectManager, user_id: int, rest: str) -> str:
    name = rest.strip()
    if not name:
        return "Usage: switch <name>"
    await pm.switch_project(user_id, name)
    return f"Switched to project '{name}'."


async def _cmd_files(pm: ProjectManager, user_id: int) -> str:
    files = await pm.list_files(user_id)
    if not files:
        return "No files in active project."
    return "Files:\n" + "\n".join(f"  {f}" for f in files)


async def _cmd_write(pm: ProjectManager, user_id: int, rest: str) -> str:
    # Split on first newline: filename\ncontent
    if "\n" not in rest:
        return "Usage: write <filename>\\n<content>"
    filename, content = rest.split("\n", 1)
    filename = filename.strip()
    if not filename:
        return "Usage: write <filename>\\n<content>"
    path = await pm.write_file(user_id, filename, content)
    size = len(content.encode("utf-8"))
    return f"File '{filename}' written ({size} bytes)."


async def _cmd_read(pm: ProjectManager, user_id: int, rest: str) -> str:
    filename = rest.strip()
    if not filename:
        return "Usage: read <filename>"
    content = await pm.read_file(user_id, filename)
    return content


async def _cmd_run(pm: ProjectManager, user_id: int, rest: str) -> str:
    filename = rest.strip()
    if not filename:
        return "Usage: run <filename>"
    project_dir = await pm.get_project_path(user_id)
    language = _detect_language(filename)
    return await bwrap_exec(str(project_dir), filename, language)


async def _cmd_exec(pm: ProjectManager, user_id: int, rest: str) -> str:
    code = rest.strip()
    if not code:
        return "Usage: exec <code>"

    # Detect language from code content
    from src.tools._code_utils import _detect_language as detect_lang, _strip_code_fences

    code = _strip_code_fences(code)
    language = detect_lang(code)
    ext = ".py" if language == "python" else ".js"
    temp_name = f"_exec_tmp{ext}"

    project_dir = await pm.get_project_path(user_id)
    temp_path = project_dir / temp_name

    try:
        temp_path.write_text(code, encoding="utf-8")
        result = await bwrap_exec(str(project_dir), temp_name, language)
    finally:
        temp_path.unlink(missing_ok=True)

    return result


def register():
    """Register the project tool."""
    tool_registry.register(
        Tool(
            name="project",
            description=(
                "Manage project workspaces — create projects, write files, "
                "and execute code in a sandboxed environment"
            ),
            function=project_tool,
            triggers=[
                "create project", "new project", "project", "workspace",
                "scaffold", "write file", "run project",
            ],
            command="project",
        )
    )
