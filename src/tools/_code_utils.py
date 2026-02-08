"""Pure utility functions for code detection and fence stripping."""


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
