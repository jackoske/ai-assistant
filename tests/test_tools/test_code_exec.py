"""Tests for the code execution tool."""

import pytest

from src.tools.code_exec import (
    _detect_language,
    _strip_code_fences,
    _validate_javascript,
    _validate_python,
    code_exec,
)


class TestDetectLanguage:
    def test_python_by_fence(self):
        assert _detect_language("```python\nprint('hi')\n```") == "python"

    def test_js_by_fence(self):
        assert _detect_language("```javascript\nconsole.log('hi')\n```") == "javascript"

    def test_python_by_heuristic(self):
        assert _detect_language("def foo():\n    print('hello')") == "python"

    def test_js_by_heuristic(self):
        assert _detect_language("const x = 5;\nconsole.log(x);") == "javascript"

    def test_default_python(self):
        assert _detect_language("x = 1 + 2") == "python"


class TestStripCodeFences:
    def test_strips_python_fence(self):
        code = "```python\nprint('hi')\n```"
        assert _strip_code_fences(code) == "print('hi')"

    def test_strips_js_fence(self):
        code = "```js\nconsole.log('hi')\n```"
        assert _strip_code_fences(code) == "console.log('hi')"

    def test_no_fences(self):
        code = "print('hi')"
        assert _strip_code_fences(code) == "print('hi')"


class TestValidatePython:
    def test_safe_code(self):
        assert _validate_python("x = 1 + 2\nprint(x)") is None

    def test_import_os(self):
        result = _validate_python("import os\nos.system('rm -rf /')")
        assert result is not None
        assert "os" in result

    def test_from_subprocess(self):
        result = _validate_python("from subprocess import call")
        assert result is not None

    def test_dunder_import(self):
        result = _validate_python("__import__('os')")
        assert result is not None

    def test_open_file(self):
        result = _validate_python("f = open('/etc/passwd')")
        assert result is not None

    def test_eval(self):
        result = _validate_python("eval('1+1')")
        assert result is not None

    def test_exec(self):
        result = _validate_python("exec('print(1)')")
        assert result is not None


class TestValidateJavaScript:
    def test_safe_code(self):
        assert _validate_javascript("const x = 1 + 2;\nconsole.log(x);") is None

    def test_require(self):
        result = _validate_javascript("const fs = require('fs')")
        assert result is not None

    def test_process(self):
        result = _validate_javascript("process.exit(1)")
        assert result is not None

    def test_eval(self):
        result = _validate_javascript("eval('1+1')")
        assert result is not None


class TestCodeExec:
    async def test_python_execution(self):
        result = await code_exec("print(2 + 3)")
        assert "5" in result

    async def test_python_multiline(self):
        code = "x = [1, 2, 3]\nfor i in x:\n    print(i)"
        result = await code_exec(code)
        assert "1" in result
        assert "2" in result
        assert "3" in result

    async def test_python_forbidden(self):
        result = await code_exec("import os\nos.listdir('.')")
        assert "Security violation" in result

    async def test_fenced_code(self):
        code = "```python\nprint('hello')\n```"
        result = await code_exec(code)
        assert "hello" in result

    async def test_empty_code(self):
        result = await code_exec("")
        assert "No code" in result
