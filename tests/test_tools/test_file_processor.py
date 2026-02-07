"""Tests for the file processor tool."""

import json
import pytest
from pathlib import Path

from src.tools.file_processor import (
    process_file,
    _process_csv,
    _process_json,
    _process_text,
    _process_code,
)


@pytest.fixture
def tmp_files(tmp_path):
    """Create temp test files."""
    # CSV
    csv_path = tmp_path / "test.csv"
    csv_path.write_text("name,age,city\nAlice,30,NYC\nBob,25,LA\n")

    # JSON
    json_path = tmp_path / "test.json"
    json_path.write_text(json.dumps({"key": "value", "list": [1, 2, 3]}))

    # Python
    py_path = tmp_path / "test.py"
    py_path.write_text("class Foo:\n    pass\n\ndef bar():\n    return 42\n")

    # Text
    txt_path = tmp_path / "test.txt"
    txt_path.write_text("Hello, this is a test file.\nLine 2.")

    return tmp_path


class TestProcessCSV:
    def test_basic_csv(self, tmp_files):
        result = _process_csv(tmp_files / "test.csv")
        assert "name" in result
        assert "age" in result
        assert "Alice" in result
        assert "Rows: 2" in result


class TestProcessJSON:
    def test_basic_json(self, tmp_files):
        result = _process_json(tmp_files / "test.json")
        assert "key" in result
        assert "value" in result

    def test_invalid_json(self, tmp_files):
        bad = tmp_files / "bad.json"
        bad.write_text("{invalid}")
        result = _process_json(bad)
        assert "Invalid JSON" in result


class TestProcessCode:
    def test_python_structure(self, tmp_files):
        result = _process_code(tmp_files / "test.py")
        assert "Foo" in result
        assert "bar" in result
        assert "Classes:" in result
        assert "Functions:" in result


class TestProcessText:
    def test_basic_text(self, tmp_files):
        result = _process_text(tmp_files / "test.txt")
        assert "Hello" in result
        assert "Line 2" in result


class TestProcessFile:
    async def test_csv_dispatch(self, tmp_files):
        result = await process_file(str(tmp_files / "test.csv"))
        assert "name" in result

    async def test_json_dispatch(self, tmp_files):
        result = await process_file(str(tmp_files / "test.json"))
        assert "key" in result

    async def test_python_dispatch(self, tmp_files):
        result = await process_file(str(tmp_files / "test.py"))
        assert "Foo" in result

    async def test_text_dispatch(self, tmp_files):
        result = await process_file(str(tmp_files / "test.txt"))
        assert "Hello" in result

    async def test_missing_file(self):
        result = await process_file("/nonexistent/file.txt")
        assert "not found" in result.lower()
