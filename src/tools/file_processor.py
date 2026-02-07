"""File processing tool — dispatches by extension.

Supports: PDF, images (via Gemini Vision OCR), CSV, JSON, code files, plain text.
"""

import csv
import io
import json
import logging
from pathlib import Path

from src.config import settings
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 8000
MAX_CSV_ROWS = 50


async def process_file(file_path: str) -> str:
    """Process a file based on its extension.

    Args:
        file_path: Path to the file to process.

    Returns:
        Extracted text/content from the file.
    """
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"

    ext = path.suffix.lower()

    try:
        if ext == ".pdf":
            return await _process_pdf(path)
        elif ext in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
            return await _process_image(path)
        elif ext == ".csv":
            return _process_csv(path)
        elif ext == ".json":
            return _process_json(path)
        elif ext in {".py", ".js", ".ts", ".java", ".c", ".cpp", ".go", ".rs", ".rb"}:
            return _process_code(path)
        elif ext in {".txt", ".md", ".rst", ".log", ".yml", ".yaml", ".toml", ".ini", ".cfg"}:
            return _process_text(path)
        else:
            return _process_text(path)
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return f"Error processing file: {e}"


async def _process_pdf(path: Path) -> str:
    """Extract text from PDF using pymupdf."""
    try:
        import pymupdf
    except ImportError:
        return "PDF processing unavailable: pymupdf not installed. Run: pip install pymupdf"

    doc = pymupdf.open(str(path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append(f"--- Page {i + 1} ---\n{text}")

    doc.close()

    if not pages:
        return "PDF contains no extractable text (may be image-based)."

    result = "\n\n".join(pages)
    if len(result) > MAX_TEXT_CHARS:
        result = result[:MAX_TEXT_CHARS] + f"\n\n[Truncated — {len(result)} chars total]"
    return result


async def _process_image(path: Path) -> str:
    """Analyze image via Gemini Vision API."""
    if not settings.gemini_api_key:
        return "Image analysis unavailable: GEMINI_API_KEY not set."

    import base64
    import httpx

    # Read and encode image
    image_data = path.read_bytes()
    b64_image = base64.b64encode(image_data).decode()

    # Determine MIME type
    ext = path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/jpeg")

    # Call Gemini Vision API
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={settings.gemini_api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": "Describe this image in detail. If it contains text, extract all visible text (OCR). If it contains code, extract the code."},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": b64_image,
                        }
                    },
                ]
            }
        ]
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=payload)

    if resp.status_code != 200:
        return f"Gemini Vision error: {resp.status_code} {resp.text[:200]}"

    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return "Could not extract content from image."


def _process_csv(path: Path) -> str:
    """Parse CSV and return a structured summary."""
    text = path.read_text(errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)

    if not rows:
        return "Empty CSV file."

    header = rows[0]
    data_rows = rows[1:]

    parts = [
        f"CSV file: {path.name}",
        f"Columns ({len(header)}): {', '.join(header)}",
        f"Rows: {len(data_rows)}",
        "",
        "First rows:",
    ]

    for row in data_rows[:MAX_CSV_ROWS]:
        parts.append(" | ".join(row))

    if len(data_rows) > MAX_CSV_ROWS:
        parts.append(f"\n[Showing {MAX_CSV_ROWS} of {len(data_rows)} rows]")

    return "\n".join(parts)


def _process_json(path: Path) -> str:
    """Parse JSON and return a formatted summary."""
    text = path.read_text(errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"

    formatted = json.dumps(data, indent=2)
    if len(formatted) > MAX_TEXT_CHARS:
        # For large JSON, show structure
        if isinstance(data, dict):
            keys = list(data.keys())
            return f"JSON object with {len(keys)} keys: {', '.join(keys[:20])}\n\n{formatted[:MAX_TEXT_CHARS]}\n\n[Truncated]"
        elif isinstance(data, list):
            return f"JSON array with {len(data)} items\n\n{formatted[:MAX_TEXT_CHARS]}\n\n[Truncated]"

    return formatted


def _process_code(path: Path) -> str:
    """Extract code structure (functions, classes)."""
    text = path.read_text(errors="replace")
    ext = path.suffix.lower()

    parts = [f"File: {path.name} ({len(text)} chars, {text.count(chr(10)) + 1} lines)"]

    # Simple structure extraction for Python
    if ext == ".py":
        import re

        classes = re.findall(r"^class\s+(\w+)", text, re.MULTILINE)
        functions = re.findall(r"^def\s+(\w+)", text, re.MULTILINE)
        imports = re.findall(r"^(?:from\s+\S+\s+)?import\s+.+", text, re.MULTILINE)

        if imports:
            parts.append(f"Imports: {len(imports)}")
        if classes:
            parts.append(f"Classes: {', '.join(classes)}")
        if functions:
            parts.append(f"Functions: {', '.join(functions)}")
        parts.append("")

    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + f"\n\n[Truncated — {len(text)} chars total]"

    parts.append(text)
    return "\n".join(parts)


def _process_text(path: Path) -> str:
    """Read plain text file."""
    text = path.read_text(errors="replace")
    if not text.strip():
        return f"Empty file: {path.name}"

    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + f"\n\n[Truncated — {len(text)} chars total]"

    return f"File: {path.name}\n\n{text}"


def register():
    """Register the file processor tool."""
    tool_registry.register(
        Tool(
            name="file_processor",
            description="Process files: PDF, images (OCR), CSV, JSON, code, text",
            function=process_file,
            triggers=["process file", "read file", "analyze file"],
        )
    )
