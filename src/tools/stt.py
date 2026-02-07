"""Async speech-to-text via Gemini STT API."""

import base64
import logging
from pathlib import Path

import httpx

from src.config import settings
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

STT_MODEL = "gemini-2.0-flash"
STT_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{STT_MODEL}:generateContent"
)
STT_TIMEOUT = 30.0
STT_PROMPT = "Please transcribe this audio."

# Telegram voice messages are OGG Opus
MIME_TYPE_OGG = "audio/ogg"


async def transcribe_audio(file_path: str) -> str:
    """Transcribe an audio file via Gemini, returning the text."""
    if not settings.gemini_api_key:
        return "Error: GEMINI_API_KEY not configured."

    path = Path(file_path)
    if not path.exists():
        return f"Error: audio file not found: {file_path}"

    audio_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")

    body = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": MIME_TYPE_OGG, "data": audio_b64}},
                    {"text": STT_PROMPT},
                ]
            }
        ]
    }

    logger.info(f"Transcribing: {file_path}")

    async with httpx.AsyncClient(timeout=STT_TIMEOUT) as client:
        try:
            resp = await client.post(
                f"{STT_URL}?key={settings.gemini_api_key}",
                headers={"Content-Type": "application/json"},
                json=body,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            return f"STT API error: {e.response.status_code}"
        except httpx.RequestError as e:
            return f"STT request failed: {e}"

    data = resp.json()
    text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    )

    return text.strip() or "No transcription returned."


def register():
    """Register the STT tool."""
    tool_registry.register(Tool(
        name="stt",
        description="Transcribe audio to text via Gemini STT",
        function=transcribe_audio,
        triggers=["transcribe", "speech to text"],
        command=None,  # Triggered by voice messages, not a /command
    ))
