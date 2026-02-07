"""Async text-to-speech via Gemini TTS API."""

import base64
import html
import logging
import re
import wave
from pathlib import Path
from typing import Optional

import httpx

from src.config import settings
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

TTS_MODEL = "gemini-2.5-flash-preview-tts"
TTS_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{TTS_MODEL}:generateContent"
)
TTS_TIMEOUT = 30.0
VOICE_NAME = "Kore"
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit
SAMPLE_RATE = 24000


def _clean_text(text: str) -> str:
    """Prepare text for TTS — strip HTML entities and non-speech chars."""
    text = html.unescape(text)
    text = re.sub(r"[^a-zA-Z0-9\s.,?!:'\"-]", "", text)
    return text.strip()


async def synthesize_speech(text: str, output_path: Optional[str] = None) -> str:
    """Convert text to speech via Gemini TTS, returning the WAV file path."""
    if not settings.gemini_api_key:
        return "Error: GEMINI_API_KEY not configured."

    text = _clean_text(text or "")
    if not text:
        return "No text provided for speech synthesis."

    if output_path is None:
        output_path = str(settings.workspace_base / "tts_output.wav")

    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": VOICE_NAME}
                }
            },
        },
        "model": TTS_MODEL,
    }

    async with httpx.AsyncClient(timeout=TTS_TIMEOUT) as client:
        try:
            resp = await client.post(
                TTS_URL,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": settings.gemini_api_key,
                },
                json=body,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            return f"TTS API error: {e.response.status_code}"
        except httpx.RequestError as e:
            return f"TTS request failed: {e}"

    data = resp.json()
    audio_b64 = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("inlineData", {})
        .get("data")
    )

    if not audio_b64:
        return "Error: no audio data in TTS response."

    pcm_data = base64.b64decode(audio_b64)
    wav_path = output_path.replace(".raw", ".wav") if output_path.endswith(".raw") else output_path

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_data)

    logger.info(f"TTS output saved: {wav_path}")
    return wav_path


def register():
    """Register the TTS tool."""
    tool_registry.register(Tool(
        name="tts",
        description="Convert text to speech audio via Gemini TTS",
        function=synthesize_speech,
        triggers=["speak", "say", "text to speech", "tts"],
        command="tts",
    ))
