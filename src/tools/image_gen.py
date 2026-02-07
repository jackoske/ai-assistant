"""Image generation via Gemini API."""

import base64
import logging
from pathlib import Path

import httpx

from src.config import settings
from src.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)


async def image_gen(prompt: str) -> str:
    """Generate an image using Gemini and save to output directory.

    Args:
        prompt: Text description of the image to generate.

    Returns:
        Path to the generated image file, or error message.
    """
    if not settings.image_gen_enabled:
        return "Image generation is disabled."

    if not settings.gemini_api_key:
        return "Image generation unavailable: GEMINI_API_KEY not set."

    prompt = prompt.strip()
    if not prompt:
        return "Please provide a description of the image to generate."

    model = settings.image_gen_model
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.gemini_api_key}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"Generate an image: {prompt}"}
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "aspectRatio": "1:1",
            },
        },
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload)

        if resp.status_code == 429:
            return "Image generation rate limited. Please wait a minute and try again."
        if resp.status_code != 200:
            return f"Image generation failed (HTTP {resp.status_code}). Please try again later."

        data = resp.json()

        # Extract image data from response
        candidates = data.get("candidates", [])
        if not candidates:
            return "No image generated."

        parts = candidates[0].get("content", {}).get("parts", [])
        for part in parts:
            if "inlineData" in part:
                inline = part["inlineData"]
                mime_type = inline.get("mimeType", "image/png")
                image_b64 = inline.get("data", "")

                if not image_b64:
                    continue

                # Determine extension
                ext_map = {
                    "image/png": ".png",
                    "image/jpeg": ".jpg",
                    "image/webp": ".webp",
                }
                ext = ext_map.get(mime_type, ".png")

                # Save to output directory
                output_dir = settings.output_path
                output_dir.mkdir(parents=True, exist_ok=True)

                import time
                filename = f"generated_{int(time.time())}{ext}"
                output_path = output_dir / filename

                image_bytes = base64.b64decode(image_b64)
                output_path.write_bytes(image_bytes)

                logger.info(f"Generated image: {output_path}")
                return str(output_path)

        # No image in response, return any text
        for part in parts:
            if "text" in part:
                return f"Model response (no image): {part['text']}"

        return "No image generated. The model may not support image generation."

    except Exception as e:
        logger.error(f"Image generation error: {e}")
        return f"Image generation failed: {e}"


def register():
    """Register the image generation tool."""
    tool_registry.register(
        Tool(
            name="image_gen",
            description="Generate images from text descriptions via Gemini",
            function=image_gen,
            triggers=["generate image", "create image", "draw", "imagine", "picture of", "image of"],
            command="imagine",
        )
    )
