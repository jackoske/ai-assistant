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

    # Try Gemini if key is set
    gemini_error = None
    if settings.gemini_api_key:
        try:
            model = settings.image_gen_model
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.gemini_api_key}"
            
            payload = {
                "contents": [{"parts": [{"text": f"Generate an image: {prompt}"}]}],
                "generationConfig": {
                    "responseModalities": ["TEXT", "IMAGE"],
                    "imageConfig": {"aspectRatio": "1:1"},
                },
            }

            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, json=payload)
                
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    for part in parts:
                        if "inlineData" in part:
                            inline = part["inlineData"]
                            mime_type = inline.get("mimeType", "image/png")
                            image_b64 = inline.get("data", "")
                            
                            if image_b64:
                                ext_map = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
                                ext = ext_map.get(mime_type, ".png")
                                
                                output_dir = settings.output_path
                                output_dir.mkdir(parents=True, exist_ok=True)
                                
                                import time
                                filename = f"generated_gemini_{int(time.time())}{ext}"
                                output_path = output_dir / filename
                                
                                output_path.write_bytes(base64.b64decode(image_b64))
                                logger.info(f"Generated image via Gemini: {output_path}")
                                return str(output_path)
            else:
                gemini_error = f"Gemini error {resp.status_code}"
                
        except Exception as e:
            gemini_error = str(e)
            logger.warning(f"Gemini image gen failed: {e}")

    # Fallback to Pollinations.ai (Free, No Key)
    logger.info(f"Falling back to Pollinations.ai (Gemini error: {gemini_error})")
    try:
        import urllib.parse
        encoded_prompt = urllib.parse.quote(prompt)
        
        pollinations_url = f"https://pollinations.ai/p/{encoded_prompt}"
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(pollinations_url, follow_redirects=True)
            
        if resp.status_code == 200:
            output_dir = settings.output_path
            output_dir.mkdir(parents=True, exist_ok=True)
            
            import time
            filename = f"generated_pollinations_{int(time.time())}.jpg"
            output_path = output_dir / filename
            output_path.write_bytes(resp.content)
            
            logger.info(f"Generated image via Pollinations: {output_path}")
            return str(output_path)
        else:
            return f"Pollinations failed (HTTP {resp.status_code}). Previous Gemini error: {gemini_error}"

    except Exception as e:
        logger.error(f"Pollinations image gen failed: {e}")
        return f"Image generation failed. Gemini: {gemini_error}. Pollinations: {e}"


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
