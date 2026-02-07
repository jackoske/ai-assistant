"""Gemini LLM provider implementation using google-genai SDK."""

import logging
from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from src.config import settings

from .base import LLMProvider, LLMResponse, Message
from .exceptions import (
    ContextLengthError,
    ProviderUnavailableError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Google Gemini API provider."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ):
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.gemini_model
        self.timeout = timeout or settings.llm_timeout_seconds
        self._client: genai.Client | None = None

        if not self.api_key:
            logger.warning("Gemini API key not configured")

    @property
    def name(self) -> str:
        return "gemini"

    def _get_client(self) -> genai.Client:
        """Get or create the Gemini client."""
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_contents(self, messages: list[Message]) -> list[types.Content]:
        """Build Gemini contents from conversation messages."""
        contents: list[types.Content] = []
        for msg in messages:
            # Gemini uses "user" and "model" roles (not "assistant")
            role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(role=role, parts=[types.Part(text=msg.content)])
            )
        return contents

    async def chat(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> LLMResponse:
        """Send a chat request to Gemini."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = self._get_client()
        contents = self._build_contents(messages)

        config_args = {
            "system_instruction": system_prompt or None,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        if "stop" in kwargs:
            config_args["stop_sequences"] = kwargs["stop"]
        
        if "format" in kwargs and kwargs["format"] == "json":
             config_args["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_args)

        try:
            response = await client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "rate" in error_msg or "quota" in error_msg:
                raise RateLimitError(self.name, message=str(e))
            if "context" in error_msg or "token" in error_msg:
                raise ContextLengthError(self.name)
            raise ProviderUnavailableError(self.name, str(e))

        # Extract content
        content = response.text or ""
        finish_reason = "stop"
        if response.candidates:
            fr = response.candidates[0].finish_reason
            if fr:
                finish_reason = str(fr).lower()

        # Extract token counts
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        if response.usage_metadata:
            prompt_tokens = response.usage_metadata.prompt_token_count or 0
            completion_tokens = response.usage_metadata.candidates_token_count or 0
            total_tokens = response.usage_metadata.total_token_count or 0

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
        )

    async def chat_stream(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream a chat response from Gemini."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = self._get_client()
        contents = self._build_contents(messages)

        config_args = {
            "system_instruction": system_prompt or None,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        
        if "stop" in kwargs:
            config_args["stop_sequences"] = kwargs["stop"]

        if "format" in kwargs and kwargs["format"] == "json":
             config_args["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_args)

        try:
            async for chunk in client.aio.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config,
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "rate" in error_msg or "quota" in error_msg:
                raise RateLimitError(self.name, message=str(e))
            raise ProviderUnavailableError(self.name, str(e))

    async def health_check(self) -> bool:
        """Check if Gemini is available."""
        if not self.api_key:
            return False

        try:
            client = self._get_client()
            # List models as a health check
            result = await client.aio.models.get(model=self.model)
            return result is not None
        except Exception as e:
            logger.debug(f"Gemini health check failed: {e}")
            return False

    async def close(self) -> None:
        """Clean up resources."""
        self._client = None
