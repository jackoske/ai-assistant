"""OpenRouter LLM provider implementation."""

import json
import logging
from collections.abc import AsyncIterator

import httpx

from src.config import settings

from .base import LLMProvider, LLMResponse, Message
from .exceptions import (
    AuthenticationError,
    ContextLengthError,
    ProviderUnavailableError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


class OpenRouterProvider(LLMProvider):
    """OpenRouter API provider (OpenAI-compatible)."""

    API_BASE = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        models: list[str] | None = None,
        timeout: float | None = None,
    ):
        self.api_key = api_key or settings.openrouter_api_key
        self.models = models or settings.openrouter_models
        self.timeout = timeout or settings.llm_timeout_seconds
        self._client: httpx.AsyncClient | None = None
        self._current_model_index = 0

        if not self.api_key:
            logger.warning("OpenRouter API key not configured")

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def current_model(self) -> str:
        """Get the current model to use."""
        if not self.models:
            return "openai/gpt-4o"
        return self.models[self._current_model_index % len(self.models)]

    def rotate_model(self) -> str:
        """Rotate to the next model in the fallback list."""
        if self.models and len(self.models) > 1:
            self._current_model_index = (self._current_model_index + 1) % len(self.models)
        return self.current_model

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.API_BASE,
                timeout=httpx.Timeout(self.timeout),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/telegram-ai-bot",
                    "X-Title": "Telegram AI Bot",
                },
            )
        return self._client

    def _build_messages(
        self, messages: list[Message], system_prompt: str | None
    ) -> list[dict]:
        """Build the messages payload for OpenRouter (OpenAI format)."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        for msg in messages:
            result.append({"role": msg.role, "content": msg.content})
        return result

    def _handle_error_response(self, response: httpx.Response) -> None:
        """Handle error responses from OpenRouter API."""
        try:
            error_data = response.json()
            error_msg = error_data.get("error", {}).get("message", response.text)
        except json.JSONDecodeError:
            error_msg = response.text

        if response.status_code == 401:
            raise AuthenticationError(self.name, error_msg)
        elif response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            retry_seconds = float(retry_after) if retry_after else None
            raise RateLimitError(self.name, retry_after=retry_seconds, message=error_msg)
        elif response.status_code == 400:
            if "context" in error_msg.lower() or "token" in error_msg.lower():
                raise ContextLengthError(self.name)
            raise ProviderUnavailableError(self.name, error_msg)
        else:
            raise ProviderUnavailableError(
                self.name, f"HTTP {response.status_code}: {error_msg}"
            )

    async def chat(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> LLMResponse:
        """Send a chat request to OpenRouter."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = await self._get_client()

        payload = {
            "model": self.current_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": self._build_messages(messages, system_prompt),
        }

        # Handle options
        if "stop" in kwargs:
            payload["stop"] = kwargs["stop"]
        
        if "format" in kwargs and kwargs["format"] == "json":
            payload["response_format"] = {"type": "json_object"}

        try:
            response = await client.post("/chat/completions", json=payload)
        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Connection error: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")

        if response.status_code != 200:
            self._handle_error_response(response)

        data = response.json()

        # Extract content from OpenAI format response
        choices = data.get("choices", [])
        content = ""
        finish_reason = "stop"
        if choices:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            finish_reason = choices[0].get("finish_reason", "stop")

        usage = data.get("usage", {})

        return LLMResponse(
            content=content,
            model=data.get("model", self.current_model),
            provider=self.name,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=finish_reason,
            metadata={"id": data.get("id")},
        )

    async def chat_stream(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream a chat response from OpenRouter."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = await self._get_client()

        payload = {
            "model": self.current_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": self._build_messages(messages, system_prompt),
            "stream": True,
        }

        # Handle options
        if "stop" in kwargs:
            payload["stop"] = kwargs["stop"]
        
        if "format" in kwargs and kwargs["format"] == "json":
            payload["response_format"] = {"type": "json_object"}

        try:
            async with client.stream("POST", "/chat/completions", json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    self._handle_error_response(response)

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue

                    data_str = line[6:]  # Remove "data: " prefix
                    if data_str == "[DONE]":
                        break

                    try:
                        data = json.loads(data_str)
                        choices = data.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse OpenRouter SSE: {line}")
                        continue

        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Connection error: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")

    async def health_check(self) -> bool:
        """Check if OpenRouter is available."""
        if not self.api_key:
            return False

        try:
            client = await self._get_client()
            # OpenRouter has a models endpoint we can use
            response = await client.get(
                "/models",
                timeout=settings.health_check_timeout_seconds,
            )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"OpenRouter health check failed: {e}")
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
