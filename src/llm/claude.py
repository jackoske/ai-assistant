"""Claude LLM provider implementation."""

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


class ClaudeProvider(LLMProvider):
    """Claude API provider."""

    API_BASE = "https://api.anthropic.com/v1"
    API_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ):
        self.api_key = api_key or settings.claude_api_key
        self.model = model or settings.claude_model
        self.timeout = timeout or settings.llm_timeout_seconds
        self._client: httpx.AsyncClient | None = None

        if not self.api_key:
            logger.warning("Claude API key not configured")

    @property
    def name(self) -> str:
        return "claude"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.API_BASE,
                timeout=httpx.Timeout(self.timeout),
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": self.API_VERSION,
                    "content-type": "application/json",
                },
            )
        return self._client

    def _build_messages(self, messages: list[Message]) -> list[dict]:
        """Build the messages payload for Claude (excluding system)."""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def _handle_error_response(self, response: httpx.Response) -> None:
        """Handle error responses from Claude API."""
        try:
            error_data = response.json()
            error_msg = error_data.get("error", {}).get("message", response.text)
            error_type = error_data.get("error", {}).get("type", "")
        except json.JSONDecodeError:
            error_msg = response.text
            error_type = ""

        if response.status_code == 401:
            raise AuthenticationError(self.name, error_msg)
        elif response.status_code == 429:
            # Extract retry-after header if present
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
        """Send a chat request to Claude."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = await self._get_client()

        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": self._build_messages(messages),
        }

        # Handle stop sequences if provided
        if "stop" in kwargs:
            payload["stop_sequences"] = kwargs["stop"]

        if system_prompt:
            payload["system"] = system_prompt

        try:
            response = await client.post("/messages", json=payload)
        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Connection error: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")

        if response.status_code != 200:
            self._handle_error_response(response)

        data = response.json()

        # Extract content from response
        content_blocks = data.get("content", [])
        content = ""
        for block in content_blocks:
            if block.get("type") == "text":
                content += block.get("text", "")

        usage = data.get("usage", {})

        return LLMResponse(
            content=content,
            model=data.get("model", self.model),
            provider=self.name,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            finish_reason=data.get("stop_reason", "end_turn"),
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
        """Stream a chat response from Claude."""
        if not self.api_key:
            raise ProviderUnavailableError(self.name, "API key not configured")

        client = await self._get_client()

        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": self._build_messages(messages),
            "stream": True,
        }

        if "stop" in kwargs:
            payload["stop_sequences"] = kwargs["stop"]

        if system_prompt:
            payload["system"] = system_prompt

        try:
            async with client.stream("POST", "/messages", json=payload) as response:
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
                        event_type = data.get("type")

                        if event_type == "content_block_delta":
                            delta = data.get("delta", {})
                            if delta.get("type") == "text_delta":
                                text = delta.get("text", "")
                                if text:
                                    yield text
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse Claude SSE: {line}")
                        continue

        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Connection error: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")

    async def health_check(self) -> bool:
        """Check if Claude API is available."""
        if not self.api_key:
            return False

        # Claude doesn't have a dedicated health endpoint
        # We could do a minimal request, but that costs money
        # Just verify we have a valid API key format
        return len(self.api_key) > 10

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
