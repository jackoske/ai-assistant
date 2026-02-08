"""Ollama LLM provider implementation."""

import json
import logging
from collections.abc import AsyncIterator

import httpx

from src.config import settings

from .base import LLMProvider, LLMResponse, Message
from .exceptions import ContextLengthError, ProviderUnavailableError

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """Ollama local LLM provider."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.llm_timeout_seconds
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return "ollama"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    def _build_messages(
        self, messages: list[Message], system_prompt: str | None
    ) -> list[dict]:
        """Build the messages payload for Ollama."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        for msg in messages:
            result.append({"role": msg.role, "content": msg.content})
        return result

    async def chat(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> LLMResponse:
        """Send a chat request to Ollama."""
        client = await self._get_client()

        options = {
            "num_predict": max_tokens,
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
        }

        # Map stop sequences
        if "stop" in kwargs:
            options["stop"] = kwargs["stop"]

        # Override temperature if provided
        if "temperature" in kwargs:
            options["temperature"] = kwargs["temperature"]

        payload = {
            "model": self.model,
            "messages": self._build_messages(messages, system_prompt),
            "stream": False,
            "options": options,
            "keep_alive": settings.ollama_keep_alive,
        }

        # Map JSON mode (string "json" or dict JSON schema for structured output)
        if "format" in kwargs:
            fmt = kwargs["format"]
            if fmt == "json" or isinstance(fmt, dict):
                payload["format"] = fmt

        try:
            response = await client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Cannot connect to Ollama: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 400:
                # Often indicates context length issues
                body = e.response.text
                if "context" in body.lower() or "token" in body.lower():
                    raise ContextLengthError(self.name)
            raise ProviderUnavailableError(
                self.name, f"HTTP error: {e.response.status_code}"
            )

        data = response.json()

        # Extract token counts from Ollama response
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return LLMResponse(
            content=data.get("message", {}).get("content", ""),
            model=data.get("model", self.model),
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=data.get("done_reason", "stop"),
            metadata={
                "total_duration": data.get("total_duration"),
                "load_duration": data.get("load_duration"),
                "eval_duration": data.get("eval_duration"),
            },
        )

    async def chat_stream(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream a chat response from Ollama."""
        client = await self._get_client()

        options = {
            "num_predict": max_tokens,
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
        }

        # Map stop sequences
        if "stop" in kwargs:
            options["stop"] = kwargs["stop"]

        # Override temperature if provided
        if "temperature" in kwargs:
            options["temperature"] = kwargs["temperature"]

        payload = {
            "model": self.model,
            "messages": self._build_messages(messages, system_prompt),
            "stream": True,
            "options": options,
            "keep_alive": settings.ollama_keep_alive,
        }

        # Map JSON mode (string "json" or dict JSON schema for structured output)
        if "format" in kwargs:
            fmt = kwargs["format"]
            if fmt == "json" or isinstance(fmt, dict):
                payload["format"] = fmt

        try:
            async with client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if data.get("done"):
                            break
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse Ollama response line: {line}")
                        continue
        except httpx.ConnectError as e:
            raise ProviderUnavailableError(self.name, f"Cannot connect to Ollama: {e}")
        except httpx.TimeoutException:
            raise ProviderUnavailableError(self.name, "Request timed out")
        except httpx.HTTPStatusError as e:
            raise ProviderUnavailableError(
                self.name, f"HTTP error: {e.response.status_code}"
            )

    async def embed(self, text: str, model: str | None = None) -> list[float]:
        """Get embedding vector for text via /api/embeddings.

        Args:
            text: Text to embed.
            model: Embedding model (defaults to chat model).

        Returns:
            Embedding vector as list of floats.
        """
        client = await self._get_client()
        payload = {"model": model or self.model, "prompt": text}

        try:
            response = await client.post(
                "/api/embeddings",
                json=payload,
                timeout=10.0,
            )
            response.raise_for_status()
        except Exception as e:
            logger.warning(f"Ollama embedding failed: {e}")
            return []

        return response.json().get("embedding", [])

    async def warm_up(self) -> bool:
        """Preload the model into GPU memory with a minimal request.

        Returns True if warm-up succeeded.
        """
        try:
            logger.info(f"Warming up Ollama model {self.model}...")
            from .base import Message as LLMMessage

            await self.chat(
                [LLMMessage(role="user", content="hi")],
                max_tokens=1,
                temperature=0.0,
            )
            logger.info(f"Ollama model {self.model} is warm")
            return True
        except Exception as e:
            logger.warning(f"Ollama warm-up failed: {e}")
            return False

    async def health_check(self) -> bool:
        """Check if Ollama is available."""
        try:
            client = await self._get_client()
            response = await client.get(
                "/api/tags",
                timeout=settings.health_check_timeout_seconds,
            )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Ollama health check failed: {e}")
            return False

    async def list_models(self) -> list[str]:
        """List available models in Ollama."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except Exception as e:
            logger.warning(f"Failed to list Ollama models: {e}")
            return []

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
