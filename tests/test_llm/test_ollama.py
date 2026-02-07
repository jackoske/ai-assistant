"""Tests for Ollama provider."""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.llm.base import Message
from src.llm.exceptions import ContextLengthError, ProviderUnavailableError
from src.llm.ollama import OllamaProvider


@pytest.fixture
def provider():
    """Create an Ollama provider instance."""
    return OllamaProvider(
        base_url="http://localhost:11434",
        model="llama3.2",
        timeout=30.0,
    )


@pytest.fixture
def mock_response():
    """Create a mock Ollama chat response."""
    return {
        "model": "llama3.2",
        "message": {"role": "assistant", "content": "Hello! How can I help you?"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 10,
        "eval_count": 8,
        "total_duration": 1000000000,
        "load_duration": 100000000,
        "eval_duration": 500000000,
    }


class TestOllamaProvider:
    """Tests for OllamaProvider."""

    async def test_name(self, provider):
        """Test provider name."""
        assert provider.name == "ollama"

    async def test_chat_success(self, provider, mock_response, monkeypatch):
        """Test successful chat request."""
        mock_post = AsyncMock()
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: mock_response,
            raise_for_status=lambda: None,
        )

        # Mock the client
        mock_client = AsyncMock()
        mock_client.post = mock_post
        mock_client.is_closed = False

        provider._client = mock_client

        messages = [Message(role="user", content="Hello")]
        response = await provider.chat(messages)

        assert response.content == "Hello! How can I help you?"
        assert response.provider == "ollama"
        assert response.model == "llama3.2"
        assert response.prompt_tokens == 10
        assert response.completion_tokens == 8
        assert response.total_tokens == 18

    async def test_chat_with_system_prompt(self, provider, mock_response, monkeypatch):
        """Test chat with system prompt."""
        mock_post = AsyncMock()
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: mock_response,
            raise_for_status=lambda: None,
        )

        mock_client = AsyncMock()
        mock_client.post = mock_post
        mock_client.is_closed = False
        provider._client = mock_client

        messages = [Message(role="user", content="Hello")]
        await provider.chat(messages, system_prompt="You are a helpful assistant")

        # Verify the system prompt was included
        call_args = mock_post.call_args
        payload = call_args.kwargs["json"]
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][0]["content"] == "You are a helpful assistant"

    async def test_chat_connection_error(self, provider):
        """Test connection error handling."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
        mock_client.is_closed = False
        provider._client = mock_client

        messages = [Message(role="user", content="Hello")]
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.chat(messages)

        assert "Cannot connect to Ollama" in str(exc_info.value)

    async def test_chat_timeout_error(self, provider):
        """Test timeout error handling."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))
        mock_client.is_closed = False
        provider._client = mock_client

        messages = [Message(role="user", content="Hello")]
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.chat(messages)

        assert "timed out" in str(exc_info.value)

    async def test_chat_context_length_error(self, provider):
        """Test context length error detection."""
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "context length exceeded: 50000 tokens"
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Bad Request",
                request=MagicMock(),
                response=mock_response,
            )
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.is_closed = False
        provider._client = mock_client

        messages = [Message(role="user", content="Hello")]
        with pytest.raises(ContextLengthError):
            await provider.chat(messages)

    async def test_health_check_success(self, provider):
        """Test successful health check."""
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            return_value=MagicMock(status_code=200)
        )
        mock_client.is_closed = False
        provider._client = mock_client

        result = await provider.health_check()
        assert result is True

    async def test_health_check_failure(self, provider):
        """Test failed health check."""
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
        mock_client.is_closed = False
        provider._client = mock_client

        result = await provider.health_check()
        assert result is False

    async def test_list_models(self, provider):
        """Test listing available models."""
        mock_response = MagicMock(
            status_code=200,
            json=lambda: {
                "models": [
                    {"name": "llama3.2"},
                    {"name": "mistral"},
                    {"name": "codellama"},
                ]
            },
            raise_for_status=lambda: None,
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.is_closed = False
        provider._client = mock_client

        models = await provider.list_models()
        assert models == ["llama3.2", "mistral", "codellama"]

    async def test_close(self, provider):
        """Test closing the provider."""
        mock_client = AsyncMock()
        mock_client.is_closed = False
        mock_client.aclose = AsyncMock()
        provider._client = mock_client

        await provider.close()
        mock_client.aclose.assert_called_once()


class TestOllamaStreaming:
    """Tests for Ollama streaming functionality."""

    async def test_chat_stream(self, provider):
        """Test streaming chat response."""
        stream_lines = [
            json.dumps({"message": {"content": "Hello"}, "done": False}),
            json.dumps({"message": {"content": " world"}, "done": False}),
            json.dumps({"message": {"content": "!"}, "done": True}),
        ]

        async def mock_aiter_lines():
            for line in stream_lines:
                yield line

        mock_response = MagicMock()
        mock_response.raise_for_status = lambda: None
        mock_response.aiter_lines = mock_aiter_lines

        mock_client = AsyncMock()
        mock_client.is_closed = False
        mock_client.stream = MagicMock()

        # Create async context manager mock
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_response)
        mock_cm.__aexit__ = AsyncMock(return_value=None)
        mock_client.stream.return_value = mock_cm

        provider._client = mock_client

        messages = [Message(role="user", content="Say hello")]
        chunks = []
        async for chunk in provider.chat_stream(messages):
            chunks.append(chunk)

        assert chunks == ["Hello", " world", "!"]
