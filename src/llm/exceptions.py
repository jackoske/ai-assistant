"""Custom exceptions for LLM providers."""


class LLMError(Exception):
    """Base exception for LLM errors."""

    def __init__(self, message: str, provider: str = "unknown"):
        self.message = message
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


class ProviderUnavailableError(LLMError):
    """Raised when an LLM provider is unavailable."""

    def __init__(self, provider: str, reason: str = "Provider is unavailable"):
        super().__init__(reason, provider)


class RateLimitError(LLMError):
    """Raised when rate limited by an LLM provider."""

    def __init__(
        self,
        provider: str,
        retry_after: float | None = None,
        message: str = "Rate limit exceeded",
    ):
        self.retry_after = retry_after
        super().__init__(message, provider)


class ContextLengthError(LLMError):
    """Raised when the context is too long for the model."""

    def __init__(
        self,
        provider: str,
        max_tokens: int | None = None,
        current_tokens: int | None = None,
    ):
        self.max_tokens = max_tokens
        self.current_tokens = current_tokens
        message = "Context length exceeded"
        if max_tokens and current_tokens:
            message = f"Context length exceeded: {current_tokens} tokens > {max_tokens} max"
        super().__init__(message, provider)


class AuthenticationError(LLMError):
    """Raised when authentication fails."""

    def __init__(self, provider: str, message: str = "Authentication failed"):
        super().__init__(message, provider)
