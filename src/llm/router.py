"""Intelligent LLM router with fallback chain."""

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from src.config import settings

from .base import LLMProvider, LLMResponse, Message
from .claude import ClaudeProvider
from .exceptions import ProviderUnavailableError, RateLimitError
from .gemini import GeminiProvider
from .ollama import OllamaProvider
from .openrouter import OpenRouterProvider

# Keys that are Ollama-specific and should be stripped for cloud providers
_OLLAMA_ONLY_KWARGS = {"format", "stop", "temperature"}

if TYPE_CHECKING:
    from src.scoring.difficulty import DifficultyScore

logger = logging.getLogger(__name__)


class ProviderTier(Enum):
    """Provider tier classification."""

    LOCAL = "local"  # Ollama - fast, free, local
    PRIMARY = "primary"  # Gemini - default cloud
    SECONDARY = "secondary"  # OpenRouter - second cloud
    FALLBACK = "fallback"  # Claude - premium fallback


@dataclass
class RoutingDecision:
    """Result of routing decision."""

    provider: LLMProvider
    tier: ProviderTier
    reason: str
    score: float | None = None


class LLMRouter:
    """Routes requests to appropriate LLM providers based on difficulty and availability."""

    def __init__(
        self,
        ollama: OllamaProvider | None = None,
        gemini: GeminiProvider | None = None,
        claude: ClaudeProvider | None = None,
        openrouter: OpenRouterProvider | None = None,
    ):
        self.ollama = ollama or OllamaProvider()
        self.gemini = gemini or GeminiProvider()
        self.claude = claude or ClaudeProvider()
        self.openrouter = openrouter or OpenRouterProvider()

        self._ollama_healthy: bool | None = None
        self._ollama_health_checked_at: float = 0.0
        self._health_ttl_seconds: float = 300.0  # 5 minutes

    async def _check_ollama_health(self) -> bool:
        """Check and cache Ollama health status with TTL."""
        now = time.monotonic()
        if self._ollama_healthy is None or (now - self._ollama_health_checked_at) > self._health_ttl_seconds:
            self._ollama_healthy = await self.ollama.health_check()
            self._ollama_health_checked_at = now
            if self._ollama_healthy:
                logger.info("Ollama is available for local inference")
            else:
                logger.info("Ollama is not available, will use cloud providers")
        return self._ollama_healthy

    async def invalidate_ollama_health(self) -> None:
        """Invalidate Ollama health cache to force recheck."""
        self._ollama_healthy = None

    def _provider_for_name(self, name: str) -> tuple[LLMProvider, ProviderTier] | None:
        """Map a provider name to its instance and tier."""
        mapping = {
            "ollama": (self.ollama, ProviderTier.LOCAL),
            "gemini": (self.gemini, ProviderTier.PRIMARY),
            "openrouter": (self.openrouter, ProviderTier.SECONDARY),
            "claude": (self.claude, ProviderTier.FALLBACK),
        }
        return mapping.get(name)

    async def route(
        self,
        message: str,
        context: list[Message] | None = None,
        difficulty_score: "DifficultyScore | None" = None,
    ) -> RoutingDecision:
        """Determine which provider to use based on difficulty and availability.

        Routing order: Ollama (simple) -> Gemini (primary) -> OpenRouter -> Claude

        Args:
            message: The user's message.
            context: Optional conversation context.
            difficulty_score: Optional pre-computed difficulty score.

        Returns:
            RoutingDecision with the selected provider.
        """
        # If a default provider is set, use it directly (skip difficulty routing)
        if settings.default_provider != "auto":
            result = self._provider_for_name(settings.default_provider)
            if result:
                provider, tier = result
                return RoutingDecision(
                    provider=provider,
                    tier=tier,
                    reason=f"Default provider: {settings.default_provider}",
                    score=difficulty_score.total if difficulty_score else 0.0,
                )
            else:
                logger.warning(f"Unknown default_provider '{settings.default_provider}', falling back to auto")

        # Get score if not provided
        score_value = difficulty_score.total if difficulty_score else 0.0

        # Check Ollama availability for local routing
        ollama_available = await self._check_ollama_health()

        # Simple queries go to Ollama if available
        if score_value < settings.simple_threshold:
            if ollama_available:
                return RoutingDecision(
                    provider=self.ollama,
                    tier=ProviderTier.LOCAL,
                    reason="Simple query, using local model",
                    score=score_value,
                )
            else:
                logger.debug("Ollama unavailable, routing simple query to cloud")

        # Complex queries or Ollama unavailable -> try Gemini first
        if settings.gemini_api_key:
            return RoutingDecision(
                provider=self.gemini,
                tier=ProviderTier.PRIMARY,
                reason="Complex query, using Gemini" if score_value >= settings.complex_threshold
                else "Ollama unavailable, using Gemini",
                score=score_value,
            )

        # Gemini not configured -> try OpenRouter
        if settings.openrouter_api_key:
            return RoutingDecision(
                provider=self.openrouter,
                tier=ProviderTier.SECONDARY,
                reason="Gemini not configured, using OpenRouter",
                score=score_value,
            )

        # OpenRouter not configured -> try Claude
        if settings.claude_api_key:
            return RoutingDecision(
                provider=self.claude,
                tier=ProviderTier.FALLBACK,
                reason="No other cloud providers, using Claude",
                score=score_value,
            )

        # Last resort: try Ollama anyway
        if ollama_available:
            return RoutingDecision(
                provider=self.ollama,
                tier=ProviderTier.LOCAL,
                reason="No cloud providers configured, using Ollama",
                score=score_value,
            )

        raise ProviderUnavailableError("router", "No LLM providers available")

    async def chat_with_fallback(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        difficulty_score: "DifficultyScore | None" = None,
        **kwargs,
    ) -> tuple[LLMResponse, RoutingDecision]:
        """Execute chat with automatic fallback on failure.

        Args:
            messages: Conversation messages.
            system_prompt: Optional system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            difficulty_score: Optional pre-computed difficulty score.
            **kwargs: Additional provider arguments (e.g. stop sequences).

        Returns:
            Tuple of (LLMResponse, RoutingDecision).

        Raises:
            ProviderUnavailableError: If all providers fail.
        """
        # Get initial routing decision
        last_message = messages[-1].content if messages else ""
        decision = await self.route(last_message, messages, difficulty_score)

        # Build fallback chain based on initial decision
        fallback_chain = self._build_fallback_chain(decision)

        last_error: Exception | None = None

        for provider, tier in fallback_chain:
            try:
                provider_kwargs = self._clean_kwargs_for_provider(provider, kwargs)
                logger.info(f"Attempting request with {provider.name}")
                response = await provider.chat(
                    messages=messages,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **provider_kwargs,
                )

                # Update decision if we fell back
                if provider != decision.provider:
                    decision = RoutingDecision(
                        provider=provider,
                        tier=tier,
                        reason=f"Fallback from {decision.provider.name}",
                        score=decision.score,
                    )

                return response, decision

            except RateLimitError as e:
                logger.warning(f"Rate limited by {provider.name}: {e}")
                last_error = e
                # Continue to next provider in chain

            except ProviderUnavailableError as e:
                logger.warning(f"Provider {provider.name} unavailable: {e}")
                last_error = e

                # If Ollama failed, invalidate health cache
                if provider == self.ollama:
                    await self.invalidate_ollama_health()
                    self._ollama_healthy = False

                # Continue to next provider in chain

        # All providers failed
        raise ProviderUnavailableError(
            "router",
            f"All providers failed. Last error: {last_error}",
        )

    def _clean_kwargs_for_provider(self, provider: LLMProvider, kwargs: dict) -> dict:
        """Strip Ollama-specific kwargs when targeting a cloud provider."""
        if isinstance(provider, OllamaProvider):
            return kwargs
        # Remove format, stop — cloud providers don't use these the same way
        return {k: v for k, v in kwargs.items() if k not in _OLLAMA_ONLY_KWARGS}

    def _build_fallback_chain(
        self, decision: RoutingDecision
    ) -> list[tuple[LLMProvider, ProviderTier]]:
        """Build the fallback chain based on initial routing decision."""
        chain: list[tuple[LLMProvider, ProviderTier]] = []

        # Start with the decided provider
        chain.append((decision.provider, decision.tier))

        # Add fallbacks based on tier
        if decision.tier == ProviderTier.LOCAL:
            # Ollama -> Gemini -> OpenRouter -> Claude
            if settings.gemini_api_key:
                chain.append((self.gemini, ProviderTier.PRIMARY))
            if settings.openrouter_api_key:
                chain.append((self.openrouter, ProviderTier.SECONDARY))
            if settings.claude_api_key:
                chain.append((self.claude, ProviderTier.FALLBACK))

        elif decision.tier == ProviderTier.PRIMARY:
            # Gemini -> OpenRouter -> Claude -> Ollama
            if settings.openrouter_api_key:
                chain.append((self.openrouter, ProviderTier.SECONDARY))
            if settings.claude_api_key:
                chain.append((self.claude, ProviderTier.FALLBACK))
            if self._ollama_healthy:
                chain.append((self.ollama, ProviderTier.LOCAL))

        elif decision.tier == ProviderTier.SECONDARY:
            # OpenRouter -> Claude -> Ollama
            if settings.claude_api_key:
                chain.append((self.claude, ProviderTier.FALLBACK))
            if self._ollama_healthy:
                chain.append((self.ollama, ProviderTier.LOCAL))

        elif decision.tier == ProviderTier.FALLBACK:
            # Claude -> Ollama
            if self._ollama_healthy:
                chain.append((self.ollama, ProviderTier.LOCAL))

        return chain

    async def close(self) -> None:
        """Close all provider connections."""
        await self.ollama.close()
        await self.gemini.close()
        await self.claude.close()
        await self.openrouter.close()
