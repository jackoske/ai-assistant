"""Intelligent LLM router with fallback chain."""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from src.config import settings

from .base import LLMProvider, LLMResponse, Message
from .claude import ClaudeProvider
from .exceptions import ProviderUnavailableError, RateLimitError
from .ollama import OllamaProvider
from .openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from src.scoring.difficulty import DifficultyScore

logger = logging.getLogger(__name__)


class ProviderTier(Enum):
    """Provider tier classification."""

    LOCAL = "local"  # Ollama - fast, free, local
    PRIMARY = "primary"  # Claude - high quality
    FALLBACK = "fallback"  # OpenRouter - backup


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
        claude: ClaudeProvider | None = None,
        openrouter: OpenRouterProvider | None = None,
    ):
        self.ollama = ollama or OllamaProvider()
        self.claude = claude or ClaudeProvider()
        self.openrouter = openrouter or OpenRouterProvider()

        self._ollama_healthy: bool | None = None

    async def _check_ollama_health(self) -> bool:
        """Check and cache Ollama health status."""
        if self._ollama_healthy is None:
            self._ollama_healthy = await self.ollama.health_check()
            if self._ollama_healthy:
                logger.info("Ollama is available for local inference")
            else:
                logger.info("Ollama is not available, will use cloud providers")
        return self._ollama_healthy

    async def invalidate_ollama_health(self) -> None:
        """Invalidate Ollama health cache to force recheck."""
        self._ollama_healthy = None

    async def route(
        self,
        message: str,
        context: list[Message] | None = None,
        difficulty_score: "DifficultyScore | None" = None,
    ) -> RoutingDecision:
        """Determine which provider to use based on difficulty and availability.

        Args:
            message: The user's message.
            context: Optional conversation context.
            difficulty_score: Optional pre-computed difficulty score.

        Returns:
            RoutingDecision with the selected provider.
        """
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
                # Fall through to Claude for simple queries when Ollama unavailable
                logger.debug("Ollama unavailable, routing simple query to Claude")

        # Complex queries or Ollama unavailable -> use Claude
        if settings.claude_api_key:
            return RoutingDecision(
                provider=self.claude,
                tier=ProviderTier.PRIMARY,
                reason="Complex query, using Claude" if score_value >= settings.complex_threshold
                else "Ollama unavailable, using Claude",
                score=score_value,
            )

        # Claude not configured -> use OpenRouter
        if settings.openrouter_api_key:
            return RoutingDecision(
                provider=self.openrouter,
                tier=ProviderTier.FALLBACK,
                reason="Claude not configured, using OpenRouter",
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
    ) -> tuple[LLMResponse, RoutingDecision]:
        """Execute chat with automatic fallback on failure.

        Args:
            messages: Conversation messages.
            system_prompt: Optional system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            difficulty_score: Optional pre-computed difficulty score.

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
                logger.info(f"Attempting request with {provider.name}")
                response = await provider.chat(
                    messages=messages,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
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

    def _build_fallback_chain(
        self, decision: RoutingDecision
    ) -> list[tuple[LLMProvider, ProviderTier]]:
        """Build the fallback chain based on initial routing decision."""
        chain: list[tuple[LLMProvider, ProviderTier]] = []

        # Start with the decided provider
        chain.append((decision.provider, decision.tier))

        # Add fallbacks based on tier
        if decision.tier == ProviderTier.LOCAL:
            # Local -> Primary -> Fallback
            if settings.claude_api_key:
                chain.append((self.claude, ProviderTier.PRIMARY))
            if settings.openrouter_api_key:
                chain.append((self.openrouter, ProviderTier.FALLBACK))

        elif decision.tier == ProviderTier.PRIMARY:
            # Primary -> Fallback -> Local (if complex enough to try local as last resort)
            if settings.openrouter_api_key:
                chain.append((self.openrouter, ProviderTier.FALLBACK))
            if self._ollama_healthy:
                chain.append((self.ollama, ProviderTier.LOCAL))

        elif decision.tier == ProviderTier.FALLBACK:
            # Fallback -> Local
            if self._ollama_healthy:
                chain.append((self.ollama, ProviderTier.LOCAL))

        return chain

    async def close(self) -> None:
        """Close all provider connections."""
        await self.ollama.close()
        await self.claude.close()
        await self.openrouter.close()
