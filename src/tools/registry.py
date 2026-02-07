"""Tool registry for managing available bot tools."""

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    """A registered tool."""

    name: str
    description: str
    function: Callable[..., Awaitable[str]]
    triggers: list[str] = field(default_factory=list)
    command: str | None = None  # Telegram /command that invokes it
    embedding: list[float] = field(default_factory=list, repr=False)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class ToolRegistry:
    """Central registry for all bot tools.

    Tools can be invoked by:
    - Telegram command (/web, /agent, /scrape, /cheat, /tts)
    - Keyword triggers in the message text
    - Semantic similarity (embedding-based selection)
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._embeddings_ready = False

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        self._embeddings_ready = False
        logger.info(f"Registered tool: {tool.name}")

    def get(self, name: str) -> Tool | None:
        """Get tool by name."""
        return self._tools.get(name)

    def get_by_command(self, command: str) -> Tool | None:
        """Get tool by its /command string."""
        command = command.lstrip("/")
        for tool in self._tools.values():
            if tool.command == command:
                return tool
        return None

    def detect_tool(self, text: str) -> tuple[Tool, str] | None:
        """Detect if text matches a tool trigger and extract the argument.

        Checks trigger keywords in the message.
        Returns (tool, extracted_argument) or None.
        """
        text_lower = text.lower()
        for tool in self._tools.values():
            for trigger in tool.triggers:
                if trigger in text_lower:
                    idx = text_lower.index(trigger)
                    arg = text[idx + len(trigger):].strip()
                    if not arg:
                        arg = text[:idx].strip()
                    return tool, arg
        return None

    # --- Embedding-based semantic selection ---

    async def build_embeddings(self, embed_fn) -> None:
        """Pre-compute embeddings for all tool descriptions.

        Args:
            embed_fn: async function(text) -> list[float]
        """
        for tool in self._tools.values():
            # Build a rich text representation for embedding
            text = f"{tool.name}: {tool.description}"
            if tool.triggers:
                text += f" (keywords: {', '.join(tool.triggers)})"
            emb = await embed_fn(text)
            if emb:
                tool.embedding = emb
                logger.debug(f"Embedded tool: {tool.name} ({len(emb)} dims)")
            else:
                logger.warning(f"Failed to embed tool: {tool.name}")

        self._embeddings_ready = any(t.embedding for t in self._tools.values())
        if self._embeddings_ready:
            logger.info(f"Tool embeddings ready ({len(self._tools)} tools)")
        else:
            logger.warning("No tool embeddings available — falling back to all tools")

    async def select_tools(
        self,
        query: str,
        embed_fn,
        top_k: int = 3,
        threshold: float = 0.3,
    ) -> list[Tool]:
        """Select the most relevant tools for a query using cosine similarity.

        Args:
            query: User message text.
            embed_fn: async function(text) -> list[float]
            top_k: Max tools to return.
            threshold: Minimum similarity score.

        Returns:
            List of relevant tools, sorted by relevance.
        """
        if not self._embeddings_ready:
            return list(self._tools.values())

        query_emb = await embed_fn(query)
        if not query_emb:
            return list(self._tools.values())

        scored: list[tuple[float, Tool]] = []
        for tool in self._tools.values():
            if not tool.embedding:
                continue
            score = _cosine_similarity(query_emb, tool.embedding)
            scored.append((score, tool))

        scored.sort(key=lambda x: x[0], reverse=True)

        selected = [tool for score, tool in scored[:top_k] if score >= threshold]

        if selected:
            names = ", ".join(f"{t.name}({scored[i][0]:.2f})" for i, t in enumerate(selected))
            logger.debug(f"Selected tools: {names}")

        return selected or list(self._tools.values())[:top_k]

    async def execute_tool(self, name: str, argument: str) -> str:
        """Execute a tool by name with the given argument.

        Args:
            name: Tool name.
            argument: Argument string to pass to the tool.

        Returns:
            Tool result string, or error message if tool not found/fails.
        """
        tool = self.get(name)
        if not tool:
            return f"Error: Tool '{name}' not found. Available tools: {', '.join(self._tools.keys())}"

        try:
            result = await tool.function(argument)
            return result
        except Exception as e:
            logger.error(f"Tool {name} execution error: {e}")
            return f"Error executing {name}: {e}"

    def tool_descriptions(
        self, tools: list["Tool"] | None = None, include_commands: bool = True
    ) -> str:
        """One-line descriptions for system prompt injection.

        Args:
            tools: Specific tools to describe. If None, describes all.
            include_commands: If True, include /command hints. Set False for ReAct
                prompts to avoid confusing the LLM into outputting /commands.
        """
        tools = tools or list(self._tools.values())
        lines = []
        for tool in tools:
            cmd = f" (/{tool.command})" if tool.command and include_commands else ""
            lines.append(f"- {tool.name}{cmd}: {tool.description}")
        return "\n".join(lines)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def format_help(self) -> str:
        """Format help text for all tools."""
        lines = ["*Available Tools:*\n"]
        for tool in self._tools.values():
            cmd = f"/{tool.command}" if tool.command else ""
            lines.append(f"*{tool.name}* {cmd}")
            lines.append(f"  {tool.description}")
            if tool.triggers:
                lines.append(f"  Triggers: {', '.join(tool.triggers)}")
            lines.append("")
        return "\n".join(lines)


# Global registry instance
tool_registry = ToolRegistry()
