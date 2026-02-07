"""Tests for the tool registry."""

import pytest

from src.tools.registry import Tool, ToolRegistry, _cosine_similarity


async def _dummy_tool(arg: str) -> str:
    return f"result: {arg}"


class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()

    def test_register_and_get(self):
        tool = Tool(name="test", description="A test tool", function=_dummy_tool)
        self.registry.register(tool)
        assert self.registry.get("test") is tool

    def test_get_missing(self):
        assert self.registry.get("nonexistent") is None

    def test_get_by_command(self):
        tool = Tool(
            name="web", description="Web search", function=_dummy_tool, command="web"
        )
        self.registry.register(tool)
        assert self.registry.get_by_command("web") is tool
        assert self.registry.get_by_command("/web") is tool

    def test_get_by_command_missing(self):
        assert self.registry.get_by_command("nope") is None

    def test_detect_tool(self):
        tool = Tool(
            name="search",
            description="Search",
            function=_dummy_tool,
            triggers=["search", "look up"],
        )
        self.registry.register(tool)

        result = self.registry.detect_tool("can you search for python?")
        assert result is not None
        assert result[0] is tool
        assert "python" in result[1].lower()

        result2 = self.registry.detect_tool("look up docker")
        assert result2 is not None
        assert result2[0] is tool
        assert "docker" in result2[1]

        assert self.registry.detect_tool("hello world") is None

    def test_tool_descriptions(self):
        tool = Tool(
            name="web_search",
            description="Search the web",
            function=_dummy_tool,
            command="web",
        )
        self.registry.register(tool)
        desc = self.registry.tool_descriptions()
        assert "web_search" in desc
        assert "/web" in desc
        assert "Search the web" in desc

    def test_list_tools(self):
        t1 = Tool(name="a", description="A", function=_dummy_tool)
        t2 = Tool(name="b", description="B", function=_dummy_tool)
        self.registry.register(t1)
        self.registry.register(t2)
        assert len(self.registry.list_tools()) == 2

    def test_format_help(self):
        tool = Tool(
            name="web",
            description="Search the web",
            function=_dummy_tool,
            triggers=["search"],
            command="web",
        )
        self.registry.register(tool)
        help_text = self.registry.format_help()
        assert "web" in help_text
        assert "Search the web" in help_text
        assert "/web" in help_text

    def test_tool_descriptions_with_subset(self):
        t1 = Tool(name="a", description="Tool A", function=_dummy_tool, command="a")
        t2 = Tool(name="b", description="Tool B", function=_dummy_tool, command="b")
        self.registry.register(t1)
        self.registry.register(t2)
        desc = self.registry.tool_descriptions([t1])
        assert "Tool A" in desc
        assert "Tool B" not in desc


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.5]
        assert abs(_cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(_cosine_similarity(a, b)) < 1e-6

    def test_empty_vectors(self):
        assert _cosine_similarity([], []) == 0.0
        assert _cosine_similarity([1.0], []) == 0.0

    def test_mismatched_lengths(self):
        assert _cosine_similarity([1.0, 2.0], [1.0]) == 0.0


class TestSemanticSelection:
    @pytest.mark.asyncio
    async def test_build_embeddings(self):
        registry = ToolRegistry()
        t1 = Tool(name="search", description="Search the web", function=_dummy_tool)
        t2 = Tool(name="shell", description="Run commands", function=_dummy_tool)
        registry.register(t1)
        registry.register(t2)

        # Mock embed function that returns distinct vectors
        async def fake_embed(text):
            if "search" in text.lower():
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        await registry.build_embeddings(fake_embed)
        assert registry._embeddings_ready
        assert t1.embedding == [1.0, 0.0, 0.0]
        assert t2.embedding == [0.0, 1.0, 0.0]

    @pytest.mark.asyncio
    async def test_select_tools_returns_most_relevant(self):
        registry = ToolRegistry()
        search = Tool(name="search", description="Search", function=_dummy_tool,
                      embedding=[1.0, 0.0, 0.0])
        shell = Tool(name="shell", description="Shell", function=_dummy_tool,
                     embedding=[0.0, 1.0, 0.0])
        registry.register(search)
        registry.register(shell)
        registry._embeddings_ready = True

        # Query vector close to "search"
        async def embed_search(text):
            return [0.9, 0.1, 0.0]

        selected = await registry.select_tools("find info", embed_search, top_k=1)
        assert len(selected) == 1
        assert selected[0].name == "search"

    @pytest.mark.asyncio
    async def test_select_tools_fallback_when_no_embeddings(self):
        registry = ToolRegistry()
        t1 = Tool(name="a", description="A", function=_dummy_tool)
        t2 = Tool(name="b", description="B", function=_dummy_tool)
        registry.register(t1)
        registry.register(t2)

        async def fake_embed(text):
            return [1.0]

        # Embeddings not built — should return all tools
        selected = await registry.select_tools("anything", fake_embed)
        assert len(selected) == 2
