"""Bot tools — web search, scraping, shell agent, cheat sheets, TTS/STT."""

from .registry import Tool, ToolRegistry, tool_registry


def register_all_tools():
    """Register all available tools with the global registry."""
    from . import cheat, code_exec, file_processor, image_gen, project, shell_agent, stt, tts, web_scrape, web_search

    web_search.register()
    web_scrape.register()
    shell_agent.register()
    cheat.register()
    tts.register()
    stt.register()
    code_exec.register()
    file_processor.register()
    image_gen.register()
    project.register()


__all__ = ["Tool", "ToolRegistry", "tool_registry", "register_all_tools"]
