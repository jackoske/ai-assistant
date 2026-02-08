"""Rich-based TUI for testing the bot without Telegram."""

import asyncio
import logging

from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.config import settings
from src.llm.base import Message
from src.llm.ollama import OllamaProvider
from src.llm.gemini import GeminiProvider
from src.llm.claude import ClaudeProvider
from src.llm.openrouter import OpenRouterProvider
from src.llm.router import LLMRouter
from src.agent.react import ReactAgent
from src.memory.conversation import ConversationManager
from src.memory.database import DatabaseManager
from src.memory.summarizer import ConversationSummarizer
from src.scoring.difficulty import DifficultyScorer
from src.tools import register_all_tools, tool_registry
from src.tools.project import init_project_tool
from src.sandbox.project_manager import ProjectManager

logger = logging.getLogger(__name__)

console = Console()


async def run_tui() -> None:
    """Run the interactive TUI chat loop."""
    # Setup rich logging (replaces default handler)
    logging.getLogger().handlers.clear()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, markup=True)],
    )

    console.print(Panel.fit(
        "[bold cyan]Telegram AI Bot — TUI Mode[/bold cyan]\n"
        "Interactive testing without Telegram.\n"
        "Type [bold]/help[/bold] for commands, [bold]/quit[/bold] to exit.",
        border_style="cyan",
    ))

    # Initialize core pipeline
    with console.status("[bold green]Initializing..."):
        db = DatabaseManager()
        await db.connect()
        await db.run_migrations()

        ollama = OllamaProvider()
        gemini = GeminiProvider()
        claude = ClaudeProvider()
        openrouter = OpenRouterProvider()
        llm_router = LLMRouter(
            ollama=ollama, gemini=gemini, claude=claude, openrouter=openrouter,
        )

        ollama_ok = await ollama.health_check()

        conv_manager = ConversationManager(db)
        summarizer = ConversationSummarizer(ollama=ollama, conversation_manager=conv_manager)
        scorer = DifficultyScorer()
        project_manager = ProjectManager(db)

        register_all_tools()
        init_project_tool(project_manager)

        if ollama_ok:
            await tool_registry.build_embeddings(ollama.embed)

    # Show status
    _print_status(ollama_ok)

    agent = ReactAgent(llm_router, tool_registry)
    history: list[Message] = []

    # REPL loop
    try:
        while True:
            try:
                user_input = await asyncio.to_thread(
                    console.input, "[bold cyan]You>[/bold cyan] "
                )
            except (EOFError, KeyboardInterrupt):
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                cmd = user_input.lower()
                if cmd in ("/quit", "/exit", "/q"):
                    break
                if cmd == "/clear":
                    history.clear()
                    console.clear()
                    console.print("[dim]Chat cleared.[/dim]")
                    continue
                if cmd == "/help":
                    _print_help()
                    continue
                if cmd == "/status":
                    ollama_ok = await ollama.health_check()
                    _print_status(ollama_ok)
                    continue
                if cmd == "/tools":
                    _print_tools()
                    continue
                if cmd == "/history":
                    _print_history(history)
                    continue

            history.append(Message(role="user", content=user_input))

            # Score and run
            score = scorer.score(user_input)
            console.print(
                f"[dim]difficulty={score.total:.1f}  "
                f"json_mode={'on' if settings.ollama_use_json_mode else 'off'}[/dim]"
            )

            system_prompt = summarizer.build_system_context(summary=None)

            with console.status("[bold green]Thinking..."):
                try:
                    result = await agent.run(
                        messages=history,
                        system_prompt=system_prompt,
                        difficulty_score=score,
                    )
                except Exception as e:
                    console.print(f"[bold red]Error:[/bold red] {e}")
                    history.pop()  # Remove failed user message
                    continue

            # Show tool calls
            if result.tool_calls:
                table = Table(
                    title="Tool Calls", show_lines=True,
                    title_style="bold yellow", border_style="yellow",
                )
                table.add_column("#", style="dim", width=3)
                table.add_column("Tool", style="cyan")
                table.add_column("Argument", max_width=40)
                table.add_column("Result", max_width=50)
                for tc in result.tool_calls:
                    table.add_row(
                        str(tc["iteration"]),
                        tc["tool"],
                        _truncate(tc["argument"], 40),
                        _truncate(tc["result"], 50),
                    )
                console.print(table)

            # Show provider info
            provider_tag = ""
            if result.llm_response:
                r = result.llm_response
                provider_tag = (
                    f"[dim]{r.provider}/{r.model} "
                    f"({r.prompt_tokens}+{r.completion_tokens} tokens) "
                    f"iters={result.iterations}[/dim]"
                )

            # Render answer
            console.print()
            try:
                console.print(Panel(
                    Markdown(result.answer),
                    title="[bold green]Bot[/bold green]",
                    subtitle=provider_tag,
                    border_style="green",
                    padding=(1, 2),
                ))
            except Exception:
                # Fallback if markdown parsing fails
                console.print(Panel(
                    result.answer,
                    title="[bold green]Bot[/bold green]",
                    subtitle=provider_tag,
                    border_style="green",
                ))

            history.append(Message(role="assistant", content=result.answer))

    finally:
        console.print("\n[dim]Shutting down...[/dim]")
        await llm_router.close()
        await db.close()
        console.print("[dim]Bye![/dim]")


def _print_status(ollama_ok: bool) -> None:
    table = Table(title="Status", border_style="blue")
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_row("Ollama", f"[green]up[/green] ({settings.ollama_model})" if ollama_ok else "[red]down[/red]")
    table.add_row("Gemini", "[green]configured[/green]" if settings.gemini_api_key else "[dim]not set[/dim]")
    table.add_row("Claude", "[green]configured[/green]" if settings.claude_api_key else "[dim]not set[/dim]")
    table.add_row("OpenRouter", "[green]configured[/green]" if settings.openrouter_api_key else "[dim]not set[/dim]")
    table.add_row("JSON mode", "[green]on[/green]" if settings.ollama_use_json_mode else "[dim]off[/dim]")
    table.add_row("Structured output", "[green]on[/green]" if settings.ollama_use_structured_output else "[dim]off[/dim]")
    table.add_row("Context window", str(settings.ollama_num_ctx))
    table.add_row("Tools", str(len(tool_registry.list_tools())))
    console.print(table)


def _print_help() -> None:
    console.print(Panel(
        "[bold]/quit[/bold]    — Exit\n"
        "[bold]/clear[/bold]   — Clear chat history\n"
        "[bold]/status[/bold]  — Show provider status\n"
        "[bold]/tools[/bold]   — List available tools\n"
        "[bold]/history[/bold] — Show conversation history\n"
        "[bold]/help[/bold]    — This message",
        title="Commands",
        border_style="blue",
    ))


def _print_tools() -> None:
    table = Table(title="Available Tools", border_style="magenta")
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Command", style="dim")
    for tool in tool_registry.list_tools():
        table.add_row(tool.name, tool.description, f"/{tool.command}" if tool.command else "—")
    console.print(table)


def _print_history(history: list[Message]) -> None:
    if not history:
        console.print("[dim]No messages yet.[/dim]")
        return
    for msg in history:
        role_style = "cyan" if msg.role == "user" else "green"
        console.print(f"[bold {role_style}]{msg.role}:[/bold {role_style}] {_truncate(msg.content, 120)}")


def _truncate(text: str, max_len: int) -> str:
    text = text.replace("\n", " ")
    if len(text) > max_len:
        return text[:max_len - 3] + "..."
    return text
