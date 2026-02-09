"""Rich-based TUI for testing the bot without Telegram."""

import asyncio
import logging
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.config import settings
from src.llm.base import Message
from src.llm.ollama import OllamaProvider
from src.llm.gemini import GeminiProvider
from src.llm.claude import ClaudeProvider
from src.llm.openrouter import OpenRouterProvider
from src.llm.router import LLMRouter
from src.agent.orchestrator import Orchestrator
from src.agent.react import ReactAgent
from src.memory.conversation import ConversationManager
from src.memory.correction_tracker import CorrectionTracker
from src.memory.database import DatabaseManager
from src.memory.extractor import FactExtractor
from src.memory.knowledge import KnowledgeBase
from src.memory.preferences import PreferenceManager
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

        # Memory subsystems (same as Telegram handler)
        knowledge_base = KnowledgeBase(db)
        preference_manager = PreferenceManager(db)
        correction_tracker = CorrectionTracker(db, preference_manager, ollama=ollama)
        fact_extractor = FactExtractor(knowledge_base, ollama=ollama)

        # Orchestrator for /agentic command
        embed_fn = ollama.embed if ollama_ok else None
        orchestrator = Orchestrator(
            llm_router, tool_registry, embed_fn=embed_fn, db=db,
        )

        # Get or create a TUI user & conversation for persistence
        tui_user = await conv_manager.get_or_create_user(
            telegram_id=0, username="tui", first_name="TUI User",
        )
        tui_conv = await conv_manager.get_or_create_conversation(tui_user.id)

    # Show status
    _print_status(ollama_ok)

    agent = ReactAgent(llm_router, tool_registry, embed_fn=embed_fn)
    history: list[Message] = []

    # REPL loop
    try:
        while True:
            try:
                user_input = await asyncio.to_thread(
                    console.input, "[bold cyan]You>[/bold cyan] "
                )
            except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                handled = await _handle_command(
                    user_input, history, ollama, ollama_ok, conv_manager,
                    tui_user, tui_conv, knowledge_base, preference_manager,
                    orchestrator,
                )
                if handled:
                    continue

            # --- Message pipeline (keep in sync with messages.py:_handle_text_inner) ---

            # Correction tracking
            prev_context = await conv_manager.get_context(tui_conv.id, limit=2)
            prev_user = prev_assistant = None
            for msg in reversed(prev_context):
                if msg.role == "assistant" and prev_assistant is None:
                    prev_assistant = msg.content
                elif msg.role == "user" and prev_user is None:
                    prev_user = msg.content
            try:
                await correction_tracker.check_for_correction(
                    tui_user.id, user_input, prev_user, prev_assistant
                )
            except Exception:
                pass

            # Store user message
            history.append(Message(role="user", content=user_input))
            await conv_manager.add_message(tui_conv.id, "user", user_input)

            # Score difficulty
            score = scorer.score(user_input, context=history[:-1])
            console.print(
                f"[dim]difficulty={score.total:.1f}  "
                f"json_mode={'on' if settings.ollama_use_json_mode else 'off'}[/dim]"
            )

            # Build system prompt with summary, task, memories, preferences
            summary = await conv_manager.get_summary(tui_conv.id)
            task_content = await conv_manager.get_task_file(tui_user.id, "current_task.md")

            memories_text = None
            if embed_fn:
                try:
                    query_emb = await embed_fn(user_input)
                    if query_emb:
                        relevant = await knowledge_base.retrieve(tui_user.id, query_emb)
                        memories_text = knowledge_base.format_memories(relevant) or None
                except Exception:
                    pass

            preferences_text = None
            try:
                prefs = await preference_manager.get_preferences(tui_user.id)
                preferences_text = preference_manager.format_preferences(prefs) or None
            except Exception:
                pass

            system_prompt = summarizer.build_system_context(
                summary, task_content,
                memories=memories_text, preferences_text=preferences_text,
            )

            # Route: ReAct agent or direct LLM chat
            use_react = (
                settings.react_enabled
                and (settings.react_skip_score <= 0 or score.total >= settings.react_skip_score)
            )

            with console.status("[bold green]Thinking..."):
                try:
                    if use_react:
                        result = await agent.run(
                            messages=history,
                            system_prompt=system_prompt,
                            difficulty_score=score,
                        )
                        response_content = result.answer
                        llm_resp = result.llm_response
                        tool_calls = result.tool_calls
                        iterations = result.iterations
                    else:
                        if settings.react_enabled:
                            console.print(
                                f"[dim]score {score.total:.1f} < {settings.react_skip_score} "
                                f"— skipping ReAct, direct chat[/dim]"
                            )
                        response, decision = await llm_router.chat_with_fallback(
                            messages=history,
                            system_prompt=system_prompt,
                            difficulty_score=score,
                        )
                        response_content = response.content
                        llm_resp = response
                        tool_calls = []
                        iterations = 0
                        console.print(f"[dim]route: {decision.reason}[/dim]")

                except Exception as e:
                    console.print(f"[bold red]Error:[/bold red] {e}")
                    history.pop()  # Remove failed user message
                    continue

            # Show tool calls
            if tool_calls:
                table = Table(
                    title="Tool Calls", show_lines=True,
                    title_style="bold yellow", border_style="yellow",
                )
                table.add_column("#", style="dim", width=3)
                table.add_column("Tool", style="cyan")
                table.add_column("Argument", max_width=40)
                table.add_column("Result", max_width=50)
                for tc in tool_calls:
                    table.add_row(
                        str(tc["iteration"]),
                        tc["tool"],
                        _truncate(tc["argument"], 100),
                        _truncate(tc["result"], 300),
                    )
                console.print(table)

            # Show provider info
            provider_tag = ""
            provider = "agent"
            model = "react"
            if llm_resp:
                provider = llm_resp.provider
                model = llm_resp.model
                provider_tag = (
                    f"[dim]{provider}/{model} "
                    f"({llm_resp.prompt_tokens}+{llm_resp.completion_tokens} tokens)"
                )
                if iterations:
                    provider_tag += f" iters={iterations}"
                provider_tag += "[/dim]"

            # Render answer
            console.print()
            try:
                console.print(Panel(
                    Markdown(response_content),
                    title="[bold green]Bot[/bold green]",
                    subtitle=provider_tag,
                    border_style="green",
                    padding=(1, 2),
                ))
            except Exception:
                console.print(Panel(
                    response_content,
                    title="[bold green]Bot[/bold green]",
                    subtitle=provider_tag,
                    border_style="green",
                ))

            # Store assistant response
            history.append(Message(role="assistant", content=response_content))
            await conv_manager.add_message(
                tui_conv.id, "assistant", response_content,
                provider=provider, model=model,
            )

            # Fact extraction (fire-and-forget)
            fact_extractor.fire_and_forget(tui_user.id, user_input, response_content)

            # Auto-summarization
            try:
                if await summarizer.should_summarize(tui_conv.id):
                    logger.info(f"Summarizing conversation {tui_conv.id}")
                    await summarizer.summarize_and_compress(tui_conv.id)
            except Exception as e:
                logger.warning(f"Summarization failed: {e}")

    finally:
        console.print("\n[dim]Shutting down...[/dim]")
        await llm_router.close()
        await db.close()
        console.print("[dim]Bye![/dim]")


async def _handle_command(
    user_input: str,
    history: list[Message],
    ollama: OllamaProvider,
    ollama_ok: bool,
    conv_manager: ConversationManager,
    tui_user,
    tui_conv,
    knowledge_base: KnowledgeBase,
    preference_manager: PreferenceManager,
    orchestrator: Orchestrator,
) -> bool:
    """Handle slash commands. Returns True if the command was handled."""
    cmd = user_input.lower()
    parts = user_input.split(maxsplit=1)
    cmd_name = parts[0][1:].lower()
    cmd_arg = parts[1].strip() if len(parts) > 1 else ""

    # Built-in commands
    if cmd in ("/quit", "/exit", "/q"):
        raise KeyboardInterrupt  # Exit the REPL loop
    if cmd == "/clear":
        history.clear()
        console.clear()
        console.print("[dim]Chat cleared.[/dim]")
        return True
    if cmd == "/help":
        _print_help()
        return True
    if cmd == "/status":
        ok = await ollama.health_check()
        _print_status(ok)
        return True
    if cmd == "/tools":
        _print_tools()
        return True
    if cmd == "/history":
        _print_history(history)
        return True

    # /agentic and /plan — multi-step orchestrator
    if cmd_name in ("agentic", "plan"):
        if not cmd_arg:
            console.print("[yellow]Usage: /agentic <goal>[/yellow]")
            return True

        async def progress_cb(update: str) -> None:
            console.print(f"  [dim]{update}[/dim]")

        with console.status("[bold green]Running agentic mode..."):
            try:
                orch_result = await orchestrator.run(
                    goal=cmd_arg,
                    user_id=tui_user.id,
                    progress_callback=progress_cb,
                )
            except Exception as e:
                console.print(f"[bold red]Agentic error:[/bold red] {e}")
                return True

        summary_line = (
            f"Completed {orch_result.steps_completed}/{orch_result.steps_total} steps "
            f"({orch_result.total_tool_calls} tool calls, {orch_result.elapsed_seconds:.1f}s)"
        )
        try:
            console.print(Panel(
                Markdown(f"{orch_result.answer}\n\n---\n*{summary_line}*"),
                title="[bold green]Agentic Result[/bold green]",
                border_style="green",
                padding=(1, 2),
            ))
        except Exception:
            console.print(Panel(
                f"{orch_result.answer}\n\n{summary_line}",
                title="[bold green]Agentic Result[/bold green]",
                border_style="green",
            ))
        return True

    # /memory — view/manage stored facts
    if cmd_name == "memory":
        args = user_input.split()
        if len(args) >= 3 and args[1].lower() == "delete":
            try:
                fact_id = int(args[2])
                deleted = await knowledge_base.delete_fact(fact_id, tui_user.id)
                if deleted:
                    console.print(f"[green]Fact #{fact_id} deleted.[/green]")
                else:
                    console.print(f"[yellow]Fact #{fact_id} not found.[/yellow]")
            except ValueError:
                console.print("[red]Invalid fact ID.[/red]")
        else:
            facts = await knowledge_base.list_facts(tui_user.id)
            if not facts:
                console.print("[dim]No stored memories yet.[/dim]")
            else:
                table = Table(title=f"Memories ({len(facts)})", border_style="magenta")
                table.add_column("#", style="dim", width=5)
                table.add_column("Conf.", width=5)
                table.add_column("Fact")
                for f in facts[:30]:
                    table.add_row(str(f["id"]), f"{f['confidence']:.0%}", f["fact"])
                console.print(table)
        return True

    # /preferences — view/manage learned preferences
    if cmd_name in ("preferences", "prefs"):
        args = user_input.split()
        if len(args) >= 3 and args[1].lower() == "delete":
            key = args[2]
            deleted = await preference_manager.delete_preference(tui_user.id, key)
            if deleted:
                console.print(f"[green]Preference '{key}' deleted.[/green]")
            else:
                console.print(f"[yellow]Preference '{key}' not found.[/yellow]")
        else:
            prefs = await preference_manager.get_preferences(tui_user.id)
            if not prefs:
                console.print("[dim]No learned preferences yet.[/dim]")
            else:
                table = Table(title=f"Preferences ({len(prefs)})", border_style="magenta")
                table.add_column("Key", style="cyan")
                table.add_column("Value")
                table.add_column("Conf.", width=5)
                for p in prefs:
                    table.add_row(p["key"], p["value"], f"{p['confidence']:.0%}")
                console.print(table)
        return True

    # /stats — usage statistics
    if cmd_name == "stats":
        try:
            stats = await conv_manager.get_usage_stats(tui_user.id)
            if not stats:
                console.print("[dim]No usage data yet.[/dim]")
            else:
                table = Table(title="Usage Statistics", border_style="blue")
                table.add_column("Provider", style="cyan")
                table.add_column("Calls", justify="right")
                table.add_column("Prompt Tokens", justify="right")
                table.add_column("Completion Tokens", justify="right")
                for provider, data in stats.items():
                    table.add_row(
                        provider,
                        str(data.get("count", 0)),
                        str(data.get("prompt_tokens", 0)),
                        str(data.get("completion_tokens", 0)),
                    )
                console.print(table)
        except Exception as e:
            console.print(f"[red]Stats error: {e}[/red]")
        return True

    # /imagine — image generation (output file path since TUI can't display images)
    if cmd_name == "imagine":
        if not cmd_arg:
            console.print("[yellow]Usage: /imagine <description>[/yellow]")
            return True
        tool = tool_registry.get("image_gen")
        if not tool:
            console.print("[red]Image generation tool not registered.[/red]")
            return True
        with console.status("[bold green]Generating image..."):
            try:
                result = await tool.function(cmd_arg)
                result_path = Path(result)
                if result_path.exists():
                    console.print(f"[green]Image saved:[/green] {result}")
                else:
                    console.print(result)
            except Exception as e:
                console.print(f"[bold red]Image error:[/bold red] {e}")
        return True

    # Tool commands (e.g., /web, /scrape, /agent, /cheat, /tts)
    tool_map = {
        "web": "web_search",
        "websearch": "web_search",
        "search": "web_search",
        "scrape": "web_scrape",
        "agent": "shell_agent",
        "cheat": "cheat",
        "tts": "tts",
    }

    tool_name = tool_map.get(cmd_name)
    if tool_name:
        tool = tool_registry.get(tool_name)
        if tool:
            if not cmd_arg:
                console.print(f"[yellow]Usage: /{cmd_name} <argument>[/yellow]")
                console.print(f"[dim]{tool.description}[/dim]")
                return True

            if tool_name == "shell_agent":
                console.print("[yellow]Warning: shell commands run without sandbox in TUI mode[/yellow]")

            with console.status(f"[bold green]Running {tool_name}..."):
                try:
                    result = await tool.function(cmd_arg)
                    console.print(Panel(result, title=f"Tool: {tool_name}", border_style="green"))
                except Exception as e:
                    console.print(f"[bold red]Tool error:[/bold red] {e}")
            return True

    # Unknown command — don't handle, let it fall through to chat
    console.print(f"[dim]Unknown command: /{cmd_name}[/dim]")
    return True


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
        "[bold]Chat[/bold]\n"
        "  /quit       — Exit\n"
        "  /clear      — Clear chat history\n"
        "  /history    — Show conversation history\n"
        "\n[bold]Tools[/bold]\n"
        "  /web        — Web search\n"
        "  /scrape     — Scrape a URL\n"
        "  /agent      — Run a shell command\n"
        "  /cheat      — Cheat sheet lookup\n"
        "  /tts        — Text-to-speech\n"
        "  /imagine    — Generate an image\n"
        "  /tools      — List all available tools\n"
        "\n[bold]Agentic[/bold]\n"
        "  /agentic    — Multi-step orchestrated mode\n"
        "  /plan       — Alias for /agentic\n"
        "\n[bold]Memory[/bold]\n"
        "  /memory     — View stored memories\n"
        "  /preferences — View learned preferences\n"
        "  /stats      — Usage statistics\n"
        "\n[bold]System[/bold]\n"
        "  /status     — Show provider status\n"
        "  /help       — This message",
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
