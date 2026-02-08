"""Command handlers for the Telegram bot."""

from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

from src.bot.access_control import AccessControlManager
from src.memory.conversation import ConversationManager
from src.agent.orchestrator import Orchestrator
from src.memory.knowledge import KnowledgeBase
from src.memory.preferences import PreferenceManager
from src.monitor.engine import MonitorEngine
from src.scheduler.engine import TaskScheduler

router = Router(name="commands")


@router.message(Command("start"))
async def cmd_start(message: Message, is_admin: bool = False) -> None:
    """Handle /start command."""
    admin_note = "\n\nYou have admin access." if is_admin else ""
    await message.answer(
        "Hello! I'm an AI assistant with multi-tier LLM routing.\n\n"
        "I automatically route your messages to the best model:\n"
        "- Simple questions -> Fast local LLM\n"
        "- Complex tasks -> Claude\n\n"
        "Commands:\n"
        "/help - Show this message\n"
        "/clear - Clear conversation history\n"
        "/stats - Show usage statistics\n"
        "/tools - List all available tools\n\n"
        "Tools:\n"
        "/web <query> - Web search\n"
        "/scrape <url> - Scrape a webpage\n"
        "/agent <cmd> - Run a shell command\n"
        "/cheat <cmd> - Cheat sheet lookup\n"
        "/tts <text> - Text to speech\n"
        "/project <cmd> - Manage project workspaces"
        f"{admin_note}"
    )


@router.message(Command("help"))
async def cmd_help(message: Message, is_admin: bool = False) -> None:
    """Handle /help command."""
    base_help = (
        "Available commands:\n\n"
        "/start - Start the bot\n"
        "/help - Show this help message\n"
        "/clear - Clear your conversation history\n"
        "/stats - View your usage statistics\n"
        "/tools - List all available tools\n\n"
        "*Tools:*\n"
        "/web <query> - Search the web\n"
        "/scrape <url> - Scrape a webpage\n"
        "/agent <command> - Run a shell command\n"
        "/cheat <command> - Cheat sheet from cheat.sh\n"
        "/tts <text> - Text to speech\n"
        "/project <cmd> - Manage project workspaces\n\n"
        "Just send me any message and I'll respond using the most appropriate AI model!"
    )

    if is_admin:
        admin_help = (
            "\n\n*Admin Commands:*\n"
            "/allow <user\\_id> [reason] - Add user to allowlist\n"
            "/revoke <user\\_id> - Remove user from allowlist\n"
            "/users - List all allowed users\n"
            "/admins - List all admins"
        )
        await message.answer(base_help + admin_help, parse_mode="Markdown")
    else:
        await message.answer(base_help)


@router.message(Command("clear"))
async def cmd_clear(
    message: Message,
    conv_manager: ConversationManager | None = None,
) -> None:
    """Handle /clear command - clears conversation history."""
    tg_user = message.from_user
    if not tg_user:
        return

    if conv_manager:
        user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
        await conv_manager.clear_conversation(user.id)

    await message.answer("Conversation history cleared. Starting fresh.")


@router.message(Command("stats"))
async def cmd_stats(
    message: Message,
    conv_manager: ConversationManager | None = None,
) -> None:
    """Handle /stats command - shows usage statistics."""
    tg_user = message.from_user
    if not tg_user:
        return

    if not conv_manager:
        await message.answer("Statistics not available.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    stats = await conv_manager.get_usage_stats(user.id)

    if not stats:
        await message.answer("No usage recorded yet. Send me a message to get started!")
        return

    lines = ["*Usage Statistics:*\n"]
    total_requests = 0
    total_tokens = 0

    for provider, data in stats.items():
        requests = data["requests"]
        tokens = data["prompt_tokens"] + data["completion_tokens"]
        total_requests += requests
        total_tokens += tokens
        lines.append(f"*{provider}*: {requests} requests, {tokens} tokens")

    lines.append(f"\n*Total*: {total_requests} requests, {total_tokens} tokens")

    await message.answer("\n".join(lines), parse_mode="Markdown")


# Scheduler commands


@router.message(Command("remind"))
async def cmd_remind(
    message: Message,
    conv_manager: ConversationManager | None = None,
    scheduler: TaskScheduler | None = None,
) -> None:
    """Handle /remind <time> <description> — set a reminder."""
    tg_user = message.from_user
    if not tg_user:
        return

    if not scheduler:
        await message.answer("Scheduler not available.")
        return

    # Parse: /remind <time_expr> <description>
    # e.g. /remind in 30 minutes Buy groceries
    #      /remind daily Check email
    text = message.text or ""
    parts = text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await message.answer(
            "Usage: /remind <time> <description>\n\n"
            "Examples:\n"
            "  /remind in 30 minutes Buy groceries\n"
            "  /remind tomorrow at 3pm Team meeting\n"
            "  /remind daily Check email\n"
            "  /remind 2h Review PR"
        )
        return

    reminder_text = parts[1].strip()

    # Try to split time expression from description
    # Strategy: try progressively longer prefixes as time expressions
    time_expr = None
    description = None
    words = reminder_text.split()

    for i in range(min(len(words), 6), 0, -1):
        candidate_time = " ".join(words[:i])
        candidate_desc = " ".join(words[i:])
        try:
            from src.scheduler.parser import parse_time_expression
            parse_time_expression(candidate_time)
            time_expr = candidate_time
            description = candidate_desc or candidate_time
            break
        except ValueError:
            continue

    if not time_expr:
        await message.answer("Could not parse the time. Try: 'in 5 minutes', 'tomorrow at 3pm', 'daily', '1h'")
        return

    if not conv_manager:
        await message.answer("Cannot create reminder: user system unavailable.")
        return

    user = await conv_manager.get_or_create_user(
        telegram_id=tg_user.id,
        username=tg_user.username,
        first_name=tg_user.first_name,
    )

    try:
        task = await scheduler.add_task(user.id, description, time_expr)
        time_str = task.next_run_at.strftime("%Y-%m-%d %H:%M")
        recurring = f" (repeats: {task.schedule_cron})" if task.schedule_cron else ""
        await message.answer(f"Reminder set for {time_str}{recurring}: {description}")
    except ValueError as e:
        await message.answer(f"Error: {e}")


@router.message(Command("tasks"))
async def cmd_tasks(
    message: Message,
    conv_manager: ConversationManager | None = None,
    scheduler: TaskScheduler | None = None,
) -> None:
    """Handle /tasks — list active scheduled tasks."""
    tg_user = message.from_user
    if not tg_user or not scheduler or not conv_manager:
        await message.answer("Scheduler not available.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    tasks = await scheduler.list_tasks(user.id)

    if not tasks:
        await message.answer("No active tasks or reminders.")
        return

    lines = ["*Active Tasks:*\n"]
    for task in tasks:
        lines.append(f"#{task.id} {task.format_status()}")

    await message.answer("\n".join(lines), parse_mode="Markdown")


@router.message(Command("cancel"))
async def cmd_cancel(
    message: Message,
    conv_manager: ConversationManager | None = None,
    scheduler: TaskScheduler | None = None,
) -> None:
    """Handle /cancel <task_id> — cancel a scheduled task."""
    tg_user = message.from_user
    if not tg_user or not scheduler or not conv_manager:
        await message.answer("Scheduler not available.")
        return

    args = message.text.split() if message.text else []
    if len(args) < 2:
        await message.answer("Usage: /cancel <task\\_id>", parse_mode="Markdown")
        return

    try:
        task_id = int(args[1])
    except ValueError:
        await message.answer("Invalid task ID.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    cancelled = await scheduler.cancel_task(task_id, user.id)

    if cancelled:
        await message.answer(f"Task #{task_id} cancelled.")
    else:
        await message.answer(f"Task #{task_id} not found or already inactive.")


# Memory commands


@router.message(Command("memory"))
async def cmd_memory(
    message: Message,
    conv_manager: ConversationManager | None = None,
    knowledge_base: KnowledgeBase | None = None,
) -> None:
    """Handle /memory [delete <id>] — list or manage stored facts."""
    tg_user = message.from_user
    if not tg_user or not knowledge_base or not conv_manager:
        await message.answer("Memory system not available.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    args = (message.text or "").split()

    # /memory delete <id>
    if len(args) >= 3 and args[1] == "delete":
        try:
            fact_id = int(args[2])
        except ValueError:
            await message.answer("Invalid fact ID.")
            return

        deleted = await knowledge_base.delete_fact(fact_id, user.id)
        if deleted:
            await message.answer(f"Fact #{fact_id} deleted.")
        else:
            await message.answer(f"Fact #{fact_id} not found.")
        return

    # /memory — list facts
    facts = await knowledge_base.list_facts(user.id)
    if not facts:
        await message.answer("No stored memories yet. I'll learn about you as we chat!")
        return

    lines = [f"*Stored Memories ({len(facts)}):*\n"]
    for f in facts[:20]:
        conf = f"({f['confidence']:.0%})"
        lines.append(f"#{f['id']} {conf} {f['fact']}")

    if len(facts) > 20:
        lines.append(f"\n... and {len(facts) - 20} more")

    lines.append("\nUse /memory delete <id> to remove a fact.")
    await message.answer("\n".join(lines), parse_mode="Markdown")


# Agentic / Plan commands


@router.message(Command("agentic"))
async def cmd_agentic(
    message: Message,
    conv_manager: ConversationManager | None = None,
    orchestrator: Orchestrator | None = None,
) -> None:
    """Handle /agentic <goal> — run multi-step agentic orchestration."""
    tg_user = message.from_user
    if not tg_user or not orchestrator or not conv_manager:
        await message.answer("Agentic mode not available.")
        return

    args = (message.text or "").split(maxsplit=1)
    if len(args) < 2 or not args[1].strip():
        await message.answer(
            "Usage: /agentic <goal>\n\n"
            "Example: /agentic Research top 3 Python web frameworks and compare them"
        )
        return

    goal = args[1].strip()
    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)

    from src.bot.handlers.messages import continuous_typing

    status_msg = await message.answer(f"Starting agentic mode...\nGoal: {goal}")

    async def progress_callback(update: str) -> None:
        try:
            await status_msg.edit_text(f"Goal: {goal}\n\n{update}")
        except Exception:
            pass  # Telegram edit throttling

    async with continuous_typing(message.chat.id, message.bot):
        try:
            result = await orchestrator.run(
                goal=goal,
                user_id=user.id,
                progress_callback=progress_callback,
            )
        except Exception as e:
            await message.answer(f"Agentic mode error: {e}")
            return

    summary = (
        f"Completed {result.steps_completed}/{result.steps_total} steps "
        f"({result.total_tool_calls} tool calls, {result.elapsed_seconds:.1f}s)"
    )
    from src.bot.handlers.tool_commands import _send_chunked
    await _send_chunked(message, f"{result.answer}\n\n_{summary}_")


@router.message(Command("plan"))
async def cmd_plan(
    message: Message,
    conv_manager: ConversationManager | None = None,
    orchestrator: Orchestrator | None = None,
) -> None:
    """Handle /plan <goal> — create and execute a plan (alias for /agentic)."""
    tg_user = message.from_user
    if not tg_user or not orchestrator or not conv_manager:
        await message.answer("Planning not available.")
        return

    args = (message.text or "").split(maxsplit=1)

    if len(args) < 2 or not args[1].strip():
        await message.answer(
            "Usage: /plan <goal>\n\n"
            "Creates a multi-step plan and executes it.\n"
            "Same as /agentic <goal>."
        )
        return

    # Delegate to /agentic handler
    await cmd_agentic(message, conv_manager, orchestrator)


# Preference commands


@router.message(Command("preferences"))
async def cmd_preferences(
    message: Message,
    conv_manager: ConversationManager | None = None,
    preference_manager: PreferenceManager | None = None,
) -> None:
    """Handle /preferences — view or clear learned preferences."""
    tg_user = message.from_user
    if not tg_user or not preference_manager or not conv_manager:
        await message.answer("Preferences not available.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    args = (message.text or "").split()

    # /preferences delete <key>
    if len(args) >= 3 and args[1] == "delete":
        key = args[2]
        deleted = await preference_manager.delete_preference(user.id, key)
        if deleted:
            await message.answer(f"Preference '{key}' deleted.")
        else:
            await message.answer(f"Preference '{key}' not found.")
        return

    # /preferences — list
    prefs = await preference_manager.get_preferences(user.id)
    if not prefs:
        await message.answer("No learned preferences yet. I'll learn from your corrections!")
        return

    lines = [f"*Learned Preferences ({len(prefs)}):*\n"]
    for p in prefs:
        conf = f"({p['confidence']:.0%})"
        lines.append(f"{conf} {p['key']}: {p['value']}")

    lines.append("\nUse /preferences delete <key> to remove one.")
    await message.answer("\n".join(lines), parse_mode="Markdown")


# Monitor commands


@router.message(Command("monitor"))
async def cmd_monitor(
    message: Message,
    conv_manager: ConversationManager | None = None,
    monitor_engine: MonitorEngine | None = None,
) -> None:
    """Handle /monitor <type> <target> [interval] — set up a monitor."""
    tg_user = message.from_user
    if not tg_user or not monitor_engine or not conv_manager:
        await message.answer("Monitoring not available.")
        return

    args = (message.text or "").split()
    if len(args) < 3:
        await message.answer(
            "Usage: /monitor <type> <target> [interval\\_minutes]\n\n"
            "Types:\n"
            "  url <url> — Monitor a URL for changes\n"
            "  rss <feed\\_url> — Monitor RSS feed for new items\n"
            "  journal <unit> — Monitor systemd journal for errors\n\n"
            "Example: /monitor url https://example.com 30",
            parse_mode="Markdown",
        )
        return

    monitor_type = args[1].lower()
    target = args[2]
    interval = int(args[3]) if len(args) > 3 and args[3].isdigit() else 60

    if monitor_type not in ("url", "rss", "journal"):
        await message.answer("Invalid type. Use: url, rss, or journal")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)

    config = {}
    if monitor_type == "url":
        config = {"url": target}
    elif monitor_type == "rss":
        config = {"feed_url": target, "keywords": []}
    elif monitor_type == "journal":
        config = {"unit": target, "pattern": "error"}

    monitor = await monitor_engine.add_monitor(user.id, monitor_type, config, interval)
    await message.answer(f"Monitor #{monitor.id} created: {monitor.format_status()}")


@router.message(Command("monitors"))
async def cmd_monitors(
    message: Message,
    conv_manager: ConversationManager | None = None,
    monitor_engine: MonitorEngine | None = None,
) -> None:
    """Handle /monitors — list active monitors."""
    tg_user = message.from_user
    if not tg_user or not monitor_engine or not conv_manager:
        await message.answer("Monitoring not available.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    monitors = await monitor_engine.list_monitors(user.id)

    if not monitors:
        await message.answer("No active monitors.")
        return

    lines = ["*Active Monitors:*\n"]
    for m in monitors:
        lines.append(f"#{m.id} {m.format_status()}")

    await message.answer("\n".join(lines), parse_mode="Markdown")


@router.message(Command("unmonitor"))
async def cmd_unmonitor(
    message: Message,
    conv_manager: ConversationManager | None = None,
    monitor_engine: MonitorEngine | None = None,
) -> None:
    """Handle /unmonitor <id> — remove a monitor."""
    tg_user = message.from_user
    if not tg_user or not monitor_engine or not conv_manager:
        await message.answer("Monitoring not available.")
        return

    args = (message.text or "").split()
    if len(args) < 2:
        await message.answer("Usage: /unmonitor <monitor\\_id>", parse_mode="Markdown")
        return

    try:
        monitor_id = int(args[1])
    except ValueError:
        await message.answer("Invalid monitor ID.")
        return

    user = await conv_manager.get_or_create_user(telegram_id=tg_user.id)
    removed = await monitor_engine.remove_monitor(monitor_id, user.id)

    if removed:
        await message.answer(f"Monitor #{monitor_id} removed.")
    else:
        await message.answer(f"Monitor #{monitor_id} not found.")


# Admin commands


@router.message(Command("allow"))
async def cmd_allow(
    message: Message,
    is_admin: bool = False,
    access_manager: AccessControlManager | None = None,
) -> None:
    """Handle /allow command - add user to allowlist (admin only)."""
    if not is_admin:
        await message.answer("This command is for admins only.")
        return

    if not access_manager:
        await message.answer("Access control not available.")
        return

    # Parse: /allow <user_id> [reason]
    args = message.text.split(maxsplit=2) if message.text else []

    if len(args) < 2:
        await message.answer(
            "Usage: /allow <user\\_id> [reason]\n"
            "Example: /allow 123456789 Friend from work",
            parse_mode="Markdown",
        )
        return

    try:
        target_id = int(args[1])
    except ValueError:
        await message.answer("Invalid user ID. Must be a number.")
        return

    reason = args[2] if len(args) > 2 else None
    admin_id = message.from_user.id if message.from_user else 0

    if access_manager.is_admin(target_id):
        await message.answer(f"User {target_id} is already an admin.")
        return

    added = await access_manager.add_allowed_user(target_id, admin_id, reason)

    if added:
        await message.answer(f"User {target_id} added to allowlist.")
    else:
        await message.answer(f"User {target_id} is already on the allowlist.")


@router.message(Command("revoke"))
async def cmd_revoke(
    message: Message,
    is_admin: bool = False,
    access_manager: AccessControlManager | None = None,
) -> None:
    """Handle /revoke command - remove user from allowlist (admin only)."""
    if not is_admin:
        await message.answer("This command is for admins only.")
        return

    if not access_manager:
        await message.answer("Access control not available.")
        return

    # Parse: /revoke <user_id>
    args = message.text.split() if message.text else []

    if len(args) < 2:
        await message.answer("Usage: /revoke <user\\_id>", parse_mode="Markdown")
        return

    try:
        target_id = int(args[1])
    except ValueError:
        await message.answer("Invalid user ID. Must be a number.")
        return

    if access_manager.is_admin(target_id):
        await message.answer("Cannot revoke admin access. Remove from config instead.")
        return

    removed = await access_manager.remove_allowed_user(target_id)

    if removed:
        await message.answer(f"User {target_id} removed from allowlist.")
    else:
        await message.answer(f"User {target_id} was not on the allowlist.")


@router.message(Command("users"))
async def cmd_users(
    message: Message,
    is_admin: bool = False,
    access_manager: AccessControlManager | None = None,
) -> None:
    """Handle /users command - list allowed users (admin only)."""
    if not is_admin:
        await message.answer("This command is for admins only.")
        return

    if not access_manager:
        await message.answer("Access control not available.")
        return

    users = await access_manager.list_allowed_users()

    if not users:
        await message.answer("No users on the allowlist (admins have access via config).")
        return

    lines = ["*Allowed Users:*\n"]
    for user in users:
        reason = f" - {user['reason']}" if user["reason"] else ""
        lines.append(f"• `{user['telegram_id']}`{reason}")

    await message.answer("\n".join(lines), parse_mode="Markdown")


@router.message(Command("admins"))
async def cmd_admins(
    message: Message,
    is_admin: bool = False,
    access_manager: AccessControlManager | None = None,
) -> None:
    """Handle /admins command - list admin IDs (admin only)."""
    if not is_admin:
        await message.answer("This command is for admins only.")
        return

    if not access_manager:
        await message.answer("Access control not available.")
        return

    admins = access_manager.list_admins()

    if not admins:
        await message.answer("No admins configured (check ADMIN\\_IDS in .env).", parse_mode="Markdown")
        return

    lines = ["*Admins (from config):*\n"]
    for admin_id in admins:
        lines.append(f"• `{admin_id}`")

    await message.answer("\n".join(lines), parse_mode="Markdown")
