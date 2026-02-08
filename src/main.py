"""Entry point for the Telegram AI Bot."""

import argparse
import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from src.bot.access_control import AccessControlManager, AllowlistMiddleware
from src.bot.handlers import commands_router, messages_router, tool_commands_router
from src.config import settings
from src.tools import register_all_tools, tool_registry
from src.llm.claude import ClaudeProvider
from src.llm.gemini import GeminiProvider
from src.llm.ollama import OllamaProvider
from src.llm.openrouter import OpenRouterProvider
from src.llm.router import LLMRouter
from src.agent.planner import PlanManager
from src.monitor.engine import MonitorEngine
from src.memory.conversation import ConversationManager
from src.memory.database import DatabaseManager
from src.memory.correction_tracker import CorrectionTracker
from src.memory.extractor import FactExtractor
from src.memory.knowledge import KnowledgeBase
from src.memory.preferences import PreferenceManager
from src.memory.summarizer import ConversationSummarizer
from src.scheduler.engine import TaskScheduler
from src.sandbox.bwrap import check_bwrap_available
from src.sandbox.project_manager import ProjectManager
from src.scoring.difficulty import DifficultyScorer
from src.tools.project import init_project_tool
from src.dashboard.app import DashboardApp
from src.dashboard.logger import DashboardHandler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Initialize dashboard handler and add to root logger
dashboard_handler = DashboardHandler()
dashboard_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(dashboard_handler)

# Suppress aiohttp access logs
logging.getLogger("aiohttp.access").setLevel(logging.WARNING)


async def main_telegram() -> None:
    """Initialize and start the bot."""
    logger.info("Starting Telegram AI Bot...")

    # Initialize database
    db = DatabaseManager()
    await db.connect()
    await db.run_migrations()
    logger.info(f"Database initialized: {settings.database_path}")

    # Initialize access control
    access_manager = AccessControlManager(db)

    if settings.admin_ids:
        logger.info(f"Admins configured: {settings.admin_ids}")
    else:
        logger.warning(
            "No admin IDs configured! Set ADMIN_IDS in .env to manage the bot. "
            "Bot will reject all users until an admin is configured."
        )

    # Initialize LLM providers
    ollama = OllamaProvider()
    gemini = GeminiProvider()
    claude = ClaudeProvider()
    openrouter = OpenRouterProvider()
    llm_router = LLMRouter(ollama=ollama, gemini=gemini, claude=claude, openrouter=openrouter)

    # Log provider availability
    ollama_ok = await ollama.health_check()
    logger.info(f"Ollama: {'available' if ollama_ok else 'unavailable'}")
    logger.info(f"Gemini: {'configured' if settings.gemini_api_key else 'not configured'} (model: {settings.gemini_model})")
    logger.info(f"Claude: {'configured' if settings.claude_api_key else 'not configured'}")
    logger.info(f"OpenRouter: {'configured' if settings.openrouter_api_key else 'not configured'}")

    # Initialize memory
    conv_manager = ConversationManager(db)
    summarizer = ConversationSummarizer(ollama=ollama, conversation_manager=conv_manager)

    # Initialize scorer
    scorer = DifficultyScorer()

    # Initialize project manager
    project_manager = ProjectManager(db)

    # Register tools and build embeddings for semantic selection
    register_all_tools()
    init_project_tool(project_manager)
    logger.info(f"Registered {len(tool_registry.list_tools())} tools")

    # Check bwrap availability
    if check_bwrap_available():
        logger.info("Bubblewrap (bwrap) sandbox: available")
    else:
        logger.warning("Bubblewrap (bwrap) not found — project code execution will run without sandbox")

    if ollama_ok:
        await tool_registry.build_embeddings(ollama.embed)
    else:
        logger.warning("Ollama unavailable — tool embeddings skipped, using all tools in prompts")

    # Initialize knowledge base, fact extractor, preferences, and correction tracker
    knowledge_base = KnowledgeBase(db)
    fact_extractor = FactExtractor(knowledge_base, ollama=ollama)
    preference_manager = PreferenceManager(db)
    correction_tracker = CorrectionTracker(db, preference_manager, ollama=ollama)

    # Initialize plan manager
    plan_manager = PlanManager(db, llm_router, tool_registry)

    # Initialize monitor engine
    monitor_engine = MonitorEngine(db)

    # Initialize scheduler
    scheduler = TaskScheduler(db)

    # Initialize bot
    bot = Bot(
        token=settings.telegram_token,
        default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
    )

    # Initialize dispatcher
    dp = Dispatcher()

    # Store shared objects in dispatcher for handlers to access
    dp["llm_router"] = llm_router
    dp["conv_manager"] = conv_manager
    dp["summarizer"] = summarizer
    dp["scorer"] = scorer
    dp["tool_registry"] = tool_registry
    dp["embed_fn"] = ollama.embed
    dp["scheduler"] = scheduler
    dp["knowledge_base"] = knowledge_base
    dp["fact_extractor"] = fact_extractor
    dp["plan_manager"] = plan_manager
    dp["monitor_engine"] = monitor_engine
    dp["preference_manager"] = preference_manager
    dp["correction_tracker"] = correction_tracker
    dp["project_manager"] = project_manager

    # Register access control middleware (checks allowlist)
    dp.message.middleware(AllowlistMiddleware(access_manager))

    # Register routers (order matters: commands before catch-all message handler)
    dp.include_router(commands_router)
    dp.include_router(tool_commands_router)
    dp.include_router(messages_router)

    # Create workspace directories
    for path in [
        settings.inbox_path,
        settings.workspace_path,
        settings.output_path,
        settings.archive_path,
        settings.projects_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    # Start background engines with bot reference
    scheduler.bot = bot
    await scheduler.start()
    monitor_engine.bot = bot
    await monitor_engine.start()

    # Start dashboard
    dashboard = DashboardApp(dashboard_handler)
    await dashboard.start()

    logger.info("Bot initialized. Starting polling...")

    try:
        await dp.start_polling(bot, allowed_updates=["message"])
    finally:
        await dashboard.stop()
        await monitor_engine.stop()
        await scheduler.stop()
        await llm_router.close()
        await bot.session.close()
        await db.close()
        logger.info("Bot stopped.")


def main() -> None:
    """Parse args and run in the selected mode."""
    parser = argparse.ArgumentParser(description="Telegram AI Bot")
    parser.add_argument(
        "--tui", action="store_true",
        help="Run in TUI mode (interactive terminal) instead of Telegram",
    )
    args = parser.parse_args()

    if args.tui:
        from src.tui.app import run_tui

        asyncio.run(run_tui())
    else:
        asyncio.run(main_telegram())


if __name__ == "__main__":
    main()
