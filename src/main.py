"""Entry point for the Telegram AI Bot."""

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from src.bot.access_control import AccessControlManager, AllowlistMiddleware
from src.bot.handlers import commands_router, messages_router
from src.config import settings
from src.memory.database import DatabaseManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


async def main() -> None:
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

    # Initialize bot with default properties
    bot = Bot(
        token=settings.telegram_token,
        default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
    )

    # Initialize dispatcher
    dp = Dispatcher()

    # Register access control middleware (checks allowlist)
    dp.message.middleware(AllowlistMiddleware(access_manager))

    # Register routers
    dp.include_router(commands_router)
    dp.include_router(messages_router)

    # Create workspace directories
    for path in [
        settings.inbox_path,
        settings.workspace_path,
        settings.output_path,
        settings.archive_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {path}")

    logger.info("Bot initialized. Starting polling...")

    try:
        await dp.start_polling(bot, allowed_updates=["message"])
    finally:
        await bot.session.close()
        await db.close()
        logger.info("Bot stopped.")


if __name__ == "__main__":
    asyncio.run(main())
