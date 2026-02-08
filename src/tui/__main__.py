"""Entry point: python -m src.tui"""

import asyncio

from .app import run_tui

if __name__ == "__main__":
    asyncio.run(run_tui())
