#!/usr/bin/env python3
"""Launch the TUI interface for testing.

Usage:
    python scripts/tui.py
    # or
    python -m src.tui
    # or
    python src/main.py --tui
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tui.app import run_tui

if __name__ == "__main__":
    asyncio.run(run_tui())
