# Telegram AI Bot

Multi-tier LLM routing bot with intelligent difficulty scoring, SQLite memory, and sandboxed file handling.

## Features

- **Smart Routing**: Automatically routes queries to the best model based on difficulty
  - Simple queries → Ollama (local, fast, free)
  - Complex queries → Claude (high quality)
  - Fallback → OpenRouter (backup)
- **Difficulty Scoring**: AST-based code analysis, keyword detection, context awareness
- **Persistent Memory**: SQLite with conversation history and summarization
- **Access Control**: Allowlist-only model with admin management
- **Secure File Handling**: Sandboxed workspaces per user

## Quick Start

### 1. Clone and Setup Environment

```bash
cd telegram-ai-bot

# Create virtual environment with uv
uv venv

# Activate it
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
# Install project with all dependencies
uv pip install -e ".[dev]"
```

### 3. Configure Environment

```bash
# Copy example config
cp .env.example .env

# Edit with your values
nano .env  # or vim, code, etc.
```

**Required settings in `.env`:**

```bash
# Get from @BotFather on Telegram
TELEGRAM_TOKEN=your_bot_token_here

# Your Telegram user ID (get from @userinfobot on Telegram)
ADMIN_IDS=[123456789]
```

**Optional settings:**

```bash
# For complex queries (recommended)
CLAUDE_API_KEY=your_claude_api_key

# Fallback provider
OPENROUTER_API_KEY=your_openrouter_api_key

# Local LLM (default: localhost:11434)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### 4. Run the Bot

```bash
# Make sure venv is activated
source .venv/bin/activate

# Run
python -m src.main
```

You should see:
```
Starting Telegram AI Bot...
Database initialized: ~/telegram-ai-workspace/bot.db
Admins configured: [123456789]
Bot initialized. Starting polling...
```

### 5. Test the Bot

Message your bot on Telegram:
- `/start` - Get started
- `/help` - See all commands
- Send any message to chat with AI

## Running Tests

```bash
# Activate venv
source .venv/bin/activate

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_scoring/test_difficulty.py -v
```

## Bot Commands

### User Commands
| Command | Description |
|---------|-------------|
| `/start` | Start the bot |
| `/help` | Show help message |
| `/clear` | Clear conversation history |
| `/stats` | View usage statistics |

### Admin Commands
| Command | Description |
|---------|-------------|
| `/allow <user_id> [reason]` | Add user to allowlist |
| `/revoke <user_id>` | Remove user from allowlist |
| `/users` | List all allowed users |
| `/admins` | List all admins |

## Project Structure

```
telegram-ai-bot/
├── src/
│   ├── main.py                 # Entry point
│   ├── config.py               # Pydantic settings
│   ├── bot/
│   │   ├── access_control.py   # Allowlist middleware
│   │   └── handlers/           # Telegram handlers
│   ├── llm/
│   │   ├── ollama.py           # Local LLM
│   │   ├── claude.py           # Claude API
│   │   ├── openrouter.py       # Fallback
│   │   └── router.py           # Intelligent routing
│   ├── scoring/
│   │   ├── difficulty.py       # Main scorer
│   │   ├── text_analyzer.py    # Text complexity
│   │   ├── code_analyzer.py    # AST analysis
│   │   └── meta_router.py      # LLM-based routing
│   ├── memory/
│   │   ├── database.py         # SQLite manager
│   │   ├── conversation.py     # Context CRUD
│   │   └── summarizer.py       # Ollama summarization
│   └── sandbox/
│       ├── manager.py          # Workspace security
│       └── file_handler.py     # File downloads
├── tests/                      # Test suite (109 tests)
├── .env.example                # Example config
└── pyproject.toml              # Dependencies
```

## How Routing Works

1. **Heuristic Scoring** (<10ms): Analyzes keywords, code complexity, context size
2. **Difficulty Classification**:
   - Score < 3.0 → Simple → Ollama
   - Score ≥ 4.0 → Complex → Claude
3. **Fallback Chain**: If primary fails → try next provider
4. **Meta-routing** (optional): Uses Ollama to classify ambiguous queries

## Requirements

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Ollama running locally (for local inference)
- Telegram Bot Token (from @BotFather)

## Optional: Setup Ollama

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3.2

# Verify it's running
curl http://localhost:11434/api/tags
```

## License

MIT
