# Telegram AI Bot

Multi-tier LLM routing bot with autonomous tool chaining, persistent memory, sandboxed code execution, and self-improving prompts.

## Features

- **Smart Routing**: Automatically routes queries to the best model based on difficulty
  - Simple queries → Ollama (local, fast, free) — optimized for Llama 3.2 3B
  - Medium queries → Gemini (primary cloud)
  - Complex queries → Claude (high quality)
  - Fallback → OpenRouter (backup)
- **ReAct Agent**: Autonomous multi-step tool chaining with workflow templates
- **TUI Mode**: Interactive terminal interface for testing without Telegram
- **10 Tools**: Web search, web scrape, shell agent, cheat sheets, TTS/STT, code execution, file processing, image generation, project workspaces
- **Project Workspaces**: Persistent project directories with bubblewrap-sandboxed code execution
- **Workflow Templates**: Pre-defined tool-chaining hints for common tasks (research, summarize, build & run)
- **Long-term Memory**: Embedding-based fact retrieval across conversations
- **Self-improving Prompts**: Learns from corrections and user preferences
- **Scheduling & Monitoring**: Background reminders, RSS/URL/journal monitoring
- **Multi-step Planning**: LLM-generated plans with persistent step tracking
- **Access Control**: Allowlist-only model with admin management

## Quick Start

### 1. Clone and Setup Environment

```bash
cd telegram-ai-bot
uv venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
uv pip install -e ".[dev]"
```

### 3. Configure Environment

```bash
cp .env.example .env
nano .env
```

**Required settings in `.env`:**

```bash
TELEGRAM_TOKEN=your_bot_token_here
ADMIN_IDS=[123456789]
```

**Optional settings:**

```bash
CLAUDE_API_KEY=your_claude_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
GEMINI_API_KEY=your_gemini_api_key
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
OLLAMA_NUM_CTX=8192
OLLAMA_USE_JSON_MODE=false
OLLAMA_USE_STRUCTURED_OUTPUT=true
```

### 4. Run the Bot

**Telegram mode** (default):
```bash
source .venv/bin/activate
python -m src.main
```

**TUI mode** (interactive terminal testing):
```bash
uv pip install -e ".[tui]"
python -m src.main --tui
```

### 5. Optional: Install Bubblewrap for Sandboxed Execution

```bash
# Arch Linux
sudo pacman -S bubblewrap

# Ubuntu/Debian
sudo apt install bubblewrap
```

The bot falls back to Python-level validation if bwrap is not installed.

## Running Tests

```bash
uv run python -m pytest tests/ -v
```

## Bot Commands

### User Commands
| Command | Description |
|---------|-------------|
| `/start` | Start the bot |
| `/help` | Show help message |
| `/clear` | Clear conversation history |
| `/stats` | View usage statistics |
| `/tools` | List all available tools |

### Tool Commands
| Command | Description |
|---------|-------------|
| `/web <query>` | Search the web |
| `/scrape <url>` | Scrape a webpage |
| `/agent <command>` | Run a shell command |
| `/cheat <command>` | Cheat sheet from cheat.sh |
| `/tts <text>` | Text to speech |
| `/exec <code>` | Execute Python/JS code |
| `/imagine <prompt>` | Generate an image |
| `/project <cmd>` | Manage project workspaces |

### Project Sub-commands
| Sub-command | Description |
|-------------|-------------|
| `create <name> [desc]` | Create and activate a project |
| `delete <name>` | Delete a project and its files |
| `list` | List all projects |
| `switch <name>` | Set active project |
| `files` | List files in active project |
| `write <file>\n<code>` | Write a file |
| `read <file>` | Read a file |
| `run <file>` | Execute via bwrap sandbox |
| `exec <code>` | Execute inline code |

### Scheduling & Monitoring
| Command | Description |
|---------|-------------|
| `/remind <time> <desc>` | Set a reminder |
| `/tasks` | List active tasks |
| `/cancel <id>` | Cancel a task |
| `/monitor <type> <target>` | Monitor URL/RSS/journal |
| `/monitors` | List active monitors |
| `/unmonitor <id>` | Remove a monitor |

### Memory & Planning
| Command | Description |
|---------|-------------|
| `/memory` | View stored facts |
| `/memory delete <id>` | Delete a fact |
| `/preferences` | View learned preferences |
| `/plan <goal>` | Create a multi-step plan |

### Admin Commands
| Command | Description |
|---------|-------------|
| `/allow <user_id> [reason]` | Add user to allowlist |
| `/revoke <user_id>` | Remove user from allowlist |
| `/users` | List allowed users |
| `/admins` | List admins |

## Architecture

```
telegram-ai-bot/
├── src/
│   ├── main.py                    # Entry point (--tui for TUI mode)
│   ├── config.py                  # Pydantic settings
│   ├── agent/
│   │   ├── react.py               # ReAct agent loop
│   │   ├── parser.py              # [TOOL:] / [ANSWER] / JSON parser
│   │   ├── prompts.py             # System prompt construction
│   │   ├── schemas.py             # Pydantic schemas for structured output
│   │   ├── workflows.py           # Workflow templates + matcher
│   │   ├── planner.py             # Multi-step plan manager
│   │   └── plan_models.py         # Plan/PlanStep dataclasses
│   ├── tui/
│   │   ├── app.py                 # Rich-based TUI for testing
│   │   └── __main__.py            # python -m src.tui
│   ├── bot/
│   │   ├── access_control.py      # Allowlist middleware
│   │   └── handlers/              # Telegram command + message handlers
│   ├── llm/
│   │   ├── ollama.py              # Local LLM provider
│   │   ├── claude.py              # Claude API provider
│   │   ├── openrouter.py          # Fallback provider
│   │   ├── gemini.py              # Gemini API provider
│   │   └── router.py              # Difficulty-based routing
│   ├── scoring/
│   │   ├── difficulty.py          # Heuristic difficulty scorer
│   │   ├── text_analyzer.py       # Text complexity analysis
│   │   ├── code_analyzer.py       # AST-based code analysis
│   │   └── meta_router.py         # LLM-based routing (optional)
│   ├── memory/
│   │   ├── database.py            # SQLite manager + migrations
│   │   ├── conversation.py        # Conversation CRUD
│   │   ├── summarizer.py          # Conversation summarization
│   │   ├── knowledge.py           # Embedding-based fact store
│   │   ├── extractor.py           # Fact extraction from chats
│   │   ├── preferences.py         # User preference manager
│   │   ├── correction_tracker.py  # Self-correction learning
│   │   └── migrations/            # Auto-discovered SQL migrations
│   ├── sandbox/
│   │   ├── manager.py             # Workspace security
│   │   ├── file_handler.py        # Telegram file downloads
│   │   ├── bwrap.py               # Bubblewrap sandbox wrapper
│   │   └── project_manager.py     # Project CRUD + file ops
│   ├── tools/
│   │   ├── registry.py            # Tool registry + semantic selection
│   │   ├── web_search.py          # Web search via DuckDuckGo
│   │   ├── web_scrape.py          # Web scraping + readability
│   │   ├── shell_agent.py         # Sanitized shell execution
│   │   ├── cheat.py               # cheat.sh integration
│   │   ├── tts.py                 # Text-to-speech (Gemini)
│   │   ├── stt.py                 # Speech-to-text (Gemini)
│   │   ├── code_exec.py           # Stateless code execution
│   │   ├── file_processor.py      # File analysis + OCR
│   │   ├── image_gen.py           # Image generation (Gemini)
│   │   └── project.py             # Project workspace tool
│   ├── scheduler/
│   │   └── engine.py              # Background task scheduler
│   └── monitor/
│       └── engine.py              # URL/RSS/journal monitoring
│   ├── dashboard/
│   │   ├── app.py                 # Web dashboard server
│   │   └── logger.py              # Dashboard log handler
├── tests/                         # 445 tests
├── .env.example
└── pyproject.toml
```

## How It Works

### Routing
1. **Heuristic Scoring** (<10ms): Analyzes keywords, code complexity, context size
2. **Difficulty Classification**: Score < 3.0 → Ollama, Score ≥ 4.0 → Claude
3. **Fallback Chain**: Primary fails → next provider

### ReAct Agent
The agent autonomously chains tools using `[TOOL: name] argument` / `[ANSWER]` tags (text mode) or structured JSON output (Ollama JSON mode). Workflow templates detect common patterns and inject step-by-step hints into the system prompt.

When Ollama is the target provider with JSON mode enabled, the agent uses a compact prompt and Ollama's constrained grammar (JSON schema enforcement) for reliable structured output from small models like Llama 3.2 3B.

| Workflow | Trigger | Tool Chain |
|----------|---------|------------|
| Research & Summarize | "summarize this URL" | web_scrape → answer |
| Web Research | "research X", "find out about X" | web_search → web_scrape → answer |
| Build & Run | "create a project and run it" | project create → write → run |
| Shell Task | "check disk space" | shell_agent → answer |

### Project Workspaces
Users create named projects with persistent files. Code execution happens inside bubblewrap namespaces (`--unshare-all`) with network isolation, read-only system mounts, and a clean environment — no API keys leak.

## Requirements

- Python 3.12+
- [uv](https://github.com/astral-sh/uv)
- Ollama running locally (for local inference + embeddings)
- Telegram Bot Token (from @BotFather)
- Optional: `bubblewrap` for sandboxed code execution
- Optional: Gemini API key for TTS/STT/image gen

## License

MIT
