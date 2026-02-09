"""Pydantic settings for the Telegram AI Bot."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram
    telegram_token: str = Field(description="Telegram Bot API token")

    # Access Control (allowlist model)
    admin_ids: list[int] = Field(
        default=[],
        description="Telegram user IDs with admin access (can manage allowlist)",
    )

    # Default provider — set to skip auto-routing and use one provider for everything
    # Options: "auto", "ollama", "openrouter", "gemini", "claude"
    #   auto       = difficulty-based routing (Ollama → Gemini → OpenRouter → Claude)
    #   ollama     = local Ollama (e.g. llama3.2)
    #   openrouter = OpenRouter API (e.g. openrouter/pony-alpha, deepseek/deepseek-chat)
    #   gemini     = Google Gemini API
    #   claude     = Anthropic Claude API
    default_provider: str = Field(default="auto", description="Provider to use for all queries (auto = difficulty-based routing)")

    # LLM Endpoints
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2")
    ollama_use_json_mode: bool = Field(default=True, description="Enable JSON mode for Ollama ReAct calls")
    ollama_num_ctx: int = Field(default=8192, description="Context window size for Ollama models")
    ollama_react_temperature: float = Field(
        default=0.2, description="Lower temperature for Ollama tool-calling in ReAct"
    )
    ollama_use_structured_output: bool = Field(
        default=True, description="Use JSON schema enforcement instead of bare format=json"
    )
    ollama_max_tokens: int = Field(
        default=1024, description="Max generation tokens for Ollama ReAct calls (lower = more context room)"
    )
    ollama_keep_alive: str = Field(
        default="30m", description="How long Ollama keeps the model loaded (e.g. 5m, 30m, -1 for forever)"
    )
    ollama_tool_top_k: int = Field(
        default=2, description="Number of tools to select for Ollama context (semantic search)"
    )
    claude_api_key: str = Field(default="")
    claude_model: str = Field(default="claude-sonnet-4-20250514")
    openrouter_api_key: str = Field(default="")
    openrouter_models: list[str] = Field(
        default=["deepseek/deepseek-chat", "google/gemini-2.5-pro", "perplexity/sonar-pro"]
    )

    # Gemini
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Routing thresholds
    simple_threshold: float = Field(default=3.0, description="Score below this uses Ollama")
    complex_threshold: float = Field(default=4.0, description="Score at or above uses Claude")

    # Memory limits
    max_context_messages: int = Field(default=20)
    summarize_after_messages: int = Field(default=15)
    max_context_chars: int = Field(default=32000)

    # Workspace paths
    workspace_base: Path = Field(default=Path.home() / "telegram-ai-workspace")
    max_file_size_mb: int = Field(default=10)

    # Timeouts
    llm_timeout_seconds: float = Field(default=120.0)
    health_check_timeout_seconds: float = Field(default=5.0)

    # ReAct agent
    react_enabled: bool = Field(default=True)
    react_max_iterations: int = Field(default=5)
    react_timeout_seconds: float = Field(default=90.0)
    react_skip_score: float = Field(
        default=0.0,
        description="Queries scoring below this bypass ReAct and go straight to chat (0 = always use ReAct)",
    )

    # Scheduler
    scheduler_enabled: bool = Field(default=True)
    scheduler_check_interval_seconds: float = Field(default=60.0)

    # Long-term memory
    memory_max_facts_per_user: int = Field(default=200)
    memory_retrieval_top_k: int = Field(default=5)
    memory_similarity_threshold: float = Field(default=0.4)

    # Planning
    planning_enabled: bool = Field(default=True)
    planning_max_steps: int = Field(default=10)

    # Agentic orchestrator
    agentic_enabled: bool = Field(default=True)
    agentic_timeout_seconds: float = Field(default=300.0)
    agentic_max_steps: int = Field(default=8)

    # Monitoring
    monitor_enabled: bool = Field(default=True)
    monitor_check_interval_seconds: float = Field(default=300.0)

    # Image generation
    image_gen_enabled: bool = Field(default=True)
    image_gen_model: str = Field(default="gemini-2.5-flash-image")

    # Project workspace (set project_enabled=false to disable the /project tool)
    project_enabled: bool = Field(default=False, description="Enable the /project tool (sandboxed code execution)")
    project_exec_timeout_seconds: float = Field(default=15.0)
    project_max_file_size_bytes: int = Field(default=512 * 1024)
    project_max_files_per_project: int = Field(default=50)
    project_max_projects_per_user: int = Field(default=10)
    bwrap_enabled: bool = Field(default=True)

    @property
    def inbox_path(self) -> Path:
        return self.workspace_base / "inbox"

    @property
    def workspace_path(self) -> Path:
        return self.workspace_base / "workspace"

    @property
    def output_path(self) -> Path:
        return self.workspace_base / "output"

    @property
    def archive_path(self) -> Path:
        return self.workspace_base / "archive"

    @property
    def projects_path(self) -> Path:
        return self.workspace_base / "projects"

    @property
    def database_path(self) -> Path:
        return self.workspace_base / "bot.db"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


settings = Settings()
