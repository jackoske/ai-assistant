# LLM Routing Logic

This document explains how the system intelligently routes requests to different LLM providers based on difficulty and availability.

## Routing Decision Flow

```mermaid
flowchart TD
    Start["🎯 Route LLM Request"]
    DefaultCheck{"Default provider set?"}
    UseDefault["Use configured default"]
    CalcScore["📊 Calculate difficulty score"]
    ScoreCheck{"Score < 3.0 (simple)?"}
    OllamaHealth{"Ollama available?"}
    UseOllama["💻 Use Ollama (Local)"]
    GeminiCheck{"Gemini configured?"}
    UseGemini["☁️ Use Gemini (Primary)"]
    OpenRouterCheck{"OpenRouter configured?"}
    UseOpenRouter["☁️ Use OpenRouter (Secondary)"]
    ClaudeCheck{"Claude configured?"}
    UseClaude["☁️ Use Claude (Fallback)"]
    FallbackOllama{"Try Ollama anyway?"}
    Error["❌ No providers available"]
    Execute["🚀 Execute with provider"]
    Failed{"Request failed?"}
    Fallback["Try next in fallback chain"]
    Success["✅ Return response"]
    
    Start --> DefaultCheck
    DefaultCheck -->|Yes| UseDefault
    DefaultCheck -->|No - auto routing| CalcScore
    CalcScore --> ScoreCheck
    ScoreCheck -->|Yes| OllamaHealth
    OllamaHealth -->|Yes| UseOllama
    OllamaHealth -->|No| GeminiCheck
    ScoreCheck -->|No - complex| GeminiCheck
    GeminiCheck -->|Yes| UseGemini
    GeminiCheck -->|No| OpenRouterCheck
    OpenRouterCheck -->|Yes| UseOpenRouter
    OpenRouterCheck -->|No| ClaudeCheck
    ClaudeCheck -->|Yes| UseClaude
    ClaudeCheck -->|No| FallbackOllama
    FallbackOllama -->|Yes| UseOllama
    FallbackOllama -->|No| Error
    
    UseDefault --> Execute
    UseOllama --> Execute
    UseGemini --> Execute
    UseOpenRouter --> Execute
    UseClaude --> Execute
    
    Execute --> Failed
    Failed -->|Yes| Fallback
    Fallback --> Execute
    Failed -->|No| Success
    
    style UseOllama fill:#90EE90
    style UseGemini fill:#87CEEB
    style UseOpenRouter fill:#DDA0DD
    style UseClaude fill:#FFB6C1
```

## Provider Tiers

| Tier | Provider | When Used | Characteristics |
|------|----------|-----------|-----------------|
| **Local** | Ollama | Score < 3.0 | Fast, free, local (Llama 3.2 3B) |
| **Primary** | Gemini | Score ≥ 3.0 or Ollama unavailable | Default cloud, good balance |
| **Secondary** | OpenRouter | Gemini not configured | Backup cloud option |
| **Fallback** | Claude | High complexity or all others failed | Premium quality |

## Difficulty Scoring

Queries are scored based on:
- **Keywords**: Technical terms, code patterns
- **Code Complexity**: AST analysis if code present
- **Context Size**: Length of conversation history
- **Query Type**: Question vs. command vs. multi-step

**Thresholds** (configurable in `.env`):
- `< 3.0` = Simple → Ollama
- `≥ 3.0` = Medium → Gemini
- `≥ 4.0` = Complex → Claude (if configured)

## Fallback Chain

If a provider fails, the system automatically tries the next in the chain:

1. **Ollama fails** → Gemini → OpenRouter → Claude
2. **Gemini fails** → OpenRouter → Claude → Ollama
3. **OpenRouter fails** → Claude → Ollama
4. **Claude fails** → Ollama

This ensures maximum availability and reliability.
