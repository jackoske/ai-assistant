# Telegram AI Bot - Documentation

Comprehensive documentation for understanding how the Telegram AI bot works.

## 📚 Documentation Index

### Core Architecture
1. **[System Architecture](01-system-architecture.md)** - High-level component overview and integrations
2. **[Message Flow](02-message-flow.md)** - How messages are processed from input to response
3. **[LLM Routing](03-llm-routing.md)** - Intelligent provider selection and fallback logic

### Agent System
4. **[ReAct Cycle](04-react-cycle.md)** - ⭐ **How the agent decides when it's done** - Complete ReAct loop explanation
5. **[Tool Selection](05-tool-selection.md)** - Semantic tool selection using embeddings
6. **[Orchestrator](06-orchestrator.md)** - Multi-step planning for complex goals

## 🎯 Quick Links

**Want to understand how the bot works?**
- Start with [System Architecture](01-system-architecture.md)
- Then read [Message Flow](02-message-flow.md)

**Want to understand the ReAct cycle?**
- Read [ReAct Cycle](04-react-cycle.md) - explains when and how the agent decides it's done

**Want to understand LLM routing?**
- Read [LLM Routing](03-llm-routing.md) - difficulty scoring and provider selection

**Want to understand multi-step tasks?**
- Read [Orchestrator](06-orchestrator.md) - complex goal decomposition

## 🔑 Key Concepts

### ReAct Agent
The core autonomous agent that chains tools together:
- **Text mode**: Uses `[TOOL: name]` and `[ANSWER]` tags
- **JSON mode**: Uses structured JSON output for Ollama
- **Exits when**: Final answer detected, max iterations, or timeout

### LLM Routing
Smart provider selection based on difficulty:
- Score < 3.0 → Ollama (local, fast)
- Score ≥ 3.0 → Gemini/Claude (cloud, powerful)
- Automatic fallback chain if providers fail

### Tool Selection
Semantic matching for efficient tool use:
- Ollama: Top 5 relevant tools (embedding-based)
- Cloud: All 10 tools available

### Orchestrator
Multi-step planning for complex goals:
- Cloud model creates plan
- Each step runs as separate ReAct agent
- Parallel execution when possible
- Final synthesis combines results

## 📖 Additional Resources

- [Main README](../README.md) - Setup and usage guide
- [Architecture Diagram](../ARCHITECTURE.md) - Complete visual overview (all-in-one)
- Source code in `src/` directory
