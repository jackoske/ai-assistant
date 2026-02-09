# System Architecture Overview

This document shows the high-level architecture of the Telegram AI Bot and how all components integrate.

## Component Diagram

```mermaid
graph TB
    User["👤 User (Telegram)"]
    Bot["🤖 Telegram Bot (aiogram)"]
    Access["🔒 Access Control"]
    Handlers["📨 Message Handlers"]
    Orchestrator["🎯 Orchestrator"]
    ReactAgent["🔄 ReAct Agent"]
    Router["🧭 LLM Router"]
    
    subgraph "LLM Providers"
        Ollama["💻 Ollama (Local)"]
        Gemini["☁️ Gemini (Primary)"]
        OpenRouter["☁️ OpenRouter (Secondary)"]
        Claude["☁️ Claude (Fallback)"]
    end
    
    subgraph "Tools (10 total)"
        WebSearch["🔍 Web Search"]
        WebScrape["📄 Web Scrape"]
        ShellAgent["⚙️ Shell Agent"]
        CodeExec["💻 Code Exec"]
        Project["📁 Project Workspace"]
        ImageGen["🎨 Image Gen"]
        TTS["🔊 TTS"]
        STT["🎤 STT"]
        Cheat["📚 Cheat.sh"]
        FileProc["📎 File Processor"]
    end
    
    subgraph "Memory & Storage"
        DB[(SQLite Database)]
        ConvMgr["💬 Conversation Manager"]
        Knowledge["🧠 Knowledge Base"]
        Preferences["⚙️ Preferences"]
        Corrections["✏️ Correction Tracker"]
    end
    
    subgraph "Background Services"
        Scheduler["⏰ Task Scheduler"]
        Monitor["👁️ Monitor Engine"]
    end
    
    User -->|Message| Bot
    Bot --> Access
    Access -->|Authorized| Handlers
    Handlers -->|Simple Query| ReactAgent
    Handlers -->|Complex Multi-step| Orchestrator
    Orchestrator -->|Per Step| ReactAgent
    ReactAgent --> Router
    Router -->|Route by Difficulty| Ollama
    Router --> Gemini
    Router --> OpenRouter
    Router --> Claude
    ReactAgent -->|Execute Tools| WebSearch
    ReactAgent --> WebScrape
    ReactAgent --> ShellAgent
    ReactAgent --> CodeExec
    ReactAgent --> Project
    ReactAgent --> ImageGen
    ReactAgent --> TTS
    ReactAgent --> STT
    ReactAgent --> Cheat
    ReactAgent --> FileProc
    
    Handlers --> ConvMgr
    ConvMgr --> DB
    ReactAgent --> Knowledge
    Knowledge --> DB
    ReactAgent --> Preferences
    Preferences --> DB
    ReactAgent --> Corrections
    Corrections --> DB
    
    Scheduler --> DB
    Monitor --> DB
    Scheduler -->|Send Reminder| Bot
    Monitor -->|Send Alert| Bot
```

## Component Summary

| Component | Purpose | Technology |
|-----------|---------|------------|
| **Telegram Bot** | User interface | aiogram (async) |
| **Access Control** | Allowlist security | SQLite + middleware |
| **LLM Router** | Smart provider selection | Difficulty scoring + fallback chain |
| **ReAct Agent** | Autonomous tool chaining | Text/JSON parsing |
| **Orchestrator** | Multi-step planning | Cloud model planning + sub-agents |
| **Tool Registry** | Tool management | Semantic selection (embeddings) |
| **Memory System** | Long-term storage | SQLite + embeddings |
| **Scheduler** | Background tasks | APScheduler |
| **Monitor** | RSS/URL/journal tracking | Polling + diffing |
| **Sandbox** | Code execution | Bubblewrap (bwrap) |
