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
# Message Processing Flow

This document shows how messages flow through the system from user input to final response.

## High-Level Flow

```mermaid
flowchart TD
    Start["📱 User sends message"]
    Access{"🔒 User in allowlist?"}
    Reject["❌ Reject message"]
    Commands{"Is /command?"}
    ToolCmd["Execute tool command directly"]
    Difficulty["📊 Score difficulty"]
    Route{"Multi-step needed?"}
    Orchestrator["🎯 Orchestrator Mode"]
    ReactAgent["🔄 ReAct Agent Mode"]
    SaveConv["💾 Save to conversation history"]
    ExtractFacts["🧠 Extract facts (background)"]
    Response["📤 Send response to user"]
    
    Start --> Access
    Access -->|No| Reject
    Access -->|Yes| Commands
    Commands -->|Yes| ToolCmd
    ToolCmd --> SaveConv
    Commands -->|No| Difficulty
    Difficulty --> Route
    Route -->|Yes - Complex goal| Orchestrator
    Route -->|No - Single query| ReactAgent
    Orchestrator --> SaveConv
    ReactAgent --> SaveConv
    SaveConv --> ExtractFacts
    SaveConv --> Response
    ExtractFacts -.->|Async| DB[(Database)]
```

## Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant B as Bot
    participant A as Access Control
    participant H as Handler
    participant R as ReAct Agent
    participant LLM as LLM Router
    participant T as Tool
    participant DB as Database
    
    U->>B: Send message
    B->>A: Check authorization
    A->>H: Authorized ✓
    H->>DB: Load conversation history
    H->>R: Create ReAct agent
    R->>LLM: Route request
    LLM->>LLM: Score difficulty
    LLM-->>R: Provider selected
    
    loop ReAct Cycle
        R->>LLM: Call LLM
        LLM-->>R: Response
        R->>R: Parse output
        alt Tool call
            R->>T: Execute tool
            T-->>R: Tool result
            R->>R: Append to messages
        else Final answer
            R->>R: Exit loop
        end
    end
    
    R-->>H: AgentResult
    H->>DB: Save conversation
    H->>DB: Extract facts (async)
    H->>B: Format response
    B->>U: Send message
```

## Processing Steps

1. **Access Control**: Check if user is in allowlist
2. **Command Detection**: Check for `/command` patterns
3. **Difficulty Scoring**: Analyze query complexity
4. **Mode Selection**: Choose Orchestrator (multi-step) or ReAct (single)
5. **Agent Execution**: Run autonomous tool chaining
6. **Persistence**: Save conversation and extract facts
7. **Response**: Send formatted message to user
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
# ReAct Agent Cycle

This document explains the ReAct (Reasoning + Acting) agent loop and **how it decides when it's done**.

## Complete ReAct Flow

```mermaid
flowchart TD
    Start["🔄 Start ReAct Agent"]
    PreparePrompt["📝 Build ReAct system prompt"]
    OllamaTarget{"Target is Ollama?"}
    SelectTools["🎯 Semantic tool selection (top-k)"]
    AllTools["📋 Use all tools"]
    TrimContext["✂️ Trim context for Ollama window"]
    JSONMode{"Use JSON mode?"}
    BuildJSON["🔧 Build JSON schema kwargs"]
    BuildText["📄 Build text mode prompt"]
    
    LoopStart["🔁 Iteration loop (max iterations)"]
    CallLLM["🤖 Call LLM via router"]
    ParseOutput["🔍 Parse LLM output"]
    
    CheckType{"Output type?"}
    ToolCall["🔧 Tool call detected"]
    FinalAnswer["✅ Final answer detected"]
    Invalid["❌ Invalid output"]
    
    ExecuteTool["⚙️ Execute tool"]
    AppendResult["➕ Append tool result to messages"]
    CheckIterations{"Max iterations reached?"}
    ForceFinal["⚠️ Force final answer request"]
    
    JSONFail{"JSON mode active?"}
    CountFails["📊 Increment parse failure count"]
    FailCheck{"Failures >= 2?"}
    FallbackText["🔄 Fallback to text mode"]
    ErrorMsg["💬 Send error message to LLM"]
    
    Return["📤 Return AgentResult"]
    
    Start --> PreparePrompt
    PreparePrompt --> OllamaTarget
    OllamaTarget -->|Yes| SelectTools
    OllamaTarget -->|No - Cloud| AllTools
    SelectTools --> TrimContext
    AllTools --> JSONMode
    TrimContext --> JSONMode
    JSONMode -->|Yes - Ollama| BuildJSON
    JSONMode -->|No| BuildText
    BuildJSON --> LoopStart
    BuildText --> LoopStart
    
    LoopStart --> CallLLM
    CallLLM --> ParseOutput
    ParseOutput --> CheckType
    
    CheckType -->|Tool call| ToolCall
    CheckType -->|Final answer| FinalAnswer
    CheckType -->|Invalid| Invalid
    
    ToolCall --> ExecuteTool
    ExecuteTool --> AppendResult
    AppendResult --> CheckIterations
    
    CheckIterations -->|No| LoopStart
    CheckIterations -->|Yes| ForceFinal
    ForceFinal --> CallLLM
    
    FinalAnswer --> Return
    
    Invalid --> JSONFail
    JSONFail -->|Yes| CountFails
    JSONFail -->|No - Text mode| Return
    CountFails --> FailCheck
    FailCheck -->|Yes| FallbackText
    FailCheck -->|No| ErrorMsg
    FallbackText --> ErrorMsg
    ErrorMsg --> LoopStart
    
    style ToolCall fill:#FFD700
    style FinalAnswer fill:#90EE90
    style Invalid fill:#FF6B6B
    style FallbackText fill:#FFA500
```

## Decision Logic: When is the ReAct Cycle Done?

```mermaid
flowchart TD
    LLMOutput["🤖 LLM generates output"]
    Parse["🔍 Parse output"]
    
    CheckAnswer{"Contains [ANSWER] tag?"}
    CheckTool{"Contains [TOOL: name] tag?"}
    CheckJSON{"JSON mode active?"}
    
    ParseJSON["Parse JSON"]
    JSONValid{"Valid JSON?"}
    HasAnswer{"Has 'answer' key?"}
    HasTool{"Has 'tool' key?"}
    
    ToolPriority{"Both tool & answer?"}
    ExecuteTool["⚙️ Execute tool (priority)"]
    ReturnAnswer["✅ DONE - Return final answer"]
    Continue["🔄 Continue loop"]
    ParseError["❌ Parse error"]
    
    LLMOutput --> Parse
    Parse --> CheckJSON
    
    CheckJSON -->|No - Text mode| CheckTool
    CheckJSON -->|Yes| ParseJSON
    
    ParseJSON --> JSONValid
    JSONValid -->|No| ParseError
    JSONValid -->|Yes| HasTool
    
    HasTool -->|Yes| HasAnswer
    HasTool -->|No| HasAnswer
    
    HasAnswer -->|Yes & no tool| ReturnAnswer
    HasAnswer -->|Yes & has tool| ToolPriority
    HasAnswer -->|No & has tool| ExecuteTool
    HasAnswer -->|No & no tool| ParseError
    
    ToolPriority --> ExecuteTool
    
    CheckTool -->|Yes| CheckAnswer
    CheckTool -->|No| CheckAnswer
    
    CheckAnswer -->|Yes & no tool| ReturnAnswer
    CheckAnswer -->|Yes & has tool| ExecuteTool
    CheckAnswer -->|No & has tool| ExecuteTool
    CheckAnswer -->|No & no tool| Continue
    
    ExecuteTool --> Continue
    ParseError --> Continue
    
    style ReturnAnswer fill:#90EE90,stroke:#2E7D32,stroke-width:3px
    style ExecuteTool fill:#FFD700,stroke:#F57C00,stroke-width:2px
    style Continue fill:#87CEEB,stroke:#1976D2,stroke-width:2px
    style ParseError fill:#FF6B6B,stroke:#C62828,stroke-width:2px
```

## How the Agent Decides It's Done

The ReAct agent exits the loop and returns a final answer when:

### ✅ Final Answer Detected

**Text Mode:**
```
[ANSWER] Here is the final response to your question...
```

**JSON Mode:**
```json
{"answer": "Here is the final response to your question..."}
```

### 🔧 Tool Call Priority

If the LLM outputs **both** a tool call and an answer:
- **Tool executes first** (small models like Llama 3.2 3B often guess the answer while requesting a tool)
- Loop continues with tool result
- LLM gets another chance to answer with real data

### ⚠️ Forced Completion

**Max iterations reached** (default: 5):
- Agent sends: "You've used all available tool calls. Please provide your final answer now using [ANSWER]."
- LLM must respond with final answer
- Prevents infinite loops

**Timeout** (default: 60 seconds):
- Returns partial results if available
- Otherwise returns timeout message

### 🔄 Fallback Logic

**JSON parse failures ≥ 2:**
- Switches from JSON mode to text mode
- Rebuilds prompt for text-based parsing
- Continues loop in text mode

## Output Formats

### Text Mode (Cloud models)
```
Let me search for that information.

[TOOL: web_search] latest AI news

[After receiving tool result...]

[ANSWER] Based on the search results, here are the latest AI developments...
```

### JSON Mode (Ollama)
```json
{
  "thought": "I need to search for this information",
  "tool": "web_search",
  "argument": "latest AI news"
}
```

Then after tool result:
```json
{
  "thought": "I now have the information needed",
  "answer": "Based on the search results, here are the latest AI developments..."
}
```

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `REACT_MAX_ITERATIONS` | 5 | Max tool calls before forcing answer |
| `REACT_TIMEOUT_SECONDS` | 60 | Max time for entire ReAct loop |
| `OLLAMA_USE_JSON_MODE` | true | Use JSON for Ollama (more reliable) |
| `OLLAMA_TOOL_TOP_K` | 5 | Number of tools to select for Ollama |
# Tool Selection

This document explains how the bot intelligently selects which tools to make available to the LLM.

## Semantic Tool Selection Flow

```mermaid
flowchart LR
    Query["📝 User query"]
    Embed["🔢 Embed query"]
    Compare["📊 Cosine similarity with tool embeddings"]
    Rank["📈 Rank tools by score"]
    Filter["🎯 Select top-k (default: 5)"]
    Threshold{"Score >= 0.3?"}
    Selected["✅ Selected tools"]
    Fallback["📋 Use all tools"]
    
    Query --> Embed
    Embed --> Compare
    Compare --> Rank
    Rank --> Filter
    Filter --> Threshold
    Threshold -->|Yes| Selected
    Threshold -->|No| Fallback
    
    style Selected fill:#90EE90
    style Fallback fill:#FFD700
```

## Why Tool Selection Matters

**For Ollama (local model):**
- Limited context window (8K tokens default)
- Smaller model (Llama 3.2 3B)
- Benefits from focused, relevant tools only
- Reduces prompt size and improves accuracy

**For Cloud models:**
- Large context windows (100K+ tokens)
- Can handle all 10 tools in prompt
- No selection needed

## How It Works

### 1. Pre-compute Tool Embeddings

At startup, each tool's description is embedded:

```python
# Tool description format
text = f"{tool.name}: {tool.description}"
if tool.triggers:
    text += f" (keywords: {', '.join(tool.triggers)})"

# Example
"web_search: Search the web using DuckDuckGo (keywords: search, find, look up)"
```

### 2. Embed User Query

When a message arrives:
```python
query_embedding = await ollama.embed("What's the weather in Paris?")
```

### 3. Calculate Similarity

Cosine similarity between query and each tool:
```python
score = cosine_similarity(query_embedding, tool.embedding)
```

### 4. Select Top-K

Default: top 5 tools with score ≥ 0.3

**Example:**
- Query: "search for latest AI news"
- Selected: `web_search` (0.85), `web_scrape` (0.42), `cheat` (0.35)

## Available Tools

| Tool | Description | Triggers |
|------|-------------|----------|
| `web_search` | Search the web using DuckDuckGo | search, find, look up |
| `web_scrape` | Scrape and extract text from a URL | scrape, fetch, read url |
| `shell_agent` | Execute shell commands safely | run command, execute, bash |
| `code_exec` | Execute Python/JavaScript code | run code, execute code |
| `project` | Manage project workspaces | project, workspace, files |
| `image_gen` | Generate images with Gemini | generate image, create image |
| `tts` | Text-to-speech | speak, voice, audio |
| `stt` | Speech-to-text | transcribe, listen |
| `cheat` | Get command cheat sheets | cheat sheet, how to |
| `file_processor` | Process files (OCR, analysis) | analyze file, read file |

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `OLLAMA_TOOL_TOP_K` | 5 | Number of tools to select |
| Tool similarity threshold | 0.3 | Minimum score to include tool |

## Benefits

✅ **Reduced prompt size** for Ollama  
✅ **Improved accuracy** with focused tools  
✅ **Faster inference** with smaller prompts  
✅ **Better tool selection** based on semantic meaning, not just keywords
# Orchestrator Mode

This document explains the multi-step orchestrator for handling complex, multi-part goals.

## Orchestrator Flow

```mermaid
flowchart TD
    Start["🎯 Complex multi-step goal"]
    Plan["☁️ Cloud model creates plan"]
    ParseSteps["📋 Parse JSON steps"]
    
    CheckDeps{"Step has dependencies?"}
    WaitDeps["⏳ Wait for dependencies"]
    ScoreStep["📊 Score step difficulty"]
    CreateAgent["🔄 Create ReAct agent for step"]
    ExecuteStep["⚙️ Execute step"]
    SaveResult["💾 Save step result"]
    
    MoreSteps{"More steps?"}
    Synthesize["☁️ Cloud model synthesizes results"]
    Return["📤 Return final answer"]
    
    Start --> Plan
    Plan --> ParseSteps
    ParseSteps --> CheckDeps
    CheckDeps -->|Yes| WaitDeps
    CheckDeps -->|No| ScoreStep
    WaitDeps --> ScoreStep
    ScoreStep --> CreateAgent
    CreateAgent --> ExecuteStep
    ExecuteStep --> SaveResult
    SaveResult --> MoreSteps
    MoreSteps -->|Yes| CheckDeps
    MoreSteps -->|No| Synthesize
    Synthesize --> Return
    
    style Plan fill:#87CEEB
    style ExecuteStep fill:#FFD700
    style Synthesize fill:#90EE90
```

## Three-Phase Process

### 1️⃣ Planning Phase

**Cloud model** (Gemini/Claude) creates a structured plan:

```json
{
  "steps": [
    {
      "number": 1,
      "description": "Search for latest Python web frameworks",
      "complexity": "simple",
      "depends_on": []
    },
    {
      "number": 2,
      "description": "Compare features and performance",
      "complexity": "medium",
      "depends_on": [1]
    },
    {
      "number": 3,
      "description": "Write summary report",
      "complexity": "simple",
      "depends_on": [1, 2]
    }
  ]
}
```

### 2️⃣ Execution Phase

Each step runs as a **separate ReAct agent**:
- Difficulty-based routing (Ollama for simple, cloud for complex)
- Full tool access
- Results passed to dependent steps

**Parallel execution** when possible:
- Steps with no dependencies run concurrently
- Steps wait for dependencies to complete

### 3️⃣ Synthesis Phase

**Cloud model** combines all results:
- Reviews original goal
- Reads all step results
- Creates cohesive final answer

## When Orchestrator is Used

The orchestrator activates for:
- Multi-part questions
- Research tasks requiring multiple sources
- Complex workflows (build → test → deploy)
- Tasks explicitly requesting a plan

**Example triggers:**
- "Research X and create a comparison report"
- "Build a web app with Y features and test it"
- "Find information about X, Y, and Z, then summarize"

## Example: Research Task

**User:** "Research the top 3 Python web frameworks and compare them"

**Plan:**
1. Search for top Python web frameworks (simple → Ollama)
2. Scrape documentation for each (simple → Ollama)
3. Compare features and performance (medium → Gemini)
4. Write summary report (simple → Ollama)

**Execution:**
- Steps 1-2 run in parallel
- Step 3 waits for 1-2
- Step 4 waits for 3

**Synthesis:**
- Gemini combines all findings
- Creates structured comparison
- Returns final report

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `ORCHESTRATOR_MAX_STEPS` | 10 | Max steps in a plan |
| `ORCHESTRATOR_TIMEOUT` | 300s | Max time for entire orchestration |

## Benefits

✅ **Handles complex multi-step tasks**  
✅ **Parallel execution** for independent steps  
✅ **Difficulty-based routing** per step  
✅ **Dependency management** ensures correct order  
✅ **Cloud model planning** for high-quality decomposition
