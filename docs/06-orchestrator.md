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
