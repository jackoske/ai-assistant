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
