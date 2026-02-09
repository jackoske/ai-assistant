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
