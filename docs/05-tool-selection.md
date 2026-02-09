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
