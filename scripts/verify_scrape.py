import asyncio
import os
import sys

sys.path.append(os.getcwd())

from src.tools.registry import Tool, ToolRegistry
from src.tools.web_scrape import register as register_scrape, web_scrape

def test_tool_triggers():
    print("Testing tool triggers...")
    
    # 1. Register the tool
    registry = ToolRegistry()
    # We need to manually register because register() uses the global tool_registry
    # But for this test let's just use the global one after clearing it
    from src.tools.registry import tool_registry
    tool_registry._tools.clear()
    register_scrape()
    
    scrape_tool = tool_registry.get("web_scrape")
    if not scrape_tool:
        print("❌ FAILURE: Web scrape tool not registered.")
        return

    print(f"Tool description: {scrape_tool.description}")
    
    # 2. Check triggers
    test_phrases = [
        "scrape reddit.com",
        "read page https://google.com",
        "fetch page example.com"
    ]
    
    for phrase in test_phrases:
        detected = tool_registry.detect_tool(phrase)
        if detected:
            tool, arg = detected
            if tool.name == "web_scrape":
                print(f"✅ SUCCESS: Detected scrape for '{phrase}' -> arg: '{arg}'")
            else:
                 print(f"❌ FAILURE: Detected wrong tool for '{phrase}': {tool.name}")
        else:
            print(f"❌ FAILURE: Did not detect scrape for '{phrase}'")

    # 3. Check if description mentions Reddit (for LLM convincing)
    if "Reddit" in scrape_tool.description:
         print("✅ SUCCESS: Description explicitly mentions Reddit.")
    else:
         print("❌ FAILURE: Description does NOT mention Reddit.")

if __name__ == "__main__":
    test_tool_triggers()
