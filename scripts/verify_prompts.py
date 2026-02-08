import asyncio
import os
import sys

# Add src to path
sys.path.append(os.getcwd())

from src.agent.prompts import build_react_prompt

def test_prompt_content():
    print("Testing prompt content...")
    tool_desc = "dummmy tool"
    prompt = build_react_prompt(tool_desc)
    
    expected = "**IMPORTANT**: If a tool provides links or sources, you MUST include them in your final answer."
    
    if expected in prompt:
        print("✅ SUCCESS: Prompt contains citation instruction.")
    else:
        print("❌ FAILURE: Prompt does NOT contain citation instruction.")
        print("-" * 20)
        print(prompt)
        print("-" * 20)

    # Also check JSON mode
    json_prompt = build_react_prompt(tool_desc, json_mode=True)
    if expected in json_prompt:
        print("✅ SUCCESS: JSON Prompt contains citation instruction.")
    else:
        print("❌ FAILURE: JSON Prompt does NOT contain citation instruction.")

if __name__ == "__main__":
    test_prompt_content()
