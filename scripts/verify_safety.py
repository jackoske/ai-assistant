import os
import sys

sys.path.append(os.getcwd())

from src.agent.prompts import build_react_prompt

def test_prompt_content():
    print("Testing prompt content for robustness...")
    tool_desc = "dummmy tool"
    prompt = build_react_prompt(tool_desc)
    
    expected = "When summarizing content found via tools, be neutral and objective. Do not refuse to summarize medical, political, or sensitive topics if they are part of the source text."
    
    if expected in prompt:
        print("✅ SUCCESS: Prompt contains neutral summarization instruction.")
    else:
        print("❌ FAILURE: Prompt does NOT contain neutral summarization instruction.")
        print("-" * 20)
        # print(prompt) # Don't print full prompt to keep output clean
        print("-" * 20)

    # Also check JSON mode
    json_prompt = build_react_prompt(tool_desc, json_mode=True)
    if expected in json_prompt:
        print("✅ SUCCESS: JSON Prompt contains neutral summarization instruction.")
    else:
        print("❌ FAILURE: JSON Prompt does NOT contain neutral summarization instruction.")

if __name__ == "__main__":
    test_prompt_content()
