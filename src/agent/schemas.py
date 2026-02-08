"""Pydantic schemas for ReAct agent structured output (Ollama JSON schema enforcement)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ReactResponse(BaseModel):
    """Structured ReAct response. Exactly one of tool/answer should be set."""

    thought: str = Field(default="", description="Reasoning for this action")
    tool: str | None = Field(default=None, description="Tool name to call")
    argument: str | None = Field(default=None, description="Argument for the tool")
    answer: str | None = Field(default=None, description="Final answer to the user")


def get_react_json_schema() -> dict:
    """Return the JSON schema dict for Ollama structured output."""
    return ReactResponse.model_json_schema()
