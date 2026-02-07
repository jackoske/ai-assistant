"""Data models for multi-step plans."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PlanStep:
    """A single step in a plan."""

    id: int
    plan_id: int
    step_number: int
    description: str
    status: str = "pending"  # pending, in_progress, completed, failed
    result: str = ""
    created_at: str = ""

    @property
    def is_done(self) -> bool:
        return self.status in ("completed", "failed")


@dataclass
class Plan:
    """A multi-step plan."""

    id: int
    user_id: int
    goal: str
    status: str = "active"  # active, completed, cancelled
    steps: list[PlanStep] = field(default_factory=list)
    created_at: str = ""

    @property
    def progress(self) -> str:
        if not self.steps:
            return "0/0"
        done = sum(1 for s in self.steps if s.is_done)
        return f"{done}/{len(self.steps)}"

    def format_status(self) -> str:
        """Format plan for display."""
        lines = [f"*Plan:* {self.goal} ({self.progress})\n"]
        for step in self.steps:
            if step.status == "completed":
                indicator = "[x]"
            elif step.status == "in_progress":
                indicator = "[~]"
            elif step.status == "failed":
                indicator = "[!]"
            else:
                indicator = "[ ]"
            lines.append(f"{indicator} Step {step.step_number}: {step.description}")
            if step.result and step.is_done:
                # Show truncated result
                result_preview = step.result[:100]
                if len(step.result) > 100:
                    result_preview += "..."
                lines.append(f"    Result: {result_preview}")
        return "\n".join(lines)
