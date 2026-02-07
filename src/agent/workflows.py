"""Workflow templates — pre-defined tool-chaining hints for the ReAct agent."""

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Workflow:
    """A workflow template that hints the ReAct agent toward a tool sequence."""

    name: str
    description: str
    patterns: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    prompt_hint: str = ""
    extra_iterations: int = 0


# ---------------------------------------------------------------------------
# Built-in workflows
# ---------------------------------------------------------------------------

BUILTIN_WORKFLOWS: list[Workflow] = [
    Workflow(
        name="research_summarize",
        description="Summarize a website or URL",
        patterns=[
            r"summarize\s+(https?://\S+)",
            r"(https?://\S+)\s+.*summarize",
            r"summarize\s+(this|that|the)\s+(site|page|url|website|article|link)",
            r"(tldr|tl;dr|summary\s+of)\s+(https?://\S+)",
            r"what\s+(does|is)\s+(this|that)\s+(site|page|url|website|article)\s+(about|say)",
            r"(?:scrape|fetch|read|get)\s+\S+\.\S+.*(?:and|then)\s+summarize",
            r"(?:search|scrape)\s+\S+\.\S+.*summarize",
        ],
        keywords=["summarize", "summary", "tldr", "scrape", "website", "page", "url", "article"],
        prompt_hint=(
            "## Suggested Workflow\n"
            'This looks like a "summarize a webpage" task. Recommended approach:\n'
            "1. Use [TOOL: web_scrape] with the URL to fetch the page content\n"
            "2. Read through the scraped content and identify the key points\n"
            "3. Provide a clear, structured summary with [ANSWER]\n"
            "\nFocus on the main content — skip navigation, ads, and boilerplate."
        ),
    ),
    Workflow(
        name="web_research",
        description="Research a topic using web search and scraping",
        patterns=[
            r"research\s+(.+)",
            r"find\s+out\s+about\s+(.+)",
            r"look\s+up\s+(.+)",
            r"what\s+(?:is|are|was|were)\s+(.{10,})\??",
            r"search\s+\S+\.\S+",
            r"search\s+(?:for\s+)?(.+?)(?:\s+and\s+|\s+then\s+)",
        ],
        keywords=["research", "find out", "look up", "search", "learn about", "information"],
        prompt_hint=(
            "## Suggested Workflow\n"
            'This looks like a research task. Recommended approach:\n'
            "1. Use [TOOL: web_search] to find relevant results for the topic\n"
            "2. Pick the most relevant result and use [TOOL: web_scrape] to get details\n"
            "3. Synthesize what you found into a clear answer with [ANSWER]\n"
            "\nIf the first search doesn't give good results, try rephrasing."
        ),
        extra_iterations=1,
    ),
    Workflow(
        name="project_build_run",
        description="Create a project, write code, and run it",
        patterns=[
            r"create\s+(?:a\s+)?(?:python|js|javascript|node)?\s*project\s+.+(?:and|then)\s+run",
            r"build\s+(?:a\s+|me\s+)?(?:python|js)?\s*.+(?:and|then)\s+(?:run|execute)",
            r"make\s+(?:a\s+|me\s+)?(?:python|js)?\s*.+(?:and|then)\s+(?:run|execute)",
            r"write\s+(?:a\s+)?(?:python|js)?\s*(?:program|script|app)\s+.+(?:and|then)\s+run",
        ],
        keywords=["create project", "build", "scaffold", "run it", "execute it", "project"],
        prompt_hint=(
            "## Suggested Workflow\n"
            'This looks like a "build and run a project" task. Recommended approach:\n'
            "1. Use [TOOL: project] create <name> <description> to create the project\n"
            "2. Use [TOOL: project] write <filename>\\n<code> for each file needed\n"
            "3. Use [TOOL: project] run <entrypoint> to execute the code\n"
            "4. Report the results with [ANSWER]\n"
            "\nChoose a short, descriptive project name (letters, digits, hyphens)."
        ),
        extra_iterations=2,
    ),
    Workflow(
        name="code_and_run",
        description="Write and execute code inline",
        patterns=[
            r"(?:write|code|create)\s+(?:a\s+)?(?:python|js|javascript)?\s*(?:script|program|code)?\s*(?:that|to|which)\s+.+(?:and|then)\s+(?:run|execute)",
            r"(?:run|execute)\s+(?:this|some|a)\s+(?:python|js|javascript)?\s*code",
        ],
        keywords=["write code", "run code", "execute", "script", "program"],
        prompt_hint=(
            "## Suggested Workflow\n"
            'This looks like a "write and run code" task. Recommended approach:\n'
            "1. First check if the user has an active project with [TOOL: project] list\n"
            "2. If not, create one with [TOOL: project] create <name>\n"
            "3. Write the code with [TOOL: project] write <filename>\\n<code>\n"
            "4. Run it with [TOOL: project] run <filename>\n"
            "5. Report results with [ANSWER]"
        ),
        extra_iterations=2,
    ),
    Workflow(
        name="shell_task",
        description="System administration or shell command tasks",
        patterns=[
            r"(?:check|show|get|what(?:'s| is))\s+(?:my\s+)?(?:disk|memory|cpu|ram|uptime|ip|network|processes)",
            r"(?:list|show|find)\s+(?:all\s+)?(?:files|directories|services|ports|containers)",
        ],
        keywords=["disk space", "memory", "cpu", "uptime", "processes", "services", "containers", "network"],
        prompt_hint=(
            "## Suggested Workflow\n"
            'This looks like a system info / shell task. Recommended approach:\n'
            "1. Use [TOOL: shell_agent] with the appropriate command\n"
            "2. Parse the output and present it clearly with [ANSWER]\n"
            "\nCommon commands: df -h (disk), free -h (memory), uptime, ps aux, docker ps."
        ),
    ),
]

# Minimum keyword hits needed for keyword-based matching
MIN_KEYWORD_HITS = 2


class WorkflowMatcher:
    """Match user messages to workflow templates."""

    def __init__(self, workflows: list[Workflow] | None = None):
        self.workflows = workflows if workflows is not None else BUILTIN_WORKFLOWS
        # Pre-compile regex patterns
        self._compiled: list[tuple[Workflow, list[re.Pattern]]] = []
        for wf in self.workflows:
            compiled_patterns = []
            for pattern in wf.patterns:
                try:
                    compiled_patterns.append(re.compile(pattern, re.IGNORECASE))
                except re.error:
                    logger.warning(f"Invalid regex in workflow {wf.name!r}: {pattern}")
            self._compiled.append((wf, compiled_patterns))

    def match(self, user_message: str) -> Workflow | None:
        """Match a user message to a workflow template.

        Priority:
        1. First regex pattern match wins
        2. If no regex matches, fall back to keyword scoring (2+ hits)

        Returns the matched Workflow or None.
        """
        if not user_message:
            return None

        text = user_message.strip()

        # Phase 1: regex matching (first match wins)
        for workflow, patterns in self._compiled:
            for pattern in patterns:
                if pattern.search(text):
                    logger.info(f"Workflow matched (regex): {workflow.name}")
                    return workflow

        # Phase 2: keyword fallback
        text_lower = text.lower()
        best_workflow: Workflow | None = None
        best_hits = 0

        for workflow, _ in self._compiled:
            hits = sum(1 for kw in workflow.keywords if kw.lower() in text_lower)
            if hits >= MIN_KEYWORD_HITS and hits > best_hits:
                best_hits = hits
                best_workflow = workflow

        if best_workflow:
            logger.info(
                f"Workflow matched (keywords, {best_hits} hits): {best_workflow.name}"
            )

        return best_workflow
