"""Code complexity analyzer using AST analysis."""

import ast
import re
from dataclasses import dataclass


@dataclass
class CodeScore:
    """Result of code analysis."""

    block_count: int
    cyclomatic_complexity: float
    debug_request_score: float
    total: float

    def __repr__(self) -> str:
        return (
            f"CodeScore(blocks={self.block_count}, complexity={self.cyclomatic_complexity:.2f}, "
            f"debug={self.debug_request_score:.2f}, total={self.total:.2f})"
        )


class CyclomaticVisitor(ast.NodeVisitor):
    """AST visitor to calculate cyclomatic complexity."""

    def __init__(self):
        self.complexity = 1  # Base complexity

    def visit_If(self, node: ast.If) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        # Each 'and' or 'or' adds a decision point
        self.complexity += len(node.values) - 1
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        # Comprehensions add complexity
        self.complexity += len(node.generators)
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.complexity += len(node.generators)
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.complexity += len(node.generators)
        self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self.complexity += len(node.generators)
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        # Python 3.10+ match statement
        self.complexity += len(node.cases)
        self.generic_visit(node)


class CodeAnalyzer:
    """Analyzes code complexity in messages."""

    # Pattern to extract code blocks (```language\ncode\n```)
    CODE_BLOCK_PATTERN = re.compile(
        r"```(?:\w+)?\s*\n(.*?)```",
        re.DOTALL,
    )

    # Debug/review request patterns
    DEBUG_PATTERNS = [
        re.compile(r"\bdebug\b", re.IGNORECASE),
        re.compile(r"\breview\b", re.IGNORECASE),
        re.compile(r"\bfix\s+(?:this|the|my)\b", re.IGNORECASE),
        re.compile(r"\bwhat(?:'s|\s+is)\s+wrong\b", re.IGNORECASE),
        re.compile(r"\bfind\s+(?:the\s+)?(?:bug|error|issue)\b", re.IGNORECASE),
        re.compile(r"\boptimize\b", re.IGNORECASE),
        re.compile(r"\bimprove\b", re.IGNORECASE),
    ]

    def analyze(self, text: str) -> CodeScore:
        """Analyze code complexity in the message.

        Args:
            text: The message text potentially containing code blocks.

        Returns:
            CodeScore with complexity metrics.
        """
        code_blocks = self._extract_code_blocks(text)
        block_count = len(code_blocks)

        # Calculate cyclomatic complexity for all code blocks
        total_complexity = 0.0
        for code in code_blocks:
            complexity = self._calculate_cyclomatic_complexity(code)
            total_complexity += complexity

        # Normalize complexity score (0-10 range)
        # A complexity of 10 is already considered "complex"
        cyclomatic_score = min(total_complexity / 2, 10.0)

        # Check for debug/review requests
        debug_score = self._score_debug_request(text)

        # Calculate total
        # Block count adds base complexity
        block_score = min(block_count * 0.5, 2.0)
        total = block_score + cyclomatic_score + debug_score

        return CodeScore(
            block_count=block_count,
            cyclomatic_complexity=cyclomatic_score,
            debug_request_score=debug_score,
            total=total,
        )

    def _extract_code_blocks(self, text: str) -> list[str]:
        """Extract code blocks from text.

        Args:
            text: The message text.

        Returns:
            List of code block contents.
        """
        matches = self.CODE_BLOCK_PATTERN.findall(text)
        return [m.strip() for m in matches if m.strip()]

    def _calculate_cyclomatic_complexity(self, code: str) -> float:
        """Calculate cyclomatic complexity of Python code.

        Args:
            code: Python source code.

        Returns:
            Cyclomatic complexity value, or 1 if parsing fails.
        """
        try:
            tree = ast.parse(code)
            visitor = CyclomaticVisitor()
            visitor.visit(tree)
            return visitor.complexity
        except SyntaxError:
            # Not valid Python, could be another language
            # Fall back to heuristic-based estimation
            return self._estimate_complexity(code)

    def _estimate_complexity(self, code: str) -> float:
        """Estimate complexity for non-Python code.

        Uses pattern matching for common control structures.

        Args:
            code: Source code in any language.

        Returns:
            Estimated complexity.
        """
        complexity = 1.0

        # Common control flow patterns across languages
        patterns = [
            (r"\bif\b", 1),
            (r"\belse\s+if\b|\belif\b|\belsif\b", 1),
            (r"\bfor\b", 1),
            (r"\bwhile\b", 1),
            (r"\bswitch\b|\bmatch\b", 1),
            (r"\bcase\b", 0.5),
            (r"\bcatch\b|\bexcept\b", 1),
            (r"\b&&\b|\band\b", 0.5),
            (r"\b\|\|\b|\bor\b", 0.5),
        ]

        for pattern, weight in patterns:
            matches = len(re.findall(pattern, code, re.IGNORECASE))
            complexity += matches * weight

        return complexity

    def _score_debug_request(self, text: str) -> float:
        """Score debug/review request indicators.

        Args:
            text: The message text.

        Returns:
            Score from 0 to 2.
        """
        for pattern in self.DEBUG_PATTERNS:
            if pattern.search(text):
                return 2.0
        return 0.0
