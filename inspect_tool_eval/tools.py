"""Custom @tool definitions and synthetic private registry for Inspect tool-use evaluation."""

from __future__ import annotations

import ast
import json
import operator
from typing import Any

from inspect_ai.tool import Tool, tool

SERVICE_REGISTRY: dict[str, dict[str, Any]] = {
    "atlas-gateway": {
        "owner_team": "edge-networking",
        "max_rps": 4250,
        "p99_latency_ms": 38,
        "monthly_budget_usd": 9400,
    },
    "zephyr-cache": {
        "owner_team": "storage-platform",
        "max_rps": 9700,
        "p99_latency_ms": 14,
        "monthly_budget_usd": 6400,
    },
    "kronos-scheduler": {
        "owner_team": "core-infra",
        "max_rps": 880,
        "p99_latency_ms": 185,
        "monthly_budget_usd": 4150,
    },
    "helios-indexer": {
        "owner_team": "search-ml",
        "max_rps": 1640,
        "p99_latency_ms": 92,
        "monthly_budget_usd": 18750,
    },
}

_OPERATORS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast(node: ast.AST) -> float | int:
    """Recursively evaluate an arithmetic AST node without using Python eval().

    Args:
        node: Parsed AST node representing a numeric constant or arithmetic operation.

    Returns:
        Evaluated numeric result as an int or float.

    Raises:
        ValueError: If the AST contains non-arithmetic or unsupported syntax.
    """
    match node:
        case ast.Expression(body=body):
            return _eval_ast(body)
        case ast.Constant(value=int() | float() as value):
            return value
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
            return _OPERATORS[type(op)](_eval_ast(left), _eval_ast(right))
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _OPERATORS:
            return _OPERATORS[type(op)](_eval_ast(operand))
        case _:
            raise ValueError(f"Unsupported arithmetic syntax: {ast.dump(node)}")


@tool
def calculator() -> Tool:
    """Create an AST-safe arithmetic calculator tool for Inspect agents.

    Returns:
        An async Inspect Tool callable accepting an arithmetic expression string.
    """

    async def execute(expression: str) -> str:
        """Evaluate an arithmetic expression safely.

        Args:
            expression: Arithmetic expression using +, -, *, /, //, %, ** (or ^ for power),
                such as "(437 * 89) - 12403".

        Returns:
            Exact numeric result as a string, or a ToolError description if malformed.
        """
        normalized = expression.strip().replace(",", "").replace("^", "**")
        try:
            tree = ast.parse(normalized, mode="eval")
            result = _eval_ast(tree)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return str(result)
        except Exception as exc:
            return f"ToolError: Invalid expression '{expression}' ({exc})"

    return execute


@tool
def lookup_record() -> Tool:
    """Create a synthetic internal service registry lookup tool for Inspect agents.

    Returns:
        An async Inspect Tool callable accepting a service identifier string.
    """

    async def execute(service_name: str) -> str:
        """Look up configuration and SLA metadata for an internal service.

        Args:
            service_name: Internal service identifier (e.g. 'atlas-gateway',
                'zephyr-cache', 'kronos-scheduler', 'helios-indexer').

        Returns:
            JSON string containing owner_team, max_rps, p99_latency_ms, and
            monthly_budget_usd, or a ToolError description if the service is unknown.
        """
        key = service_name.strip().lower().strip("'\"")
        record = SERVICE_REGISTRY.get(key)
        if record is None:
            available = ", ".join(sorted(SERVICE_REGISTRY))
            return f"ToolError: Unknown service '{service_name}'. Available: {available}"
        return json.dumps({"service": key, **record})

    return execute
