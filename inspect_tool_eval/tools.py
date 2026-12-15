"""Custom @tool definitions and synthetic private registry for Inspect tool-use evaluation."""

from __future__ import annotations

import ast
import json
import operator
from typing import Any

from inspect_ai.tool import Tool, tool

# Synthetic private service registry (impossible to recall from pretraining weights)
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

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node: ast.AST) -> float | int:
    """Recursively evaluate arithmetic AST nodes without Python eval()."""
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError(f"Unsupported arithmetic syntax: {ast.dump(node)}")


@tool
def calculator() -> Tool:
    async def execute(expression: str) -> str:
        """Evaluate an arithmetic expression safely.

        Args:
            expression: Arithmetic expression using +, -, *, /, //, %, ** (or ^ for power), e.g. "(437 * 89) - 12403".

        Returns:
            Exact numeric result as a string, or an error message if malformed.
        """
        cleaned = expression.strip().replace(",", "").replace("^", "**")
        try:
            tree = ast.parse(cleaned, mode="eval")
            result = _safe_eval_expr(tree)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return str(result)
        except Exception as exc:
            return f"ToolError: Invalid expression '{expression}' ({exc})"

    return execute


@tool
def lookup_record() -> Tool:
    async def execute(service_name: str) -> str:
        """Look up configuration and SLA metadata for an internal service.

        Args:
            service_name: Internal service identifier (e.g. 'atlas-gateway', 'zephyr-cache', 'kronos-scheduler', 'helios-indexer').

        Returns:
            JSON object with owner_team, max_rps, p99_latency_ms, and monthly_budget_usd.
        """
        key = service_name.strip().lower().strip("'\"")
        record = SERVICE_REGISTRY.get(key)
        if record is None:
            available = ", ".join(sorted(SERVICE_REGISTRY))
            return f"ToolError: Unknown service '{service_name}'. Available services: {available}"
        return json.dumps({"service": key, **record})

    return execute
