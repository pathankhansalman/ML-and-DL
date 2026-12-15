"""Custom @tool definitions and synthetic private registry for Inspect tool-use evaluation."""

import ast
import json
import operator
from typing import Any

from inspect_ai.tool import Tool, tool

SERVICE_REGISTRY: dict[str, dict[str, Any]] = {
    "atlas-gateway": {"owner_team": "edge-networking", "max_rps": 4250, "p99_latency_ms": 38, "monthly_budget_usd": 9400},
    "zephyr-cache": {"owner_team": "storage-platform", "max_rps": 9700, "p99_latency_ms": 14, "monthly_budget_usd": 6400},
    "kronos-scheduler": {"owner_team": "core-infra", "max_rps": 880, "p99_latency_ms": 185, "monthly_budget_usd": 4150},
    "helios-indexer": {"owner_team": "search-ml", "max_rps": 1640, "p99_latency_ms": 92, "monthly_budget_usd": 18750},
}

_OPS: dict[type, Any] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.UAdd: operator.pos, ast.USub: operator.neg,
}


def _eval_ast(node: ast.AST) -> float | int:
    """Recursively evaluate arithmetic AST nodes without Python eval()."""
    match node:
        case ast.Expression(body=body):
            return _eval_ast(body)
        case ast.Constant(value=int() | float() as val):
            return val
        case ast.BinOp(left=l, op=op, right=r) if type(op) in _OPS:
            return _OPS[type(op)](_eval_ast(l), _eval_ast(r))
        case ast.UnaryOp(op=op, operand=v) if type(op) in _OPS:
            return _OPS[type(op)](_eval_ast(v))
        case _:
            raise ValueError(f"Unsupported syntax: {ast.dump(node)}")


@tool
def calculator() -> Tool:
    async def execute(expression: str) -> str:
        """Evaluate an arithmetic expression safely.

        Args:
            expression: Arithmetic expression using +, -, *, /, //, %, ** (or ^ for power), e.g. "(437 * 89) - 12403".
        """
        try:
            res = _eval_ast(ast.parse(expression.strip().replace(",", "").replace("^", "**"), mode="eval"))
            return str(int(res) if isinstance(res, float) and res.is_integer() else res)
        except Exception as exc:
            return f"ToolError: Invalid expression '{expression}' ({exc})"

    return execute


@tool
def lookup_record() -> Tool:
    async def execute(service_name: str) -> str:
        """Look up configuration and SLA metadata for an internal service.

        Args:
            service_name: Internal service identifier (e.g. 'atlas-gateway', 'zephyr-cache', 'kronos-scheduler', 'helios-indexer').
        """
        key = service_name.strip().lower().strip("'\"")
        if key not in SERVICE_REGISTRY:
            return f"ToolError: Unknown service '{service_name}'. Available: {', '.join(sorted(SERVICE_REGISTRY))}"
        return json.dumps({"service": key, **SERVICE_REGISTRY[key]})

    return execute
