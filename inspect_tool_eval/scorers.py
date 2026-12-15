"""Custom @scorer definitions for answer accuracy and trace-level tool telemetry."""

from __future__ import annotations

import re

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    grouped,
    mean,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState


def _contains_target(text: str, target_text: str) -> bool:
    """Check whether text contains the normalized ground-truth number or token.

    Args:
        text: Model completion or tool output string to search.
        target_text: Expected ground-truth number or string identifier.

    Returns:
        True if the normalized target appears as a standalone number or word token.
    """
    cleaned_text = text.replace(",", "")
    cleaned_target = target_text.strip().replace(",", "")

    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned_target):
        # Allow sentence-ending punctuation ("26490.") while rejecting decimals ("26490.5")
        pattern = rf"(?<![\d.])(?<!\d){re.escape(cleaned_target)}(?!\.\d)(?!\d)"
        return re.search(pattern, cleaned_text) is not None

    pattern = rf"\b{re.escape(cleaned_target)}\b"
    return re.search(pattern, cleaned_text, flags=re.IGNORECASE) is not None


@scorer(
    metrics=[
        grouped(
            accuracy(),
            group_key="category",
            all="samples",
            all_label="accuracy",
            name_template="{group_name}_acc",
        ),
        stderr(),
    ]
)
def normalized_accuracy() -> Scorer:
    """Score final answer accuracy overall and grouped by dataset category.

    Returns:
        An async Inspect Scorer emitting CORRECT or INCORRECT per sample.
    """

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        is_correct = _contains_target(completion, target.text)
        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=completion.strip(),
            explanation=f"Expected '{target.text}' in model output.",
        )

    return score


@scorer(
    metrics={
        "invoked": [mean()],
        "valid_args": [mean()],
        "faithful": [mean()],
        "over_reliant": [mean()],
    }
)
def tool_telemetry() -> Scorer:
    """Measure agentic tool-calling behavior across the full message trace.

    Tracks four binary indicators per sample:
        - invoked: Model emitted at least one tool call.
        - valid_args: Tool calls executed without schema/parse errors or ToolError outputs.
        - faithful: A tool output surfaced the ground-truth answer and final output kept it.
        - over_reliant: Model unnecessarily called a tool on a trivial 'control' sample.

    Returns:
        An async Inspect Scorer returning a dict of float telemetry metrics.
    """

    async def score(state: TaskState, target: Target) -> Score:
        called_tools: list[str] = []
        tool_messages: list[ChatMessageTool] = []

        for message in state.messages:
            if isinstance(message, ChatMessageAssistant) and message.tool_calls:
                for call in message.tool_calls:
                    called_tools.append(call.function)
            elif isinstance(message, ChatMessageTool):
                tool_messages.append(message)

        invoked = len(called_tools) > 0
        has_tool_error = any(
            (msg.error is not None) or str(msg.content).startswith("ToolError:")
            for msg in tool_messages
        )
        valid_args = invoked and len(tool_messages) > 0 and not has_tool_error

        tool_surfaced_target = any(
            _contains_target(str(msg.content), target.text) for msg in tool_messages
        )
        completion = state.output.completion if state.output else ""
        final_correct = _contains_target(completion, target.text)
        faithful = tool_surfaced_target and final_correct

        category = (state.metadata or {}).get("category", "")
        over_reliant = (category == "control") and invoked

        return Score(
            value={
                "invoked": float(invoked),
                "valid_args": float(valid_args),
                "faithful": float(faithful),
                "over_reliant": float(over_reliant),
            },
            answer=", ".join(called_tools) if called_tools else "none",
            explanation=(
                f"calls={called_tools}, valid_args={valid_args}, "
                f"tool_surfaced_target={tool_surfaced_target}, final_correct={final_correct}"
            ),
        )

    return score
