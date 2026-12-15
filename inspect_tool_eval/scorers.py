"""Custom @scorer and @metric definitions for answer accuracy and tool telemetry."""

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


def _contains_target(completion: str, target_text: str) -> bool:
    """Match normalized numbers (ignoring commas/trailing periods) or exact word tokens."""
    cleaned_completion = completion.replace(",", "")
    cleaned_target = target_text.strip().replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned_target):
        # Allow sentence-ending period (e.g. "is 26490.") while rejecting decimals ("26490.5")
        pattern = rf"(?<![\d.])(?<!\d){re.escape(cleaned_target)}(?!\.\d)(?!\d)"
        return re.search(pattern, cleaned_completion) is not None
    pattern = rf"\b{re.escape(cleaned_target)}\b"
    return re.search(pattern, cleaned_completion, flags=re.IGNORECASE) is not None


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
    """Deterministic scorer handling comma-formatted numbers and exact entity tokens."""

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        matched = _contains_target(completion, target.text)
        return Score(
            value=CORRECT if matched else INCORRECT,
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
    """Diagnose agentic tool-use behavior across message traces.

    - invoked: 1.0 if at least one tool call was emitted by the model.
    - valid_args: 1.0 if tool calls were made AND none returned a ToolError/parse error.
    - faithful: 1.0 if a tool output actually contained the ground-truth target AND the final answer preserved it.
    - over_reliant: 1.0 if a 'control' item unnecessarily triggered a tool call.
    """

    async def score(state: TaskState, target: Target) -> Score:
        tool_calls = [
            tc
            for msg in state.messages
            if isinstance(msg, ChatMessageAssistant) and msg.tool_calls
            for tc in msg.tool_calls
        ]
        tool_msgs = [
            msg for msg in state.messages if isinstance(msg, ChatMessageTool)
        ]

        invoked = len(tool_calls) > 0
        has_error = any(
            (msg.error is not None) or str(msg.content).startswith("ToolError:")
            for msg in tool_msgs
        )
        valid_args = invoked and len(tool_msgs) > 0 and not has_error

        tool_surfaced_target = any(
            _contains_target(str(msg.content), target.text) for msg in tool_msgs
        )
        completion = state.output.completion if state.output else ""
        final_correct = _contains_target(completion, target.text)
        faithful = tool_surfaced_target and final_correct

        category = (state.metadata or {}).get("category", "")
        over_reliant = (category == "control") and invoked

        called_names = [tc.function for tc in tool_calls]
        return Score(
            value={
                "invoked": 1.0 if invoked else 0.0,
                "valid_args": 1.0 if valid_args else 0.0,
                "faithful": 1.0 if faithful else 0.0,
                "over_reliant": 1.0 if over_reliant else 0.0,
            },
            answer=", ".join(called_names) if called_names else "none",
            explanation=(
                f"calls={called_names}, valid_args={valid_args}, "
                f"tool_surfaced_target={tool_surfaced_target}, final_correct={final_correct}"
            ),
        )

    return score
