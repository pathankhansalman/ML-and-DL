"""Custom @scorer definitions for answer accuracy and trace-level tool telemetry."""

import re

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, grouped, mean, scorer, stderr
from inspect_ai.solver import TaskState


def _matches(text: str, target: str) -> bool:
    """Match normalized numbers (ignoring commas/trailing periods) or exact word tokens."""
    text, target = text.replace(",", ""), target.strip().replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", target):
        return re.search(rf"(?<![\d.])(?<!\d){re.escape(target)}(?!\.\d)(?!\d)", text) is not None
    return re.search(rf"\b{re.escape(target)}\b", text, flags=re.IGNORECASE) is not None


@scorer(
    metrics=[
        grouped(accuracy(), group_key="category", all="samples", all_label="accuracy", name_template="{group_name}_acc"),
        stderr(),
    ]
)
def normalized_accuracy() -> Scorer:
    """Deterministic scorer matching normalized numbers and exact entity tokens."""
    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        return Score(
            value=CORRECT if _matches(completion, target.text) else INCORRECT,
            answer=completion.strip(),
            explanation=f"Expected '{target.text}'.",
        )

    return score


@scorer(metrics={k: [mean()] for k in ("invoked", "valid_args", "faithful", "over_reliant")})
def tool_telemetry() -> Scorer:
    """Diagnose tool invocation, argument validity, output faithfulness, and control over-reliance."""

    async def score(state: TaskState, target: Target) -> Score:
        calls = [tc.function for m in state.messages if isinstance(m, ChatMessageAssistant) and m.tool_calls for tc in m.tool_calls]
        tool_msgs = [m for m in state.messages if isinstance(m, ChatMessageTool)]
        completion = state.output.completion if state.output else ""

        invoked = bool(calls)
        valid_args = invoked and bool(tool_msgs) and not any(m.error or str(m.content).startswith("ToolError:") for m in tool_msgs)
        faithful = any(_matches(str(m.content), target.text) for m in tool_msgs) and _matches(completion, target.text)
        over_reliant = ((state.metadata or {}).get("category") == "control") and invoked

        return Score(
            value={"invoked": float(invoked), "valid_args": float(valid_args), "faithful": float(faithful), "over_reliant": float(over_reliant)},
            answer=", ".join(calls) or "none",
            explanation=f"calls={calls}, valid={valid_args}, faithful={faithful}",
        )

    return score
