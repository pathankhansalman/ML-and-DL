"""Inspect AI evaluation task: Parametric Memory vs. CoT vs. Tool-Augmented Execution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from inspect_ai import Task, eval, task
from inspect_ai.dataset import json_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import model_graded_qa
from inspect_ai.solver import Solver, chain_of_thought, generate, system_message, use_tools

from scorers import normalized_accuracy, tool_telemetry
from tools import calculator, lookup_record

DATASET_PATH = Path(__file__).parent / "samples.jsonl"
DEFAULT_MODEL = "hf/Qwen/Qwen2.5-0.5B-Instruct"

DIRECT_SYSTEM = (
    "Answer the user's question concisely. Give the exact final number or identifier."
)
AGENT_SYSTEM = (
    "You have access to `calculator` for exact arithmetic and `lookup_record` for "
    "internal service registry queries. Call tools whenever exact computation or "
    "internal records are needed, then state the final answer clearly."
)

Mode = Literal["direct", "cot", "agent"]

SUMMARY_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("Overall", "normalized_accuracy", "accuracy"),
    ("Arith", "normalized_accuracy", "arithmetic_acc"),
    ("Lookup", "normalized_accuracy", "lookup_acc"),
    ("Comp", "normalized_accuracy", "composable_acc"),
    ("Ctrl", "normalized_accuracy", "control_acc"),
    ("Invoked", "invoked", "mean"),
    ("Valid", "valid_args", "mean"),
    ("Faithful", "faithful", "mean"),
    ("OverRel", "over_reliant", "mean"),
)


def _build_solvers(mode: Mode) -> list[Solver]:
    """Build the ordered solver pipeline for a given evaluation regime.

    Args:
        mode: Evaluation regime ('direct', 'cot', or 'agent').

    Returns:
        Ordered list of Inspect Solver callables.

    Raises:
        KeyError: If mode is not one of 'direct', 'cot', or 'agent'.
    """
    plans: dict[Mode, list[Solver]] = {
        "direct": [
            system_message(DIRECT_SYSTEM),
            generate(tool_calls="none"),
        ],
        "cot": [
            system_message(DIRECT_SYSTEM),
            chain_of_thought(),
            generate(tool_calls="none"),
        ],
        "agent": [
            system_message(AGENT_SYSTEM),
            use_tools([calculator(), lookup_record()]),
            generate(tool_calls="loop"),
        ],
    }
    return plans[mode]


@task
def tool_augmentation_eval(
    mode: Mode = "agent",
    use_judge: bool = False,
    max_tokens: int = 256,
) -> Task:
    """Create the Inspect Task comparing parametric, CoT, and tool-augmented solving.

    Args:
        mode: Solver regime ('direct', 'cot', or 'agent').
        use_judge: Whether to attach Inspect's `model_graded_qa()` LLM-as-judge scorer.
        max_tokens: Maximum tokens generated per assistant turn.

    Returns:
        Configured Inspect Task instance ready for `inspect eval` or `eval()`.
    """
    scorers = [normalized_accuracy(), tool_telemetry()]
    if use_judge:
        scorers.append(model_graded_qa())

    return Task(
        dataset=json_dataset(str(DATASET_PATH)),
        solver=_build_solvers(mode),
        scorer=scorers,
        message_limit=10,
        config=GenerateConfig(
            temperature=0.01,
            max_tokens=max_tokens,
            max_connections=1,
        ),
    )


def run_ablation(model: str = DEFAULT_MODEL) -> None:
    """Run all three solver regimes sequentially and print a comparative summary table.

    Defaults Hugging Face CUDA models to float16 and batch size 1 so peak VRAM stays
    within 4 GB GPUs.

    Args:
        model: Inspect model identifier (e.g. 'hf/Qwen/Qwen2.5-0.5B-Instruct').
    """
    modes: tuple[Mode, ...] = ("direct", "cot", "agent")
    tasks = [tool_augmentation_eval(mode=m) for m in modes]

    model_args: dict[str, object] = {}
    if model.startswith("hf/"):
        model_args["do_sample"] = False
        if torch.cuda.is_available():
            model_args["dtype"] = torch.float16
            model_args["batch_size"] = 1

    logs = eval(
        tasks,
        model=model,
        model_args=model_args,
        max_samples=1,
        log_dir=str(Path(__file__).parent / "logs"),
    )

    header = "Mode     | " + " | ".join(f"{label:>8}" for label, _, _ in SUMMARY_COLUMNS)
    rule = "=" * len(header)
    print(f"\n{rule}\nAblation Summary ({model})\n{rule}\n{header}\n{'-' * len(header)}")

    for mode, log in zip(modes, logs):
        scores_by_name = {
            score.name: score.metrics
            for score in (log.results.scores if log.results else [])
        }
        formatted_cells: list[str] = []
        for _, scorer_name, metric_key in SUMMARY_COLUMNS:
            metric_obj = scores_by_name.get(scorer_name, {}).get(metric_key)
            value = float(metric_obj.value) if metric_obj is not None else 0.0
            formatted_cells.append(f"{value:>8.1%}")
        print(f"{mode:<8} | " + " | ".join(formatted_cells))

    print(rule)


if __name__ == "__main__":
    run_ablation()
