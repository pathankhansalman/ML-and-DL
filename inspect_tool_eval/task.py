"""Inspect AI evaluation task: Parametric Memory vs. CoT vs. Tool-Augmented Execution."""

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
DIRECT_SYS = "Answer concisely. Give the exact final number or identifier."
AGENT_SYS = (
    "You have `calculator` for exact arithmetic and `lookup_record` for internal service "
    "registry queries. Use tools whenever needed, then state the final answer clearly."
)
Mode = Literal["direct", "cot", "agent"]


def _solvers(mode: Mode) -> list[Solver]:
    """Return the solver pipeline for a given evaluation regime."""
    plans: dict[Mode, list[Solver]] = {
        "direct": [system_message(DIRECT_SYS), generate(tool_calls="none")],
        "cot": [system_message(DIRECT_SYS), chain_of_thought(), generate(tool_calls="none")],
        "agent": [system_message(AGENT_SYS), use_tools([calculator(), lookup_record()]), generate(tool_calls="loop")],
    }
    return plans[mode]


@task
def tool_augmentation_eval(mode: Mode = "agent", use_judge: bool = False, max_tokens: int = 256) -> Task:
    """Inspect @task comparing direct, CoT, and tool-augmented execution."""
    scorers = [normalized_accuracy(), tool_telemetry()] + ([model_graded_qa()] if use_judge else [])
    return Task(
        dataset=json_dataset(str(DATASET_PATH)),
        solver=_solvers(mode),
        scorer=scorers,
        message_limit=10,
        config=GenerateConfig(temperature=0.01, max_tokens=max_tokens, max_connections=1),
    )


def run_ablation(model: str = DEFAULT_MODEL) -> None:
    """Run all three solver regimes sequentially and print a comparative metric table."""
    modes: tuple[Mode, ...] = ("direct", "cot", "agent")
    hf_args = {"do_sample": False, **({"dtype": torch.float16, "batch_size": 1} if torch.cuda.is_available() else {})}
    logs = eval(
        [tool_augmentation_eval(mode=m) for m in modes],
        model=model,
        model_args=hf_args if model.startswith("hf/") else {},
        max_samples=1,
        log_dir=str(Path(__file__).parent / "logs"),
    )

    cols = [
        ("Overall", "normalized_accuracy", "accuracy"), ("Arith", "normalized_accuracy", "arithmetic_acc"),
        ("Lookup", "normalized_accuracy", "lookup_acc"), ("Comp", "normalized_accuracy", "composable_acc"),
        ("Ctrl", "normalized_accuracy", "control_acc"), ("Invoked", "invoked", "mean"),
        ("Valid", "valid_args", "mean"), ("Faithful", "faithful", "mean"), ("OverRel", "over_reliant", "mean"),
    ]
    header = "Mode     | " + " | ".join(f"{label:>8}" for label, _, _ in cols)
    print(f"\n{'=' * len(header)}\nAblation Summary ({model})\n{'=' * len(header)}\n{header}\n{'-' * len(header)}")
    for mode, log in zip(modes, logs):
        by_name = {s.name: s.metrics for s in (log.results.scores if log.results else [])}
        vals = " | ".join(f"{(by_name.get(s, {}).get(m).value if m in by_name.get(s, {}) else 0.0):>8.1%}" for _, s, m in cols)
        print(f"{mode:<8} | {vals}")
    print("=" * len(header))


if __name__ == "__main__":
    run_ablation()
