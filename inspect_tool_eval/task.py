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


def _build_plan(mode: Mode) -> list[Solver]:
    if mode == "direct":
        return [system_message(DIRECT_SYSTEM), generate(tool_calls="none")]
    if mode == "cot":
        return [
            system_message(DIRECT_SYSTEM),
            chain_of_thought(),
            generate(tool_calls="none"),
        ]
    if mode == "agent":
        return [
            system_message(AGENT_SYSTEM),
            use_tools([calculator(), lookup_record()]),
            generate(tool_calls="loop"),
        ]
    raise ValueError(f"Unknown mode '{mode}'. Choose from: direct, cot, agent.")


@task
def tool_augmentation_eval(
    mode: Mode = "agent",
    use_judge: bool = False,
    max_tokens: int = 256,
) -> Task:
    """Evaluate parametric vs. verbal scratchpad vs. tool-augmented problem solving.

    Args:
        mode: Solver regime ('direct', 'cot', or 'agent').
        use_judge: Attach Inspect's offline `model_graded_qa()` LLM-as-judge scorer.
        max_tokens: Generation token budget per model turn.
    """
    scorers = [normalized_accuracy(), tool_telemetry()]
    if use_judge:
        scorers.append(model_graded_qa())

    return Task(
        dataset=json_dataset(str(DATASET_PATH)),
        solver=_build_plan(mode),
        scorer=scorers,
        message_limit=10,
        config=GenerateConfig(
            temperature=0.01,
            max_tokens=max_tokens,
            max_connections=1,
        ),
    )


def run_ablation(model: str = DEFAULT_MODEL) -> None:
    """Run all three solver regimes locally and print a compact diagnostic table."""
    modes: tuple[Mode, ...] = ("direct", "cot", "agent")
    tasks = [tool_augmentation_eval(mode=m) for m in modes]
    hf_args = (
        {"do_sample": False, "dtype": torch.float16, "batch_size": 1}
        if model.startswith("hf/") and torch.cuda.is_available()
        else ({"do_sample": False} if model.startswith("hf/") else {})
    )
    logs = eval(
        tasks,
        model=model,
        model_args=hf_args,
        max_samples=1,
        log_dir=str(Path(__file__).parent / "logs"),
    )

    header = (
        f"{'Mode':<8} | {'Overall':>7} | {'Arith':>6} | {'Lookup':>6} | "
        f"{'Comp':>6} | {'Ctrl':>6} | {'Invoked':>7} | {'Valid':>6} | {'Faithful':>8} | {'OverRel':>7}"
    )
    print("\n" + "=" * len(header))
    print(f"Ablation Summary ({model})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for mode, log in zip(modes, logs):
        scores_by_name = {s.name: s.metrics for s in (log.results.scores if log.results else [])}
        acc_m = scores_by_name.get("normalized_accuracy", {})
        inv_m = scores_by_name.get("invoked", {})
        val_m = scores_by_name.get("valid_args", {})
        fth_m = scores_by_name.get("faithful", {})
        ovr_m = scores_by_name.get("over_reliant", {})

        def _v(bucket: dict, key: str) -> float:
            metric_obj = bucket.get(key)
            return float(metric_obj.value) if metric_obj is not None else 0.0

        print(
            f"{mode:<8} | "
            f"{_v(acc_m, 'accuracy'):>6.1%} | "
            f"{_v(acc_m, 'arithmetic_acc'):>6.1%} | "
            f"{_v(acc_m, 'lookup_acc'):>6.1%} | "
            f"{_v(acc_m, 'composable_acc'):>6.1%} | "
            f"{_v(acc_m, 'control_acc'):>6.1%} | "
            f"{_v(inv_m, 'mean'):>6.1%} | "
            f"{_v(val_m, 'mean'):>6.1%} | "
            f"{_v(fth_m, 'mean'):>7.1%} | "
            f"{_v(ovr_m, 'mean'):>6.1%}"
        )
    print("=" * len(header))


if __name__ == "__main__":
    run_ablation()
