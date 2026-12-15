# Inspect AI Evaluation: Parametric Memory vs. Tool-Augmented Execution

Offline evaluation suite built with [UK AISI Inspect](https://inspect.aisi.org.uk/) (`inspect-ai`) to separate **computation/memory limits** from **agentic tool-interface limits** in small language models (`Qwen/Qwen2.5-0.5B-Instruct`).

## Research Question

When a sub-1B model fails on quantitative or factual queries, is the bottleneck:
1. **Parametric / scratchpad capacity** (resolved by supplying external tools), or
2. **Agentic orchestration** (malformed tool arguments, multi-step chaining failures, or blind tool over-reliance)?

## Architecture & Inspect Primitives Showcased

| File | Responsibility | Inspect Primitives |
|---|---|---|
| `samples.jsonl` | 16-sample diagnostic benchmark across 4 categories (`arithmetic`, `lookup`, `composable`, `control`) | `json_dataset()`, `Sample.metadata` |
| `tools.py` | AST-safe arithmetic `calculator` + synthetic private registry `lookup_record` | `@tool` |
| `scorers.py` | Answer normalization, per-category breakdown, and trace-level tool diagnostics | `@scorer`, `grouped()`, `accuracy()`, multi-metric `Score(value={...})` |
| `task.py` | Parameterized 3-regime solver pipeline (`direct`, `cot`, `agent`) + optional LLM judge | `@task`, `system_message()`, `chain_of_thought()`, `use_tools()`, `generate(tool_calls=...)`, `model_graded_qa()`, `eval()` |

## Quickstart (100% Offline, Zero API Keys)

Run from `inspect_tool_eval/` using the repo's `.venv`:

```bash
# Run all 3 ablation modes (direct, cot, agent) on local FP16 GPU / CPU
python task.py

# Or run a single regime via the Inspect CLI
inspect eval task.py --model hf/Qwen/Qwen2.5-0.5B-Instruct -T mode=agent -M do_sample=False

# Optional: enable offline LLM-as-judge grading alongside deterministic scorers
inspect eval task.py --model hf/Qwen/Qwen2.5-0.5B-Instruct -T mode=agent -T use_judge=True -M do_sample=False

# Launch Inspect's interactive web log viewer to inspect message & tool-call traces
inspect view --log-dir logs
```

> **4 GB VRAM Note:** `task.py` defaults Hugging Face CUDA runs to `dtype=torch.float16`, `batch_size=1`, and `max_samples=1` so VRAM stays safely under ~3.4 GB on 4 GB GPUs (e.g., GTX 1650).

## Local Ablation Results (`hf/Qwen/Qwen2.5-0.5B-Instruct`)

| Mode | Overall | Arithmetic | Lookup | Composable | Control | Tool Invoked | Valid Args | Faithful | Over-Reliant (all / ctrl) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`direct`** | 25.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% |
| **`cot`** | 31.2% | 25.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% |
| **`agent`** | **75.0%** | **100.0%** | **100.0%** | **25.0%** | **75.0%** | 100.0% | 87.5% | 62.5% | 25.0% / 100.0% |

### Diagnostic Takeaways from Message Traces
1. **Single-hop tool use works cleanly at 0.5B:** Both `arithmetic` (0% → **100%**) and private `lookup` (0% → **100%**) are completely solved once tools are attached; verbal CoT alone barely moves arithmetic (25%).
2. **Multi-hop composition fails via parallel symbolic calls (`composable` = 25%):** Instead of waiting for `lookup_record` outputs before calling `calculator`, the 0.5B model emits all tool calls in a single turn with invented symbolic expressions like `(max_rps('atlas-gateway') + max_rps('kronos-scheduler'))`, triggering `ToolError`.
3. **Tool over-reliance degrades trivial queries (`control` drops 100% → 75%):** In `agent` mode, the 0.5B model invokes tools on **4/4 control questions** (25% of the full dataset), even hallucinating `lookup_record(service_name='atlas-japan')` when asked for the capital of Japan and trusting the resulting error over its own parametric knowledge.
