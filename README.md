# ML and DL Research

This repository contains machine learning, deep learning, and AI alignment research projects.

---

## 🌟 Featured Project: Mechanistic Interpretability & AI Safety

### **[Causal Circuit Mapping and Activation Steering of Evasion Intent in Trading Agents](mats_probing/)**
* **Author:** Salman Khan Pathan
* **Focus:** Reverse-engineering regulatory evasion circuits in LLMs (`Qwen2.5-0.5B`) using Linear Probing, Causal Activation Patching, Direct Logit Attribution (DLA), and Representation Engineering (PCA Activation Steering).
* **Key Findings:**
  * Intent emerges in **middle layers (Layers 6–15)** with $100\%$ probe accuracy.
  * **Late-layer MLPs (Layers 19–21)** act as the primary vocabulary writers, driving $>83\%$ of positive logit attribution.
  * **Low-Rank PCA Steering** achieves a **$4.58\times$ efficacy gain** over mean difference, successfully enforcing compliance at runtime.
  * Middle-layer steering (**Layer 12**) provides robust buffer protection against out-of-distribution language collapse.

👉 **[Read the Full Project Documentation & Methodology in `mats_probing/`](mats_probing/README.md)**

---

## 🧪 AI Safety & Agent Evaluations

### **[Parametric Memory vs. Tool-Augmented Execution (UK AISI Inspect)](inspect_tool_eval/)**
* **Focus:** Offline 3-regime ablation (`direct` vs. `cot` vs. `agent` tool-calling) on `Qwen2.5-0.5B-Instruct` using `inspect-ai`, separating parametric computation limits from agentic tool-orchestration failures.
* **Key Findings:**
  * Single-hop tool calls lift multi-step arithmetic and synthetic registry lookups from **0% → 100%** (overall accuracy **25.0% → 75.0%**).
  * Multi-hop composition (`composable` = **25.0%**) fails via premature parallel tool calls with symbolic placeholder arguments.
  * Unnecessary tool invocation on trivial queries (`control` drops **100% → 75%**) exposes small-model tool over-reliance.

👉 **[Read the Evaluation Setup & Results in `inspect_tool_eval/`](inspect_tool_eval/README.md)**
