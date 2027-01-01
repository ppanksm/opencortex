# OpenCortex

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![RAM Budget](https://img.shields.io/badge/RAM-%3C_5_GB-orange.svg)](#measured-results)
[![Runtime](https://img.shields.io/badge/Runtime-llama.cpp_b13368-informational.svg)](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)

**Decoupled, open-weight, sovereign cognitive architecture running under 5 GB RAM** on consumer laptops and free Kaggle T4/P100 GPUs — built around **100% frozen [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)** (`2.7 GiB`, looped `num_loops: 2`) plus on-demand `all-MiniLM-L6-v2-Q8_0.gguf` (`24 MB`).

> **Core Principle:** *jo jis kaam mein fit baithe, wahi wahan* — separate **intelligence** from **memorized knowledge**. Keep weights frozen and small; keep facts, documents, tool registries, and skills in editable local files you own. Swapping the base model loses zero memory.

---

## Key Capabilities
- **Mark-I — Tri-Memory & Active Epistemic Seeking:** SQLite semantic triples + FAISS episodic logs + Markdown playbooks + live `/teach` zero-retraining updates + counterfactual override.
- **Mark-III — Symbolic Precision & Skills:** SymPy `CALC`, sandboxed Python, Z3 solver, BFS graph walk, `AUTO_BACKTRACK`, and `SkillLibrary`.
- **Mark-IV — Learn-to-Tool:** Classifies `ONE_TIME` vs `REUSABLE`, sanitizes untrusted API docs, synthesizes AST-sandboxed Python tools, runs smoke/404 self-debug tests, and reuses tools with **0 LLM calls in `83–137 ms`** (`953×–3,415×` faster than recompiling).
- **Mark-V.1 — Active Data Triage:** Hybrid BM25 + embeddings, HTML boilerplate stripping, injection/entity/variant/person-name hard gates, authority/freshness superseding, `[CONFLICT]` surfacing, and `FAST_ABSTAIN`.
- **Mark-VI — Virtual Context OS (`1M+` tokens in `4K` window):** Treats `ctx=4096` as L1 registers over disk-backed SQLite FTS5 (`L3`) + `~219`-token digest map (`L2`) + pinned verified evidence ledger (`L1`) with `O(1)`-RAM `GREP` / `MAP_SCAN` syscalls (`3–98 ms` over `1.06M` unique tokens).
- **Unified Auto-Router ([`src/unified_cortex.py`](src/unified_cortex.py)):** Deterministic 0-LLM router connecting **Mark-IV tools → Mark-I/III memory → Mark-VI docs → Mark-III math/code/Z3 → `SELF_CHAT` → `CHAT_GENERAL`** (labeled `frozen_weights_only` when no tool/doc/memory matches).
- **Self-Awareness Manifest:** [`OPENCORTEX_SELF.md`](OPENCORTEX_SELF.md) gives OpenCortex a compact, evidence-grounded `SELF_CARD` so it knows exactly what it is, its measured scores, and its real limitations.

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Query / API Doc / 1M+ Token Archive"] --> CLI["src/interact.py (--mode auto)"]
    CLI --> R["src/unified_cortex.py\n(0-LLM Deterministic Router)"]
    R --> M4["Mark-IV: Learn-to-Tool"]
    R --> M1["Mark-I/III: Tri-Memory + Graph"]
    R --> M6["Mark-VI: Virtual Context OS\n(+ Mark-V.1 Triage)"]
    R --> M3["Mark-III: SymPy / Python / Z3 / Critic"]
    R --> CH["Self-Card / Weights-Only Chat"]
    M1 & M3 & M4 & M6 & CH --> NB["Frozen Nanbeige4.3-3B-Q4_K_M\n(ctx=4096, q8_0/f16 KV, < 5 GB RAM)"]
```

Deep technical breakdown → [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Measured Results *(100% Frozen `Nanbeige4.3-3B-Q4_K_M`, Zero LoRA, `< 5 GB` RAM)*

### Complete Architectural Suites (`Kaggle Tesla T4`, `2.8–4.0 GB` VRAM, Frozen 3B — [`v5`](results/OPENCORTEX_COMPLETE_GPU_REPORT.md) · [`v6`](results/V6_FIX_VERIFY_REPORT.md))
| Benchmark | Baseline | **OpenCortex (T4 GPU)** | Key Telemetry | Report |
|---|---:|---:|---|---|
| **Mark-I Active Seeking** (`n=12` + teach) | `33.3%` solo | **`12/12 (100.0%)`** `cache=ON` | `LEARN=PASS`, `0` contam, `p50=7.93s`, `2.96 GB` | [OPENCORTEX_COMPLETE_GPU_REPORT.md](results/OPENCORTEX_COMPLETE_GPU_REPORT.md) |
| **Mark-I Counterfactual** (`n=18`) | `0/18 (0.0%)` | **`17/18 (94.4%)`** | `0 PRIOR_LEAK`, `p50: 10.90s → 5.55s`, `2.97 GB` | [COUNTERFACTUAL_REPORT.md](results/COUNTERFACTUAL_REPORT.md) |
| **Mark-III Symbolic+Z3+Skills** (`n=8`) | — | **`5/8 (62.5%)`** *(v6)* | `m3_d2_cod` **PASS**, `0` contam, `p50=27.46s`, `3.99 GB` | [V6_FIX_VERIFY_REPORT.md](results/V6_FIX_VERIFY_REPORT.md) |
| **Mark-IV Learn-to-Tool** (`3` unseen APIs) | — | **`3/3` Att-1**, **`40/40` reuse** (`34` 0-LLM) | `sec=4/4`, `164–178 ms`, `97–112×` vs compile | [MARK4_REPORT.md](results/MARK4_REPORT.md) |
| **Mark-IV.2 Messy 6-API** | — | **`6/6 (100.0%)`**, **`15/15` 0-LLM reuse** | `HONESTY=PASS`, `153–220 ms`, `93–193×` | [MARK4_MESSY_REPORT.md](results/MARK4_MESSY_REPORT.md) |
| **Mark-V.1 Structured Triage** (`n=10`) | `2/10 (20.0%)` | **`10/10 (100.0%)`** | `bad=0`, `inj=0`, `ctx −80.8%`, `p50=1.89s` | [MARK5_REPORT.md](results/MARK5_REPORT.md) |
| **Mark-V.1 Blind Real-Life v2** (`n=8`) | `3/8 (37.5%)` | **`8/8 (100.0%)`** *(audited)* | `bad=0`, `inj=0`, `ctx −68.2%`, `p50=3.00s` | [REALLIFE_V2_REPORT.md](results/REALLIFE_V2_REPORT.md) |
| **Mark-VI `1M`-Token Virtual Ctx** (`1.20M` tok, `ctx=4096`) | `5/10 (50.0%)` | **`9/10 (90.0%)`** | `pmax=2,486t`, **`775.6×`**, `inj_leak=0`, `57–116 ms` | [MILLION_CTX_REPORT.md](results/MILLION_CTX_REPORT.md) |

### Official Public LLM Benchmarks — Full Unmodified Splits (`Kaggle 2× Tesla T4`, `2.8–3.2 GB` VRAM, Frozen 3B)
| Benchmark | Split / `n` | Solo Frozen 3B (`v4`) | **OpenCortex (+ Tools, `v5`/`v6`)** | Latency / Tokens |
|---|---|---:|---:|---|
| **ARC-Challenge** | `test` (**`1,172 / 1,172`**) | **`86.4%`** (CI `84.4–88.3%`) | — *(closed-book)* | `p50=0.11s`, `0.0021 Wh/q` |
| **MMLU (0-shot)** | `all/test` (**`14,042 / 14,042`**) | **`66.9%` micro / `68.18%` macro** (CI `66.1–67.7%`) | — *(closed-book)* | `p50=0.13s`, `0.0029 Wh/q` |
| **MMLU (5-shot)** | `all/test` (**`14,042 / 14,042`**) | `53.1%` micro / `55.03%` macro\* | — *(closed-book)* | `p50=0.12s`, `0.0031 Wh/q` |
| **HumanEval** | `pass@1` (**`164 / 164`**) | `81.1%` (`133/164`, `max=512`) | **`84.8%`** (`v5`, `139/164`, `CI 78.5–89.5%`\*\*) | `p50=7.98s`, `41,762` tok |
| **GSM8K** | `main/test` (**`1,319 / 1,319`**) | `83.9%` (`1,107/1,319`, `452,209t`) | **`85.1%`** (`v6`, `1,122/1,319`, **`−47.0%` tok**\*\*\*) | **`p50: 10.95s → 6.25s`** (`−42.9%`) |

*\*5-shot raw Q/A inside chat template triggered `51.9%` `D`-bias (`7,292/14,042` predicted `D`).*  
*\*\*Up `+24.4 pp` from v4's regressive wrapper (`60.4%`); `7` wins over v4 Solo (`2` doctest/syntax repairs, `2` `max_tokens=768` vs `512`, `3` drift) vs `1` loss (`McNemar p=0.0703`).*  
*\*\*\*Restoring labeled Python CoT prints + removing stale Step-1 `Emit ANSWER:` anchors jumped `v5 77.6% → v6 85.1%` (`+7.43 pp`, `+98` items, exact McNemar **`p < 0.000001`**); vs v4 Solo `83.9%` (`+1.14 pp`, `p=0.3485` — parity/edge at `239,783` vs `452,209` tokens, `−47.0%`).*  
Full reports → [`V6_FIX_VERIFY_REPORT.md`](results/V6_FIX_VERIFY_REPORT.md) · [`OPENCORTEX_COMPLETE_GPU_REPORT.md`](results/OPENCORTEX_COMPLETE_GPU_REPORT.md) · [`KAGGLE_V4_FULL_REPORT.md`](results/KAGGLE_V4_FULL_REPORT.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)

---

## Quick Start (Laptop: 8 GB RAM+)

### 1. Clone & Install Python Dependencies
```bash
git clone https://github.com/ppanksm/opencortex.git
cd opencortex
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install numpy faiss-cpu requests scipy pytest sympy z3-solver datasets
pytest -q                       # 38 unit tests (no model required)
```

### 2. Add `llama-server` (`b13368`) & Models
- Download the `llama.cpp` **`b13368`** release matching your OS/CPU/GPU from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) and place `llama-server` (or `llama-server.exe` + `.dll`s on Windows) into `./bin/`.
- Download GGUFs into `./models/`:
  - **Required (`~2.7 GB`):** [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf)
  - **Optional (`~24 MB`, lazy-loaded for memory routing):** [`all-MiniLM-L6-v2-Q8_0.gguf`](https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q8_0.gguf)

### 3. Run the Unified CLI (`src/interact.py`)
```bash
python3 src/interact.py                                       # Unified /mode auto (default across Mark-I to Mark-VI)
python3 src/interact.py --load ./my_notes_folder              # Auto-routes doc hits to Mark-VI Virtual Context OS
python3 src/interact.py --mode tools                          # Force exact SymPy CALC + Python sandbox
python3 src/interact.py --load ./notes.md --ask "Summarize"   # One-shot query with route + provenance trace
```
*(Slash commands inside chat: `/mode auto|chat|tools|docs|memory`, `/tools`, `/api <doc> | <req>`, `/load <path>`, `/grep <text>`, `/scan <tok> | filter=W | agg=sum`, `/teach S | p | o`, `/think on|off`, `/mem`, `/self`, `/help`, `/exit`.)*

### 4. Run Full Unmodified Public Benchmarks on Kaggle (`T4 x2`)
Open [`kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb`](kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb) or [`kaggle/OpenCortex_Complete_Suite_Kaggle_T4.ipynb`](kaggle/OpenCortex_Complete_Suite_Kaggle_T4.ipynb) on Kaggle with **Accelerator: GPU T4 x2** and **Internet: ON**.

---

## Honest Limits & Scope of Improvement
Tracked transparently in [`OPENCORTEX_SELF.md`](OPENCORTEX_SELF.md):
- **Not AGI / not "super intelligence"** — still bounded by frozen 3B reasoning depth (without ingested docs, `CHAT_GENERAL` can hallucinate niche topics).
- **P0 Remaining:** Mark-III generic Z3/SymPy hints (`Eq`/`Unequal` vs `==`/`!=`, `solve` dict `KeyError: 0`), Kaggle GPU re-run for `66be4d9` + `4aca706`, and multi-turn MMLU `5-shot` formatting test (`D`-bias).
- **P1 Evidence:** Blind mixed auto-router eval + blind v2 `1M`-token archive sweep (`n=50+`).
- **P2 Architecture (Mark-VII):** Checkpointable multi-hour task tree + compressed failure ledger + scaling `benchmarks/meta_lora_dataset.jsonl` (`12 → 200–500` synthetic traces) for Kaggle QLoRA A/B.

## License
Apache License 2.0 — see [`LICENSE`](LICENSE). All active models are open-weight / Apache-2.0.
