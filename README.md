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
- **Self-Awareness Manifest:** [`OPENCORTEX_SELF.md`](OPENCORTEX_SELF.md) gives OpenCortex a compact, evidence-grounded `SELF_CARD` so it knows exactly what it is, its measured scores, and its real limitations.

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Query / 1M+ Token Archive"] --> CLI["src/interact.py"]
    CLI --> M1["Mark-I: Tri-Memory"]
    CLI --> M3["Mark-III: SymPy / Python / Z3"]
    CLI --> M4["Mark-IV: Learn-to-Tool"]
    CLI --> M5["Mark-V.1: Data Triage"]
    CLI --> M6["Mark-VI: Virtual Context OS"]
    M1 & M3 & M4 & M5 & M6 --> NB["Frozen Nanbeige4.3-3B-Q4_K_M\n(ctx=4096, q8_0 KV, < 5 GB RAM)"]
```

Deep technical breakdown → [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Measured Results *(100% Frozen `Nanbeige4.3-3B-Q4_K_M`, Zero LoRA, `< 5 GB` RAM)*

### Architectural Suites
| Benchmark | Baseline | OpenCortex | Key Telemetry | Report |
|---|---:|---:|---|---|
| **Active Seeking** | `33.3%` solo | **`91.7%`** | `0` contaminations, `4.45 GB` | [MARK1_SEEKER_REPORT.md](results/MARK1_SEEKER_REPORT.md) |
| **Counterfactual Override** | `0/7` solo | **`16/16 (100.0%)`** | `0/18` prior leaks, `4.83 GB` | [COUNTERFACTUAL_REPORT.md](results/COUNTERFACTUAL_REPORT.md) |
| **Learn-to-Tool (9 unseen APIs)** | — | **`3/3` + `6/6`** | `40/40` reuse (`85%` 0-LLM, `83–91 ms`); messy `15/15` (`83–137 ms`) | [MARK4_REPORT.md](results/MARK4_REPORT.md), [MARK4_MESSY_REPORT.md](results/MARK4_MESSY_REPORT.md) |
| **Blind Real-Life Prose v2** | `4/8 (50.0%)` Naive RAG | **`7/8 (87.5%)` audited** | `0` bad/scam/contam leaks, `−70.9%` ctx tok, `4.549 GB` | [REALLIFE_V2_REPORT.md](results/REALLIFE_V2_REPORT.md) |
| **1M-Token Virtual Context OS** (`1.06M` unique tok, `ctx=4096`) | `5/10 (50.0%)` Naive BM25 (`1` inj leak) | **`7/10` raw / `8/10` composite\*** | `0` inj leaks, `max_pt=2,685t`, `3–98 ms` syscalls, `4.59–4.98 GB` | [MILLION_CTX_REPORT.md](results/MILLION_CTX_REPORT.md) |

*\*Composite re-tested `mc_06, mc_09, mc_10` after removing the literal `CODE=` prompt placeholder and fixing newline syscall parsing; raw first-pass remains `7/10 = 70.0%`.*

### Official Public LLM Benchmarks — Full Unmodified Splits (`Kaggle 2× Tesla T4`, `3.15 GB` VRAM, Frozen 3B)
| Benchmark | Split / `n` | Solo Frozen 3B | **OpenCortex (+ Tools)** | Latency / Power |
|---|---|---:|---:|---|
| **ARC-Challenge** | `test` (**`1,172 / 1,172`**) | **`86.4%`** (CI `84.4–88.3%`) | — *(closed-book)* | `p50=0.11s`, `63.9 W`, `0.0021 Wh/q` |
| **MMLU (0-shot)** | `all/test` (**`14,042 / 14,042`**) | **`66.9%` micro / `68.18%` macro** (CI `66.1–67.7%`) | — *(closed-book)* | `p50=0.13s`, `64.0 W`, `0.0029 Wh/q` |
| **MMLU (5-shot)** | `all/test` (**`14,042 / 14,042`**) | `53.1%` micro / `55.03%` macro\* | — *(closed-book)* | `p50=0.12s`, `66.8 W`, `0.0031 Wh/q` |
| **GSM8K** | `main/test` (`1,319` Solo / `1,266` OC\*\*) | **`83.9%`** (`1,107/1,319`, `CI 81.8–85.8%`) | `80.5%` (`1,019/1,266`, **`−51.3%` tok, `−48.1%` time, `~−50%` Wh/q**\*\*\*) | `p50: 10.95s → 4.67s` |
| **HumanEval** | `pass@1` (**`164 / 164`**) | **`81.1%`** (`133/164`, `CI 74.4–86.4%`) | `60.4%` (`99/164` — wrapper regressed\*\*\*\*) | `p50: 6.06s → 9.93s` |

*\*5-shot raw Q/A inside chat template triggered `51.9%` `D`-bias (`7,292/14,042` predicted `D`).*  
*\*\*Shard 0 hit the `240`-min wall timer cleanly at `607/660` (`53` left); paired `n=1,266`: Solo `83.81%` vs OC `80.49%` (`103` OC-only flips, `145` Solo-only).*  
*\*\*\*Forensic bug found: `_extract_gsm8k_pred` grabbed the **first** number in multi-number `PYTHON_OK` stdout (`33` failures had `gold` as the **last** number, `11` directly inside `LOOP_GUARD`).*  
*\*\*\*\*Multi-turn `PYTHON:/ANSWER:` wrapper hurt HumanEval when `tool==0` (`69/128 = 53.9%`), whereas non-truncated `tool>0` passed `30/31 = 96.8%` (selection bias caveat).*  
Full Kaggle v4 report & forensic breakdown → [`results/KAGGLE_V4_FULL_REPORT.md`](results/KAGGLE_V4_FULL_REPORT.md) · Report index → [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)

---

## Quick Start (Laptop: 8 GB RAM+)

### 1. Clone & Install Python Dependencies
```bash
git clone https://github.com/ppanksm/opencortex.git
cd opencortex
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install numpy faiss-cpu requests scipy pytest sympy z3-solver datasets
pytest -q                       # 27 unit tests (no model required)
```

### 2. Add `llama-server` (`b13368`) & Models
- Download the `llama.cpp` **`b13368`** release matching your OS/CPU/GPU from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) and place `llama-server` (or `llama-server.exe` + `.dll`s on Windows) into `./bin/`.
- Download GGUFs into `./models/`:
  - **Required (`~2.7 GB`):** [`Nanbeige4.3-3B-Q4_K_M.gguf`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf)
  - **Optional (`~24 MB`, for `/mode memory`):** [`all-MiniLM-L6-v2-Q8_0.gguf`](https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q8_0.gguf)

### 3. Run the Unified CLI (`src/interact.py`)
```bash
python3 src/interact.py                                       # Grounded chat (/self loads OPENCORTEX_SELF.md)
python3 src/interact.py --mode tools                          # Exact SymPy CALC + Python sandbox
python3 src/interact.py --mode docs --load ./my_notes_folder  # 1M+ token Virtual Context OS in ctx=4096
python3 src/interact.py --mode docs --ask "Count E-7412"      # One-shot query
```
*(Slash commands inside chat: `/mode chat|tools|docs|memory`, `/load <path>`, `/grep <text>`, `/scan <tok> | filter=W | agg=sum`, `/teach S | p | o`, `/think on|off`, `/mem`, `/self`, `/help`, `/exit`.)*

### 4. Run Full Unmodified Public Benchmarks on Kaggle (`T4 x2`)
Open [`kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb`](kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb) on Kaggle with **Accelerator: GPU T4 x2** and **Internet: ON** to run full `ARC-C (1,172)`, `MMLU (14,042)`, `GSM8K (1,319)`, and `HumanEval (164)` with `grammar1` zero-truncation MCQ scoring and `nvidia-smi` VRAM/Watt/`Wh/query` telemetry.

---

## Honest Limits & Scope of Improvement
Tracked transparently in [`OPENCORTEX_SELF.md`](OPENCORTEX_SELF.md):
- **Not AGI / not "super intelligence"** — still bounded by frozen 3B reasoning depth.
- **P0 Fixes:** Unit/decimal gate before `CALC` (`v2_08_ac`, `mc_10_cross_doc_calc`), `[EXACT_ID_ABSENT]` gate in `virtual_context.py` (`mc_09_absence_proof`), duplicate-`CALC` `LOOP_GUARD` in `src/interact.py`, and warn-only coding Skeptic Critic.
- **P1 Evidence:** Full unmodified public benchmark sweep on Kaggle T4/2×T4 (`±1–2%` CIs) + strictly blind v2 `1M`-token archive.
- **P2 Architecture (Mark-VII):** Checkpointable multi-hour task tree + compressed failure ledger + scaling `benchmarks/meta_lora_dataset.jsonl` (`12 → 200–500` synthetic traces) for Kaggle QLoRA A/B.

## License
Apache License 2.0 — see [`LICENSE`](LICENSE). All active models are open-weight / Apache-2.0.
