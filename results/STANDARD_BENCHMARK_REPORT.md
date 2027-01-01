# OpenCortex Standard Public LLM Benchmark Report

> **Update (2027-01-01):** Full unmodified public benchmark sweeps on **Kaggle `2× Tesla T4`** (`32,169+` rows, `3.15 GB` VRAM, frozen 3B) are now complete — see [`KAGGLE_V4_FULL_REPORT.md`](KAGGLE_V4_FULL_REPORT.md). The tables below are kept as the historical `n=80` CPU-only baseline.

- **Date:** 2026-12-30
- **System:** **OpenCortex** on 100% frozen **`Nanbeige4.3-3B-Q4_K_M.gguf`** (`2.7 GiB`, looped transformer `num_loops: 2`, Apache-2.0) — zero LoRA, zero retraining, zero weight modification.
- **Runtime & Hardware:** `llama.cpp v1.2.0-dev (b13368)`, `4`-vCPU Intel Xeon Platinum 8581C (CPU-only, no GPU), `ctx=4096`, `kv_cache=q8_0`, greedy decoding (`temperature=0.0`, `seed=42`), `enable_thinking=False`.
- **Official Public Datasets (unmodified test splits, fixed `seed=42` subsets, SHA-256 locked in `benchmarks/official/SHA256SUMS_OFFICIAL.txt` — all `OK`):**
  - `HumanEval.jsonl.gz` (`openai/human-eval`, 164 total → `humaneval_15.json`, first `10` evaluated paired)
  - `gsm8k_25.json` (`openai/gsm8k`, `main/test`, 1,319 total → first `10` evaluated paired)
  - `arc_c_30.json` (`allenai/ai2_arc`, `ARC-Challenge/test`, 1,172 total → `30` evaluated)
  - `mmlu_30.json` (`cais/mmlu`, `all/test`, 14,042 total → `30` evaluated)
- **Honest Scope Disclosure:** These are **fixed-seed subsets (`n=80` official items evaluated)** due to 4-core CPU throughput (`~3.7 tok/s`), **NOT** full 14,042-item / 1,319-item / 164-item leaderboard sweeps. Wilson 95% confidence intervals are reported for every single score.

---

## 1. Main Official Benchmark Results (Exact Same Frozen `Nanbeige4.3-3B-Q4_K_M`)

| Benchmark | Split / `n` | Protocol | Solo Frozen 3B | **OpenCortex (+ Tools)** | Delta | p50 Latency | Total Tokens | Peak HWM RAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **ARC-Challenge** | `test` (`n=30` / 1,172) | 0-shot MCQ, `max=24` | **`27/30 = 90.0%`** (CI `74.4–96.5%`) | — *(closed-book MCQ)* | — | `3.75s` | `204` | `4.605 GB` |
| **MMLU (all)** | `test` (`n=30` / 14,042) | 0-shot MCQ, `max=24` | **`21/30 = 70.0%`** (CI `52.1–83.3%`)\* | — *(closed-book MCQ)* | — | `5.89s` | `352` | `4.767 GB` |
| **GSM8K** | `test` (`n=10` / 1,319) | Exact numeric match | `8/10 = 80.0%` (CI `49.0–94.3%`) | **`9/10 = 90.0%`** (CI `59.6–98.2%`) | **+10.0 pp** | `92.29s` → **`73.54s`** (`−20.3%`) | `4,120` → **`3,380`** (`−18.0%`) | **`4.460 GB`** |
| **HumanEval** | `test` (`n=10` / 164) | Official `pass@1` `check()` | `9/10 = 90.0%` (CI `59.6–98.2%`) | **`9/10 = 90.0%`** (CI `59.6–98.2%`)\*\* | `+0.0 pp` | `34.72s` → `58.51s` | `1,581` → `2,646` | **`4.492 GB`** |

- \*`MMLU` transparency note: **`7/9`** misses (`mmlu_1084` CS, `4386/4422` math, `8751/9125/9292` moral scenarios, `10485` accounting) produced empty `pred=` because the model started explaining and hit **`max_tokens=24`**. On the 23 items where it emitted a choice letter, it scored **`21/23 = 91.3%`**. Official score stays strictly **`21/30 = 70.0%`**.
- \*\*`HumanEval` transparency note: `OpenCortex` flipped `HumanEval/163` (`FAIL → PASS`, `tl=0` — framing effect, not Python retry), regressed `HumanEval/139` (`PASS → FAIL`, `tl=0` — skipped Python), and hit **`4/4 = 100.0%`** on the 4 items where it actually executed Python (`HumanEval/28, 35, 26, 22`).

---

## 2. Published 3B Reference Context *(NOT Apples-to-Apples!)*

External published scores below are included **solely for rough scale context** — they use **full datasets, BF16 weights, and different shot counts / thinking modes**, NOT our `Q4_K_M`, 0-shot, `enable_thinking=False`, fixed-subset protocol:

| Model (Published Source) | MMLU | GSM8K | ARC-Challenge | HumanEval |
|---|---:|---:|---:|---:|
| `Llama-3.2-3B-Instruct` ([Meta card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) / [summary](https://localaimaster.com/models/llama-3-2-3b)) | `63.4%` (5-shot) | `77.7%` (8-shot CoT) | `78.6%` (0-shot) | — |
| `Qwen2.5-3B` / `3B-Instruct` ([Qwen2.5 report](https://arxiv.org/html/2412.15115v2) / [summary](https://www.emergentmind.com/topics/qwen2-5-3b-instruct-model)) | `65.6%` (5-shot) | `79.1%` (base) / up to `86.7%` | — | `42.1%` (base) / `74.4%` (Instruct) |
| `Nanbeige4.3-3B` ([model card](https://aiweekly.co/alerts/nanbeige-ships-3b-model-trained-via-on-policy-distillation), BF16) | — | — | — | *(reports GPQA `89.4%`, AIME'26 `95.08%`, SWE-bench Pro `67.85%`)* |
| **OpenCortex (`Nanbeige4.3-3B-Q4_K_M`, `< 4.8 GB`)** | `70.0%` (`n=30`, 0-shot) | **`90.0%`** (`n=10`, +tools) | `90.0%` (`n=30`, 0-shot) | `90.0%` (`n=10`, +tools) |

---

## 3. Raw Failures (Complete List)
- **ARC-Challenge (`3` misses):** `MCAS_2006_9_43` (`pred=, gold=C` truncated at 24 tok), `Mercury_SC_408366` (`C vs B`), `Mercury_412463` (`C vs D`).
- **MMLU (`9` misses):** `7` truncated at `max_tokens=24` (`1084, 4386, 4422, 8751, 9125, 9292, 10485`) + `2` wrong picks (`mmlu_5168` `C vs D`, `mmlu_13464` `C vs B`).
- **GSM8K:**
  - `Solo` (`2` misses): `gsm8k_13` (`2.0 vs 18.0`), `gsm8k_198` (`280.0 vs 320.0`) — **both fixed by OpenCortex (`18.0`, `320.0`)!**
  - `OpenCortex` (`1` miss): `gsm8k_407` (`14000.0 vs 2000.0` — computed `PYTHON_OK: 2000` on steps 1 & 2, then overwrote with `14000` on step 3 due to missing duplicate-tool / convergence guard; fixed in `run_standard_eval.py`).
- **HumanEval:**
  - `Solo` (`1` miss): `HumanEval/163` (`AssertionError: Test 1`).
  - `OpenCortex` (`1` miss): `HumanEval/139` (`AssertionError`, skipped `PYTHON` tool `tl=0`).

---

## 4. OpenCortex Architectural Benchmarks (Summary of Locked Suites)
Alongside standard closed-book tests (where external memory does not apply), OpenCortex was built and evaluated for **decoupled knowledge, active seeking, tool compilation, and data triage** — all under **`5 GB` RAM**, **100% frozen `Nanbeige4.3-3B-Q4_K_M`**:
- **Active Seeking (`heldout_seeker.json`, n=12):** Solo `33.3%` → Mark-I **`91.7%`** (`0` contaminations, `4.45 GB`).
- **Counterfactual Override (`heldout_counterfactual.json`, n=16):** Solo `0/7` → OpenCortex Lean **`16/16 = 100.0%`** (`0/18` prior leaks, `4.83 GB`).
- **Learn-to-Tool (`heldout_mark4.json` + `messy`, 9 unseen APIs):** **`3/3` + `6/6`** compiled & verified; Mark-IV.1 **`40/40` reuse (`34/40` 0-LLM, `83–91 ms`, `1,242×–1,279×` faster)**; messy **`15/15` 0-LLM reuse (`83–137 ms`, `953×–3,415×` faster)** (`4.83–4.96 GB`).
- **Strictly Blind Real-Life v2 (`heldout_reallife_v2.json`, 8 everyday domains):** Naive Top-4 RAG `4/8 = 50.0%` (`9` bad leaks, `1` scam leak, `4` contam) → Mark-V.1 + Mark-III **`7/8 = 87.5%` audited** *(raw `8/8`)* (`0` bad leaks, `0` injections, `0` contam, `−70.9%` context tokens, `4.55 GB`).

---

## 5. Reproduction Commands
```bash
# Verify official dataset checksums
(cd benchmarks/official && sha256sum -c SHA256SUMS_OFFICIAL.txt)

# Run standard benchmarks (resumable JSONL checkpoints)
python3 benchmarks/run_standard_eval.py --bench arc_c --mode solo
python3 benchmarks/run_standard_eval.py --bench mmlu --mode solo
python3 benchmarks/run_standard_eval.py --bench gsm8k --mode solo --limit 10
python3 benchmarks/run_standard_eval.py --bench gsm8k --mode opencortex --limit 10
python3 benchmarks/run_standard_eval.py --bench humaneval --mode solo --limit 10
python3 benchmarks/run_standard_eval.py --bench humaneval --mode opencortex --limit 10
```

## 6. Next Step for Formal Leaderboard Publication
Run the **full unmodified splits** (`ARC-C 1,172`, `MMLU 14,042` with `max_tokens=160` / logprob choice scoring, `GSM8K 1,319`, `HumanEval 164`) on a **Kaggle T4/A100 GPU** using [`kaggle/opencortex_code_bundle.zip`](../kaggle/opencortex_code_bundle.zip) to tighten the 95% confidence intervals to **`±1–2%`**.
