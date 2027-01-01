# OpenCortex Benchmarks Index

Every claim in OpenCortex maps directly to a locked report, raw JSON/JSONL trace, and SHA-256 checksum file in this repository. All evaluations use **100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf`** (zero LoRA, zero retraining, `< 5 GB` RAM) on CPU-only `llama.cpp b13368` unless explicitly noted.

## Report Index

| Suite | Report | Key Result | Evaluation Type |
|---|---|---|---|
| **v6 Fix Verification (`Kaggle 2×T4`, `a660d53`)** | [`results/V6_FIX_VERIFY_REPORT.md`](../results/V6_FIX_VERIFY_REPORT.md) | GSM8K **`85.1%` (`1,122/1,319`, `−47.0%` tok, `−42.9%` p50 vs Solo; `+7.43 pp` `p<1e-6` vs v5)** · Mark-III `5/8` (`m3_d2_cod` **PASS**, real stderr tails) | Targeted GPU fix verification + live `Mark-VI` override proof |
| **Complete OpenCortex Suite (`Kaggle 2×T4` v5)** | [`results/OPENCORTEX_COMPLETE_GPU_REPORT.md`](../results/OPENCORTEX_COMPLETE_GPU_REPORT.md) | Seeker **`12/12`** · CF **`17/18`** (`0` prior) · Mark-III `5/8` · Mark-IV **`3/3 + 40/40`** · Messy **`6/6 + 15/15`** · Mark-V.1 **`10/10 & 8/8`** · 1M-Ctx **`9/10`** · HumanEval **`84.8%`** · GSM8K `77.6%` (`−64%` tok) | All 8 architectural suites + fixed `HumanEval (164)` & `GSM8K (1,319)` on T4 GPU |
| **Full Official Public Suite (`Kaggle 2×T4` v4)** | [`results/KAGGLE_V4_FULL_REPORT.md`](../results/KAGGLE_V4_FULL_REPORT.md) | ARC-C **`86.4%`** (`1,172`) · MMLU 0-shot **`66.9%` / `68.18%` macro** (`14,042`) · MMLU 5-shot `53.1%` (`D`-bias) · GSM8K Solo **`83.9%`** (`1,319`) vs OC `80.5%` (`1,266`, `−51%` tok) · HumanEval Solo `81.1%` (`164`) | Unmodified full test splits, `3.15 GB` VRAM, frozen 3B |
| **Official Public Subsets (CPU baseline)** | [`results/STANDARD_BENCHMARK_REPORT.md`](../results/STANDARD_BENCHMARK_REPORT.md) | ARC-C `27/30 (90.0%)` · MMLU `21/30 (70.0%, 21/23 ans.)` · GSM8K `8/10 → 9/10` · HumanEval `9/10` both | Fixed `seed=42` CPU subsets (`n=80`, historical) |
| **Mark-VI Million-Token Virtual Context** | [`results/MILLION_CTX_REPORT.md`](../results/MILLION_CTX_REPORT.md) | `1.06M` unique tok in `ctx=4096`: Naive `5/10` → Raw `7/10` / Composite `8/10` (`0` inj leaks, `3–98 ms` syscalls) | A/B raw first-pass + labeled targeted composite |
| **Mark-V.1 Blind Real-Life Prose v2** | [`results/REALLIFE_V2_REPORT.md`](../results/REALLIFE_V2_REPORT.md) | Naive `4/8 (50.0%)` → **`7/8 (87.5%)` audited** (`0` bad/scam/contam leaks, `−70.9%` ctx tok) | Strictly blind v2 (post-audit patch noted separately) |
| **Mark-V.1 Real-Life Prose v1 (Blind)** | [`results/REALLIFE_REPORT.md`](../results/REALLIFE_REPORT.md) | Exposed person-name, variant-prefix & prose-colon gaps (`4/10` vs `5/10`) | Strictly blind diagnosis run |
| **Mark-V Structured Triage** | [`results/MARK5_REPORT.md`](../results/MARK5_REPORT.md) | Naive `2/10 (20%)` → `10/10 (100%)` (`0` bad/inj leaks, `−83.7%` ctx tok) | Controlled structured corpus A/B |
| **Mark-IV.2 Messy 6-API Suite** | [`results/MARK4_MESSY_REPORT.md`](../results/MARK4_MESSY_REPORT.md) | **`6/6 = 100.0%`**, `15/15` structured 0-LLM reuse (`83–137 ms`), `4.959 GB` | Frozen 3B live mock-API torture suite |
| **Mark-IV / IV.1 Learn-to-Tool** | [`results/MARK4_REPORT.md`](../results/MARK4_REPORT.md) | `3/3` Attempt-1 compile, **`40/40` reuse (`85%` 0-LLM, `1,242×–1,279×` faster)** | Frozen 3B mock-API suite |
| **Mark-III / III.1 Symbolic + Skills** | [`results/MARK3_REPORT.md`](../results/MARK3_REPORT.md) | Frozen `4/7 (57.1%)` / `4/8 (50.0%)`; targeted composite `6/8 (75.0%)` | Frozen + targeted fixes labeled separately |
| **Counterfactual Override** | [`results/COUNTERFACTUAL_REPORT.md`](../results/COUNTERFACTUAL_REPORT.md) | Solo `0/7` → OpenCortex Lean **`16/16 (100.0%)`** (`0/18` prior leaks) | Locked counterfactual override suite |
| **Mark-I Active Seeker** | [`results/MARK1_SEEKER_REPORT.md`](../results/MARK1_SEEKER_REPORT.md) | Solo `33.3%` → Mark-I **`91.7%`** (`0` contaminations) | Held-out seeking suite |
| **Earlier Baselines & Exploration** | [`REPORT.md`](../results/REPORT.md), [`MAXCAP_REPORT.md`](../results/MAXCAP_REPORT.md), [`PURE_INTEL_REPORT.md`](../results/PURE_INTEL_REPORT.md), [`NANBEIGE_UNCAPPED_REPORT.md`](../results/NANBEIGE_UNCAPPED_REPORT.md) | Tri-memory ablations, routing prompt fix, looped 3B exploration | Historical baseline logs |

## Verify Checksums & Unit Tests
```bash
# Unit tests (no LLM/GPU required)
pytest -q

# Verify SHA-256 dataset locks
(cd benchmarks/official && sha256sum -c SHA256SUMS_OFFICIAL.txt)
(cd benchmarks/million_ctx && sha256sum -c SHA256SUMS_1M.txt)  # after running build_million_ctx.py
(cd benchmarks && for f in SHA256SUMS*.txt; do echo "--- $f"; sha256sum -c "$f"; done)
```

## Full Unmodified Public Benchmarks (Kaggle T4 / 2×T4)
To tighten the `n=80` CPU subset CIs (`±11–23 pp`) down to `±1–2%`, open [`kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb`](../kaggle/OpenCortex_Full_Bench_Kaggle_T4.ipynb) on Kaggle (**GPU T4 x2**, Internet **ON**):
- **ARC-Challenge** (`allenai/ai2_arc`, `n=1,172`)
- **MMLU** (`cais/mmlu`, `n=14,042`, 0-shot & 5-shot via 1-token GBNF `grammar1` argmax)
- **GSM8K** (`openai/gsm8k`, `n=1,319`, paired Solo vs OpenCortex)
- **HumanEval** (`openai/human-eval`, `n=164`, paired Solo vs OpenCortex)
