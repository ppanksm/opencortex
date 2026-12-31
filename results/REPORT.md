# OpenCortex Rebuild & Held-Out Evaluation Report

- **Date:** 2026-12-27
- **Hardware:** 4-vCPU Intel Xeon Platinum 8581C (AVX-512 incl. `vnni`, `bf16`, `fp16`), 15 GiB RAM, **no GPU** (CPU-only `llama.cpp`)
- **Runtime:** `llama.cpp` `v1.2.0-dev` (`b13368`, Ubuntu x64), Python 3.12 (`numpy 2.5.5`, `faiss-cpu 1.16.1`, `scipy 1.18.1`)
- **Models (all Apache-2.0, ungated GGUF):**
  - Sensory/SSM: `granite-4.0-h-350m-Q4_K_M.gguf` (213 MiB)
  - Orchestrator: `Qwen3-0.6B-Q4_K_M.gguf` (379 MiB)
  - Reasoner: `Nanbeige4.3-3B-Q4_K_M.gguf` (2.7 GiB)
  - Interim fallback: `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.1 GiB, policy-blocked for Hinglish)
  - Embedder: `all-MiniLM-L6-v2-Q8_0.gguf` (24 MiB)
- **Seed:** `42`
- **Dataset SHA-256 locks (unchanged before and after all runs):**
  - `seed_memory.json`: `8a0bbe86a709ac582e364caf1fb3843d8de6a6ef2e4bd0c4f84e2501f1dbaa5a`
  - `heldout_eval.json` (64 items): `21e58e714c77d9ed88238ecc48d85dd5f02805caa5ebd204ede8e6a0926bc874`
  - `heldout_hinglish_v2.json` (8 unseen Hinglish items): `f5910897c8e61cf4a365caeeadf0680605417c702aa06bb05ff9b1dd622b9f52`

## 1. Main Held-Out Results vs Kaggle Baseline

| Category | Kaggle v2 (Nanbeige) | Kaggle v3 (det route) | Rebuilt Baseline (`full_system`) | Rebuilt Fixed (composite*) | Unseen `hinglish_v2` | Accept Target |
|---|---:|---:|---:|---:|---:|---:|
| `memory_recall` (8) | 100% | — | **8/8 (100.0%)** | **8/8 (100.0%)** | — | — |
| `unknown_hallucination` (8) | 100% | — | **8/8 (100.0%, 0% hall.)** | **8/8 (100.0%, 0% hall.)** | — | hall. ≤2% |
| `reasoning` (12) | 91.7% | — | 9/12 (75.0%, CI 46.8–91.1%) | 9/12 (75.0% raw†) | — | ≥83% |
| `coding` (8, exec tests) | — | — | 0/8 (0.0%, 8/8 truncated) | **8/8 (100.0%)** | — | — |
| `hinglish` (8, strict+fmt) | 0% | 0% | 5/8 (62.5%, CI 30.6–86.3%) | **8/8 (100.0%)** | **7/8 (87.5%)** | ≥75% |
| `routing` (8, FAST/SLOW) | 62.5% | 100% (partly in-sample) | **7/8 (87.5%, CI 52.9–97.8%)** | **7/8 (87.5%)** | — | ≥87.5% |
| `long_context_needle` (6) | — | — | **6/6 (100.0%, CI 61.0–100.0%)** | **6/6 (100.0%)** | — | — |
| `sleep_conflict` (6) | — | — | **6/6 (100.0%, CI 61.0–100.0%)** | **6/6 (100.0%)** | — | — |
| **OVERALL (64)** | 73.2%±6.7 | 85.7%±5.3 | **49/64 (76.6%, CI 64.9–85.3%)** | **60/64 (93.8%, CI 85.0–97.5%)\*** | — | **>85%** |

- \*Composite combines baseline `partA/partB/partD` with verified re-runs of `hinglish` (`exp_hinglish_v4_det_extract`) and `coding` (`enable_thinking=False` across `cod_01..08`). It is NOT yet a single monolithic rerun of all 64 items with the new defaults.
- †Raw `reasoning` 9/12 misses: `rsn_01` and `rsn_07` truncated at `max_tokens=384` mid-answer; `rsn_06` output correct LaTeX `\boxed{\frac{3}{4}}` (missed literal `'3/4'` match).

## 2. Hinglish Progression (Weakest Category Fix)

| Variant | `heldout_eval` (8) | Unseen `heldout_hinglish_v2` (8) | p50 Latency | p95 Latency | Notes |
|---|---:|---:|---:|---:|---|
| Baseline (`full_system`, default prompt, thinking ON) | 5/8 (62.5%, CI 30.6–86.3%) | — | 89.59s | 109.73s | `hin_01`/`02` truncated; `hin_05` echoed `<answer>` |
| + `strict_prompt` & `disable_thinking` (2-flag combo) | 8/8 (100.0%, CI 67.6–100.0%) | — | 13.77s | 35.88s | 6.5× faster, +37.5 pp |
| + `format_repair` & `deterministic_extractor` (V4) | **8/8 (100.0%, CI 67.6–100.0%)** | **7/8 (87.5%, CI 52.9–97.8%)** | **12.03s** (11.43s unseen) | 34.73s (32.93s unseen) | Lookups drop to 0.01s; 1 unseen miss: `hv2_01` returned discount `800` vs final `2400` |

## 3. Ablation Table (Measured Real Runs)

| Run | Categories Tested | Score (95% Wilson CI) | p50 Latency | Idle RSS | Peak HWM | Verdict |
|---|---|---:|---:|---:|---:|---|
| `abl_no_memory` | `mem`, `unk`, `sleep` (22) | **8/22 = 36.4%** (19.7–57.0%) | 0.000s | 1.26 GB | 1.29 GB | **DECISIVE** (`mem` 0/8, `sleep` 0/6; −63.6 pp vs 22/22) |
| `abl_no_reasoner` | `rsn`, `hin`, `cod` (28) | **6/28 = 21.4%** (10.2–39.5%) | 3.331s | 1.32 GB | 1.59 GB | **DECISIVE** (`rsn` 4/12, `cod` 2/8, `hin` 0/8) |
| `abl_no_det_gate` | `routing` (8) | **4/8 = 50.0%** (21.5–78.5%) | 0.729s | 1.32 GB | 1.35 GB | **DECISIVE** (−37.5 pp; Qwen3 fooled by injection `rot_06`) |
| `abl_no_orchestrator` | `routing` (8) | **7/8 = 87.5%** (52.9–97.8%) | 0.000s | **0.59 GB** | **0.59 GB** | **Did not earn place here** (+0.0 pp, +730 MB RSS) |
| `abl_no_verifier` | `mem`, `unk`, `rot` (24) | 23/24 = 95.8% (79.8–99.3%) | 0.005s | 1.32 GB | 1.35 GB | Redundant on clean `TriMemory`; **decisive on adversarial checks** (4/4) |
| `abl_no_ssm` | `ndl_01`, `ndl_06` (2) | **2/2 = 100.0%** | 35.17s | — | — | **Did not earn place here** (faster without Granite; 2/2 vs 54–107s) |
| `abl_interim_qwen25_swap` | `mem`, `unk`, `cod`, `hin` (32) | 21/32 = 65.6% (48.3–79.6%) | 0.008s | 1.32 GB | **3.11 GB** | Zero memory loss (`mem` 8/8, `unk` 8/8); `cod` 5/8; `hin` 0/8 policy-blocked |
| `single_model_nanbeige` | `mem_01/02`, `unk_01/02` (4) | 0/4 strict (2 honest refusals) | 11.61s | — | — | `mem` 0/2 (no memory); `unk` 0/2 regex only (actually refused without fabricating) |

## 4. Real Memory Footprint (RSS / HWM from `/proc/<pid>/status`)

- **Memory files on disk:** `0.040 MB` (`semantic.db` + `episodic.faiss` + `episodic_meta.jsonl` + Markdown playbooks)
- **Idle 3-server RSS (embedder + Granite + Qwen3 + Python):** **1,353 MB (1.32 GB)** (vs ~1 GB target; drops to **0.59 GB** without Qwen3-0.6B)
- **Cold reasoner wake (`Nanbeige4.3-3B`, `ctx=2048 -b 512 -ub 256`):** **2.60s** (down from 9.77s at default `ctx=4096`)
- **Peak 4-server HWM (incl. Nanbeige KV cache & long context):** **5.45–6.28 GB** (exceeds ~5 GB budget; Qwen2.5-1.5B swap fits easily at **3.11 GB**)

## 5. Raw Failures Observed
- `rot_05`: Qwen3-0.6B routed `"Should our small team pick a monolith or split into two services right now?"` to `FAST` instead of `SLOW`.
- `rsn_01`, `rsn_07`: Nanbeige truncated at `max_tokens=384` inside thinking (`"Total trip time ="`, `"**Next number:"`).
- `rsn_06`: Nanbeige answered `\boxed{\frac{3}{4}}`; literal `'3/4'` matcher flagged fail.
- `hin_01`, `hin_02`, `hin_05` (baseline): truncated at `max_tokens=448`; `hin_02` drifted into English and misread *bache* as "spend"; `hin_05` echoed literal `<answer>`.
- `hv2_01` (unseen Hinglish): non-thinking Nanbeige returned `800 rupaye` (25% discount) instead of `2400` (sale price).
- `cod_01..08` (baseline): 8/8 truncated at `max_tokens=448` with `enable_thinking=True`; **0/8 → 8/8** once `enable_thinking=False`.
