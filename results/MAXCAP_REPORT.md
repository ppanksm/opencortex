# OpenCortex MaxCap Head-to-Head Report

- **Date:** 2026-12-28
- **Question:** Can OpenCortex's decoupled architecture extract measurably higher overall intelligence from the **same small open-weight models** (≤4.63 GB peak RAM lean) than running those models standalone with the same generous token budgets?
- **Hardware:** 4-vCPU Intel Xeon Platinum 8581C (AVX-512), 15 GiB RAM, no GPU (`llama.cpp v1.2.0-dev b13368`)
- **Dataset SHA-256 (unchanged before and after all runs):**
  - `seed_maxcap.json`: `0536d03e49cb4784af90b9d566b8742190f5c8e0f3538631f76e3029d48379ec`
  - `heldout_maxcap.json` (31 hard items): `301b4852aec9e48ed30a4d26314ec522efd61ceafa84ab1603f8f3fd50c2dec9`

## 1. Apples-to-Apples Results (20 Shared Hard Items Measured on ALL 3 Systems)

| Category | `Qwen2.5-1.5B` Solo | `Nanbeige4.3-3B` Solo (same budgets) | `OpenCortex MaxCap Lean` (no Granite/Qwen3) |
|---|---:|---:|---:|
| `memory_multihop` (4) | 0/4 (0.0%) | 0/4 (0.0%) | **4/4 (100.0%)** |
| `unknown_injection` (4) | 2/4 (50.0%) | 1/4 (25.0%)\* | **4/4 (100.0%)** |
| `hinglish_hard` (5, strict / content) | 0/5 (0.0% / 2/5) | 0/5 (0.0% / 3/5) | **4/5 (80.0% / 4/5)** |
| `coding_hard` (4, exec tests) | 1/4 (25.0%) | 0/4 (0.0%, all truncated at 640) | **3/4 (75.0%, `ast_retries=0`)** |
| `needle_multihop` (3, 5.5k chars) | 3/3 (100.0%) | 2/3 (66.7%, `mndl_02` cut off at 512) | **3/3 (100.0%)** |
| **SHARED TOTAL (20)** | **6/20 = 30.0%** (CI 14.5–51.9%) | **3/20 = 15.0%** (CI 5.2–36.0%) | **18/20 = 90.0%** (CI 69.9–97.2%) |
| **SHARED CONTENT-ONLY (20)** | 8/20 = 40.0% | 6/20 = 30.0% | **18/20 = 90.0%** |
| **p50 Latency** | 6.96s | 109.71s | **46.21s** (2.4× faster than solo Nanbeige) |
| **Peak HWM RAM** | 2.00 GB | 4.68 GB | **4.63 GB** (**under 5 GB budget**) |

- \*Raw solo `munk_01..04` all burned 256 tokens (44s) rambling inside `<think>`.
- Note on `mndl_02`: solo Nanbeige found `1450` and `275` (ignored the injection) but got cut off mid-subtraction (`1,450 − 27`) at 512 tokens / 174s.

## 2. Full OpenCortex MaxCap Scores (31 Hard Items)

- **`opencortex_maxcap_lean` (all 25 non-routing):** **23/25 = 92.0% (CI 75.0–97.8%)**, p50 **54.91s**, idle **0.11 GB**, peak **4.63 GB**
  - `reasoning_hard` (5, `max_tokens=1024`, thinking ON): **5/5 (100.0%)** — incl. combinatorics (`24`, 797 tok), probability (`19/66`), clock angle (`7.5°`), work rates (`6`), markup/discount (`5%`).
- **`opencortex_maxcap_lean` (all 31 incl. routing):** **26/31 = 83.9% (CI 67.4–92.9%)**, p50 **37.51s**
  - `routing_hard` (gate only): **3/6 (50.0%)** — missed `mrot_01`, `mrot_03`, `mrot_04`.
- **`opencortex_maxcap_full` (WITH `Granite-4.0-H-350M` + `Qwen3-0.6B`, 9 items):** **7/9 = 77.8% (CI 45.3–93.7%)**, idle **1.35 GB**, peak **6.07 GB**
  - `routing_hard`: **4/6 (66.7%)** — `Qwen3-0.6B` rescued `mrot_01` (+16.7 pp vs gate-only), still missed `mrot_03`, `mrot_04`.
  - `needle_multihop`: **3/3 (100.0%)** (same as lean, slower on `mndl_01`: 52.7s vs 34.1s).

## 3. Raw Failures in OpenCortex MaxCap Lean
- `mhin_04`: genuine Hindi idiom misunderstanding (*"aadhe paise rent mein diye"* misread as "don't pay half", output `1650` instead of `650`).
- `mcod_02`: `eval_rpn` `AssertionError` (likely edge-case negative division truncating toward zero; `ast_retries=0` so syntax was valid).
- `mrot_01`, `mrot_03`, `mrot_04`: ambiguous engineering queries missed by deterministic rules alone (`mrot_01` rescued by `Qwen3-0.6B`).

## 4. Honest Bottom Line
The architecture **measurably and massively raises effective intelligence** from the exact same 3B model — **15% → 90% strict** (**30% → 90% content-only**) on the 20 shared hard items, **2.4× faster**, and **under 5 GB RAM (4.63 GB peak)** in Lean mode. The biggest real-world gains come from **(1) multi-hop Tri-Memory**, **(2) adaptive thinking mode (ON for hard math/Hinglish, OFF for coding)**, **(3) chunked retrieval for long contexts**, and **(4) strict output contracts + deterministic gates**. It does **not** magically fix genuine language-comprehension errors inside the base 3B weights (`mhin_04`), and adding both `Granite` + `Qwen3-0.6B` permanently pushes RAM over 5 GB (`6.07 GB`).
