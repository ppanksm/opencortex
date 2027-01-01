# OpenCortex Full Unmodified Public LLM Benchmark Report — Kaggle `2× Tesla T4` (v4)

- **Run Date (UTC):** 2026-12-31 → 2027-01-01 (`17,166s` = `4.77 hours` wall time, `KernelWorkerStatus.COMPLETE`)
- **Kernel:** `pankajmishra1616/opencortex-full-benchmark-t4` (v4, commit `c758825`, `NvidiaTeslaT4` `2×15,360 MB`)
- **Model:** **`Nanbeige4.3-3B-Q4_K_M.gguf`** (`2.79 GB`, looped `num_loops: 2`, Apache-2.0) — **100% frozen, zero LoRA, zero retraining**
- **Runtime Config (auto-probed winner `fa_q8`):** `llama.cpp b13368` CUDA 12.8, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -c 4096`, `temperature=0.0`, `seed=42`, `enable_thinking=False`, `CUDA_MODULE_LOADING=LAZY`
- **GPU Auto-Probe Results (`best_gpu_cfg.json`):**
  - `safe_f16` (`-fa off`, `f16` KV): `load=73.67s`, `warmup=64.229s`, `p1=0.100s`, `p2=0.071s`, `VRAM=3,301 MB`
  - `fa_f16` (`-fa on`, `f16` KV): `load=26.10s`, `warmup=17.128s`, `p1=0.091s`, `p2=0.073s`, `VRAM=3,133 MB`
  - **`fa_q8` (`-fa on`, `q8_0` KV — winner):** **`load=2.32s`, `warmup=0.259s`, `p1=0.060s`, `p2=0.058s`, `pp=520.7 t/s`, `VRAM=2,807 MB` probe / `3,153–3,163 MB` runtime**
- **Dataset SHA-256 Locks (unmodified official HuggingFace / GitHub test splits):**
  - `arc_c`: `e6120875cc14d0f7_n1172` (`allenai/ai2_arc`, `ARC-Challenge/test`, `n=1,172`)
  - `mmlu`: `99e537733c8335c5_n14042` (`cais/mmlu`, `all/test`, `n=14,042`, `57` subjects)
  - `gsm8k`: `dbde6d2dd7cb7201_n1319` (`openai/gsm8k`, `main/test`, `n=1,319`)
  - `humaneval`: `b796127e635a67f9` (`openai/human-eval`, `n=164`)

---

## 1. Full Official Results Table

| Benchmark | Split / Mode | Status | `n` / Expected | Score | 95% Wilson CI | p50 | Total Tok | Peak VRAM | Mean Power | Est. Wh/q |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **ARC-Challenge** | `test`, 0-shot `grammar1` | **`complete`** | **`1,172 / 1,172`** | **`86.4%`** (`1,013`) | `84.4–88.3%` | `0.110s` | `1,172` | `3,153 MB` | `63.88 W` | `0.002089` |
| **MMLU (0-shot)** | `all/test`, `grammar1` | **`complete`** | **`14,042 / 14,042`** | **`66.9%` micro** / **`68.18%` macro** (`9,393`) | `66.1–67.7%` | `0.133s` | `14,042` | `3,163 MB` | `63.95 W` | `0.002949` |
| **MMLU (5-shot)** | `all/test`, `grammar1` | **`complete`** | **`14,042 / 14,042`** | `53.1%` micro / `55.03%` macro (`7,457`) | `52.3–53.9%` | `0.123s` | `14,042` | `3,161 MB` | `66.81 W` | `0.003083` |
| **GSM8K (Solo)** | `main/test`, `max=512` | **`complete`** | **`1,319 / 1,319`** | **`83.9%`** (`1,107`) | `81.8–85.8%` | `10.945s` | `452,209` | `3,155 MB` | `66.28–69.60 W` | `0.2086–0.2326` |
| **GSM8K (OpenCortex)** | `main/test`, `CALC`/`PYTHON` | `partial`\*\* | `1,266 / 1,319` | `80.5%` (`1,019`) | `78.2–82.6%` | **`4.668s`** | **`211,133`** | `3,155 MB` | `63.49–66.17 W` | **`0.1033–0.1149`** |
| **HumanEval (Solo)** | `pass@1`, `max=512` | **`complete`** | **`164 / 164`** | **`81.1%`** (`133`) | `74.4–86.4%` | `6.056s` | `32,030` | `3,155 MB` | `65.67–68.56 W` | `0.1135–0.1343` |
| **HumanEval (OpenCortex)** | `pass@1`, multi-turn wrapper | **`complete`** | **`164 / 164`** | `60.4%` (`99`) | `52.7–67.5%` | `9.925s` | `53,179` | `3,155 MB` | `65.76–68.68 W` | `0.1915–0.2264` |

*\*\*Shard 0 hit the `240`-minute Stage 2 wall budget cleanly at `607/660` (`53` items left). Shard 1 completed `659/659` (`80.4%`).*

---

## 2. Paired Comparisons (Exact Same Items, McNemar Two-Sided Exact Test)

### GSM8K (`paired n=1,266`)
- **Solo:** `1,061/1,266 = 83.81%` | `433,846` tok (`342.7/q`) | `14,758.7s` (`11.66s/q`)
- **OpenCortex:** `1,019/1,266 = 80.49%` | **`211,133` tok (`166.8/q`, `−51.3%`)** | **`7,660.9s` (`6.05s/q`, `−48.1%`)** | `tools_used=1,263/1,266` | **`~−50%` Wh/query**
- **Delta:** `−3.32 pp` accuracy (`both_pass=916`, `both_fail=102`, `oc_only=103`, `solo_only=145`, McNemar `p=9.09e-3`)
- **Forensic bug found (NOT retroactively altered in scores above):** `LOOP_GUARD` fired `545` times. In **`11`** failed `LOOP_GUARD` items and **`33`** total failed `PYTHON_OK` items, the **last number on the last `PYTHON_OK` stdout line literally equaled `gold`**, because `_extract_gsm8k_pred` extracted the *first* number from multi-number prints (e.g., `gsm8k_1000: "60 minutes = 1.0 hours"` → `60.0` vs `1.0`; `gsm8k_101: "39 24 6.0"` → `39.0` vs `6.0`; `gsm8k_1014: "9.25 0.75 3.0"` → `9.25` vs `3.0`).
- **Takeaway:** Even with that extraction bug, OpenCortex cut tokens, wall time, and GPU energy in **half** (`−51.3%` tok, `−48.1%` time, `~−50%` Wh/q) while flipping `103` Solo misses to PASS.

### HumanEval (`paired n=164/164`)
- **Solo:** **`133/164 = 81.10%`** | `32,030` tok (`195.3/q`) | `1,092.4s` (`6.66s/q`)
- **OpenCortex (multi-turn wrapper):** `99/164 = 60.37%` | `53,179` tok (`324.3/q`, `+66.0%`) | `1,839.5s` (`11.22s/q`, `+68.4%`) | `tools_used=36/164`
- **Delta:** `−20.73 pp` (`both_pass=92`, `both_fail=24`, `oc_only=7`, `solo_only=41`, McNemar `p=6.24e-7`)
- **Forensic breakdown (why the wrapper hurt):**
  - `tool == 0` (`128/164` skipped Python): **`69/128 = 53.9%`** (`28` failed non-truncated + `8` hit `512`-tok cap when Solo passed). Wrapping the spec in `SPECIFICATION:/VERIFIED_RESULTS:/STEP 1/3:` degraded the instruct model's direct coding quality.
  - `tool > 0` (`36/164` ran Python self-tests): **`30/36 = 83.3%`** (`30/31 = 96.8%` when `tok < 512`, `0/5` vs `1/5`? `1/5` when `tok >= 512` — *selection bias caveat: simpler functions fit under 512 tokens*).
  - Failure modes on `41` `solo_only`: `assertion_err: 34`, `syntax/indent_err: 6`, `timeout: 1`.
- **Actionable fix:** Keep Solo's clean prompt as Step 1 with `max_tokens=768`, and run Python self-test verification **only after** Step 1 emits code (never force a noisy `PYTHON:/ANSWER:` wrapper before coding).

---

## 3. MMLU `0-shot` vs `5-shot` — Exact `D`-Bias Root Cause (`n=14,042` Each)

| Protocol | Micro Avg | Macro Avg (57 subjects) | `A` | `B` | `C` | `D` |
|---|---:|---:|---:|---:|---:|---:|
| Gold distribution | — | — | `3,222` | `3,462` | `3,582` | `3,776` |
| **MMLU `0-shot`** | **`66.89%`** | **`68.18%`** | `3,967` | `2,260` | `3,377` | `4,438` |
| **MMLU `5-shot`** | `53.10%` | `55.03%` | `2,689` | `1,751` | `2,310` | **`7,292` (`51.9%`!)** |

- **Top-5 `0-shot` subjects:** `high_school_world_history` (`86.1%`), `high_school_psychology` (`84.8%`), `logical_fallacies` (`84.0%`), `high_school_government_and_politics` (`83.4%`), `high_school_geography` (`83.3%`).
- **Bottom-5 `0-shot` subjects:** `high_school_mathematics` (`37.0%`), `global_facts` (`41.0%`), `moral_scenarios` (`42.5%`), `abstract_algebra` (`46.0%`), `college_mathematics` (`47.0%`).
- **Why `5-shot` dropped `−13.79 pp`:** Packing 5 raw `Question: ... Answer: X` exemplars into a single user turn under the instruct chat template induced severe `D`-bias (`7,292/14,042 = 51.9%` predicted `D`).

---

## 4. What Earlier Bugs This Run Also Fixed & Proved
- **Kaggle v2 silent CPU fallback (`peakVRAM=0.0MB`, `0.15 it/s`):** Caused by `cudart-llama-*.tar.gz` extracting into a sibling folder omitted from `LD_LIBRARY_PATH`. Fixed in `61e517f` (`_consolidate_cudart_libs` + `_lib_dirs`).
- **Kaggle v3 first-call `60s` timeout:** First-run CUDA PTX JIT took `64.2s` on `safe_f16`. Fixed in `c758825` (`CUDA_MODULE_LOADING=LAZY`, auto-probe selecting `fa_q8` at `2.32s` load / `0.0595s` latency / `3,153 MB` VRAM).
- **Speedup achieved:** `arc_c` went from `6.322s/item` (v2 CPU fallback) → **`0.110s/item`** (`8.48 it/s`, **`57.5×` faster**).

## 5. Summary JSONs & Checkpoints
Compact summaries committed under `results/kaggle_v4_summary/` (`best_gpu_cfg.json`, `kaggle_full_combined_summary.json`, `kaggle_merged_summary.json`, `kaggle_full_benchmark_summary_*.json`). Full raw JSONLs (`32,169+` rows) and zip live locally under `results/kaggle_run_v4/` (gitignored) and on Kaggle output for `pankajmishra1616/opencortex-full-benchmark-t4` v4.
