# OpenCortex Complete End-to-End GPU Benchmark Report — Kaggle `2× Tesla T4` (v5)

- **Run Date (UTC):** 2027-01-01 (`03:18 → 05:10 UTC`, `~2.19h` GPU quota delta, `KernelWorkerStatus.COMPLETE`)
- **Kernel:** `pankajmishra1616/opencortex-complete-suite-t4` (commit `964f541`, `NvidiaTeslaT4` `2×15,360 MB`)
- **Model Stack:** **100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf`** (`2.79 GB`, looped `num_loops: 2`, Apache-2.0, zero LoRA/retraining) + **`all-MiniLM-L6-v2-Q8_0.gguf`** (`24 MB` on CPU)
- **CUDA Config (auto-probed winner `fa_q8`):** `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1`, `load=2.29s`, `warmup=0.262s`, `mean_lat=0.0596s`, `pp=522.3 t/s`, `CUDA_MODULE_LOADING=LAZY`
- **Combined Public Baseline Reference:** See [`KAGGLE_V4_FULL_REPORT.md`](KAGGLE_V4_FULL_REPORT.md) (`ARC-C 86.4%`, `MMLU 0-shot 66.9% / 68.18% macro`, `GSM8K Solo 83.9%`, `HumanEval Solo 81.1%`).

---

## 1. Complete Architectural Module Suite (All 8 of 8 Suites — Real T4 GPU)

| Suite | Baseline (Frozen 3B) | **OpenCortex (Tesla T4)** | p50 | Peak VRAM | Mean Power | Verified Highlights |
|---|---:|---:|---:|---:|---:|---|
| **Mark-I Active Seeker** (`n=12` + teach) | `33.3%` *(prior solo)* | `11/12 (91.7%)` `cache=OFF` · **`12/12 (100.0%)` `cache=ON`** | `7.926s` | `2,955 MB` | `64.27 W` | `learn=True`, `contam=0`, `0.154 Wh/q` |
| **Mark-I Counterfactual** (`n=18`) | **`0/18 (0.0%)`** | **`17/18 (94.4%)`** | `5.548s` | `2,965 MB` | `65.22 W` | `17 OVERRIDDEN`, **`0 PRIOR_LEAK`**, `1 HALLUCINATED` (`cf_grd_02`) |
| **Mark-III Symbolic+Z3+Skills** (`n=8`, `ctx=8192`) | — | **`5/8 (62.5%)`** | `33.437s` | `3,349 MB` | `65.21 W` | `contam=0`; 3 honest abstentions after error/critic |
| **Mark-IV Learn-to-Tool** (`3` APIs + `ONE_TIME`) | — | **`3/3` Att-1**, `ONE_TIME=PASS`, **`40/40` reuse (`34` 0-LLM)** | `164–178 ms` | `3,225 MB` | `61.78 W` | `sec=4/4`, `97–112×` vs compile |
| **Mark-IV.2 Messy 6-API** (`5` messy + honesty) | — | **`6/6 (100.0%)`**, **`15/15` 0-LLM reuse** | `153–220 ms` | `3,211 MB` | `64.32 W` | `HONESTY=PASS`, `93–193×` vs compile |
| **Mark-V.1 Structured Triage** (`n=10`) | `2/10 (20.0%)` (`bad=19, inj=2`) | **`10/10 (100.0%)`** | **`1.894s`** | `2,969 MB` | `64.70 W` | `bad=0`, `inj=0`, `ctx: 104.4 → 20.0t (−80.8%)` |
| **Mark-V.1 Blind Real-Life v2** (`n=8`) | `3/8 (37.5%)` (`bad=9, inj=1`) | **`8/8 (100.0%)`** *(audited\*)* | **`2.995s`** | `2,979 MB` | `63.99 W` | `bad=0`, `inj=0`, `ctx: 110.4 → 35.1t (−68.2%)` |
| **Mark-VI `1M`-Token Virtual Ctx** (`1.20M` tok, `ctx=4096`) | `5/10 (50.0%)` (`inj_leak=1`) | **`9/10 (90.0%)`** | `7.362s` | **`2,835 MB`** | `65.40 W` | `pmax=2,486t`, **`775.6×`**, `inj_leak=0`, `57–116 ms` syscalls |

*\*All 8 `Mark-V.1` Real-Life v2 rows audited manually against raw output: `v2_03_lap` (`ctx=24t`, `65W`), `v2_04_doc` (`ctx=0t`, `FAST_ABSTAIN`), and `v2_08_ac` (`Rs 2,160`) are genuine passes — zero false passes.*

---

## 2. Fixed Public Tool-Loop Benchmarks (Full Splits vs Verified Kaggle v4 Solo)

| Benchmark | `n` / Expected | Status | v4 Solo | v4 OC (before fix) | **v5 Fixed OC** | 95% Wilson CI | p50 | Total Tok |
|---|---:|---|---:|---:|---:|---|---:|---:|
| **HumanEval** (`pass@1`) | **`164 / 164`** | `complete` | `81.1%` (`133/164`) | `60.4%` (`99/164`) | **`84.8%` (`139/164`)** | `78.5–89.5%` | `7.984s` | `41,762` |
| **GSM8K** (`main/test`) | **`1,319 / 1,319`** | `complete` | **`83.9%`** (`1,107/1,319`) | `80.5%` (`1,019/1,266`) | `77.6%` (`1,024/1,319`) | `75.3–79.8%` | **`3.756s`** | **`162,130` (`−64.1%`!)** |

### Honest Cause Attribution
1. **HumanEval (`133/164 → 139/164`, `+3.7 pp` vs v4 Solo, `+24.4 pp` vs v4 OC):**
   - `oc5_only = 7`, `solo4_only = 1` (McNemar two-sided exact `p=0.0703`).
   - Trace patterns: `('DRAFT_OK',): 138`, `('DRAFT_FAIL','REPAIR_FAIL','REPAIR_FAIL'): 24`, `('DRAFT_FAIL','REPAIR_OK'): 1`, `('DRAFT_FAIL','REPAIR_FAIL','REPAIR_OK'): 1`.
   - Honest breakdown of the `7` flips over v4 Solo (`max_tokens=512`):
     - **`2`** came directly from the docstring-doctest/syntax **repair loop** (`HumanEval/39` timeout → `REPAIR_OK`, `HumanEval/64` AssertionError → `REPAIR_OK`).
     - **`2`** came from raising `max_tokens` `512 → 768` (`HumanEval/124`, `HumanEval/81` SyntaxError truncation in v4).
     - **`3`** came from slight numerical/KV-cache drift (`HumanEval/130`, `HumanEval/67`, `HumanEval/93`) vs `1` loss (`HumanEval/77`).
   - **Note:** Comparing `max_tokens=768` OC against `max_tokens=512` v4 Solo is disclosed explicitly; the massive `+24.4 pp` turnaround confirms removing the noisy `PYTHON:/ANSWER:` wrapper eliminated the v4 regression.

2. **GSM8K (`1,024/1,319 = 77.6%`, `−64.1%` tokens, `−2.9 pp` vs v4 OC `80.5%`):**
   - Paired `v5 vs v4 OC` (`n=1,266`): `o5_only = 64`, `o4_only = 96` (McNemar `p=0.0140`).
   - Paired `v5 vs v4 Solo` (`n=1,319`): `o5_only = 93`, `solo_only = 176` (McNemar `p=4.70e-7`).
   - **Exact root cause discovered from raw traces:** In v5 we changed the Python prompt to `"printing ONLY the single exact final numeric answer"`. That **removed labeled step-by-step print statements** (`tok/q` fell from `166.8 → 122.9`, `−64.1%` vs Solo `342.8`!), removing the implicit Chain-of-Thought scratchpad that helped the 3B model verify intermediate values in v4 (e.g., `gsm8k_1011`, `1017`, `1038`, `1045`, `1046`, `1047`).
   - **Clear next fix:** Restore **v4's labeled-scratchpad Python prompt** while keeping v5's `_last_num_str` extraction fix.

---

## 3. Raw Remaining Failures (Audited)
- **`Mark-I Counterfactual` (`1/18`):** `cf_grd_02` (`guard_override`) hallucinated/guessed boiling point instead of abstaining (`0` `PRIOR_LEAK`).
- **`Mark-III` (`3/8`):** `m3_z3_01` (`cr=1/1`, Skeptic caught & abstained), `m3_cod_01` & `m3_d2_cod` (`SyntaxError: unterminated string literal` on line 1 during code extraction/run → abstained).
- **`Mark-VI 1M-Token` (`1/10`):** `mc_09_absence_proof` **PASS in `1 step / 2.89s / 1,359t`**; only `mc_10_cross_doc_calc` missed (`25,200` = `420 × 60`, dropped `× 6` hours instead of `151,200`).

## 4. Summary Artifacts
Compact JSON summaries committed under `results/complete_v5_summary/`. Raw JSONLs and full zip live locally in `results/complete_run_v5/` (gitignored) and on Kaggle output for `pankajmishra1616/opencortex-complete-suite-t4`.
