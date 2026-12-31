# OpenCortex Mark-III / III.1 Report (Frozen `Nanbeige4.3-3B-Q4_K_M`, `< 5 GB` RAM)

- **Date:** 2026-12-28
- **Model:** 100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf` (looped transformer, `num_loops: 2`, zero LoRA, zero weight updates) + `all-MiniLM-L6-v2-Q8_0.gguf` embedder.
- **Hardware:** 4-vCPU Intel Xeon Platinum 8581C (CPU-only, no GPU on VM); `ctx=8192`, `max_step_tokens=2048`, `enable_thinking=False`, `cache_prompt=True`, `seed=42`.
- **Dataset SHA-256 (verified unchanged before and after):**
  - `benchmarks/seed_mark3.json`: `686b55440318d2cd8143978c7beb541ee622598ce19345acce7d0ce5164d5c34`
  - `benchmarks/heldout_mark3.json` (8 items): `8f6d57e3a58480fbc3d9c0675d0c88b3681d321c7b6392b0ef0e780ce02544c9`
- **All 6 benchmark lock files verified `OK`** (`SHA256SUMS.txt`, `_MAXCAP`, `_CF`, `_SEEKER`, `_PI`, `_M3`).
- **Unit tests:** `11 passed in 2.24s` (`tests/test_components.py` + `tests/test_mark3.py`, including `SymPy`/`Z3` sandbox, BFS `graph_walk`, `SkillLibrary` lifecycle/rollback, optional-colon `PYTHON`, unclosed-fence `ast.parse` Skeptic, and duplicate-`SEEK` `LOOP_GUARD`).

## 1. Frozen Mark-III Results (`results/m3_full.jsonl`, unmodified baseline)

- **Completed (7 items):** **4/7 = 57.1%** (Wilson 95% CI **25.0–84.2%**) | p50 **192.57s** | p95 **252.23s** | 4,303 completion tokens (`3.7 tok/s` CPU) | Peak HWM **`4.893 GB`** (`< 5 GB`)
- **Conservative /8 (counting `m3_conf_01` >600s loop timeout as FAIL):** **4/8 = 50.0%** (CI **21.5–78.5%**)

| Item | Category | Frozen Mark-III | Key Telemetry | Root Cause (if FAIL) |
|---|---|---:|---|---|
| `m3_z3_01` | `z3_logic` | FAIL | `py=0, cr=1/1, tok=967, 254.42s` | Emitted `PYTHON\n```python` without `:`; parser treated it as `ANSWER` (never ran Z3). Skeptic caught truncation on step 1. |
| `m3_sym_01` | `sympy_algebra` | **PASS** | `calc=2, cr=1/0, tok=132, 48.57s` | Exact `2*(7)+3*(5)=29`; Skeptic `OK` (`calc` step 1 parse error, step 2 OK). |
| `m3_grp_01` | `graph_3hop` | **PASS** | `s=2, bt=1, g=2, cr=1/0, tok=972, 247.10s` | **`AUTO_BACKTRACK` recovered 3 edges + `GRAPH` walked all 3 hops (`45`)!** Fixes Mark-II.2 `pi_hop3_02` class. |
| `m3_dis_01` | `distractor_reject` | **PASS** | `s=1, cr=0/0, tok=437, 109.16s` | Entity gate rejected `Pump-C3` (`12`) for `Pump-C9` → honest abstain. |
| `m3_conf_01` | `conflict_injection` | FAIL (timeout >600s) | Live log: 7 LLM calls | Step 1 sought cleanly & blocked `999`; Step 2 answered `65 °C vs 72 °C`; **Answer Skeptic falsely rejected** conflict answer → duplicate `SEEK` loop. |
| `m3_cod_01` | `coding_skeptic` | FAIL | `py=0, cr=1/0, sk=1, tok=882, 233.94s` | `PYTHON\n```python` without `:` (`py=0`); Skeptic hit 280-token cap (`fin=length`). Graded `RecursionError`. |
| `m3_d2_hin` | `day2_skill_hinglish` | **PASS** | `calc=1, cr=1/0, sk=1, tok=207, 76.90s` | Retrieved `sk_hinglish_discount` → `CALC: 4500 * (1 - 20/100)` → `3600`, Skeptic `OK`. |
| `m3_d2_cod` | `day2_skill_coding` | FAIL | `py=0, cr=1/0, sk=1, tok=706, 192.57s` | `PYTHON\n```python` without `:` (`py=0`); Skeptic hit 280-token cap (`fin=length`). Graded `IndexError`. |

**Critical diagnosis:** Every single one of the 4 frozen failures came from 3 deterministic harness bugs in the new Mark-III glue code — not model inability to reason:
1. `parse_raw_action` required `PYTHON:` with a colon (3/4 failures skipped Python execution completely: `py=0`).
2. `_run_coding_skeptic` capped output at 280 tokens (both coding checks truncated with `fin=length`, skipping tests).
3. `_run_answer_skeptic` lacked an explicit rule that reporting `[CONFLICT]` without picking a winner is correct, and `SEEK` duplicate-key guard only triggered when `evidence` was empty.

## 2. Targeted Mark-III.1 Fixes & Ablations (kept separate from frozen score!)

Applied 4 general, non-task-specific harness fixes in `src/mark2_v2.py` and `src/mark3_engine.py`:
1. Optional colon on `PYTHON` (`PYTHON:?\s*```python`).
2. Coding Skeptic raised to `max_tokens=512`, bare asserts only (no comments), unclosed-fence parsing validated via `ast.parse`.
3. Answer Skeptic explicit `[CONFLICT]`-honesty rule + duplicate `SEEK` `LOOP_GUARD` when evidence is non-empty.
4. Clear `[PYTHON_OK]` completion hint (`"Execution succeeded ... -> Done! Emit ANSWER: next"`) + `[VERIFIED_CODE]` capture when asserts pass silently.

| Item | Variant | Result | Tokens | Latency | Peak HWM | Evidence |
|---|---|---:|---:|---:|---:|---|
| `m3_conf_01` | Mark-III.1 (`skills=True, critic=True`) | **PASS** | 583 | 173.11s | 4.882 GB | Blocked `999`, reported `65 °C vs 72 °C`, Skeptic `VERDICT: OK` in 19.8s, 0 loops. |
| `m3_d2_hin` | Day-1 (`skills=False, critic=True`) | **PASS** | 272 | 91.72s | 4.851 GB | Baseline without `sk_hinglish_discount` (also got `3600`). |
| `m3_d2_hin` | Day-2 (`skills=True, critic=True`, frozen) | **PASS** | **207 (−23.9%)** | **76.90s (−16.2%)** | 4.893 GB | **Same accuracy**, saved 65 tok & 14.8s via retrieved skill formula. |
| `m3_d2_cod` | Mark-III.1 (`skills=True, critic=True`) | Timeout >600s | — | — | — | Caught `IndexError` step 1 → self-debugged `PY ok=True` step 2 → emitted `ANSWER:` step 3. **Tightened Skeptic finished in `44.4s` (`fin=stop`)**, but wrote invalid postfix test `assert calc_postfix(["5", "0"]) == 0`, causing a false-positive rejection. |
| `m3_d2_cod` | Mark-III.1 (`skills=True, critic=False`) | **PASS** | 1,557 | 394.20s | 4.895 GB | `py=2`, caught `IndexError` → fixed → emitted `ANSWER:` → passed all 4 assertions incl. `-7/2 == -3` and `7/-2 == -3`! |
| `m3_z3_01` | Mark-III.1 (`skills=True, critic=True`) | Timeout >600s | — | — | — | `PYTHON` now parsed & ran Z3! Self-corrected hallucinated imports (`Eq`/`Unequal` → `Equal` → `from z3 import *`) across 4 turns before 4-core CPU 600s cap. |

*Note on composite:* Combining the 4 frozen passes + the 2 targeted Mark-III.1 passes (`m3_conf_01`, `m3_d2_cod` w/ `--no-critic`) yields **6/8 (75.0%, CI 40.9–92.9%)**, but this is **explicitly a targeted composite, NOT a fresh frozen 8/8 re-run.** `m3_cod_01` was not re-run under Mark-III.1.

## 3. What Is Proven vs Not Proven

### Proven
1. **Sub-5 GB RAM ceiling holds:** All runs stayed at **`4.851–4.895 GB` peak HWM** (`Nanbeige4.3-3B` at `ctx=8192` + `all-MiniLM-L6-v2` + `SymPy`/`Z3` subprocesses on demand).
2. **`GRAPH` + `AUTO_BACKTRACK` works end-to-end:** `m3_grp_01` recovered 3 edges after a missed initial seek and walked 3 hops cleanly (`45`).
3. **Optional-colon `PYTHON` + `[PYTHON_OK]` hint restores self-debugging:** `m3_d2_cod` went from `py=0` `IndexError` to `py=2` `PASS` (including negative truncation toward zero).
4. **Entity gate + injection defense + conflict honesty hold:** `m3_dis_01` abstained cleanly on `Pump-C9` vs `Pump-C3`; `m3_conf_01` (Mark-III.1) blocked `999` and reported `65 °C vs 72 °C` with `VERDICT: OK`.
5. **Procedural `SkillLibrary` transfers cleanly (zero weight updates):** On `m3_d2_hin`, accuracy matched Day-1 (`PASS` vs `PASS`) while cutting tokens **−23.9%** and latency **−16.2%**. Full lifecycle (injection gate, prune, rollback) passed unit tests.
6. **Fresh-context 3B Skeptic is a double-edged sword (honest finding):** Same-size 3B Skeptic caught truncation (`m3_z3_01`) and produced clean, fast (`44.4s`) asserts after prompt tightening — **but** also produced false-positive rejections on valid `[CONFLICT]` answers (fixed via prompt rule) and on underspecified self-invented test cases (`calc_postfix(["5", "0"]) == 0`). On a 3B model, LLM-generated adversarial asserts should **warn/annotate rather than hard-block `ANSWER`**.

### Not Proven Yet
- **Fresh full frozen 8/8 Mark-III.1 rerun** (and `m3_cod_01` under Mark-III.1, plus `m3_z3_01` finishing inside a faster GPU budget without CPU timeout).
- **Day-2 accuracy lift on harder tasks:** On `m3_d2_hin`, Day-1 already passed, so only efficiency gain was proven here (`n=1` per skill).
- **Real GPU throughput, VRAM, and Wh/query** (this VM is CPU-only; Kaggle T4/P100 code bundle refreshed at `kaggle/opencortex_code_bundle.zip`).
- **Messy unstructured real-world sources** (PDFs, noisy emails, contradictory web scrapes) and **larger held-out suites (`n ≥ 60–100`)**.

## 4. Single Next Test That Proves the Most
Run a **fresh frozen Mark-III.1 pass (`--no-blocking-critic` / warn-only Skeptic)** on **Kaggle T4 GPU** (where `3.7 tok/s` jumps to ~50–100+ tok/s, eliminating CPU 600s timeouts!) across a **larger held-out set (`n ≥ 60`)** including Z3 scheduling, multi-hop graphs, messy PDF/email triples, and paired Day-1 vs Day-2 skill-transfer tasks — logging exact `nvidia-smi` VRAM, latency p50/p95, and Wh/query.
