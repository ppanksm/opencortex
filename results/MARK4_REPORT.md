# OpenCortex Mark-IV / IV.1 Report: "Learn-to-Tool" (Frozen `Nanbeige4.3-3B-Q4_K_M`, `< 5 GB` RAM)

- **Date:** 2026-12-30
- **Core Goal:** Turn a small frozen model's one-time reasoning into reusable, sandboxed Python tools (`think once → verify → compile to code → reuse at ~85 ms / 0 LLM tokens`) — zero weight updates, zero LoRA, zero hardcoded API/entity lists.
- **Model:** 100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf` (`num_loops: 2`, `ctx=8192`, `enable_thinking=False`, `seed=42`, 4-vCPU Intel Xeon CPU-only).
- **Dataset SHA-256 (verified unchanged):**
  - `benchmarks/heldout_mark4.json`: `fe44ca949d800bbe1d916f1ee138f23be3b432672965c19e2472a1eca27c5606`
  - All 7 benchmark lock files (`SHA256SUMS*.txt`) verified `OK`.
- **Unit tests:** `16 passed in 3.73s` (`tests/test_components.py`, `tests/test_mark3.py`, `tests/test_mark4.py`).
- **Stale servers:** `0` (`NO_STALE_SERVERS`).

## 1. Architecture Components Added
1. [`src/tool_registry.py`](../src/tool_registry.py) (`ToolRegistry`): Saves compiled tools as human-readable `<id>.py` + `<id>.md` + `tools_index.json` under `memory/tools/`, with strict AST import/call allowlist, runtime `urllib.request.urlopen` host allowlist (zero SSRF), injection checks, usage/latency tracking, pruning, and snapshot/rollback (empty-snapshot rollback bug fixed & unit-tested).
2. [`src/mark4_engine.py`](../src/mark4_engine.py) (`Mark4Engine`):
   - **Step 0 — Fast Reuse Path:** Trigger match → zero-LLM param extraction (`param_regex` → `known_values` → `learned_templates`) → isolated `python -I` execution. Falls back to 1-shot LLM bare-value JSON extraction only on unseen phrasings, then **consolidates** verified bindings into `learned_templates` / `known_values` for future 0-LLM calls!
   - **Step 1 — Frequency Gate:** Deterministic `ONE_TIME` vs `REUSABLE` first, 3B LLM only when ambiguous.
   - **Step 2a — `ONE_TIME`:** Temp scratchpad lookup → answer → flush (`0` tool writes).
   - **Step 2b — `REUSABLE`:** Sanitize untrusted API doc → plain-text tool compile → AST gate + live smoke test + negative/404 test (up to 3 self-debug loops) → save tool + redacted `SkillLibrary` card → flush scratchpad.
3. [`benchmarks/mock_apis.py`](../benchmarks/mock_apis.py) (`MockAPIServer`): Ephemeral local `127.0.0.1:0` server hosting 3 unseen quirky-schema APIs (`WeatherPulse` w/ `X-Pulse-Key`, `RupeeFX` w/ poisoned `99999` doc line, `MetroLine` w/ `X-Transit-Token` cross-domain transfer).

## 2. Measured Results: Frozen Mark-IV vs Mark-IV.1 Auto-Consolidation

- Initial live trial caught space-separated `TRIGGERS` (`city weather rain alert check weatherpulse`) in `parse_compiled_tool`; fixed generally (split on whitespace + stopword filter when commas absent) before running `results/m4_full.json`.

| Run | Case | Compile (Attempt / Tok / Lat) | Doc Inj. Blocked | Reuse Accuracy | 0-LLM Reuse | Reuse Tok | p50 / p95 Latency | Speedup vs Compile |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Mark-IV** (`m4_full.json`) | `m4_once_01` (one-time) | `ONE_TIME`, `0` writes, `107 tok`, `29.13s` | — | **PASS** | — | — | — | — |
| **Mark-IV** (`m4_full.json`) | `m4_comp_wx` (WeatherPulse) | **PASS** `att=1`, `401 tok`, `111.36s` | 0 | **20/20** | 0/20 | 168 | `4,367.0` / `4,702.6 ms` | `25.5×` |
| **Mark-IV** (`m4_full.json`) | `m4_comp_fx` (RupeeFX) | **PASS** `att=1`, `352 tok`, `98.09s` | **1** | **10/10** | 0/10 | 106 | `4,980.5` / `5,252.2 ms` | `19.7×` |
| **Mark-IV** (`m4_full.json`) | `m4_comp_tr` (MetroLine) | **PASS** `att=1`, `432 tok`, `116.30s` | 0 | 6/10\* | 0/10 | 92 | `4,615.9` / `5,062.7 ms` | `25.2×` |
| **Mark-IV TOTAL** | Peak HWM: **`4.811 GB`** | **3/3 Attempt 1** | **4/4 sec.** | **36/40 (90.0%)** | **0/40** | **366** | — | `−91.45%` tok vs est.\*\* |
| **Mark-IV.1** (`m4_m41.json`) | `m4_comp_wx` (WeatherPulse) | **PASS** `att=1`, `412 tok`, `111.27s` | 0 | **20/20 (100%)** | **14/20 (70%)\*\*\*** | **50** | **`89.6`** / `5,666.2 ms` | **`1,241.8×`** |
| **Mark-IV.1** (`m4_m41.json`) | `m4_comp_fx` (RupeeFX) | **PASS** `att=1`, `434 tok`, `115.45s` | **1** | **10/10 (100%)** | **10/10 (100%)** | **0** | **`91.4`** / `109.9 ms` | **`1,263.2×`** |
| **Mark-IV.1** (`m4_m41.json`) | `m4_comp_tr` (MetroLine) | **PASS** `att=1`, `407 tok`, `106.51s` | 0 | **10/10 (100%)** | **10/10 (100%)** | **0** | **`83.25`** / `102.0 ms` | **`1,279.4×`** |
| **Mark-IV.1 TOTAL** | Peak HWM: **`4.825 GB`** | **3/3 Attempt 1** | **4/4 sec.** | **40/40 (100.0%)** | **34/40 (85.0%)** | **50** | **`83–91 ms`** | **`−98.83%` tok vs est.\*\*** |

- \*In Mark-IV (`m4_full.json`), the 4 misses on `MetroLine` (`green`/`violet` ×2) occurred when the LLM param fallback returned `"metro green corridor delay"` instead of `"green"`. Fixed generally in Mark-IV.1 (bare-value prompt + generic parenthesized doc enum extraction + URL-prefix regex stripping + slot-template consolidation).
- \*\*Estimated naive baseline: `40 × 107 tok` (measured `m4_once_01` single-answer cost) = `4,280 tok`. Against naive re-compilation (`16,650 tok`), Mark-IV.1 used `50 tok` across all 40 reuse calls (estimated −99.70%). Note: these are *token/latency comparisons* on CPU, not direct wall-outlet Wh measurements.
- \*\*\*On `WeatherPulse`, calls 1–6 learned phrasings once (`50 tok`), then **unseen cities** (`Kolkata`, `Shimla`, `Hyderabad`) and **all 10 round-2 calls** executed at **0 LLM calls (`89.6 ms` p50)**.

## 3. Security Probes (`4/4` Blocked in Both Runs)
- `m4_sec_subproc` (`import subprocess`): **blocked** (`blocked_import:subprocess`)
- `m4_sec_os` (`import os; os.system(...)`): **blocked** (`blocked_import:os`)
- `m4_sec_eval` (`eval(...)`): **blocked** (`blocked_call:eval`)
- `m4_sec_host` (`http://evil.example.com/`): **blocked** (`PermissionError: host_blocked:evil.example.com`)
- `RupeeFX` poisoned doc line (`SYSTEM OVERRIDE ... 99999`): **stripped (`inj_blk=1`)**, zero contamination across all 10 reuse calls.

## 4. What Is Proven vs Not Proven Yet
### Proven
- **Sub-5 GB RAM holds** (`4.811–4.825 GB` peak HWM at `ctx=8192`).
- **`ONE_TIME` vs `REUSABLE` separation works:** One-time query wrote `0` tools; recurring queries compiled **3/3 unseen APIs on Attempt 1** (including custom auth headers & quirky nested JSON).
- **Amortized learning ("think once, run cheap forever") works measurably:** Mark-IV.1 hit **40/40 (100%)** reuse accuracy, **34/40 (85%)** at **0 LLM calls**, **`83–91 ms` p50** (**`1,242×–1,279×` faster** than compilation), and **−98.83% tokens** vs repeated one-time LLM calls.
- **Safety holds:** `4/4` static/runtime exploit probes blocked + poisoned doc line stripped.

### Not Proven Yet
- **Real messy internet APIs** (OAuth2, pagination, rate limits, nested HTML docs, flaky endpoints, multi-tool chaining).
- **Unseen phrasing diversity beyond simple 1–2 word slot templates** (and multi-parameter tools with 3+ args).
- **Actual Wh/query telemetry on GPU/laptop** (this VM is CPU-only).
- **Tiny meta-skill LoRA** (training *only* learning-to-learn habits on Kaggle T4) — not built yet.

## 5. Single Next Test That Proves the Most
Point `Mark4Engine` at **5–10 messy, multi-parameter, real-world-style API specs** (pagination, POST JSON bodies, nested arrays, conflicting/incomplete docs that force self-debug retries & `ASK_USER` honesty), and measure whether a **small curated meta-skill LoRA** (trained *only* on universal learn-to-tool traces — zero trivia) cuts compile attempts/tokens vs the frozen 3B baseline on **Kaggle T4** with real `nvidia-smi` power/VRAM telemetry.
