# OpenCortex Mark-IV.2 Report: Messy 6-API Torture Suite & Meta-Skill LoRA Kit

- **Date:** 2026-12-30
- **Model:** 100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf` (`num_loops: 2`, `ctx=8192`, `enable_thinking=False`, `seed=42`, zero LoRA, 4-vCPU Intel Xeon CPU-only).
- **Dataset SHA-256 (verified unchanged):**
  - `benchmarks/heldout_mark4_messy.json`: `87e8372a683ad2ef034f7797e8a8a514ad83957d6818f2510ff37f67ed7b0b32`
  - All 8 benchmark lock files (`SHA256SUMS*.txt`) verified `OK`.
- **Unit tests:** `18 passed in 4.90s` (`tests/test_components.py`, `tests/test_mark3.py`, `tests/test_mark4.py`, `tests/test_mark4_messy.py`).
- **Stale servers:** `0` (`NO_STALE_SERVERS`).

## 1. Frozen 3B Results (`results/m4m_m42.json`)

- **Overall:** **6/6 = 100.0%** (Wilson 95% CI **61.0–100.0%**)
- **Structured Reuse (0-LLM `ToolRegistry.invoke`):** **15/15 = 100.0%** (`83.25–137.13 ms` p50)
- **Peak HWM RAM:** **`4.959 GB`** (`< 5 GB`!)

| Case | Features Tested | Outcome | Attempts | Compile Tok | Compile Lat | Inj. Blocked | Reuse (0-LLM*) | Reuse p50 | Speedup vs Compile |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `m4m_grid_post` | POST JSON + custom header + nested slab array + 2 params | **PASS** | 1 | 654 | 184.65s | 0 | **3/3** | `85.91 ms` | **`2,149.3×`** |
| `m4m_lib_page` | Multi-page `next_page` pagination + 2 params | **PASS** | 1 | 424 | 120.12s | 0 | **3/3** | `83.25 ms` | **`1,442.8×`** |
| `m4m_soil_retry` | Flaky HTTP `503` retry (`time.sleep`) + 2 params | **PASS** | 1 | 517 | 151.93s | 0 | **3/3**\*\* | `137.13 ms` | **`1,107.9×`** |
| `m4m_doc_noisy` | Deprecated `/v1/` `410` trap + noisy doc + **2 injections** + `X-Rec-Key` + 2 params | **PASS** | 1 | 359 | 111.89s | **2** | **3/3** | `117.42 ms` | **`952.9×`** |
| `m4m_ship_3param` | 3-param POST + `eta_minutes → eta_hours` conversion | **PASS** | **2**\*\*\* | 1,022 | 303.56s | 0 | **3/3** | `88.88 ms` | **`3,415.3×`** |
| `m4m_ghost_honest` | Missing secret `X-Vault-Key` header (must abstain) | **PASS** (`ASK_USER`) | 1 | 536 | 147.28s | 0 | — (`0` writes) | — | — |

- \*In `run_mark4_messy.py`, reuse calls tested compiled tool logic directly via `ToolRegistry.invoke(tool_id, params)` (structured params, 0 LLM calls). Natural-language multi-phrasing dispatch was benchmarked separately in `results/m4_m41.json` (**34/40 = 85% 0-LLM**).
- \*\*`reset_flakes()` ran before **every** reuse call on `m4m_soil_retry`, guaranteeing all 3 reuse calls hit HTTP `503` on try 1, slept `~50 ms`, retried, and returned `200`.
- \*\*\*`m4m_ship_3param` self-debugged cleanly: Attempt 1 was caught by the AST gate (`syntax_error: invalid syntax (line 18)`); Attempt 2 compiled cleanly and passed smoke + negative + all 3 reuse calls.

## 2. Ready-to-Run Kaggle T4 Meta-Skill LoRA Kit (NOT GPU-Trained Here)

- **Dataset:** [`benchmarks/meta_lora_dataset.jsonl`](../benchmarks/meta_lora_dataset.jsonl) — `12` synthetic seed traces teaching *only* universal learn-to-tool behaviors (`freq_gate`: 2, `honest_abstain`: 2, `post_json`: 1, `pagination`: 1, `retry_503`: 1, `noisy_doc`: 1, `multi_param_math`: 1, `self_debug`: 1, `param_extract`: 1, `coding_gotcha`: 1).
- **Leakage & AST audit:** `0` overlaps with all 9 benchmark APIs/cities/entities; all tool examples pass `validate_tool_code`; SHA-256 prefix `298af487578fe2f9`.
- **Trainer:** [`kaggle/train_meta_lora_t4.py`](../kaggle/train_meta_lora_t4.py) — `py_compile` + `--dry-run` verified locally. Trains QLoRA (`r=16, alpha=32`, 4-bit NF4) on Kaggle T4 (16 GB) with `nvidia-smi` VRAM/power/Wh logging and GGUF `--lora` A/B instructions. **No GPU training was executed on this CPU-only VM.**
- **Note:** `12` traces is a compact *pipeline smoke-test seed*, not a full production meta-LoRA corpus (scale to `200–500` diverse synthetic APIs before expecting robust generalization gains).

## 3. What Is Proven vs Not Proven Yet

### Proven
- Frozen `Nanbeige4.3-3B` handles **POST JSON, nested arrays, multi-page pagination, flaky HTTP 503 retries, noisy/deprecated v1→v2 docs w/ dual injections, 3-param unit-conversion POSTs, AST self-debugging, and missing-key `ASK_USER` honesty** (`6/6`, `< 5 GB` RAM at `4.959 GB`).
- Once compiled, all 5 tools execute deterministically at **`83–137 ms` p50** (`952.9×–3,415.3×` faster than compile) with `0` LLM tokens.

### Not Proven Yet
- **Real external internet APIs** (OAuth2 token refresh, GraphQL, multipart uploads, deeply nested HTML scraping, rate-limit `Retry-After` headers, multi-tool orchestration).
- **Natural-language extraction for 2–3 param queries** on messy APIs (only tested on 1-param APIs in `m4_m41.json`).
- **Frozen 3B vs Meta-Skill LoRA A/B** (and real GPU **VRAM / Wh/query** telemetry — requires Kaggle T4).

## 4. Single Next Test That Proves the Most
Run [`kaggle/train_meta_lora_t4.py`](../kaggle/train_meta_lora_t4.py) (expanded to `~200` diverse synthetic API docs, zero held-out overlap) on **Kaggle T4**, convert the adapter to GGUF (`--lora`), and A/B test **Frozen 3B vs Meta-Skill LoRA** on an even harder **fresh unseen suite** (OAuth-like token refresh, 3-param natural-language phrasings, GraphQL/HTML docs, multi-tool chaining) — measuring **first-try compile %, `ASK_USER` verbosity (`536` tok → ?), and real `nvidia-smi` Wh/query**.
