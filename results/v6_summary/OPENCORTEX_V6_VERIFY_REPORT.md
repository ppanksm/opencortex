# OpenCortex v6 Fix Verification Report (Kaggle 2×T4)

# OpenCortex Complete Module Suite — Kaggle GPU Report

- **Generated (UTC):** `2027-01-01T06:21:06Z`
- **GPU:** `Tesla T4` (id `0`, `fa=on`, `kv=f16`, `-np 1`)
- **Model:** `Nanbeige4.3-3B-Q4_K_M.gguf` (100% frozen, zero LoRA) + `all-MiniLM-L6-v2-Q8_0.gguf` (CPU `24 MB`)

| Suite | Baseline | OpenCortex | p50 | Peak VRAM | Mean W | Key Note |
|---|---:|---:|---:|---:|---:|---|
| **Mark-III Symbolic+Z3+Skills** (`n=8`) | — | **`5/8 (62.5%)`** | `27.458s` | `3987.0 MB` | `64.46 W` | `contam=0` |

## GSM8K v6 OpenCortex (vs v4 Solo 83.9% | v4 OC 80.5% | v5 OC 77.6%)

| File | `n` / Expected | Status | v6 Acc | 95% Wilson CI | p50 | Total Tok | Baseline |
|---|---:|---|---:|---|---:|---:|---|
| `full_Q4_K_M_gsm8k_opencortex_MERGED.jsonl` | `1319` / `1319` | `complete` | **`85.1%`** (`1122`) | `83.0–86.9%` | `6.249s` | `239783` | v4 Solo `83.9%` (`452,209t`), v4 OC `80.5%`, v5 OC `77.6%` (`162,130t`) |
