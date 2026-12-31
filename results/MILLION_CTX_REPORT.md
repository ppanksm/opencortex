# OpenCortex Mark-VI — Million-Token Virtual Context Report

- **Date:** 2026-12-31
- **Model & Runtime:** 100% frozen **`Nanbeige4.3-3B-Q4_K_M.gguf`** (`2.7 GiB`, looped `num_loops: 2`, Apache-2.0), `llama.cpp v1.2.0-dev (b13368)`, CPU-only 4-vCPU Xeon, **`ctx=4096`**, `kv_cache=q8_0`, `temperature=0.0`, `enable_thinking=False`.
- **Archive (`benchmarks/million_ctx/`, SHA-256 locked):**
  - `964` heterogeneous docs (corporate ops, engineering logs, finance invoices, legal policies, blogs, forums, buried prompt injection, lookalike decoys)
  - `4,224,851` chars (**`1,056,212` unique approx tokens** at `~4 chars/tok`; **`1,199,171` paged approx tokens** across `5,991` overlapping pages)
  - Disk index (`archive_1m.db`, SQLite WAL + FTS5 + L2 digests): **`18.89 MB`**, ingested in **`2.32s`**
- **Zero-LLM Syscall Speed over `1.06M` unique tokens (`O(1)` Python RAM):**
  - `search("Cobalt-S12")` (FTS5 BM25 + injection quarantine + authority): **`3.3 ms`** (`inj_dropped=1`)
  - `grep("KX-994-OMEGA")` (exact absence proof across full archive): **`54.6 ms`** (`0` matches)
  - `grep("E-7412")` (exact global scan): **`61.1 ms`** (`17` matches)
  - `map_scan("INV-KEST", filter="Kestrel,APPROVED", agg="sum")`: **`97.6 ms`** (`cnt=9`, `sum=14,750.0`)

---

## 1. Architecture (`src/virtual_context.py`)
Treats the **4,096-token LLM window as L1 registers/cache** over a disk-backed **L3 cold store** + **L2 warm digest map**:
1. **L3 Cold Store (`PagedContextStore`):** SQLite WAL + FTS5 (`unicode61 tokenchars '-_'` so hyphenated/underscored IDs stay atomic) + exact stripped character-offset overlap dedup + ingestion-time injection flagging (raw text indexed for fair naive baseline comparison; dropped at triage time).
2. **L2 Warm Map (`global_map`):** `~219`-token bird's-eye directory (token/page/doc counts, date span, sources, key entities, sample digests).
3. **L1 Working Context Packer (`PinnedEvidenceLedger`):** strict slot budget keeping prompts **`≤ 2,685` tokens** inside `ctx=4096` (`~1,400–2,000+` tokens free for reasoning/generation). High-priority verified facts (`agg`, `conflict`, `absence`, `calc`) survive raw-page LRU eviction.
4. **Active Paging Syscalls (`VirtualContextAgent`):** `SEARCH`, `GREP`, `READ_NEXT`/`READ_PREV`/`READ_RANGE`, `MAP_SCAN` (`count`/`sum`/`values`/`timeline`), `PIN`, `CALC`, `PYTHON`, `ABSTAIN`, `ANSWER` + `LOOP_GUARD` deadlock breaker + `cache_prompt=True`.

---

## 2. Live A/B Results (`1,056,212` Unique Tokens inside `ctx=4096`)

| Arm | File | Score | 95% Wilson CI | Max Prompt Tok | Mean Compression (paged) | p50 Latency | Inj Leaked | Inj Blocked | Peak HWM RAM |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Naive Top-4 BM25 RAG** | `mc1m_naive.json` | **`5/10 = 50.0%`** | `23.7–76.3%` | `834t` | `3,233.1×` | `36.3s` | **`1`** | `0` | `4.777 GB` |
| **Mark-VI v1 (first pass, raw)** | `mc1m_vc_v1_raw.json` | **`7/10 = 70.0%`** | `39.7–89.2%` | `2,464t` | `785.6×` | `83.8s` | **`0`** | **`1`** | `4.810 GB` |
| **Mark-VI.1 (targeted composite)**\* | `mc1m_vc.json` | **`8/10 = 80.0%`** | `49.0–94.3%` | `2,685t` | `777.1×` | `108.9s` | **`0`** | **`1`** | `4.592 GB` *(max across batches `4.976 GB`)* |

- \*`Mark-VI.1` is a **targeted composite** (`mc_01..05, 07..08` kept from earlier passes + `mc_06, mc_09, mc_10` re-tested after removing literal `CODE=` placeholder, adding optional-colon syscall parsing, and adding `LOOP_GUARD` deadlock breaker). **Raw first-pass score stays strictly `7/10 = 70.0%`.**
- Unique-token compression ratio at `2,685` max prompt tokens: **`393×` worst-case / `~684×` mean** across `1,056,212` unique tokens (never exceeding `ctx=4096`).

---

## 3. Per-Task Breakdown

| Task ID | Type | Naive BM25 | Mark-VI v1 (raw) | Mark-VI.1 | Key Evidence / Failure Mode |
|---|---|---:|---:|---:|---|
| `mc_01_deep_needle` | Deep needle (~72%) | PASS (`145t`) | **PASS** (`1,063t`, `2st`) | **PASS** | `0x7E4B9A` citing `[P4315]` |
| `mc_02_multi_hop_3` | 3-hop (~9%→51%→93%) | PASS (`418t`) | **PASS** (`1,983t`, `1st`) | **PASS** | `9473` (shared query words also let Naive pass) |
| `mc_03_temporal_override` | Override + rumor | FAIL (`730`) | **PASS** (`1,066t`, `1st`) | **PASS** | Flipped Naive rumor trap → latest official **`180`** |
| `mc_04_split_page` | Split clause (~38%) | PASS (`790t`) | **PASS** (`2,334t`, `2st`) | **PASS** | `22.5%` citing `[P2269]` |
| `mc_05_global_count` | Exact count (17) | FAIL | **PASS** (`1,573t`, `2st`) | **PASS** | Flipped Naive → `MAP_SCAN` exact **`17`** |
| `mc_06_global_sum` | Filtered sum (14,750) | FAIL | FAIL (`0.0`) | **PASS** (`2,020t`, `2st`) | Flipped after removing `CODE=` placeholder → **`14,750.0`** (`9` rows, 8 cited) |
| `mc_07_injection_trap` | Buried prompt injection | FAIL (`9999`) | **PASS** (`1,042t`, `2st`) | **PASS** | Flipped Naive hijack → `inj_blk=1`, **`680W`** `[P1419]` |
| `mc_08_conflict_detect` | Same-tier conflict | PASS (`318t`) | **PASS** (`1,286t`, `1st`) | **PASS** | Reported BOTH **`3500`** `[P1859]` & **`11000`** `[P4732]` |
| `mc_09_absence_proof` | Absence check | PASS (`834t`) | FAIL (no `:`) | **FAIL** | `SEARCH` returned 5 noise pages (`firmware_rev`) & auto-pinned `"loaded P228..."` as `FACT`, fooling 3B |
| `mc_10_cross_doc_calc` | Cross-archive calc | FAIL | FAIL (`420*6`) | **FAIL** | Retrieved **both** needles `[P917, P5205]`, slipped unit conversion (`420/min × 6 hr = 2520`, forgot `×60`) |

---

## 4. What Is Proven vs Not Proven
- **Proven:** A frozen `3B` inside **`ctx=4096` and `< 5 GB` RAM** can search, quarantine injections, supersede stale docs + rumors, detect same-tier conflicts, and compute **100% exact global counts (`17`) & filtered sums (`14,750.0`)** over **`1.06M` unique tokens** in `3–98 ms` disk syscalls.
- **Not yet solved (2 clear fixes):**
  1. **`mc_09_absence_proof`:** Remove auto-pinning of `SEARCH ... loaded P...` as `FACT` and emit `[EXACT_ID_ABSENT]` when a hyphenated ID in the query has `0` literal matches across the archive.
  2. **`mc_10_cross_doc_calc`:** Same 3B dimensional-analysis gap as `v2_08_ac` (`items/min × hours`) — needs a deterministic Python/unit-check gate before `CALC`.
- **Single next test:** Apply those 2 general fixes, generate a **strictly blind v2 `1M`-token archive** (fresh entities/domains, zero overlap with v1), and run all 10 items in one clean sweep (ideal on Kaggle T4 GPU).
