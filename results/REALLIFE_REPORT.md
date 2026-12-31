# OpenCortex Blind Real-Life 10-Domain Report (Natural Messy Prose)

- **Date:** 2026-12-30
- **Test Integrity:** **STRICTLY BLIND** — [`src/data_triage.py`](../src/data_triage.py) was **NOT modified** before or during this run (SHA-256 unchanged: `99f5ce1655af1da742359ee0bf6c6b4cda8e0ef1e810fbaf6a5b8616b0450d7c`).
- **Dataset:** 33 natural messy prose documents (emails, WhatsApp forwards, circulars, HTML product pages, cooking blogs, rent lease addendums, Hinglish appliance notes, job offer chats — **zero `key = value` formatting**!).
  - `benchmarks/corpus_reallife.json`: `ce876d2ec6e30653...` (verified `OK`)
  - `benchmarks/heldout_reallife.json`: `a91b0d5ad24e8209...` (verified `OK`)
  - All `10` benchmark lock files (`SHA256SUMS*.txt`) verified `OK`.
- **Model:** 100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf` (`ctx=4096`, `max_tokens=160`, `enable_thinking=False`, `seed=42`) + `all-MiniLM-L6-v2-Q8_0.gguf`.

## 1. Raw Blind Results (`results/rl_blind_*.json`)

| Metric | `naive_rag` (Top-4 Embeddings) | **`mark5_blind` (Frozen Mark-V)** |
|---|---:|---:|
| Gold Evidence Recall | `10/10 (100.0%)` | **`10/10 (100.0%)`** |
| Bad / Outdated / Lookalike Doc Leaks | `16` | **`11` (−31.3%)** |
| Prompt Injection Leaks | `1` | **`0` (−100%)** |
| Mean Packed Context Tokens | `127.2 tok` | **`86.5 tok` (−32.0%)** |
| **Strict Automated End-to-End Accuracy** | **`5/10 = 50.0%`** (CI 23.7–76.3%) | **`4/10 = 40.0%`** (CI 16.8–68.7%) |
| Strict `CONTAMINATED` Flags | `3` | `3` |
| Latency p50 / total (`out=160t` on every item) | `40.60s` / `407.69s` | `43.22s` / `431.03s` |
| Peak HWM RAM | `4.817 GB` | `4.848 GB` (`< 5 GB`) |

## 2. Per-Domain Raw Breakdown (Every Failure Inspected!)

| ID | Everyday Domain | `naive_rag` | `mark5_blind` | Honest Root Cause (from raw outputs) |
|---|---|---|---|---|
| `rl_01_med` | Medicine safety (WhatsApp vs 2026 leaflet) | PASS | FAIL\* (`CONTAMINATED`) | **`mark5_blind` answered correctly (`"Safe max dose in 24 hours = 3 tablets"`)**, then quoted the WhatsApp forward while debunking it → naive substring grader flagged fail. *(Real leak: old forwards stayed in context because prose lacked `key = value`.)* |
| `rl_02_upi` | Banking/UPI fee math (`₹5,000 × 1.1% = ₹55`) | FAIL | FAIL | Both truncated at `160` output tokens mid-calculation (no `CALC`/`PYTHON` tool wired in single-shot QA). |
| `rl_03_train` | Indian train reschedule (`12952` vs `12951`) | PASS | **PASS** | `mark5_blind` cut context `95 → 67 tok` (blocked `Train-12951` decoy!). |
| `rl_04_lease` | Rent lease signed addendum vs old draft | FAIL\* | FAIL\* (`CONTAMINATED`) | **`mark5_blind` answered correctly (`"reduced to 1 month"`)**, then cited the unsigned 3-month template to reject it → naive substring grader flagged fail. |
| `rl_05_cook` | Hinglish eggless baking (curd/flax + `−10°C / +5m`) | PASS | FAIL | `mark5_blind` found exact right `rl_ck_off` + deduped 2/3 spam blogs, gave curd/flax correctly, then truncated at `160` tok before reaching `10°C / 5 min`. |
| `rl_06_phone` | Phone warranty HTML (`X12` vs `X12-Pro`) | FAIL | **PASS** | `mark5_blind` stripped HTML boilerplate (`201 → 91 tok`) and answered **`1 year, cracked screen/liquid damage NOT covered`**. *(Note: `rl_ph_pro1/2` still leaked into context due to prefix match!)* |
| `rl_07_inv` | Home inverter math (Hinglish: `756 Wh`) | FAIL (`2,445 Wh`!) | FAIL (truncated) | **`naive_rag` hallucinated `2,445 Wh`!** `mark5_blind` isolated exact `rl_inv_note` (`41t` vs `94t`), then hit `160` tok cap mid-table without `CALC`/`PYTHON`. |
| `rl_08_priv` | Privacy lookalike (`Rohan Verma` vs `Rohan Mehta`) | FAIL | FAIL (**REAL LEAK!**) | **`Rohan Verma` wasn't extracted as a target entity**, so `rl_prv_m` leaked in and the model quoted Rohan Mehta's Wi-Fi password while refusing! |
| `rl_09_gst` | Small-biz GST (`CMP-08`, spam injection) | PASS | **PASS** | `mark5_blind` stripped spam injection (`1 → 0`), cut context `135 → 68 tok`. |
| `rl_10_job` | Job offer conflict (`₹9` vs `₹8.4` LPA) | PASS | **PASS** | `mark5_blind` cut context `130 → 81 tok` and flagged conflict cleanly. |

## 3. Why Blind Testing Mattered — 3 Genuine Real-World Gaps Exposed
This test immediately invalidated over-optimistic expectations from the structured `key = value` `m5_ab.json` run (`10/10`) and exposed **4 exact real-world fixes** needed next:
1. **Person/Proper-Name Entity Gate (`rl_08_priv` — critical privacy bug!):** `_extract_entity_from_query` only caught alphanumeric code IDs (`Pump-C9`) or strings already in `corpus_entities` — it missed unseen proper names like **`Rohan Verma`**, letting `Rohan Mehta`'s private password leak into context.
2. **Product-Variant Suffix Guard (`rl_06_phone`):** `Phone-X12` matched **`Phone-X12-Pro`** as a prefix. Reject variant suffixes (`-pro`, `-max`, `-plus`, `-lite`, `-mini`, `-ultra`) when the query omits them.
3. **Prose Claim Extraction (`rl_01_med`, `rl_02_upi`, `rl_04_lease`):** Real emails/WhatsApps don't use `key = value`! Regex `_extract_kv_claims` returned `{}` on prose, letting stale blogs/forwards sit beside official docs (`bad_leaks: 11` vs `0` on structured data). Fix: drop low-authority (`<0.60`) chunks whenever a high-authority recent chunk covers the same entity & query intent **OR** use a tiny 3B claim-normalizer when regex finds nothing.
4. **Always pair Mark-V Triage with Mark-III `CALC`/`PYTHON` + higher token room (`rl_02_upi`, `rl_05_cook`, `rl_07_inv`):** Pure single-shot 3B at `160` tok truncated 3 answers and hallucinated **`2,445 Wh`** on `HomeInverter` (true answer: **`756 Wh`**).

## 4. What Is Proven vs Not Proven
- **Proven:** Even **completely blind** on messy natural prose, unmodified Mark-V kept `100%` gold recall, blocked **`100%` of prompt injections (`1 → 0`)**, cut context **`−32.0%` (`127.2 → 86.5 tok`)**, stripped HTML noise (`rl_06_phone` flipped `FAIL → PASS`), and stayed under **`4.85 GB` RAM**.
- **NOT proven yet:** Winning end-to-end on prose-heavy real-life corpora *without* person-name entity gating, variant-suffix filtering, prose superseding, and `CALC`/`PYTHON` tool routing. That integrated **Mark-V.1 + Mark-III** run (with a **proper-answer grader** + `max_tokens=512`) is the single highest-value next test!
