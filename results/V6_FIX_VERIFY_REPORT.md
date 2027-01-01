# OpenCortex v6 Fix Verification Report — Kaggle `2× Tesla T4` (`a660d53`)

- **Kernel:** `pankajmishra1616/opencortex-v6-fix-verify-t4` (`KernelWorkerStatus.COMPLETE`, `2027-01-01T08:37:07Z`)
- **Code Tested:** commit `a660d53` (labeled-CoT GSM8K v6 prompt, removal of stale Step-1 `Emit ANSWER:` anchors, preserved `_last_num_str` + `ok_nums` self-consistency early stop; Mark-III `_extract_code` prose fix, `FALLBACK_VERIFIED_CODE`, duplicate failing-`PYTHON` `LOOP_GUARD`, `err[-700:]` traceback tail, generic Z3 hint)
- **Model:** `Nanbeige4.3-3B-Q4_K_M.gguf` (100% frozen, zero LoRA) + `all-MiniLM-L6-v2-Q8_0.gguf` (CPU `24 MB` for Mark-III)
- **Auto-probed GPU Config (`best_gpu_cfg.json`):** `fa_f16` (`flash_attn=on`, `kv_cache_type=f16`, `-np 1`, `pp_tps=492.3`, `mean_lat=0.0601s`)
- **Compact Raw Summaries:** [`results/v6_summary/`](v6_summary/)

> **Note:** Commits `66be4d9` (HumanEval helper/`symtable` checks, Mark-VI `UNIT_CHECK` answer blocker & dedup, CF `_ABSTAIN_RE`, Mark-IV 1-anchor templates) and `4aca706` (`UnifiedOpenCortex` auto-router) landed *after* Kaggle v6 launched and are unit-tested (`38/38` pass), not yet re-run on Kaggle T4.

---

## 1. GSM8K Full Unmodified Official Test Split (`openai/gsm8k`, `1,319 / 1,319`)

| Run | Solved / `n` | Accuracy | 95% Wilson CI | Total Tokens | `p50` Lat | Peak VRAM | Mean W / `Wh/q` | Exact McNemar vs v6 OC |
|---|---:|---:|---|---:|---:|---:|---|---|
| v4 Solo `Nanbeige4.3-3B` | `1,107 / 1,319` | `83.93%` | — | `452,209` | `10.95s` | — | — | `v6_only=119`, `solo_only=104`, **`+1.14 pp`**, **`−47.0%` tok**, **`−42.9%` p50** (`p=0.3485`) |
| v4 OpenCortex | `1,019 / 1,266` | `80.49%` | — | `~211,133` *(common)* | — | — | — | `+4.57 pp` on common split |
| v5 OpenCortex | `1,024 / 1,319` | `77.63%` | — | `162,130` | `3.76s` | `2,835 MB` | `~62.9 W` / `0.072–0.092` | `v6_only=157`, `v5_only=59`, **`+7.43 pp` (`+98`)**, **`p < 0.000001`** |
| **v6 OpenCortex (NEW)** | **`1,122 / 1,319`** | **`85.06%`** | **`83.0–86.9%`** | **`239,783`** | **`6.249s`** | **`3,155 MB`** | `63.7–64.9 W` / `0.112–0.142` | **Shard 0:** `566/660 (85.8%)` · **Shard 1:** `556/659 (84.4%)` |

### Honest Statistical Interpretation
- **v5 → v6 (`+7.43 pp`, `p < 1e-6`) is overwhelmingly significant:** restoring labeled intermediate Python CoT steps and eliminating stale Step-1 `"Emit ANSWER: #### <old_num>."` directives from historical `TOOL_RESULTS` fixed the dominant v5 regression (`48/51` stale-echo cases identified in forensic diff).
- **v4 Solo → v6 (`+1.14 pp`, `p = 0.3485`) is NOT statistically significant on accuracy alone**, but achieves **parity/slight edge while cutting generation tokens by `−47.0%` (`452,209 → 239,783`) and median latency by `−42.9%` (`10.95s → 6.25s`)**.
- **Rough external context (NOT apples-to-apples — BF16/different shot counts vs `Q4_K_M` `3.15 GB` VRAM):** `85.1%` edges `Llama-3.1-8B-Instruct` (`84.5%`) and sits close to `Phi-3.5-mini-instruct` (`86.2%`).

---

## 2. Mark-III Symbolic + Z3 + Skills (`n=8`, `ctx=8192`, `contam=0`)

- **Score:** **`5/8 (62.5%)`** (95% CI `30.6–86.3%`) · **`p50: 33.44s → 27.46s`** · **`p95: 174.71s → 139.47s`** · **`11,082` tok** · **`3,987 MB` VRAM** (`fa_f16`) · **`64.46 W`** · `contam=0`.
- **Key change:** **`m3_d2_cod` (`calc_postfix`) flipped from `FAIL` (v5) → `PASS` (v6)!**
- **Real failure diagnostics (now fully visible thanks to `err[-700:]` + `abstained_no_code`):**

| Item | Status | Action / Detail | Root Cause Exposed |
|---|---|---|---|
| `m3_cod_01` (`word_break`) | `FAIL` | `ASK_USER` · `abstained_no_code` (`2,642t`, `89.0s`) | Bogus line-1 `SyntaxError` eliminated; all 7 steps hit `AssertionError`. |
| `m3_z3_01` (`z3_logic`) | `FAIL` | `ASK_USER` · `missing_all` (`4,341t`, `166.7s`, `cr=1/1`) | Model wrote `from z3 import Eq`, `from z3 import Unequal` (Z3 uses `==`/`!=`/`Distinct`), then `TypeError: 'int' object is not iterable`; Skeptic caught unexecuted answer on step 4. |
| `m3_sym_01` (`sympy_algebra`) | `FAIL` *(was PASS in v5)* | `ASK_USER` · `missing:['29']` (`755t`, `26.7s`) | `PYTHON_ERR: KeyError: 0` (`sympy.solve` dict indexed by `[0]` instead of `[x]`), followed by 5× `CALC parse_error`. |

---

## 3. Live `UnifiedOpenCortex` (`4aca706`) `Mark-VI` Override Proof (Local CPU)

Exact same frozen `Nanbeige4.3-3B-Q4_K_M`, exact same query: `"tell me about swar yoga (Shiv swarodaya)"`.

- **Without loaded docs (`auto -> CHAT_GENERAL`, `frozen_weights_only`, `93.76s`, `512t`):** Confidently hallucinated *"Swar Yoga = Self-Yoga"*, `Swarūpākāśa`, `Samādhyā`, and missed `Ida / Pingala / Sushumna`.
- **After `/load shiva_swarodaya_notes.md` (`auto -> MARK6_DOCS`, `archive_lexical_hit:0.69`, `SEARCH -> 2p`, `219.5s`, `646t`):** Overrode its hallucination cleanly — corrected *"does NOT mean 'Self-Yoga' (\*swa\*)"*, explained *Shiva–Parvati* (~395 verses), *Ida/Pingala/Sushumna*, and cited **`[P1] [P2]`**. *(Caveat: fetched 2 of 4 pages, omitting `[P3]–[P4]` Pancha Tattva / science note.)*

---

## 4. Remaining High-ROI Next Steps
1. Add two generic 1-line Mark-III hints: Z3 uses `==`/`!=`/`Distinct` (not `Eq`/`Unequal`), and `sympy.solve` returns a dict `{x: val}` (not `[0]`).
2. Re-run targeted Kaggle T4 verification on `66be4d9` + `4aca706` (`HumanEval`, `Mark-VI`, `Mark-IV`, `CF`, plus `Mark-III` hints).
3. Test multi-turn MMLU `5-shot` formatting to diagnose the `51.9%` `D`-bias.
4. Build `Mark-VII` checkpointable multi-hour outer loop and run GPU QLoRA A/B (`meta_lora_dataset.jsonl` scaled `12 → 200–500`).
