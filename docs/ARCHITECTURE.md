# OpenCortex Architecture

OpenCortex is a decoupled cognitive runtime built around **100% frozen `Nanbeige4.3-3B-Q4_K_M.gguf`** (`2.7 GiB`, looped transformer `num_loops: 2`, Apache-2.0) running on `llama.cpp v1.2.0-dev (b13368)` under a strict **`< 5 GB` RAM** budget.

> Principle: **jo jis kaam mein fit baithe, wahi wahan** — every subsystem handles only the job it is measurably best at. Knowledge stays in editable files and SQLite/FAISS stores, never baked into weights.

```mermaid
flowchart TD
    U["User Query / Local Archive (1M+ tokens)"] --> CLI["src/interact.py (chat / tools / docs / memory)"]
    CLI -->|chat| SC["OPENCORTEX_SELF.md (SELF_CARD ~200 tok)"]
    CLI -->|memory| M1["Mark-I: Tri-Memory + Active Seeker"]
    CLI -->|tools| M3["Mark-III: SymPy CALC / Python / Z3 / Graph / Skills"]
    CLI -->|APIs| M4["Mark-IV: Learn-to-Tool (AST Sandbox + 0-LLM Reuse)"]
    CLI -->|RAG prose| M5["Mark-V.1: Data Triage + Injection/Entity/Conflict Gates"]
    CLI -->|1M+ tokens| M6["Mark-VI: Virtual Context OS (ctx=4096 L1 Cache)"]
    M1 --> LLM["Frozen Nanbeige4.3-3B-Q4_K_M (llama-server, q8_0 KV)"]
    M3 --> LLM
    M4 --> LLM
    M5 --> LLM
    M6 --> LLM
    M6 --> L3["L3 Cold Store: SQLite WAL + FTS5 + O(1)-RAM GREP/MAP_SCAN"]
    M6 --> L2["L2 Warm Map: Hierarchical Section Digests (~219 tok)"]
    M6 --> L1["L1 Working View: Pinned Evidence Ledger + Triaged Pages"]
```

## Module Evolution & Design Decisions

### 1. Mark-I — Tri-Memory & Active Epistemic Seeking (`src/memory.py`, `src/epistemic_loop.py`, `src/sleep_cycle.py`)
- **Semantic Memory (SQLite):** Structured `(subject, predicate, object, source, updated_at, active)` triples with conflict flags.
- **Episodic Memory (FAISS `IndexFlatIP` + JSONL):** Timestamped experiences embedded via on-demand `all-MiniLM-L6-v2-Q8_0.gguf` (`24 MB`).
- **Procedural Memory (Markdown):** Human-readable playbooks under `memory/playbooks/`.
- **Active Seeking Loop:** Instead of guessing from stale parametric weights, the model executes bounded `SEEK` → entity/injection gate → `CALC` / `ASK_USER` / `ANSWER` cycles. Live `/teach` writes update memory immediately with zero retraining.
- **Sleep Cycle:** Offline distillation from episodic logs into verified SQLite triples, noise pruning, conflict detection, and rollback snapshots.

### 2. Mark-III / III.1 — Symbolic Precision & Skill Memory (`src/mark3_engine.py`, `src/symbolic_tools.py`, `src/skill_memory.py`)
- Adds SymPy exact evaluation, isolated Python sandbox execution (`6s` timeout), Z3 constraint solving, deterministic BFS `GRAPH` walk, `AUTO_BACKTRACK`, and a reusable `SkillLibrary`.
- Includes `LOOP_GUARD` against duplicate `SEEK` calls and learned lesson: a same-size 3B Red-Team Skeptic produces false-positive rejections on coding tests (prefer warn-only over hard-reject).

### 3. Mark-IV / IV.1 / IV.2 — Learn-to-Tool (`src/tool_registry.py`, `src/mark4_engine.py`)
- Classifies tasks as **`ONE_TIME`** (direct solve, `0` registry writes) vs **`REUSABLE`** (compile a reusable Python tool from untrusted API docs).
- Sanitizes API docs before compilation, validates generated code via AST import/call allowlist + runtime host allowlist, executes live smoke + negative tests with self-debug retry (`max_compile_attempts=3`), and promotes verified tools into `ToolRegistry`.
- **Zero-LLM Slot Consolidation:** Parameter extraction templates and enum values resolve repeated natural-language queries in `83–137 ms` (`953×–3,415×` faster than recompiling).

### 4. Mark-V / V.1 — Active Data Triage (`src/data_triage.py`, `src/mark5_pipeline.py`)
- Hybrid BM25 + dense embedding retrieval + HTML boilerplate stripping.
- **Hard Gates:** Prompt-injection drop, entity/variant prefix mismatch (`Phone-X12` vs `Phone-X12-Pro`), unseen person-name mismatch (`Rohan Verma` vs `Rohan Mehta`), and `FAST_ABSTAIN` (`0` tok, `0.0s`).
- **Scoring & Resolution:** Relevance + source authority ladder (`verified_sqlite` > `official_doc` > `local_doc` > `blog` > `forum` > `untrusted_paste`) + freshness decay; supersedes stale drafts and explicitly surfaces same-tier disagreements as `[CONFLICT]`.

### 5. Mark-VI — Virtual Context OS (`src/virtual_context.py`)
Treats `ctx=4096` as **L1 CPU registers/cache** over a **disk-backed 1M+ token archive**:
- **L3 Cold Store (`PagedContextStore`):** SQLite WAL + FTS5 (`unicode61 tokenchars '-_'` preserves hyphenated/underscored IDs atomically) with exact stripped character-offset overlap dedup and ingestion-time injection flagging.
- **L2 Warm Map (`global_map`):** `~219`-token directory covering total tokens, pages, docs, dates, sources, key entities, and sample digests.
- **L1 Budget Packer (`PinnedEvidenceLedger`):** Reserves strict slot budgets so prompts stay `≤ 2,685` tokens inside `ctx=4096`. Verified `agg`, `conflict`, `absence`, and `calc` findings survive raw-page LRU eviction.
- **Active Paging Syscalls:** `SEARCH`, `GREP`, `READ_NEXT`/`READ_PREV`/`READ_RANGE`, `MAP_SCAN` (`count`/`sum`/`values`/`timeline`), `PIN`, `CALC`, `PYTHON`, `ABSTAIN`, `ANSWER` + `LOOP_GUARD` deadlock breaker + `cache_prompt=True`.
