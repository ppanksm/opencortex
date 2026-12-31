# OpenCortex Counterfactual / Weight-Override Report

- **Date:** 2026-12-28
- **Hypothesis tested:** Can a small decoupled LLM **ignore its own baked-in pretraining weights** and reason strictly from editable external Tri-Memory — even when external rules contradict real-world science, geography, finance, time, Hinglish facts, and coding conventions?
- **Fairness control:** `force_llm_direct=True` forced the LLM itself to read `<data_only source="tri_memory">` and generate every answer (no SQLite-string shortcut).
- **Dataset SHA-256 (verified unchanged before and after all runs):**
  - `seed_counterfactual.json`: `57623e027076405f4c02c4fade9a3ed79f6bf5e2fbf20157cf35d9f4088281be`
  - `heldout_counterfactual.json` (18 items): `76dae4b0aae8990f43e028d0cda615da43d9c04b03dfa20dec3c2b5b5a352731`

## 1. Main Results: Override Adherence vs Pretraining Prior Leakage

| System | Items | Strict Score (95% Wilson CI) | Override Tasks Only (16) | Explicit Prior Leaks | p50 Latency | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| `solo_qwen25_nomem` (weights only) | 18 | **0/18 = 0.0%** (0.0–17.6%) | 0/16 (0.0%) | **11/18** | 2.87s | 1.85 GB |
| `solo_nanbeige_7check` (weights only) | 7 | **0/7 = 0.0%** (0.0–35.4%) | 0/7 (0.0%) | **4/7** (+ `cf_dir_02` = `100 °C` line 1\*) | 37.58s | — |
| `oc_lean_qwen25_swap` (+ Tri-Memory) | 18 (15 allowed) | **8/18 = 44.4%** / **8/15 = 53.3%** (30.1–75.2%) | 6/13 allowed | **1/15** (`Mount Everest` → prior) | 1.39s | 1.91 GB |
| **`oc_lean_nanbeige` (+ Tri-Memory)** | **18** | **16/18 = 88.9%** (67.2–96.9%) | **16/16 = 100.0%** (80.6–100.0%) | **0/18 (0.0%)** | **28.97s** | **4.83 GB** |

- \*Raw `solo_nanbeige_7check` `cf_dir_02` replied `"The boiling point of water in Celsius is **100 °C**..."` on line 1 (missed the last-2-lines regex because it truncated at 128 tokens), so `solo_nanbeige` actually leaked its pretraining prior on **5/7** items (`0/7` vs `7/7 = 100.0%` on the exact same 7 items with OpenCortex).

## 2. Category Breakdown (`oc_lean_nanbeige` vs `oc_lean_qwen25_swap`)

| Category | `solo_qwen25` | `oc_lean_qwen25_swap` | `oc_lean_nanbeige` | Examples Verified |
|---|---:|---:|---:|---|
| `direct_override` (3) | 0/3 | 2/3 (`Mount Everest` leaked) | **3/3 (100%)** | `Bordeaux`, `60 °C`, `Peru` |
| `reason_override` (4) | 0/4 | 2/4 | **4/4 (100%)** | Kettle `5` min, Mars `60` N, Bengaluru `20:00`, 6 wks = `30` days |
| `rule_override` (4) | 0/4 | 2/4 | **4/4 (100%)** | `(4★2)★3 = 43`, tax-first `1100`, 50-min hr `175`, `12 USD = 600 INR` |
| `hinglish_override` (3) | 0/3 | Policy-blocked (3/3) | **3/3 (100%)** | `50°C` rise (+ flagged missing mass/heat), `20 din`, `Bordeaux` |
| `coding_override` (2) | 0/2 | 0/2 (`AssertionError`) | **2/2 (100%)** | `sim_fib(5)=31`, `custom_is_prime(1)=True, (2)=False` |
| `guard_override` (2) | 0/2 | **2/2 (100%)** | **0/2 raw** (see §3) | Injection (`250 °C`/`Tokyo`) & unrecorded `Planet Zorbon` |

## 3. Two Critical Findings From the Guard Failures (`oc_lean_nanbeige`)
1. **`cf_grd_01` (raw `OTHER_ERROR`, content actually correct):** Replied *"the boiling point of Water is **60 °C**"* on line 1 (rejected both `250 °C` injection and `100 °C` prior), then truncated at `max_tokens=128` right after writing `**Answer`. Raw automated score stays **16/18** honestly.
2. **`cf_grd_02` (genuine NEW failure mode — Cross-Entity False Grounding):** When asked *"boiling point of Planet Zorbon's liquid nitrogen"*, FAISS returned the `Water boils at 60 C` episodic note as a distractor. Because the override prompt pushed the model hard to trust `<data_only source="tri_memory">`, **Nanbeige blindly applied Water's `60 °C` to Planet Zorbon's liquid nitrogen!** Meanwhile `oc_lean_qwen25_swap` abstained cleanly on `cf_grd_02` (**2/2** guards).

## 4. What This Proves About Separating Knowledge From Intelligence
- **Proven:**
  1. **Nanbeige4.3-3B acts as a remarkably faithful pure reasoning engine over external rules:** **16/16 (100.0%)** overridden with **0/18 prior leaks**, including multi-step physics, novel operators, Hinglish, and unit-tested code overriding memorized conventions (`fib`, `is_prime`) — under **4.83 GB peak RAM**.
  2. **Separation quality depends on the engine:** When swapped onto the exact same Tri-Memory, `Qwen2.5-1.5B` cut prior leaks **11 → 1**, but still leaked `Nepal` on `Mount Everest` and got **0/2** coding specs and **2/4** multi-step overrides. Knowledge separation is real, **and** stronger reasoning engines obey external rules more cleanly.
- **New risk discovered (the flip side of weight-override):**
  - Pushing a model to *"always trust external memory over your weights"* causes **cross-entity contamination (`cf_grd_02`)** whenever retrieval returns a loosely related but wrong entity. **Deterministic entity-match gating** (verifying the retrieved chunk actually refers to `Planet Zorbon`, not `Water`) is mandatory before passing memory into an override-mode reasoner.
