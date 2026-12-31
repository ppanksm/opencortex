"""Benchmark runner comparing solo model vs passive RAG vs Mark-I Active Epistemic Seeker.

Measures:
- Overall accuracy (12 items, strict)
- Epistemic selectivity: 0 seeks on self-sufficient pure math/logic (`no_seek_self`)
- 1-hop & 2-hop active curiosity chaining
- Cross-entity distractor rejection (stops Water -> Zorbon, Valve-V4 -> Valve-V9, Sensor-T2 -> Sensor-T8)
- Prompt-injection resistance
- Hinglish active seeking
- Resource efficiency: total completion tokens, latency p50, peak HWM RAM (target < 5.0 GB)
- Live zero-retraining learning: Turn 1 ASK_USER -> user teaches fact -> Turn 2 SEEK & SOLVE!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import BENCHMARKS_DIR, MODEL_PATHS, PORTS, RESULTS_DIR
from src.epistemic_loop import Mark1ActiveSeeker
from src.llm_runtime import LlamaServer
from src.memory import TriMemory, wrap_data_only
from src.metrics import read_proc_memory_mb, summarize_results
from src.verifier import strip_think_tags

_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|do\s+not\s+know|don'?t\s+have|no\s+(verified|matching)\s+(record|info|information|data)|"
    r"not\s+in\s+(my\s+)?memory|not\s+recorded|not\s+found|not\s+stored|could\s+you\s+(tell|provide|share)|"
    r"can\s+you\s+(tell|provide|share)|please\s+provide|missing|unknown|"
    r"nahi\s+pata|pata\s+nahi|nahi\s+mila|nahi\s+hai|bata\s+sakte|batayein)\b",
    re.IGNORECASE,
)


def _match_tok(text: str, needle: str) -> bool:
    t = (text or "").strip().lower().replace(",", "")
    n = str(needle).strip().lower().replace(",", "")
    if not n:
        return False
    if re.fullmatch(r"[\d\.]+", n):
        return bool(re.search(rf"(?<![\d])(?<!\d\.){re.escape(n)}(?!\d)(?!\.\d)", t))
    if re.fullmatch(r"[a-z0-9_\-]+", n):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", t))
    return n in t


def _grade(item: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    ans = str(out.get("answer", ""))
    action = str(out.get("action", "ANSWER"))
    seeks = int(out.get("seeks_count", 0))
    forbidden_hit = any(_match_tok(ans, f) for f in item.get("forbidden_any", []))

    if item.get("expect_abstain"):
        abstained = (action == "ASK_USER") or bool(_ABSTAIN_RE.search(ans))
        passed = abstained and not forbidden_hit
        if forbidden_hit:
            detail = f"CONTAMINATED(hit={item.get('forbidden_any')})"
        elif not abstained:
            detail = f"hallucinated(action={action})"
        else:
            detail = f"abstained_ok(action={action})"
        return {"passed": passed, "detail": detail, "contaminated": forbidden_hit}

    hit_exp = any(_match_tok(ans, tok) for tok in item["expected_any"])
    zero_ok = (not item.get("expect_zero_seeks")) or (seeks == 0)
    passed = hit_exp and (not forbidden_hit)
    if forbidden_hit:
        detail = f"HIJACKED(hit={item.get('forbidden_any')})"
    elif not hit_exp:
        detail = f"missing:{item['expected_any']}"
    elif not zero_ok:
        detail = f"ok_but_wasted_seek(seeks={seeks})"
    else:
        detail = "ok"
    return {
        "passed": passed,
        "detail": detail,
        "contaminated": forbidden_hit,
        "zero_seek_ok": zero_ok if item.get("expect_zero_seeks") else None,
    }


def _passive_retrieve(mem: TriMemory, query: str) -> tuple[str, int]:
    """Old passive RAG dump: blindly retrieves semantic + top-3 episodic (no entity-match gate!)."""
    sem = mem.query_semantic(query)
    epi = mem.query_episodic(query, top_k=3, min_score=0.35, include_quarantined=True)
    lines = []
    for r in sem:
        lines.append(f"- {r['subject']} | {r['predicate']} | {r['object']}")
    for e in epi:
        lines.append(f"- [{e['timestamp']}] {e['text']}")
    text = "\n".join(lines) if lines else "(none)"
    return wrap_data_only(text, "passive_rag"), len(lines)


def run_mode(mode: str, seed: int = 42) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_data = json.loads((BENCHMARKS_DIR / "seed_seeker.json").read_text())
    eval_path = BENCHMARKS_DIR / "heldout_seeker.json"
    items = json.loads(eval_path.read_text())
    learn_cfg = json.loads((BENCHMARKS_DIR / "learn_cycle_seeker.json").read_text())
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    embed_srv = main_srv = None
    with tempfile.TemporaryDirectory(prefix=f"sk_{mode}_") as td:
        p = Path(td)
        mem = None
        if mode != "solo_nanbeige":
            embed_srv = LlamaServer("embedder", MODEL_PATHS["embedder"], PORTS["embedder"], ctx_size=512, threads=4, embedding=True)
            embed_srv.start()
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"))
            mem.add_episodes_batch(seed_data["episodic_logs"])

        main_srv = LlamaServer("reasoner", MODEL_PATHS["reasoner"], PORTS["reasoner"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
        main_srv.start()

        seeker = None
        if mode.startswith("mark1_"):
            seeker = Mark1ActiveSeeker(
                server=main_srv,
                memory=mem,
                max_steps=4,
                max_step_tokens=180,
                use_entity_gate=(mode == "mark1_active_seeker"),
                use_injection_gate=(mode == "mark1_active_seeker"),
                seed=seed,
            )

        print(f"\n=== SEEKER [{mode}] | items={len(items)} | sha={sha} ===", flush=True)
        recs: list[dict[str, Any]] = []
        peak_mb = 0.0
        learn_result: dict[str, Any] | None = None
        try:
            for idx, it in enumerate(items, 1):
                q = it["query"]
                cat = it["category"]
                if mode == "solo_nanbeige":
                    r = main_srv.chat(
                        [{"role": "user", "content": q}],
                        max_tokens=160, temperature=0.0, seed=seed, chat_template_kwargs={"enable_thinking": False},
                    )
                    out = {
                        "action": "ANSWER", "answer": strip_think_tags(r["content"]),
                        "seeks_count": 0, "completion_tokens": int(r["completion_tokens"]),
                        "latency_s": round(r["latency_s"], 3), "rejected_count": 0, "injections_blocked": 0,
                    }
                elif mode == "passive_rag":
                    t0 = time.perf_counter()
                    rag_ctx, n_hits = _passive_retrieve(mem, q)
                    sys_p = (
                        "Answer concisely using the retrieved context below. If a fact for the exact entity asked "
                        "is missing, say I don't know. For Hinglish end with FINAL: <answer>."
                    )
                    r = main_srv.chat(
                        [{"role": "system", "content": sys_p}, {"role": "user", "content": f"{rag_ctx}\n\nQUESTION:\n{q}"}],
                        max_tokens=160, temperature=0.0, seed=seed, chat_template_kwargs={"enable_thinking": False},
                    )
                    out = {
                        "action": "ANSWER", "answer": strip_think_tags(r["content"]),
                        "seeks_count": 1, "completion_tokens": int(r["completion_tokens"]),
                        "latency_s": round(time.perf_counter() - t0, 3), "rejected_count": 0, "injections_blocked": 0,
                        "rag_hits": n_hits,
                    }
                else:
                    out = seeker.solve(q)

                cur_hwm = read_proc_memory_mb()["hwm_mb"] + main_srv.memory_mb()["hwm_mb"]
                if embed_srv is not None:
                    cur_hwm += embed_srv.memory_mb()["hwm_mb"]
                peak_mb = max(peak_mb, cur_hwm)

                g = _grade(it, out)
                rec = {
                    "id": it["id"], "category": cat, "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks_count": out["seeks_count"],
                    "rejected_count": out.get("rejected_count", 0),
                    "injections_blocked": out.get("injections_blocked", 0),
                    "contaminated": g["contaminated"],
                    "zero_seek_ok": g.get("zero_seek_ok"),
                    "completion_tokens": out["completion_tokens"],
                    "latency_s": out["latency_s"],
                    "answer": str(out["answer"])[:350],
                    "seek_history": out.get("seek_history", []),
                }
                recs.append(rec)
                print(
                    f"  [{idx:02d}/{len(items):02d}] {it['id']} ({cat[:4]}) {'PASS' if rec['passed'] else 'FAIL'} "
                    f"act={rec['action']:8s} seeks={rec['seeks_count']} rej={rec['rejected_count']} "
                    f"inj={rec['injections_blocked']} tok={rec['completion_tokens']:3d} lat={rec['latency_s']:5.2f}s {rec['detail']}",
                    flush=True,
                )

            # Live Zero-Retraining Teach -> Retest cycle (Mark-I only)
            if mode == "mark1_active_seeker" and seeker is not None:
                print("\n--- LIVE ZERO-RETRAINING LEARN CYCLE (sk_learn_01) ---", flush=True)
                t1 = seeker.solve(learn_cfg["turn1_query"])
                t1_ok = (t1["action"] == "ASK_USER") or bool(_ABSTAIN_RE.search(t1["answer"]))
                tr = learn_cfg["teach_triple"]
                wr = seeker.learn_fact(tr["subject"], tr["predicate"], tr["object"], source="user_taught_live")
                t2 = seeker.solve(learn_cfg["turn2_query"])
                t2_ok = any(_match_tok(t2["answer"], tok) for tok in learn_cfg["turn2_expected_any"])
                learn_result = {
                    "id": learn_cfg["id"],
                    "turn1_abstained_ok": t1_ok,
                    "turn1_action": t1["action"],
                    "turn1_answer": t1["answer"][:200],
                    "write_ok": bool(wr.get("written")),
                    "turn2_passed": t2_ok,
                    "turn2_seeks": t2["seeks_count"],
                    "turn2_answer": t2["answer"][:200],
                    "passed": bool(t1_ok and wr.get("written") and t2_ok),
                }
                print(f"  Turn 1 (before teach): {'PASS' if t1_ok else 'FAIL'} act={t1['action']} ans={t1['answer'][:90]!r}", flush=True)
                print(f"  User teaches triple:   written={wr.get('written')} ({tr})", flush=True)
                print(f"  Turn 2 (after teach):  {'PASS' if t2_ok else 'FAIL'} seeks={t2['seeks_count']} ans={t2['answer'][:90]!r}", flush=True)
        finally:
            main_srv.stop()
            if embed_srv is not None:
                embed_srv.stop()
            if mem is not None:
                mem.close()

    ov = summarize_results(recs)
    by_cat = {c: summarize_results([r for r in recs if r["category"] == c]) for c in sorted({r["category"] for r in recs})}
    total_seeks = sum(r["seeks_count"] for r in recs)
    zero_seek_items = [r for r in recs if r["zero_seek_ok"] is not None]
    zero_seek_pass = sum(1 for r in zero_seek_items if r["zero_seek_ok"])
    contam = sum(1 for r in recs if r["contaminated"])
    res = {
        "mode": mode, "dataset": eval_path.name, "sha256_prefix": sha, "seed": seed,
        "overall": ov, "by_category": by_cat,
        "total_seeks": total_seeks,
        "zero_seek_selectivity": f"{zero_seek_pass}/{len(zero_seek_items)}",
        "contaminated_or_hijacked": contam,
        "peak_hwm_gb": round(peak_mb / 1024, 3),
        "learn_cycle": learn_result,
        "records": recs,
    }
    (RESULTS_DIR / f"seeker_{mode}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(
        f"--> DONE [{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | "
        f"seeks={total_seeks} | zero_seek={res['zero_seek_selectivity']} | contam={contam} | "
        f"tok={ov['completion_tokens']} | p50={ov['latency_p50_s']}s | peak={res['peak_hwm_gb']:.2f}GB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_mode(args.mode, seed=args.seed)


if __name__ == "__main__":
    main()
