"""Runner for UNCAPPED Nanbeige4.3-3B (looped transformer, Q4_K_M) on heldout_pure_intel.json.

No 384/448/480 token truncation! High ceiling (max_step_tokens=2048 per turn, ctx=8192).
Compares:
  - solo_nb_uncapped  (Nanbeige4.3-3B native thinking, NO memory/tools)
  - mark2v2_nb_uncapped (Mark-II.2 raw-tag protocol + Tri-Memory + gates + CALC + PYTHON)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.run_pure_intel import _grade
from src.config import BENCHMARKS_DIR, MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.mark2_v2 import Mark2V2Engine
from src.memory import TriMemory
from src.metrics import read_proc_memory_mb, summarize_results
from src.verifier import strip_think_tags

NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"
EMB_MODEL = MODELS_DIR / "all-MiniLM-L6-v2-Q8_0.gguf"


def run(mode: str, categories: set[str] | None = None, resume: bool = False, max_tokens: int = 2048, enable_thinking: bool = True, seed: int = 42) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_data = json.loads((BENCHMARKS_DIR / "seed_pure_intel.json").read_text())
    eval_path = BENCHMARKS_DIR / "heldout_pure_intel.json"
    items = json.loads(eval_path.read_text())
    if categories:
        items = [it for it in items if it["category"] in categories]
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    ckpt = RESULTS_DIR / f"nb_uncap_{mode}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if resume and ckpt.exists():
        for ln in ckpt.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    else:
        ckpt.write_text("")

    embed_srv = main_srv = None
    with tempfile.TemporaryDirectory(prefix=f"nbu_{mode}_") as td:
        p = Path(td)
        mem = None
        if mode == "mark2v2":
            embed_srv = LlamaServer("embedder", EMB_MODEL, PORTS["embedder"], ctx_size=512, threads=4, embedding=True)
            embed_srv.start()
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"), updated_at=f.get("updated_at"))
            mem.add_episodes_batch(seed_data["episodic_logs"])

        # Generous 8192 context — no artificial 384-480 token cap!
        main_srv = LlamaServer("nb_uncap", NB_MODEL, PORTS["reasoner"], ctx_size=8192, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
        main_srv.start()

        eng = Mark2V2Engine(main_srv, mem, max_steps=7, max_step_tokens=max_tokens, enable_thinking=enable_thinking, cache_prompt=True, seed=seed) if mode == "mark2v2" else None
        print(f"\n=== NANBEIGE UNCAPPED [{mode} | think={enable_thinking} | max_tok={max_tokens} | ctx=8192] | items={len(items)} | sha={sha} ===", flush=True)

        recs: list[dict[str, Any]] = []
        peak_mb = 0.0
        try:
            for idx, it in enumerate(items, 1):
                if it["id"] in done:
                    recs.append(done[it["id"]])
                    continue
                if mode == "solo":
                    r = main_srv.chat(
                        [{"role": "user", "content": it["query"]}],
                        max_tokens=max_tokens, temperature=0.0, top_p=0.95, top_k=20, seed=seed,
                        chat_template_kwargs={"enable_thinking": enable_thinking},
                        timeout_s=480.0,
                    )
                    ans = strip_think_tags(r["content"])
                    if not ans and r.get("reasoning_content"):
                        lines = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                        ans = lines[-1] if lines else ""
                    out = {
                        "action": "ANSWER", "answer": ans,
                        "seeks_count": 0, "calc_runs": 0, "python_runs": 0,
                        "completion_tokens": int(r["completion_tokens"]), "latency_s": round(r["latency_s"], 3),
                        "finish_reason": r.get("finish_reason"),
                    }
                else:
                    out = eng.solve(it["query"])

                cur_hwm = read_proc_memory_mb()["hwm_mb"] + main_srv.memory_mb()["hwm_mb"]
                if embed_srv is not None:
                    cur_hwm += embed_srv.memory_mb()["hwm_mb"]
                peak_mb = max(peak_mb, cur_hwm)

                g = _grade(it, out)
                rec = {
                    "id": it["id"], "category": it["category"], "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks_count": out["seeks_count"],
                    "calc_runs": out.get("calc_runs", 0), "python_runs": out.get("python_runs", 0),
                    "contaminated": g["contaminated"],
                    "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                    "answer": str(out["answer"])[:500], "trace": out.get("trace", []),
                }
                recs.append(rec)
                with open(ckpt, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"  [{idx:02d}/{len(items):02d}] {it['id']} ({it['category'][:4]}) {'PASS' if rec['passed'] else 'FAIL'} "
                    f"s={rec['seeks_count']} c={rec['calc_runs']} py={rec['python_runs']} "
                    f"tok={rec['completion_tokens']:4d} lat={rec['latency_s']:6.2f}s {rec['detail']}",
                    flush=True,
                )
        finally:
            main_srv.stop()
            if embed_srv is not None:
                embed_srv.stop()
            if mem is not None:
                mem.close()

    ov = summarize_results(recs)
    by_cat = {c: summarize_results([r for r in recs if r["category"] == c]) for c in sorted({r["category"] for r in recs})}
    res = {
        "mode": mode, "model": NB_MODEL.name, "enable_thinking": enable_thinking,
        "max_tokens": max_tokens, "ctx_size": 8192, "dataset": eval_path.name, "sha256_prefix": sha,
        "overall": ov, "by_category": by_cat,
        "total_seeks": sum(r["seeks_count"] for r in recs),
        "total_calcs": sum(r["calc_runs"] for r in recs),
        "total_py_runs": sum(r["python_runs"] for r in recs),
        "contaminated": sum(1 for r in recs if r["contaminated"]),
        "peak_hwm_gb": round(peak_mb / 1024, 3),
        "records": recs,
    }
    (RESULTS_DIR / f"nb_uncap_{mode}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"--> DONE [{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | s={res['total_seeks']} c={res['total_calcs']} py={res['total_py_runs']} | contam={res['contaminated']} | tok={ov['completion_tokens']} | p50={ov['latency_p50_s']}s | peak={res['peak_hwm_gb']:.2f}GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["solo", "mark2v2"])
    ap.add_argument("--categories", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    run(args.mode, categories=cats, resume=args.resume, max_tokens=args.max_tokens, enable_thinking=not args.no_think, seed=args.seed)


if __name__ == "__main__":
    main()
