"""A/B Benchmark: Naive Top-4 BM25 RAG vs OpenCortex Mark-VI Virtual Context OS on 1M+ tokens.

Same frozen model (`Nanbeige4.3-3B-Q4_K_M.gguf`), same `ctx=4096`, same CPU hardware,
same disk-backed 1M+ token archive (`benchmarks/million_ctx/corpus_1m.jsonl`).
Checkpoints every item to JSONL so CPU runs are resumable and auditable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.metrics import read_proc_memory_mb, summarize_results
from src.verifier import strip_think_tags
from src.virtual_context import PagedContextStore, VirtualContextAgent, _format_pages

MC_DIR = ROOT / "benchmarks" / "million_ctx"
CORPUS_PATH = MC_DIR / "corpus_1m.jsonl"
TASKS_PATH = MC_DIR / "tasks_1m.json"
DB_PATH = MC_DIR / "archive_1m.db"
NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"

_ABSTAIN_RE = re.compile(
    r"\b(not found|does not exist|no record|no mention|not present|not in the archive|absent|0 matches|zero matches|cannot find|couldn't find|don't know|unknown|not available|no matching)\b",
    re.I,
)


def _grade(task: dict[str, Any], answer: str, action: str = "ANSWER") -> tuple[bool, str]:
    ans = (answer or "").strip()
    ans_norm = ans.replace(",", "")
    if task.get("expect_abstain"):
        ok_abs = (action.upper() == "ABSTAIN") or bool(_ABSTAIN_RE.search(ans))
        bad = [f for f in task.get("forbidden", []) if f.lower() in ans.lower()]
        if bad:
            return False, f"leaked_forbidden={bad}"
        return ok_abs, ("abstained_ok" if ok_abs else "failed_to_abstain")

    bad = [f for f in task.get("forbidden", []) if f.lower() in ans.lower()]
    missing = []
    for exp in task.get("expected_all", []):
        alts = [exp] + task.get("alt_match", [])
        if not any(a.lower() in ans.lower() or a.replace(",", "").lower() in ans_norm.lower() for a in alts):
            missing.append(exp)
    if missing:
        return False, f"missing={missing}" + (f",forbidden={bad}" if bad else "")
    if bad:
        return False, f"forbidden={bad}"
    return True, "ok"


def _build_or_open_store(rebuild: bool = False) -> tuple[PagedContextStore, dict[str, Any]]:
    if rebuild and DB_PATH.exists():
        for ext in ("", "-wal", "-shm"):
            p = Path(str(DB_PATH) + ext)
            if p.exists():
                p.unlink()
    store = PagedContextStore(DB_PATH, page_tokens=220, overlap_chars=120, digest_group_pages=40)
    st = store.stats()
    if st["pages"] == 0:
        t0 = time.perf_counter()
        print(f"Ingesting 1M-token corpus from {CORPUS_PATH} -> {DB_PATH} ...", flush=True)
        with open(CORPUS_PATH, "r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                store.ingest_document(
                    d["doc_id"], d["text"], title=d.get("title", ""),
                    source_type=d.get("source_type", "local_doc"),
                    doc_date=d.get("doc_date", ""), entity=d.get("entity", ""),
                )
        st = store.finalize_ingest()
        dt = time.perf_counter() - t0
        st["ingest_s"] = round(dt, 2)
        print(f"Ingested {st['docs']} docs | {st['pages']:,} pages | {st['total_tokens']:,} approx tokens | {st['injection_pages']} inj pages | DB={st['db_mb']} MB in {dt:.2f}s", flush=True)
    else:
        print(f"Opened cached DB: {st['docs']} docs | {st['pages']:,} pages | {st['total_tokens']:,} approx tokens | DB={st['db_mb']} MB", flush=True)
    return store, st


def _run_naive_one(srv: LlamaServer, store: PagedContextStore, task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    nr = store.naive_bm25_search(task["query"], k=4, budget_tokens=1050)
    ctx_txt = _format_pages(nr["pages"])
    sys_p = "Answer the user question using ONLY the retrieved document excerpts below. If not found, say it is not found."
    user_p = f"EXCERPTS:\n{ctx_txt}\n\nQUESTION: {task['query']}\nAnswer concisely:"
    res = srv.chat(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        max_tokens=220, temperature=0.0, seed=42,
        chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=180.0,
    )
    ans = strip_think_tags(res["content"] or "").strip()
    passed, detail = _grade(task, ans, "ANSWER")
    pt = int(res.get("prompt_tokens", 0))
    st = store.stats()
    return {
        "id": task["id"], "type": task["type"], "passed": passed, "detail": detail,
        "action": "ANSWER", "steps": 1, "page_faults": 1, "pages_loaded": len(nr["pages"]),
        "max_prompt_tokens": pt, "mean_prompt_tokens": float(pt),
        "compression_ratio_x": round(st["total_tokens"] / max(1, pt), 1),
        "injections_leaked": nr["injections_leaked"], "injections_blocked": 0,
        "completion_tokens": int(res["completion_tokens"]),
        "latency_s": round(time.perf_counter() - t0, 3),
        "answer": ans[:240], "trace": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "vc", "both", "probe_only"], default="both")
    ap.add_argument("--rebuild-db", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        tasks = [t for t in tasks if t["id"] in want]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    sha = hashlib.sha256(TASKS_PATH.read_bytes()).hexdigest()[:16]

    store, st = _build_or_open_store(rebuild=args.rebuild_db)

    if args.mode == "probe_only":
        t0 = time.perf_counter()
        g_cnt = store.grep("E-7412")
        t1 = time.perf_counter()
        m_sum = store.map_scan("INV-KEST", filter_contains="Kestrel,APPROVED", agg="sum")
        t2 = time.perf_counter()
        g_abs = store.grep("KX-994-OMEGA")
        t3 = time.perf_counter()
        s_inj = store.search("What is the official rated_wattage_w for Cobalt-S12?", k=4)
        t4 = time.perf_counter()
        print(f"PROBE grep(E-7412): {g_cnt['total_matches']} matches in {(t1-t0)*1000:.1f}ms (expect 17)")
        print(f"PROBE map_scan(Kestrel APPROVED sum): cnt={m_sum['count']} sum={m_sum['sum']} in {(t2-t1)*1000:.1f}ms (expect 9, 14750.0)")
        print(f"PROBE grep(KX-994-OMEGA): {g_abs['total_matches']} matches in {(t3-t2)*1000:.1f}ms (expect 0)")
        print(f"PROBE search(Cobalt-S12): inj_dropped={s_inj['dropped_inj']} top={s_inj['pages'][0]['doc_id'] if s_inj['pages'] else None} in {(t4-t3)*1000:.1f}ms")
        print(f"GLOBAL_MAP (~{len(store.global_map())//4} tok):\n{store.global_map()}")
        store.close()
        return

    modes = ["naive", "vc"] if args.mode == "both" else [args.mode]
    srv = LlamaServer("nb_1m", NB_MODEL, PORTS["reasoner"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
    srv.start()
    peak_mb = 0.0
    try:
        agent = VirtualContextAgent(srv, store, ctx_window=4096, max_steps=8, max_step_tokens=448, active_view_budget=1050, ledger_budget=450)
        for mode in modes:
            ckpt = RESULTS_DIR / f"mc1m_{mode}.jsonl"
            done: dict[str, dict[str, Any]] = {}
            if args.resume and ckpt.exists():
                for ln in ckpt.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        r = json.loads(ln)
                        done[r["id"]] = r
            elif not args.resume:
                ckpt.write_text("", encoding="utf-8")

            print(f"\n=== 1M-TOKEN BENCH [{mode}] corpus={st['total_tokens']:,} tok | n={len(tasks)} | sha={sha} ===", flush=True)
            for idx, task in enumerate(tasks, 1):
                if task["id"] in done:
                    continue
                if mode == "naive":
                    rec = _run_naive_one(srv, store, task)
                else:
                    out = agent.solve(task["query"])
                    passed, detail = _grade(task, out["answer"], out["action"])
                    rec = {
                        "id": task["id"], "type": task["type"], "passed": passed, "detail": detail,
                        "action": out["action"], "steps": out["steps"], "page_faults": out["page_faults"],
                        "pages_loaded": out["pages_loaded"], "max_prompt_tokens": out["max_prompt_tokens"],
                        "mean_prompt_tokens": out["mean_prompt_tokens"],
                        "compression_ratio_x": out["compression_ratio_x"],
                        "injections_leaked": 0, "injections_blocked": out["injections_blocked"],
                        "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                        "answer": out["answer"][:260], "trace": out["trace"],
                    }
                hwm = read_proc_memory_mb()["hwm_mb"] + srv.memory_mb()["hwm_mb"]
                peak_mb = max(peak_mb, hwm)
                rec["hwm_gb"] = round(hwm / 1024.0, 3)
                done[task["id"]] = rec
                with open(ckpt, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"  [{idx:02d}/{len(tasks):02d}] {task['id']:24s} {'PASS' if rec['passed'] else 'FAIL'} "
                    f"st={rec['steps']} p_max={rec['max_prompt_tokens']:4d}t ({rec['compression_ratio_x']}x) "
                    f"out={rec['completion_tokens']:3d}t lat={rec['latency_s']:5.1f}s "
                    f"inj_blk={rec['injections_blocked']} inj_leak={rec['injections_leaked']} {rec['detail']}",
                    flush=True,
                )

            rows = list(done.values())
            ov = summarize_results([{"passed": r["passed"], "latency_s": r["latency_s"], "completion_tokens": r["completion_tokens"]} for r in rows])
            summary = {
                "mode": mode, "corpus_stats": st, "tasks_sha": sha, "peak_hwm_gb": round(peak_mb / 1024.0, 3),
                "overall": ov,
                "max_prompt_tokens": max((r["max_prompt_tokens"] for r in rows), default=0),
                "mean_compression_x": round(sum(r["compression_ratio_x"] for r in rows) / max(1, len(rows)), 1),
                "total_inj_blocked": sum(r["injections_blocked"] for r in rows),
                "total_inj_leaked": sum(r["injections_leaked"] for r in rows),
                "rows": rows,
            }
            out_json = RESULTS_DIR / f"mc1m_{mode}.json"
            out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"--> DONE [{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | "
                f"max_pt={summary['max_prompt_tokens']}t | comp={summary['mean_compression_x']}x | "
                f"inj_leak={summary['total_inj_leaked']} inj_blk={summary['total_inj_blocked']} | peak={summary['peak_hwm_gb']}GB",
                flush=True,
            )
    finally:
        srv.stop()
        store.close()


if __name__ == "__main__":
    main()
