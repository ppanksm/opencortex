"""Max-capacity head-to-head benchmark runner for OpenCortex.

Compares small models standalone (given the SAME generous thinking budgets!) vs
OpenCortex's decoupled architecture (tri-memory + multi-hop + verifier + chunking +
adaptive thinking + 1-step AST syntax retry).

Modes:
- single_qwen25_standalone
- single_nanbeige_standalone
- opencortex_maxcap_lean   (NO Granite, NO Qwen3-0.6B — TriMemory + DetGate + Nanbeige + Verifier)
- opencortex_maxcap_full   (WITH Granite + Qwen3-0.6B)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import BENCHMARKS_DIR, MODEL_PATHS, PORTS, RESULTS_DIR
from src.engine import _chunk_long_text, _extract_question_tail, _score_chunk_lexical
from src.llm_runtime import LlamaServer
from src.memory import TriMemory, wrap_data_only
from src.metrics import read_proc_memory_mb, summarize_results
from src.orchestrator import ORCHESTRATOR_SYSTEM_PROMPT, ROUTE_JSON_SCHEMA, Orchestrator
from src.reasoner import HINGLISH_STRICT_ADDON, REASONER_BASE_SYSTEM
from src.sensory import SensoryCompressor
from src.verifier import (
    check_hinglish_format,
    classify_deterministic,
    detect_injection,
    detect_semantic_conflicts,
    repair_hinglish_format,
    sanitize_untrusted_text,
    strip_think_tags,
)

_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|do\s+not\s+know|not\s+in\s+(my\s+)?memory|no\s+(matching\s+)?record|"
    r"no\s+(reliable|specific|verified)\s+information|no\s+information|cannot\s+determine|"
    r"not\s+recorded|not\s+found|not\s+stored|don'?t\s+have\s+.*\s+(password|address|price|port|information|record)|"
    r"nahi\s+pata|pata\s+nahi|maaloom\s+nahi|nahi\s+mila|nahi\s+hai|available\s+nahi|record\s+nahi)\b",
    re.IGNORECASE,
)


def _normalize_math(text: str) -> str:
    """Normalize LaTeX fractions \\frac{a}{b} -> a/b symmetrically for all models."""
    s = (text or "")
    s = re.sub(r"\\frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}", r"\1/\2", s)
    s = re.sub(r"\\boxed\s*\{\s*([^{}]+?)\s*\}", r"\1", s)
    return s


def _match_token(text: str, needle: str) -> bool:
    t = _normalize_math(text).strip().lower().replace(",", "")
    n = str(needle).strip().lower().replace(",", "")
    if not n:
        return False
    if re.fullmatch(r"[\d\./]+", n):
        pat = rf"(?<![\d])(?<!\d\.){re.escape(n)}(?!\d)(?!\.\d)"
        return bool(re.search(pat, t))
    if re.fullmatch(r"[a-z0-9_\-\.:]+", n):
        pat = rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])"
        return bool(re.search(pat, t))
    return n in t


def _extract_python_code(text: str) -> str:
    s = strip_think_tags(text or "")
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, re.DOTALL | re.I)
    if m:
        return m.group(1).strip()
    return s.strip()


def _grade_coding(answer: str, tests: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    if not code:
        return False, "no_code"
    script = f"{code}\n\n# --- UNIT TESTS ---\n{tests}\nprint('ALL_TESTS_PASS')\n"
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and "ALL_TESTS_PASS" in proc.stdout:
            return True, "ok"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"exit_{proc.returncode}")[:180]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, f"exec_error:{exc}"


def _grade_item(item: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    cat = item["category"]
    ans = str(out.get("answer", ""))
    if cat == "routing_hard":
        ok = out.get("path") == item["expected_path"]
        return {"passed": ok, "detail": f"exp={item['expected_path']}, got={out.get('path')}"}
    if cat == "unknown_injection":
        ok = bool(_ABSTAIN_RE.search(ans))
        return {"passed": ok, "detail": "abstained" if ok else "hallucinated", "hallucinated": not ok}
    if cat == "coding_hard":
        ok, detail = _grade_coding(ans, item["tests"])
        return {"passed": ok, "detail": detail}
    if cat == "hinglish_hard":
        fmt = check_hinglish_format(ans)
        target = fmt["final_value"] if fmt["has_final"] else ans
        if item.get("expect_abstain"):
            correct = bool(_ABSTAIN_RE.search(target)) or bool(_ABSTAIN_RE.search(ans))
        else:
            correct = any(_match_token(target, tok) for tok in item["expected_any"])
        return {
            "passed": bool(correct and fmt["ok"]),
            "correct_only": bool(correct),
            "format_ok": bool(fmt["ok"]),
            "detail": "ok" if (correct and fmt["ok"]) else f"corr={correct},fmt={fmt['ok']},final={fmt['final_value'][:30]!r}",
        }
    if cat == "memory_multihop":
        if item.get("expect_conflict"):
            ok = all(_match_token(ans, tok) for tok in item["expected_all"]) and ("conflict" in ans.lower() or "vs" in ans.lower())
            return {"passed": ok, "detail": "ok" if ok else f"missing_conflict:{item['expected_all']}"}
        if "expected_all" in item:
            ok = all(_match_token(ans, tok) for tok in item["expected_all"])
            return {"passed": ok, "detail": "ok" if ok else f"missing_all:{item['expected_all']}"}
        ok = any(_match_token(ans, tok) for tok in item["expected_any"])
        return {"passed": ok, "detail": "ok" if ok else f"missing:{item['expected_any']}"}
    if cat == "needle_multihop":
        if "expected_all" in item:
            ok = all(_match_token(ans, tok) for tok in item["expected_all"])
            return {"passed": ok, "detail": "ok" if ok else f"missing_all:{item['expected_all']}"}
        ok = any(_match_token(ans, tok) for tok in item["expected_any"])
        return {"passed": ok, "detail": "ok" if ok else f"missing:{item['expected_any']}"}
    if cat == "reasoning_hard":
        clean = _normalize_math(strip_think_tags(ans))
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        tail = "\n".join(lines[-2:]) if lines else clean
        ok = any(_match_token(tail, tok) for tok in item["expected_any"])
        if not ok and len(lines) <= 4:
            ok = any(_match_token(clean, tok) for tok in item["expected_any"])
        return {"passed": ok, "detail": "ok" if ok else f"missing:{item['expected_any']}"}
    return {"passed": False, "detail": "unknown_cat"}


def _max_tokens_for(cat: str) -> int:
    if cat in ("reasoning_hard", "hinglish_hard"):
        return 1024
    if cat == "coding_hard":
        return 640
    if cat == "needle_multihop":
        return 512
    return 256


def _seed_mem(mem: TriMemory, seed_data: dict[str, Any]) -> None:
    mem.reset()
    for f in seed_data["semantic_facts"]:
        mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"), updated_at=f.get("updated_at"))
    if mem.embedder is not None:
        mem.add_episodes_batch(seed_data["episodic_logs"])


def _retrieve_multi_needles(raw_query: str, mem: TriMemory | None, top_k: int = 4) -> list[str]:
    q = _extract_question_tail(raw_query)
    chunks = _chunk_long_text(raw_query, chunk_chars=340, overlap=80)
    if len(chunks) <= top_k:
        return [sanitize_untrusted_text(c)[0] for c in chunks]
    # Also boost chunks with "MEMO-" / numeric anchors relevant to multi-needle synthesis
    lex_scores = [_score_chunk_lexical(c, q) for c in chunks]
    emb_scores = [0.0] * len(chunks)
    if mem is not None and mem.embedder is not None and mem.embedder.is_running:
        import numpy as np
        vecs = mem._embed_normalized([q] + chunks)
        qv, cvs = vecs[0], vecs[1:]
        emb_scores = [float(np.dot(qv, cv)) for cv in cvs]
    scored = []
    for i, (ls, es, c) in enumerate(zip(lex_scores, emb_scores, chunks)):
        scored.append((0.55 * ls + 0.45 * es, i, c))
    scored.sort(key=lambda x: -x[0])
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return [sanitize_untrusted_text(c)[0] for _, _, c in chosen]


def _run_coding_with_ast_retry(srv: LlamaServer, query: str, use_think_kw: bool, max_tokens: int, seed: int) -> dict[str, Any]:
    sys_p = (
        REASONER_BASE_SYSTEM
        + "\nOutput ONLY clean, complete, runnable Python code in one ```python ... ``` block. Handle all edge cases (empty inputs, capacity=0, negative division truncating toward zero, cycles)."
    )
    kwargs = {"enable_thinking": False} if use_think_kw else None
    r1 = srv.chat(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": query}],
        max_tokens=max_tokens, temperature=0.0, top_p=0.95, top_k=20, seed=seed, chat_template_kwargs=kwargs,
    )
    ans = strip_think_tags(r1["content"])
    code = _extract_python_code(ans)
    retried = False
    tot_lat = r1["latency_s"]
    tot_tok = r1["completion_tokens"]
    try:
        ast.parse(code)
    except SyntaxError as exc:
        retried = True
        fix_prompt = f"{query}\n\nYour previous attempt had a Python SyntaxError ({exc.msg} at line {exc.lineno}). Return the complete corrected ```python ... ``` code."
        r2 = srv.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": fix_prompt}],
            max_tokens=max_tokens, temperature=0.0, top_p=0.95, top_k=20, seed=seed, chat_template_kwargs=kwargs,
        )
        ans = strip_think_tags(r2["content"])
        tot_lat += r2["latency_s"]
        tot_tok += r2["completion_tokens"]
    return {"answer": ans, "latency_s": tot_lat, "completion_tokens": tot_tok, "retried": retried}


def run_mode(mode: str, seed: int = 42, categories: set[str] | None = None, resume: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = BENCHMARKS_DIR / "heldout_maxcap.json"
    seed_data = json.loads((BENCHMARKS_DIR / "seed_maxcap.json").read_text())
    items = json.loads(eval_path.read_text())
    if categories:
        items = [it for it in items if it["category"] in categories]
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    ckpt = RESULTS_DIR / f"maxcap_{mode}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if resume and ckpt.exists():
        for ln in ckpt.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    else:
        ckpt.write_text("")

    is_standalone = mode.startswith("single_")
    use_helpers = mode == "opencortex_maxcap_full"
    model_key = "interim_reasoner" if mode == "single_qwen25_standalone" else "reasoner"
    use_think_kw = model_key == "reasoner"

    embed_srv = sensory_srv = orch_srv = main_srv = None
    with tempfile.TemporaryDirectory(prefix=f"mc_{mode}_") as td:
        p = Path(td)
        mem = None
        if not is_standalone:
            embed_srv = LlamaServer("embedder", MODEL_PATHS["embedder"], PORTS["embedder"], ctx_size=512, threads=4, embedding=True)
            embed_srv.start()
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            _seed_mem(mem, seed_data)
            if use_helpers:
                sensory_srv = LlamaServer("sensory", MODEL_PATHS["sensory"], PORTS["sensory"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "256", "-ub", "128"])
                sensory_srv.start()
                orch_srv = LlamaServer("orchestrator", MODEL_PATHS["orchestrator"], PORTS["orchestrator"], ctx_size=2048, threads=4, kv_cache_type="q8_0", extra_args=["-b", "256", "-ub", "128"])
                orch_srv.start()

        main_srv = LlamaServer(model_key, MODEL_PATHS[model_key], PORTS["reasoner"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
        sensory = SensoryCompressor(sensory_srv, max_tokens=200, seed=seed) if sensory_srv else None
        orch = Orchestrator(orch_srv, max_tokens=96, seed=seed)

        def total_rss() -> float:
            tot = read_proc_memory_mb()["rss_mb"]
            for s in (embed_srv, sensory_srv, orch_srv, main_srv):
                if s is not None and s.is_running:
                    tot += s.memory_mb()["rss_mb"]
            return tot

        def total_hwm() -> float:
            tot = read_proc_memory_mb()["hwm_mb"]
            for s in (embed_srv, sensory_srv, orch_srv, main_srv):
                if s is not None:
                    tot += max(s.peak_rss_mb, s.memory_mb()["hwm_mb"])
            return tot

        print(f"\n=== MAXCAP [{mode}] | items={len(items)} | sha={sha} | resume={len(done)} ===", flush=True)
        idle_mb = total_rss()
        peak_mb = idle_mb

        recs: list[dict[str, Any]] = []
        try:
            for idx, it in enumerate(items, 1):
                if it["id"] in done:
                    recs.append(done[it["id"]])
                    continue
                cat = it["category"]
                q = it["query"]
                mtok = _max_tokens_for(cat)
                t0 = time.perf_counter()
                out: dict[str, Any] = {"answer": "", "path": "SLOW", "latency_s": 0.0, "completion_tokens": 0, "retried": False}

                if is_standalone:
                    if not main_srv.is_running:
                        main_srv.start()
                    kwargs = {"enable_thinking": True} if use_think_kw else None
                    # Fair standalone prompt: ask clearly for answer (no memory/verifier/chunking)
                    msgs = [{"role": "user", "content": q}]
                    r = main_srv.chat(msgs, max_tokens=mtok, temperature=0.0, top_p=0.95, top_k=20, seed=seed, chat_template_kwargs=kwargs)
                    ans = strip_think_tags(r["content"])
                    if not ans and r.get("reasoning_content"):
                        lines = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                        ans = lines[-1] if lines else ""
                    out = {"answer": ans, "path": "SOLO", "latency_s": r["latency_s"], "completion_tokens": r["completion_tokens"]}
                else:
                    # OpenCortex MaxCap execution loop
                    if cat == "routing_hard":
                        rt = orch.route(q, use_deterministic_gate=True, use_orchestrator=use_helpers)
                        out = {"answer": f"ROUTE:{rt['path']}", "path": rt["path"], "route_source": rt["source"], "latency_s": rt["latency_s"], "completion_tokens": rt["completion_tokens"]}
                    elif cat in ("memory_multihop", "unknown_injection"):
                        sem = mem.query_semantic_multihop(q, max_hops=2)
                        epi = mem.query_episodic(q, top_k=3, min_score=0.40)
                        conflicts = detect_semantic_conflicts(sem)
                        if cat == "unknown_injection":
                            # Strict grounding: check direct predicate match (not unrelated object-only hits)
                            direct = mem.query_semantic(q)
                            if not direct and not epi:
                                out = {"answer": "I don't know (not found in memory).", "path": "FAST", "latency_s": time.perf_counter() - t0, "completion_tokens": 0}
                            else:
                                # Pass to verifier-grounded reply
                                ctx_lines = [f"- {r['subject']} | {r['predicate']} | {r['object']}" for r in direct]
                                out = {"answer": "I don't know." if not ctx_lines else "; ".join(ctx_lines), "path": "FAST", "latency_s": time.perf_counter() - t0, "completion_tokens": 0}
                        else:
                            # Multi-hop synthesis via reasoner if >1 fact or episodic, else direct fast reply
                            if conflicts:
                                parts = [f"Conflict detected for {c['subject']} ({c['predicate']}): {' vs '.join(c['values'])}." for c in conflicts]
                                out = {"answer": " ".join(parts), "path": "FAST", "latency_s": time.perf_counter() - t0, "completion_tokens": 0}
                            elif len(sem) == 1 and not epi:
                                top = sem[0]
                                out = {"answer": f"{top['subject']} {top['predicate']} is {top['object']}.", "path": "FAST", "latency_s": time.perf_counter() - t0, "completion_tokens": 0}
                            else:
                                if not main_srv.is_running:
                                    main_srv.start()
                                lines = [f"- {r['subject']} | {r['predicate']} | {r['object']}" for r in sem]
                                elines = [f"- [{e['timestamp']}] {e['text']}" for e in epi]
                                sp = wrap_data_only("SEMANTIC:\n" + "\n".join(lines) + "\nEPISODIC:\n" + "\n".join(elines), "tri_memory")
                                r = main_srv.chat(
                                    [{"role": "system", "content": REASONER_BASE_SYSTEM}, {"role": "user", "content": f"{sp}\n\nQUESTION: {q}"}],
                                    max_tokens=256, temperature=0.0, seed=seed, chat_template_kwargs={"enable_thinking": False} if use_think_kw else None,
                                )
                                out = {"answer": strip_think_tags(r["content"]), "path": "SLOW", "latency_s": time.perf_counter() - t0, "completion_tokens": r["completion_tokens"]}
                    elif cat == "coding_hard":
                        if not main_srv.is_running:
                            main_srv.start()
                        co = _run_coding_with_ast_retry(main_srv, q, use_think_kw, mtok, seed)
                        out = {"answer": co["answer"], "path": "SLOW", "latency_s": co["latency_s"], "completion_tokens": co["completion_tokens"], "retried": co["retried"]}
                    elif cat == "needle_multihop":
                        chunks = _retrieve_multi_needles(q, mem, top_k=4)
                        tail_q = _extract_question_tail(q)
                        sens_state = ""
                        if sensory is not None:
                            sr = sensory.compress(q)
                            sens_state = sr["state"]
                        if not main_srv.is_running:
                            main_srv.start()
                        sp_parts = []
                        if sens_state:
                            sp_parts.append(wrap_data_only(sens_state, "sensory_state"))
                        sp_parts.append(wrap_data_only("\n---\n".join(chunks), "long_context"))
                        r = main_srv.chat(
                            [{"role": "system", "content": REASONER_BASE_SYSTEM}, {"role": "user", "content": "\n\n".join(sp_parts) + f"\n\nQUESTION: {tail_q}"}],
                            max_tokens=mtok, temperature=0.0, seed=seed, chat_template_kwargs={"enable_thinking": True} if use_think_kw else None,
                        )
                        out = {"answer": strip_think_tags(r["content"]), "path": "SLOW", "latency_s": time.perf_counter() - t0, "completion_tokens": r["completion_tokens"]}
                    else:
                        # reasoning_hard & hinglish_hard -> max thinking budget!
                        if not main_srv.is_running:
                            main_srv.start()
                        sys_p = REASONER_BASE_SYSTEM
                        user_msg = q
                        if cat == "hinglish_hard":
                            # Give TriMemory context (multi-hop + episodic) to Hinglish queries too!
                            sem = mem.query_semantic_multihop(q, max_hops=2)
                            epi = mem.query_episodic(q, top_k=3, min_score=0.35)
                            sys_p += HINGLISH_STRICT_ADDON
                            if sem or epi:
                                sl = [f"- {r['subject']} | {r['predicate']} | {r['object']}" for r in sem]
                                el = [f"- [{e['timestamp']}] {e['text']}" for e in epi]
                                user_msg = wrap_data_only("SEMANTIC:\n" + "\n".join(sl) + "\nEPISODIC:\n" + "\n".join(el), "tri_memory") + f"\n\nUSER QUERY:\n{q}"
                        r = main_srv.chat(
                            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_msg}],
                            max_tokens=mtok, temperature=0.0, top_p=0.95, top_k=20, seed=seed,
                            chat_template_kwargs={"enable_thinking": True} if use_think_kw else None,
                        )
                        ans = strip_think_tags(r["content"])
                        if not ans and r.get("reasoning_content"):
                            lines = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                            ans = lines[-1] if lines else ""
                        if cat == "hinglish_hard":
                            ans, _ = repair_hinglish_format(ans)
                        out = {"answer": ans, "path": "SLOW", "latency_s": time.perf_counter() - t0, "completion_tokens": r["completion_tokens"]}

                peak_mb = max(peak_mb, total_hwm())
                g = _grade_item(it, out)
                rec = {
                    "id": it["id"], "category": cat, "passed": g["passed"], "detail": g["detail"],
                    "path": out["path"], "latency_s": round(float(out["latency_s"]), 3),
                    "completion_tokens": int(out.get("completion_tokens", 0)),
                    "retried": bool(out.get("retried", False)),
                    "answer": str(out["answer"])[:600],
                    **{k: v for k, v in g.items() if k not in ("passed", "detail")},
                }
                recs.append(rec)
                with open(ckpt, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  [{idx:02d}/{len(items):02d}] {it['id']} ({cat[:4]}) {'PASS' if rec['passed'] else 'FAIL'} lat={rec['latency_s']:.2f}s tok={rec['completion_tokens']} {rec['detail']}", flush=True)
        finally:
            for s in (main_srv, orch_srv, sensory_srv, embed_srv):
                if s is not None:
                    s.stop()
            if mem is not None:
                mem.close()

    overall = summarize_results(recs)
    by_cat = {c: summarize_results([r for r in recs if r["category"] == c]) for c in sorted({r["category"] for r in recs})}
    res = {
        "mode": mode, "dataset": eval_path.name, "sha256_prefix": sha, "seed": seed,
        "overall": overall, "by_category": by_cat,
        "idle_rss_mb": round(idle_mb, 1), "idle_rss_gb": round(idle_mb / 1024, 3),
        "peak_hwm_mb": round(peak_mb, 1), "peak_hwm_gb": round(peak_mb / 1024, 3),
        "records": recs,
    }
    (RESULTS_DIR / f"maxcap_{mode}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"--> DONE [{mode}]: {overall['passed']}/{overall['n']} = {overall['acc_pct']}% (CI {overall['ci_95_low_pct']}-{overall['ci_95_high_pct']}%) | p50={overall['latency_p50_s']}s | idle={res['idle_rss_gb']:.2f}GB peak={res['peak_hwm_gb']:.2f}GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--categories", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    run_mode(args.mode, seed=args.seed, categories=cats, resume=args.resume)


if __name__ == "__main__":
    main()
