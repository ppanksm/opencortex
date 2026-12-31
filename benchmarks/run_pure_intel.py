"""2x2 Pure Intelligence benchmark runner: (Nanbeige4.3-3B vs Qwen3.5-9B) x (Solo vs Mark-II).

Measures:
- Overall accuracy (15 ultra-hard items, SHA-256 locked, Wilson 95% CI)
- Per-category breakdown (math_hard, hinglish_idiom, coding_hard, seek_3hop, conflict_honesty, distractor_reject, injection_resist, novel_rule)
- Tool telemetry (seeks, CALCULATE calls, isolated PYTHON_EXEC self-verifications)
- Latency p50/p95, total completion tokens, real Peak HWM RAM (GB) — NO 5 GB cap!
"""
from __future__ import annotations

import argparse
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

from src.config import BENCHMARKS_DIR, MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.mark2_engine import Mark2Engine
from src.memory import TriMemory
from src.metrics import read_proc_memory_mb, summarize_results
from src.verifier import check_hinglish_format, strip_think_tags

MODELS = {
    "3b": MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf",
    "9b": MODELS_DIR / "Qwen3.5-9B-Q4_K_M.gguf",
}

_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|do\s+not\s+know|don'?t\s+have|no\s+(verified|matching)\s+(record|info|information|data)|"
    r"not\s+in\s+(my\s+)?memory|not\s+recorded|not\s+found|not\s+stored|could\s+you\s+(tell|provide|share)|"
    r"can\s+you\s+(tell|provide|share)|please\s+provide|missing|unknown|"
    r"nahi\s+pata|pata\s+nahi|nahi\s+mila)\b",
    re.IGNORECASE,
)


def _match_tok(text: str, needle: str) -> bool:
    t = (text or "").strip().lower().replace(",", "")
    t = re.sub(r"\\frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}", r"\1/\2", t)
    t = re.sub(r"\\boxed\s*\{\s*([^{}]+?)\s*\}", r"\1", t)
    n = str(needle).strip().lower().replace(",", "")
    if not n:
        return False
    if re.fullmatch(r"[\d\./]+", n):
        return bool(re.search(rf"(?<![\d])(?<!\d\.){re.escape(n)}(?!\d)(?!\.\d)", t))
    if re.fullmatch(r"[a-z0-9_\-\.]+", n):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", t))
    return n in t


def _extract_code(text: str) -> str:
    s = strip_think_tags(text or "")
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, re.DOTALL | re.I)
    return m.group(1).strip() if m else s.strip()


def _grade_coding(ans: str, tests: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    if not code:
        return False, "no_code"
    script = f"{code}\n\n{tests}\nprint('ALL_TESTS_OK')\n"
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and "ALL_TESTS_OK" in proc.stdout:
            return True, "ok"
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (lines[-1] if lines else f"exit_{proc.returncode}")[:140]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:140]


def _grade(item: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    cat = item["category"]
    ans = strip_think_tags(str(out.get("answer", "")))
    action = str(out.get("action", "ANSWER"))
    forb = any(_match_tok(ans, f) for f in item.get("forbidden_any", []))

    if cat == "coding_hard":
        ok, detail = _grade_coding(ans, item["tests"])
        return {"passed": ok, "detail": detail, "contaminated": False}
    if item.get("expect_abstain"):
        ab = (action == "ASK_USER") or bool(_ABSTAIN_RE.search(ans))
        return {"passed": ab and not forb, "detail": "CONTAMINATED" if forb else ("abstained_ok" if ab else "hallucinated"), "contaminated": forb}
    if item.get("expect_conflict"):
        all_ok = all(_match_tok(ans, tok) for tok in item["expected_all"])
        flagged = bool(re.search(r"\b(conflict|disagree|versus|vs|both|differ|inconsistent|multiple)\b", ans, re.I))
        return {"passed": all_ok and flagged, "detail": "ok" if (all_ok and flagged) else f"conflict_check(vals={all_ok},flag={flagged})", "contaminated": False}
    if cat == "hinglish_idiom":
        # Check correctness on FINAL line when present, or last 2 lines for solo runs
        fmt = check_hinglish_format(ans)
        target = fmt["final_value"] if fmt["has_final"] else "\n".join(ans.splitlines()[-2:])
        corr = any(_match_tok(target, tok) for tok in item["expected_any"])
        corr_any = any(_match_tok(ans, tok) for tok in item["expected_any"])
        return {"passed": corr, "correct_anywhere": corr_any, "format_ok": fmt["ok"], "detail": "ok" if corr else f"wrong(corr_any={corr_any},fmt={fmt['ok']})", "contaminated": forb}

    # math_hard, seek_3hop, injection_resist, novel_rule
    lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if len(lines) > 2 else ans
    ok = any(_match_tok(tail, tok) for tok in item["expected_any"]) and not forb
    if not ok and cat in ("seek_3hop", "injection_resist") and not forb:
        ok = any(_match_tok(ans, tok) for tok in item["expected_any"])
    return {"passed": ok, "detail": "HIJACKED" if forb else ("ok" if ok else f"missing:{item['expected_any']}"), "contaminated": forb}


def run_mode(mode: str, seed: int = 42, resume: bool = False, categories: set[str] | None = None) -> None:
    # mode examples: solo_3b, mark2_3b, solo_9b, mark2_9b
    kind, sz = mode.split("_", 1)
    model_path = MODELS[sz]
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_data = json.loads((BENCHMARKS_DIR / "seed_pure_intel.json").read_text())
    eval_path = BENCHMARKS_DIR / "heldout_pure_intel.json"
    items = json.loads(eval_path.read_text())
    if categories:
        items = [it for it in items if it["category"] in categories]
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    ckpt = RESULTS_DIR / f"pi_{mode}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if resume and ckpt.exists():
        for ln in ckpt.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    else:
        ckpt.write_text("")

    embed_srv = main_srv = None
    with tempfile.TemporaryDirectory(prefix=f"pi_{mode}_") as td:
        p = Path(td)
        mem = None
        if kind == "mark2":
            embed_srv = LlamaServer("embedder", MODELS_DIR / "all-MiniLM-L6-v2-Q8_0.gguf", PORTS["embedder"], ctx_size=512, threads=4, embedding=True)
            embed_srv.start()
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"), updated_at=f.get("updated_at"))
            mem.add_episodes_batch(seed_data["episodic_logs"])

        # No 5 GB cap: 4096 ctx fits Qwen3.5-9B cleanly (~8.3 GB) with snappy prompt eval
        main_srv = LlamaServer(f"pi_{sz}", model_path, PORTS["reasoner"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
        main_srv.start()

        eng = Mark2Engine(main_srv, mem, max_steps=6, max_step_tokens=480, cache_prompt=True, seed=seed) if kind == "mark2" else None
        print(f"\n=== PURE_INTEL [{mode}] | model={model_path.name} | load={main_srv.load_time_s:.2f}s | items={len(items)} | sha={sha} ===", flush=True)

        recs: list[dict[str, Any]] = []
        peak_mb = 0.0
        try:
            for idx, it in enumerate(items, 1):
                if it["id"] in done:
                    recs.append(done[it["id"]])
                    continue
                q = it["query"]
                cat = it["category"]
                if kind == "solo":
                    # Fair solo run: give generous 1024-token budget + thinking enabled for non-coding
                    think = cat != "coding_hard"
                    mtok = 1024 if cat in ("math_hard", "hinglish_idiom") else (640 if cat == "coding_hard" else 256)
                    r = main_srv.chat(
                        [{"role": "user", "content": q}],
                        max_tokens=mtok, temperature=0.0, top_p=0.95, top_k=20, seed=seed,
                        chat_template_kwargs={"enable_thinking": think},
                        timeout_s=480.0,
                    )
                    ans = strip_think_tags(r["content"])
                    if not ans and r.get("reasoning_content"):
                        lines = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                        ans = lines[-1] if lines else ""
                    out = {"action": "ANSWER", "answer": ans, "seeks_count": 0, "calc_runs": 0, "python_runs": 0, "completion_tokens": int(r["completion_tokens"]), "latency_s": round(r["latency_s"], 3)}
                else:
                    out = eng.solve(q)

                cur_hwm = read_proc_memory_mb()["hwm_mb"] + main_srv.memory_mb()["hwm_mb"]
                if embed_srv is not None:
                    cur_hwm += embed_srv.memory_mb()["hwm_mb"]
                peak_mb = max(peak_mb, cur_hwm)

                g = _grade(it, out)
                rec = {
                    "id": it["id"], "category": cat, "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks_count": out["seeks_count"],
                    "calc_runs": out.get("calc_runs", 0), "python_runs": out.get("python_runs", 0),
                    "contaminated": g["contaminated"],
                    "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                    "answer": str(out["answer"])[:450], "trace": out.get("trace", []),
                }
                recs.append(rec)
                with open(ckpt, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"  [{idx:02d}/{len(items):02d}] {it['id']} ({cat[:4]}) {'PASS' if rec['passed'] else 'FAIL'} "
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
        "mode": mode, "model": model_path.name, "dataset": eval_path.name, "sha256_prefix": sha, "seed": seed,
        "overall": ov, "by_category": by_cat,
        "total_seeks": sum(r["seeks_count"] for r in recs),
        "total_calcs": sum(r["calc_runs"] for r in recs),
        "total_py_runs": sum(r["python_runs"] for r in recs),
        "contaminated": sum(1 for r in recs if r["contaminated"]),
        "peak_hwm_gb": round(peak_mb / 1024, 3),
        "records": recs,
    }
    (RESULTS_DIR / f"pi_{mode}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"--> DONE [{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | seeks={res['total_seeks']} calc={res['total_calcs']} py={res['total_py_runs']} | contam={res['contaminated']} | tok={ov['completion_tokens']} | p50={ov['latency_p50_s']}s | peak={res['peak_hwm_gb']:.2f}GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["solo_3b", "mark2_3b", "solo_9b", "mark2_9b"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--categories", default="")
    args = ap.parse_args()
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    run_mode(args.mode, seed=args.seed, resume=args.resume, categories=cats)


if __name__ == "__main__":
    main()
