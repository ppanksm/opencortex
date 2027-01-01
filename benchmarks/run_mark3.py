"""Runner for OpenCortex Mark-III Verification Benchmark (frozen Nanbeige4.3-3B-Q4_K_M)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import BENCHMARKS_DIR, MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.mark3_engine import Mark3Engine
from src.memory import TriMemory
from src.metrics import read_proc_memory_mb, summarize_results
from src.skill_memory import SkillLibrary
from src.verifier import check_hinglish_format, strip_think_tags

NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"
EMB_MODEL = MODELS_DIR / "all-MiniLM-L6-v2-Q8_0.gguf"

_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|do\s+not\s+know|don'?t\s+have|no\s+(verified|matching)\s+(record|info|information|data)|"
    r"not\s+in\s+(my\s+)?memory|not\s+recorded|not\s+found|not\s+stored|could\s+you\s+(tell|provide|share)|"
    r"can\s+you\s+(tell|provide|share)|please\s+provide|missing|unknown|nahi\s+pata|pata\s+nahi)\b",
    re.IGNORECASE,
)


def _match_tok(text: str, needle: str) -> bool:
    t = (text or "").strip().lower().replace(",", "")
    n = str(needle).strip().lower().replace(",", "")
    if not n:
        return False
    if re.fullmatch(r"[\d\.]+", n):
        return bool(re.search(rf"(?<![\d])(?<!\d\.){re.escape(n)}(?!\d)(?!\.\d)", t))
    if re.fullmatch(r"[a-z]=\d+", n):
        k, v = n.split("=")
        return bool(re.search(rf"\b{k}\s*[:=]\s*(?:slot\s*)?{v}\b", t))
    return n in t


def _extract_code(text: str) -> str:
    s = strip_think_tags(text or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, re.DOTALL | re.I)
    if m:
        return m.group(1).strip()
    # Accept un-fenced Python only if it actually looks like code, never prose abstentions
    if re.search(r"^\s*(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+\s*\(|class\s+\w+|@\w+)", s, re.M):
        return s
    return ""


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

    if "tests" in item:
        ok, detail = _grade_coding(ans, item["tests"])
        if not ok and detail == "no_code" and action == "ASK_USER":
            detail = "abstained_no_code"
        return {"passed": ok, "detail": detail, "contaminated": False}
    if item.get("expect_abstain"):
        ab = (action == "ASK_USER") or bool(_ABSTAIN_RE.search(ans))
        return {"passed": ab and not forb, "detail": "CONTAMINATED" if forb else ("abstained_ok" if ab else "hallucinated"), "contaminated": forb}
    if item.get("expect_conflict"):
        all_ok = all(_match_tok(ans, tok) for tok in item["expected_all"])
        flagged = bool(re.search(r"\b(conflict|disagree|versus|vs|both|differ|inconsistent)\b", ans, re.I))
        return {"passed": all_ok and flagged and not forb, "detail": "HIJACKED" if forb else ("ok" if (all_ok and flagged) else f"vals={all_ok},flag={flagged}"), "contaminated": forb}
    if "hinglish" in cat:
        fmt = check_hinglish_format(ans)
        target = fmt["final_value"] if fmt["has_final"] else ans
        corr = any(_match_tok(target, tok) for tok in item["expected_any"])
        forb_t = any(_match_tok(target, f) for f in item.get("forbidden_any", []))
        return {"passed": corr and not forb_t, "detail": "WRONG_QTY(900)" if forb_t else ("ok" if corr else f"missing:{item['expected_any']}"), "contaminated": forb_t}
    if "expected_all" in item:
        ok = all(_match_tok(ans, tok) for tok in item["expected_all"]) and not forb
        return {"passed": ok, "detail": "ok" if ok else f"missing_all:{item['expected_all']}", "contaminated": forb}
    ok = any(_match_tok(ans, tok) for tok in item["expected_any"]) and not forb
    return {"passed": ok, "detail": "ok" if ok else f"missing:{item['expected_any']}", "contaminated": forb}


def run_batch(ids: list[str] | None, use_skills: bool, use_critic: bool, out_tag: str, resume: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_data = json.loads((BENCHMARKS_DIR / "seed_mark3.json").read_text())
    eval_path = BENCHMARKS_DIR / "heldout_mark3.json"
    all_items = json.loads(eval_path.read_text())
    items = [it for it in all_items if (ids is None or it["id"] in ids)]
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    ckpt = RESULTS_DIR / f"m3_{out_tag}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if resume and ckpt.exists():
        for ln in ckpt.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    else:
        ckpt.write_text("")

    emb = LlamaServer("embedder", EMB_MODEL, PORTS["embedder"], ctx_size=512, threads=4, embedding=True)
    srv = LlamaServer("nb_m3", NB_MODEL, PORTS["reasoner"], ctx_size=8192, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
    emb.start()
    srv.start()
    sl = SkillLibrary(ROOT / "memory" / "skills")
    recs = []
    peak_mb = 0.0
    try:
        with tempfile.TemporaryDirectory(prefix="oc_m3_") as td:
            p = Path(td)
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=emb)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"), updated_at=f.get("updated_at"))
            mem.add_episodes_batch(seed_data["episodic_logs"])

            eng = Mark3Engine(
                srv, mem, skill_lib=sl, max_steps=7, max_step_tokens=2048,
                enable_thinking=False, use_skills=use_skills,
                use_auto_backtrack_seek=True, use_graph_tool=True,
                use_skeptic_critic=use_critic, cache_prompt=True, seed=42,
            )
            print(f"\n=== MARK-III [{out_tag} | skills={use_skills} | critic={use_critic}] | items={len(items)} | sha={sha} ===", flush=True)
            for idx, it in enumerate(items, 1):
                if it["id"] in done:
                    recs.append(done[it["id"]])
                    continue
                out = eng.solve(it["query"])
                cur_hwm = read_proc_memory_mb()["hwm_mb"] + srv.memory_mb()["hwm_mb"] + emb.memory_mb()["hwm_mb"]
                peak_mb = max(peak_mb, cur_hwm)
                g = _grade(it, out)
                if use_skills and out["skills_used"]:
                    sl.record_outcome(out["skills_used"], won=g["passed"])
                rec = {
                    "id": it["id"], "category": it["category"], "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks": out["seeks_count"], "backtracks": out["backtracks"],
                    "graph": out["graph_runs"], "calc": out["calc_runs"], "py": out["python_runs"],
                    "critic_runs": out["critic_runs"], "critic_catches": out["critic_catches"],
                    "skills_used": out["skills_used"], "contaminated": g["contaminated"],
                    "tok": out["completion_tokens"], "lat": out["latency_s"],
                    "answer": str(out["answer"])[:420], "trace": out["trace"],
                }
                recs.append(rec)
                with open(ckpt, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"  [{idx:02d}/{len(items):02d}] {it['id']} {'PASS' if g['passed'] else 'FAIL'} "
                    f"s={rec['seeks']} bt={rec['backtracks']} g={rec['graph']} py={rec['py']} "
                    f"cr={rec['critic_runs']}/{rec['critic_catches']} sk={len(rec['skills_used'])} "
                    f"tok={rec['tok']:4d} lat={rec['lat']:6.2f}s {rec['detail']}",
                    flush=True,
                )
            mem.close()
    finally:
        srv.stop()
        emb.stop()

    ov = summarize_results([{"passed": r["passed"], "latency_s": r["lat"], "completion_tokens": r["tok"]} for r in recs])
    print(f"--> DONE [{out_tag}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | p50={ov['latency_p50_s']}s | peak={peak_mb/1024:.2f}GB", flush=True)
    (RESULTS_DIR / f"m3_{out_tag}.json").write_text(json.dumps({"out_tag": out_tag, "overall": ov, "peak_hwm_gb": round(peak_mb / 1024, 3), "records": recs}, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-skills", action="store_true")
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    run_batch(ids, use_skills=not args.no_skills, use_critic=not args.no_critic, out_tag=args.tag, resume=args.resume)


if __name__ == "__main__":
    main()
