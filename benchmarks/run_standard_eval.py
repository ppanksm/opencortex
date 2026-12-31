"""Standard public LLM benchmark evaluator for Solo Nanbeige4.3-3B-Q4_K_M vs OpenCortex.

Benchmarks (fixed seed=42 subsets of official unmodified public test splits):
- ARC-Challenge (allenai/ai2_arc, n=30):   0-shot MCQ exact match (A/B/C/D)
- MMLU          (cais/mmlu, all, n=30):     0-shot MCQ exact match (A/B/C/D)
- GSM8K         (openai/gsm8k, test, n=25): Exact numeric match (Solo CoT vs OpenCortex + PYTHON/CALC)
- HumanEval     (openai/human-eval, n=15):  Official pass@1 check() execution (Solo vs OpenCortex + self-debug)

Strict fairness rules:
- Greedy decoding (temperature=0.0, seed=42), identical base weights (Nanbeige4.3-3B-Q4_K_M.gguf).
- Zero prompt leakage; HumanEval official hidden tests are NEVER shown to the model.
- Checkpoints every item immediately to JSONL so runs are 100% resumable and auditable.
"""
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
from src.mark2_engine import safe_eval_symbolic
from src.mark2_v2 import parse_raw_action
from src.metrics import read_proc_memory_mb, summarize_results
from src.symbolic_tools import exec_symbolic_python
from src.verifier import strip_think_tags

NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"
OFF_DIR = BENCHMARKS_DIR / "official"
LETTERS = ["A", "B", "C", "D", "E"]


def _extract_choice(text: str) -> str:
    s = strip_think_tags(text or "").strip().upper()
    m = re.search(r"(?:ANSWER|FINAL|CHOICE)\s*[:=\-]\s*\(?([A-E])\)?\b", s)
    if m:
        return m.group(1)
    m2 = re.match(r"^\s*\(?([A-E])\)?(?:[\.\)\s:]|$)", s)
    if m2:
        return m2.group(1)
    m3 = re.findall(r"\b([A-E])\b", s)
    return m3[-1] if m3 else ""


def _parse_num(raw: str) -> float | None:
    s = (raw or "").replace(",", "").replace("$", "").replace("₹", "").strip()
    s = re.sub(r"[^0-9\.\-/]", "", s)
    if not s:
        return None
    try:
        if "/" in s and s.count("/") == 1:
            a, b = s.split("/")
            return float(a) / float(b)
        return float(s)
    except Exception:
        return None


def _extract_gsm8k_gold(answer_str: str) -> float | None:
    m = re.search(r"####\s*([^\n]+)", answer_str or "")
    return _parse_num(m.group(1)) if m else None


def _extract_gsm8k_pred(text: str) -> float | None:
    s = strip_think_tags(text or "").strip()
    m = re.search(r"####\s*\$?\s*([\-0-9,\./]+)", s)
    if m:
        return _parse_num(m.group(1))
    m2 = re.search(r"(?:FINAL|ANSWER|TOTAL)\s*[:=]\s*\$?\s*([\-0-9,\./]+)", s, re.I)
    if m2:
        return _parse_num(m2.group(1))
    m3 = re.findall(r"[\-]?\$?\d[\d,]*(?:\.\d+)?", s)
    return _parse_num(m3[-1]) if m3 else None


def _extract_py_code(text: str, prompt: str, entry_point: str) -> str:
    s = strip_think_tags(text or "")
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, re.I | re.S)
    code = m.group(1).strip() if m else s.strip()
    if f"def {entry_point}" in code:
        return code
    # If model emitted only the function body, prepend official prompt signature
    if not code.startswith(("def ", "from ", "import ")):
        return prompt.rstrip() + "\n" + "\n".join(("    " + ln if ln.strip() and not ln.startswith(" ") else ln) for ln in code.splitlines()) + "\n"
    return prompt + "\n" + code


def _run_humaneval_test(prompt: str, code: str, test_src: str, entry_point: str) -> tuple[bool, str]:
    full = f"{prompt}\n\n{code}\n\n{test_src}\n\ncheck({entry_point})\nprint('HE_PASS_OK')\n"
    # If code already contains full def matching entry_point, avoid duplicate def shadowing issues
    if f"def {entry_point}" in code:
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("from ", "import ")))
        full = f"{imports}\n\n{code}\n\n{test_src}\n\ncheck({entry_point})\nprint('HE_PASS_OK')\n"
    with tempfile.TemporaryDirectory(prefix="oc_he_") as td:
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", full], cwd=td, capture_output=True, text=True, timeout=6.0)
            if proc.returncode == 0 and "HE_PASS_OK" in proc.stdout:
                return True, "ok"
            lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (lines[-1] if lines else f"exit_{proc.returncode}")[:140]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, str(exc)[:140]


def _solve_gsm8k_opencortex(srv: LlamaServer, question: str, max_steps: int = 3, max_tokens: int = 448) -> tuple[str, int, float, int, list[dict[str, Any]]]:
    sys_p = (
        "You solve grade-school math problems using exact tools.\n"
        "Emit EXACTLY ONE plain-text action per turn (no JSON):\n"
        "1) CALC: <pure numeric expression, e.g. (16 - 3 - 4) * 2>\n"
        "2) PYTHON:\n```python\n<Python snippet printing the exact numeric answer>\n```\n"
        "3) ANSWER: #### <exact final numeric answer only>"
    )
    ev: list[str] = []
    trace: list[dict[str, Any]] = []
    seen_tools: dict[tuple[str, str], str] = {}
    ok_nums: list[str] = []
    tot_tok = 0
    tot_lat = 0.0
    tools = 0
    last_ans = ""
    for step in range(1, max_steps + 1):
        hint = "Emit ANSWER: #### <number> now." if step == max_steps else "Emit PYTHON, CALC:, or ANSWER: #### <number>."
        ev_blk = "\n".join(ev) if ev else "(none yet)"
        user_p = f"PROBLEM:\n{question}\n\nTOOL_RESULTS:\n{ev_blk}\n\nSTEP {step}/{max_steps}: {hint}"
        res = srv.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens, temperature=0.0, seed=42,
            chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0,
        )
        tot_tok += int(res["completion_tokens"])
        tot_lat += float(res["latency_s"])
        raw = strip_think_tags(res["content"] or "").strip()
        parsed = parse_raw_action(raw)
        if parsed["action"] == "CALC":
            key = ("CALC", re.sub(r"\s+", " ", parsed["payload"].strip()))
            if key in seen_tools:
                val_s = seen_tools[key]
                trace.append({"step": step, "act": "LOOP_GUARD", "out": val_s})
                last_ans = f"#### {val_s}"
                break
            tools += 1
            val = safe_eval_symbolic(parsed["payload"])
            if val is not None:
                val_s = str(val)
                seen_tools[key] = val_s
                ev.append(f"[CALC] {parsed['payload']} = {val} -> Done! Emit ANSWER: #### {val}")
                trace.append({"step": step, "act": "CALC", "out": val_s})
                last_ans = f"#### {val}"
                if val_s in ok_nums:
                    break
                ok_nums.append(val_s)
            else:
                ev.append(f"[CALC_ERR] Could not evaluate: {parsed['payload']}")
                trace.append({"step": step, "act": "CALC_ERR", "out": parsed["payload"][:60]})
            continue
        if parsed["action"] == "PYTHON":
            key = ("PYTHON", re.sub(r"\s+", " ", parsed["payload"].strip()))
            if key in seen_tools:
                val_s = seen_tools[key]
                trace.append({"step": step, "act": "LOOP_GUARD", "out": val_s})
                last_ans = f"#### {val_s}"
                break
            tools += 1
            ok, out = exec_symbolic_python(parsed["payload"], timeout_s=5.0)
            tag = "PYTHON_OK" if ok else "PYTHON_ERR"
            out_last = out.strip().splitlines()[-1].strip() if (ok and out.strip()) else ""
            ev.append(f"[{tag}] {out}" + (" -> Verified! Emit ANSWER: #### <exact number>." if ok else ""))
            trace.append({"step": step, "act": tag, "out": out[:80]})
            if ok and out_last:
                seen_tools[key] = out_last
                last_ans = f"#### {out_last}"
                if out_last in ok_nums:
                    break
                ok_nums.append(out_last)
            continue
        last_ans = parsed["answer"].strip() or raw
        trace.append({"step": step, "act": "ANSWER", "out": last_ans[:60]})
        break
    return last_ans, tot_tok, round(tot_lat, 3), tools, trace


def _solve_humaneval_opencortex(srv: LlamaServer, prompt: str, entry_point: str, max_steps: int = 3, max_tokens: int = 512) -> tuple[str, int, float, int, list[dict[str, Any]]]:
    sys_p = (
        "You are an expert Python engineer solving a function specification.\n"
        "Emit EXACTLY ONE plain-text action per turn:\n"
        "1) PYTHON:\n```python\n<complete function implementation + 3-4 self-test assert lines + print('SELF_OK')>\n```\n"
        "2) ANSWER:\n```python\n<complete verified function implementation>\n```"
    )
    ev: list[str] = []
    trace: list[dict[str, Any]] = []
    tot_tok = 0
    tot_lat = 0.0
    tools = 0
    last_code = ""
    for step in range(1, max_steps + 1):
        hint = "Emit ANSWER: with the final complete ```python ... ``` code block now." if step == max_steps else "Test with PYTHON (asserts + print('SELF_OK')) or emit ANSWER:."
        ev_blk = "\n".join(ev) if ev else "(none yet)"
        user_p = f"SPECIFICATION:\n```python\n{prompt}\n```\n\nVERIFIED_RESULTS:\n{ev_blk}\n\nSTEP {step}/{max_steps}: {hint}"
        res = srv.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens, temperature=0.0, seed=42,
            chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0,
        )
        tot_tok += int(res["completion_tokens"])
        tot_lat += float(res["latency_s"])
        raw = strip_think_tags(res["content"] or "").strip()
        parsed = parse_raw_action(raw)
        if parsed["action"] == "PYTHON":
            tools += 1
            code = parsed["payload"]
            # Strip trailing asserts when saving fallback candidate code
            fn_lines = [ln for ln in code.splitlines() if not ln.strip().startswith(("assert ", "print('SELF_OK'", 'print("SELF_OK"'))]
            fn_only = "\n".join(fn_lines).strip()
            ok, out = exec_symbolic_python(code, timeout_s=5.0)
            tag = "PYTHON_OK" if ok else "PYTHON_ERR"
            ev.append(f"[{tag}] {out}" + (" -> Self-tests passed! Emit ANSWER: with the complete function." if ok else " -> Fix the bug and retry."))
            trace.append({"step": step, "act": tag, "out": out[:80]})
            if ok and f"def {entry_point}" in fn_only:
                last_code = f"```python\n{fn_only}\n```"
                # Return cleanly once self-tests pass to avoid unnecessary regression edits
                if "SELF_OK" in out:
                    break
            elif not last_code and f"def {entry_point}" in fn_only:
                last_code = f"```python\n{fn_only}\n```"
            continue
        last_code = parsed["answer"].strip() or raw
        trace.append({"step": step, "act": "ANSWER", "out": f"len={len(last_code)}"})
        break
    return last_code, tot_tok, round(tot_lat, 3), tools, trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["arc_c", "mmlu", "gsm8k", "humaneval"], required=True)
    ap.add_argument("--mode", choices=["solo", "opencortex"], default="solo")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    file_map = {
        "arc_c": "arc_c_30.json",
        "mmlu": "mmlu_30.json",
        "gsm8k": "gsm8k_25.json",
        "humaneval": "humaneval_15.json",
    }
    data_path = OFF_DIR / file_map[args.bench]
    items = json.loads(data_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(data_path.read_bytes()).hexdigest()[:16]

    ckpt = RESULTS_DIR / f"std_{args.bench}_{args.mode}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if args.resume and ckpt.exists():
        for ln in ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[str(r["id"])] = r
    elif not args.resume:
        ckpt.write_text("", encoding="utf-8")

    srv = LlamaServer("nb_std", NB_MODEL, PORTS["reasoner"], ctx_size=4096, threads=4, kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"])
    srv.start()
    peak_mb = 0.0
    try:
        sl = items[args.offset : args.offset + args.limit]
        print(f"\n=== STANDARD [{args.bench} | {args.mode}] n={len(sl)} (offset={args.offset}) sha={sha} ===", flush=True)
        for i, raw_it in enumerate(sl, args.offset + 1):
            if args.bench == "humaneval":
                iid = str(raw_it["task_id"])
            elif args.bench == "arc_c":
                iid = str(raw_it["row"]["id"])
            else:
                iid = f"{args.bench}_{raw_it['orig_idx']}"
            if iid in done:
                continue

            tools = 0
            trace: list[dict[str, Any]] = []
            if args.bench == "arc_c":
                row = raw_it["row"]
                labels = [str(x).strip().upper() for x in row["choices"]["label"]]
                texts = row["choices"]["text"]
                # Normalize numeric labels (1/2/3/4) to A/B/C/D
                gold_raw = str(row["answerKey"]).strip().upper()
                gold = LETTERS[labels.index(gold_raw)] if gold_raw in labels and labels.index(gold_raw) < 5 else gold_raw
                opts = "\n".join(f"{LETTERS[j]}) {texts[j]}" for j in range(len(texts)))
                prompt = f"Answer with ONLY the single letter (A, B, C, or D).\n\nQuestion: {row['question']}\n{opts}\nAnswer:"
                res = srv.chat([{"role": "user", "content": prompt}], max_tokens=24, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=120.0)
                pred = _extract_choice(res["content"])
                passed = (pred == gold)
                tok, lat, detail = int(res["completion_tokens"]), round(res["latency_s"], 3), f"pred={pred},gold={gold}"

            elif args.bench == "mmlu":
                row = raw_it["row"]
                gold = LETTERS[int(row["answer"])]
                opts = "\n".join(f"{LETTERS[j]}) {row['choices'][j]}" for j in range(len(row["choices"])))
                prompt = f"Subject: {row['subject']}\nAnswer with ONLY the single letter (A, B, C, or D).\n\nQuestion: {row['question']}\n{opts}\nAnswer:"
                res = srv.chat([{"role": "user", "content": prompt}], max_tokens=24, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=120.0)
                pred = _extract_choice(res["content"])
                passed = (pred == gold)
                tok, lat, detail = int(res["completion_tokens"]), round(res["latency_s"], 3), f"pred={pred},gold={gold},subj={row['subject']}"

            elif args.bench == "gsm8k":
                row = raw_it["row"]
                gold = _extract_gsm8k_gold(row["answer"])
                if args.mode == "solo":
                    prompt = f"Solve step by step and end with exact line `#### <number>`.\n\nProblem: {row['question']}"
                    res = srv.chat([{"role": "user", "content": prompt}], max_tokens=512, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0)
                    ans_txt, tok, lat = res["content"], int(res["completion_tokens"]), round(res["latency_s"], 3)
                else:
                    ans_txt, tok, lat, tools, trace = _solve_gsm8k_opencortex(srv, row["question"])
                pred = _extract_gsm8k_pred(ans_txt)
                passed = (gold is not None and pred is not None and abs(pred - gold) < 1e-4)
                detail = f"pred={pred},gold={gold}"

            else:  # humaneval
                he_prompt = raw_it["prompt"]
                ep = raw_it["entry_point"]
                if args.mode == "solo":
                    prompt = f"Complete the following Python function. Output ONLY one ```python ... ``` code block containing the complete function.\n\n```python\n{he_prompt}\n```"
                    res = srv.chat([{"role": "user", "content": prompt}], max_tokens=512, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0)
                    ans_txt, tok, lat = res["content"], int(res["completion_tokens"]), round(res["latency_s"], 3)
                else:
                    ans_txt, tok, lat, tools, trace = _solve_humaneval_opencortex(srv, he_prompt, ep)
                code = _extract_py_code(ans_txt, he_prompt, ep)
                passed, msg = _run_humaneval_test(he_prompt, code, raw_it["test"], ep)
                detail = msg

            hwm = read_proc_memory_mb()["hwm_mb"] + srv.memory_mb()["hwm_mb"]
            peak_mb = max(peak_mb, hwm)
            rec = {"id": iid, "passed": bool(passed), "tok": tok, "lat": lat, "tools": tools, "detail": detail, "trace": trace}
            done[iid] = rec
            with open(ckpt, "a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec) + "\n")
            print(f"  [{i:02d}] {iid:22s} {'PASS' if passed else 'FAIL'} tl={tools} tok={tok:3d} lat={lat:5.1f}s {detail}", flush=True)

        rows = list(done.values())
        ov = summarize_results([{"passed": r["passed"], "latency_s": r["lat"], "completion_tokens": r["tok"]} for r in rows])
        out_p = RESULTS_DIR / f"std_{args.bench}_{args.mode}.json"
        out_p.write_text(json.dumps({"bench": args.bench, "mode": args.mode, "sha": sha, "peak_hwm_gb": round(peak_mb / 1024.0, 3), "overall": ov, "rows": rows}, indent=2) + "\n")
        print(f"--> [{args.bench}|{args.mode}] {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | p50={ov['latency_p50_s']}s | peak={peak_mb/1024.0:.3f}GB", flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
