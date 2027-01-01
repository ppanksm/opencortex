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


def _prompt_preamble_without_entry(prompt: str, code: str, entry_point: str) -> str:
    """Keep prompt imports and helper defs/classes not redefined in `code` (fixes HumanEval/38, 50, etc.)."""
    import ast
    src = prompt or ""
    try:
        tree = ast.parse(src)
        code_defs: set[str] = set()
        try:
            ct = ast.parse(code)
            for node in ct.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    code_defs.add(node.name)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        code_defs.add(a.asname or a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if a.name != "*":
                            code_defs.add(a.asname or a.name)
        except SyntaxError:
            pass
        lines = src.splitlines()
        keep: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == entry_point or node.name in code_defs:
                    continue
                seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                keep.append(seg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                keep.append(seg)
        return "\n\n".join(keep)
    except SyntaxError:
        return "\n".join(ln for ln in src.splitlines() if ln.startswith(("from ", "import ")))


def _find_undefined_names(full_src: str) -> list[str]:
    """Use Python's real symtable compiler pass to catch undefined globals/imports (e.g. re, gcd)."""
    import ast
    import builtins
    import symtable
    try:
        tree = ast.parse(full_src)
    except SyntaxError:
        return []
    # Skip check if star-import is present (symbols unknown statically)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []
    try:
        top = symtable.symtable(full_src, "<candidate>", "exec")
    except SyntaxError:
        return []
    defined = set(dir(builtins))
    for sym in top.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace() or sym.is_parameter():
            defined.add(sym.get_name())
    missing: list[str] = []
    seen_m: set[str] = set()

    def _walk_tbl(tbl: symtable.SymbolTable, is_top: bool) -> None:
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if sym.is_referenced() and name not in defined and name not in seen_m:
                if (is_top and not (sym.is_assigned() or sym.is_imported() or sym.is_namespace())) or (
                    not is_top and sym.is_global() and not sym.is_assigned()
                ):
                    missing.append(name)
                    seen_m.add(name)
        for ch in tbl.get_children():
            _walk_tbl(ch, False)

    _walk_tbl(top, True)
    return missing


def _run_humaneval_test(prompt: str, code: str, test_src: str, entry_point: str) -> tuple[bool, str]:
    full = f"{prompt}\n\n{code}\n\n{test_src}\n\ncheck({entry_point})\nprint('HE_PASS_OK')\n"
    # If code already contains full def matching entry_point, keep imports + helper defs without shadowing entry_point
    if f"def {entry_point}" in code:
        preamble = _prompt_preamble_without_entry(prompt, code, entry_point)
        full = f"{preamble}\n\n{code}\n\n{test_src}\n\ncheck({entry_point})\nprint('HE_PASS_OK')\n"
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


def _last_num_str(raw: str) -> str:
    """Extract the last numeric token from a tool stdout line (fixes '60 minutes = 1.0 hours' -> '1.0')."""
    s = (raw or "").strip()
    if not s:
        return ""
    last_line = s.splitlines()[-1].strip()
    matches = re.findall(r"[\-]?\$?\d[\d,]*(?:\.\d+)?", last_line)
    if not matches:
        return ""
    return matches[-1].replace("$", "").replace(",", "")


def _extract_docstring_doctests(prompt: str) -> list[tuple[str, str]]:
    """Extract (expr, expected) doctest pairs from the input HumanEval prompt docstring (never reads hidden tests)."""
    pairs: list[tuple[str, str]] = []
    lines = (prompt or "").splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith(">>> "):
            expr = s[4:].strip()
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith((">>>", '"""', "'''", "...")):
                    # Skip prose explanations; keep valid Python literals/expressions
                    if re.match(r"^[\[\(\{\'\"\-0-9TFN]", nxt) and not nxt.lower().startswith(("true ", "false ", "for ", "note")):
                        pairs.append((expr, nxt))
                        i += 2
                        continue
        i += 1
    return pairs[:6]


def _verify_humaneval_candidate(prompt: str, code: str, entry_point: str, doctests: list[tuple[str, str]]) -> tuple[bool, str, bool]:
    """Return (ok, error_msg, had_runtime_check). Runs syntax, undefined-name, and prompt doctests only."""
    preamble = _prompt_preamble_without_entry(prompt, code, entry_point)
    full = f"{preamble}\n\n{code}" if f"def {entry_point}" in code else f"{prompt}\n\n{code}"
    try:
        compile(full, "<candidate>", "exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})", False
    undef = _find_undefined_names(full)
    if undef:
        return False, f"NameError: undefined name(s) {undef} — add missing import or helper definition", False
    if not doctests:
        return True, "syntax_ok", False
    checks = []
    for expr, exp in doctests:
        # Guard against non-expression expected lines
        try:
            compile(exp, "<exp>", "eval")
            compile(expr, "<expr>", "eval")
        except SyntaxError:
            continue
        checks.append(f"assert ({expr}) == ({exp}), f'got {{({expr})!r}} expected {{({exp})!r}} for {expr}'")
    if not checks:
        return True, "syntax_ok", False
    script = f"{full}\n\n" + "\n".join(checks) + "\nprint('DT_OK')\n"
    with tempfile.TemporaryDirectory(prefix="oc_dt_") as td:
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", script], cwd=td, capture_output=True, text=True, timeout=4.0)
            if proc.returncode == 0 and "DT_OK" in proc.stdout:
                return True, "doctest_ok", True
            lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (lines[-1] if lines else f"exit_{proc.returncode}")[:180], True
        except subprocess.TimeoutExpired:
            return False, "timeout", True
        except Exception as exc:
            return False, str(exc)[:160], True


def _solve_gsm8k_opencortex(srv: LlamaServer, question: str, max_steps: int = 3, max_tokens: int = 448) -> tuple[str, int, float, int, list[dict[str, Any]]]:
    sys_p = (
        "You solve grade-school math problems using exact tools.\n"
        "Emit EXACTLY ONE plain-text action per turn (no JSON):\n"
        "1) CALC: <pure numeric expression, e.g. (16 - 3 - 4) * 2>\n"
        "2) PYTHON:\n```python\n<Python snippet printing labeled intermediate steps, ending with print('FINAL:', ans)>\n```\n"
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
        if step == max_steps:
            hint = "Emit ANSWER: #### <exact final numeric answer> now (verify against the question and latest tool step)."
        elif ev:
            hint = "If a tool step fully answers the question, emit ANSWER: #### <number>; otherwise run the next CALC or PYTHON step."
        else:
            hint = "Emit PYTHON, CALC:, or ANSWER: #### <number>."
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
                ev.append(f"[Step {step} CALC] {parsed['payload']} = {val}")
                trace.append({"step": step, "act": "CALC", "out": val_s})
                last_ans = f"#### {val}"
                if val_s in ok_nums:
                    break
                ok_nums.append(val_s)
            else:
                ev.append(f"[Step {step} CALC_ERR] Could not evaluate: {parsed['payload']}")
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
            out_num = _last_num_str(out) if ok else ""
            ev.append(f"[Step {step} {tag}] {out}")
            trace.append({"step": step, "act": tag, "out": out[:120]})
            if ok and out_num:
                seen_tools[key] = out_num
                last_ans = f"#### {out_num}"
                if out_num in ok_nums:
                    break
                ok_nums.append(out_num)
            continue
        last_ans = parsed["answer"].strip() or raw
        trace.append({"step": step, "act": "ANSWER", "out": last_ans[:60]})
        break
    return last_ans, tot_tok, round(tot_lat, 3), tools, trace


def _solve_humaneval_opencortex(srv: LlamaServer, prompt: str, entry_point: str, max_steps: int = 3, max_tokens: int = 768) -> tuple[str, int, float, int, list[dict[str, Any]]]:
    """Clean Solo-first coding + deterministic syntax/docstring-doctest check + targeted repair only on failure."""
    doctests = _extract_docstring_doctests(prompt)
    trace: list[dict[str, Any]] = []
    tot_tok = 0
    tot_lat = 0.0
    tools = 0

    # Step 1: exact clean Solo prompt (avoids the v4 multi-turn wrapper regression)
    step1_prompt = (
        "Complete the following Python function. Output ONLY one ```python ... ``` "
        f"code block containing the complete function.\n\n```python\n{prompt}\n```"
    )
    res = srv.chat(
        [{"role": "user", "content": step1_prompt}],
        max_tokens=max_tokens, temperature=0.0, seed=42,
        chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0,
    )
    tot_tok += int(res["completion_tokens"])
    tot_lat += float(res["latency_s"])
    best_raw = strip_think_tags(res["content"] or "").strip()
    cand_code = _extract_py_code(best_raw, prompt, entry_point)

    ok, msg, ran_dt = _verify_humaneval_candidate(prompt, cand_code, entry_point, doctests)
    if ran_dt or not ok:
        tools += 1
    trace.append({"step": 1, "act": "DRAFT_OK" if ok else "DRAFT_FAIL", "out": msg[:80]})
    if ok:
        return best_raw, tot_tok, round(tot_lat, 3), tools, trace

    # Repair loop (only triggered when syntax or prompt docstring doctests actually failed)
    last_err = msg
    last_code_str = cand_code
    for step in range(2, max_steps + 1):
        tools += 1
        fix_prompt = (
            "Your previous Python solution failed verification.\n"
            f"SPECIFICATION:\n```python\n{prompt}\n```\n\n"
            f"PREVIOUS_CODE:\n```python\n{last_code_str}\n```\n\n"
            f"ERROR:\n{last_err}\n\n"
            "Fix the bug and output ONLY one ```python ... ``` code block containing the complete corrected function."
        )
        res2 = srv.chat(
            [{"role": "user", "content": fix_prompt}],
            max_tokens=max_tokens, temperature=0.0, seed=42,
            chat_template_kwargs={"enable_thinking": False}, cache_prompt=False, timeout_s=240.0,
        )
        tot_tok += int(res2["completion_tokens"])
        tot_lat += float(res2["latency_s"])
        raw2 = strip_think_tags(res2["content"] or "").strip()
        code2 = _extract_py_code(raw2, prompt, entry_point)
        ok2, msg2, _ = _verify_humaneval_candidate(prompt, code2, entry_point, doctests)
        trace.append({"step": step, "act": "REPAIR_OK" if ok2 else "REPAIR_FAIL", "out": msg2[:80]})
        if ok2:
            return raw2, tot_tok, round(tot_lat, 3), tools, trace
        last_err = msg2
        last_code_str = code2
        if "SyntaxError" in msg and "SyntaxError" not in msg2:
            best_raw = raw2
    return best_raw, tot_tok, round(tot_lat, 3), tools, trace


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
