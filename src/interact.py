"""Unified Interactive CLI for OpenCortex (Nanbeige4.3-3B-Q4_K_M, < 5 GB RAM).

Run directly on a laptop (CPU) or Kaggle/GPU (-ngl 99):
    python3 src/interact.py
    python3 src/interact.py --mode tools
    python3 src/interact.py --mode docs --load ./notes_folder
    python3 src/interact.py --mode docs --load benchmarks/million_ctx/tasks_1m.json --ask "What tasks are listed?"
    python3 src/interact.py --ask "Explain recursion simply in Hinglish."

Modes (switch anytime with /mode):
  auto    Unified auto-router (default): Mark-IV tools -> Mark-I/III memory -> Mark-VI docs -> Mark-III math/code -> self/chat
  chat    Fast multi-turn conversation (direct frozen Nanbeige4.3-3B, /think on|off)
  tools   Exact CALC (SymPy) + PYTHON sandbox loop (up to 4 steps, zero mental-math slips)
  docs    Mark-VI Virtual Context OS (load 1M+ tokens of files/folders into SQLite FTS5
          and query inside ctx=4096 with SEARCH, GREP, READ_NEXT, MAP_SCAN, CALC, PYTHON)
  memory  Mark-I Tri-Memory (SQLite facts + FAISS episodes; auto-loads embedder on demand)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chat import discover_assets, parse_teach_payload
from src.config import MEMORY_DIR, PLAYBOOKS_DIR, PORTS
from src.llm_runtime import LlamaServer
from src.mark2_engine import safe_eval_symbolic
from src.mark2_v2 import parse_raw_action
from src.metrics import read_proc_memory_mb
from src.skill_memory import SkillLibrary
from src.symbolic_tools import check_unit_and_decimal_hints, exec_symbolic_python
from src.tool_registry import ToolRegistry
from src.mark7_horizon import Mark7HorizonRunner, MissionState
from src.unified_cortex import UnifiedOpenCortex
from src.verifier import strip_think_tags
from src.virtual_context import PagedContextStore, VirtualContextAgent, _parse_map_scan_args

TEXT_EXTS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".jsonl", ".csv", ".log", ".yaml", ".yml", ".toml", ".html", ".sql", ".sh"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "models", "bin"}

HELP_TEXT = """
Modes:
  /mode auto                         Unified auto-router across Mark-I to Mark-VI (default)
  /mode chat                         Direct multi-turn chat
  /mode tools                        Exact CALC (SymPy) + PYTHON sandbox loop
  /mode docs                         Mark-VI Virtual Context OS (1M+ tokens inside 4K window)
  /mode memory                       Mark-I Tri-Memory (/teach, /note, /facts, /sleep)

Long-Horizon Missions (Mark-VII — checkpointable hours-capable loop):
  /mission <goal>                    Start 60m checkpointed multi-step mission
  /mission <Nm> | <goal>             Start N-minute mission (e.g. /mission 240m | build ...)
  /mission-resume <checkpoint.json>  Resume a paused/stopped mission from disk
  /mission-status <checkpoint.json>  Inspect sub-goals, attempts, and failure ledger

Learn-to-Tool (Mark-IV):
  /tools                             List compiled reusable Python tools
  /api <doc_file> | <request>        Sanitize API doc, compile/test/register reusable tool

Document Archive (Virtual Context OS — 0 LLM tokens for /grep & /scan):
  /load <file_or_folder>             Index local file(s) or codebase folder into SQLite FTS5
  /db <path_to_archive.db>           Open an existing PagedContextStore DB (e.g. archive_1m.db)
  /docs                              Show loaded archive stats (docs, pages, tokens, DB MB)
  /grep <literal>                    Instant exact scan across the entire loaded archive
  /scan <tok> | filter=W | agg=sum   Instant count/sum scan across the entire archive

Tri-Memory (loads embedder only when /mode memory or memory routing is needed):
  /teach Subject | predicate | obj   Store verified fact (zero retraining)
  /note <text>                       Store timestamped episodic note
  /facts                             List active semantic facts
  /sleep                             Run sleep cycle (distill/prune/conflicts)

Controls:
  /think on|off                      Toggle Nanbeige reasoning mode (default: off for speed)
  /tokens <N>                        Set max output tokens (default: 512)
  /trace on|off                      Show/hide live tool & paging trace (default: on)
  /mem                               Show real RSS/HWM RAM usage
  /self                              Display OPENCORTEX_SELF.md (identity & improvement scope)
  /clear                             Clear chat conversation history
  /help                              Show this help
  /exit                              Quit cleanly and stop llama-server
""".strip()


def _detect_gpu() -> bool:
    import subprocess
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, text=True)
        return "GPU " in out
    except Exception:
        return False


def _load_self_card(max_chars: int = 3500) -> str:
    fp = ROOT / "OPENCORTEX_SELF.md"
    if not fp.exists():
        return "You are OpenCortex, a concise, honest AI assistant."
    txt = fp.read_text(encoding="utf-8", errors="ignore")
    s_tag, e_tag = "<!-- SELF_CARD_START -->", "<!-- SELF_CARD_END -->"
    if s_tag in txt and e_tag in txt:
        card = txt.split(s_tag, 1)[1].split(e_tag, 1)[0].strip()
    else:
        card = txt[:max_chars].strip()
    return card[:max_chars]


def _ingest_path(store: PagedContextStore, target: Path, max_file_mb: float = 12.0) -> dict[str, Any]:
    if not target.exists():
        return {"ok": False, "error": f"Path not found: {target}"}
    files: list[Path] = []
    if target.is_file():
        files = [target]
    else:
        for p in sorted(target.rglob("*")):
            if not p.is_file():
                continue
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if p.suffix.lower() not in TEXT_EXTS:
                continue
            if p.stat().st_size > max_file_mb * 1024 * 1024:
                continue
            files.append(p)
    if not files:
        return {"ok": False, "error": f"No supported text files found in {target}"}

    t0 = time.perf_counter()
    ingested = 0
    for fp in files:
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            if not raw.strip():
                continue
            if fp.suffix.lower() == ".jsonl":
                # Support JSONL doc archives like corpus_1m.jsonl cleanly
                added_jsonl = False
                for i, ln in enumerate(raw.splitlines()):
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and "text" in obj:
                            store.ingest_document(
                                doc_id=str(obj.get("doc_id", f"{fp.name}_{i}")),
                                text=str(obj["text"]),
                                title=str(obj.get("title", fp.name)),
                                source_type=str(obj.get("source_type", "local_doc")),
                                doc_date=str(obj.get("doc_date", "")),
                                entity=str(obj.get("entity", "")),
                            )
                            ingested += 1
                            added_jsonl = True
                    except json.JSONDecodeError:
                        break
                if added_jsonl:
                    continue
            rel = str(fp.relative_to(target)) if target.is_dir() else fp.name
            store.ingest_document(doc_id=rel, text=raw, title=rel, source_type="local_doc", doc_date=time.strftime("%Y-%m-%d", time.gmtime(fp.stat().st_mtime)))
            ingested += 1
        except Exception:
            continue
    st = store.finalize_ingest()
    st["ok"] = True
    st["files_scanned"] = len(files)
    st["docs_added"] = ingested
    st["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return st


def _solve_tools(srv: LlamaServer, query: str, max_steps: int = 4, max_tokens: int = 512, enable_thinking: bool = False) -> dict[str, Any]:
    sys_p = (
        "You are OpenCortex with exact calculation & Python tools.\n"
        "Emit EXACTLY ONE plain-text action per turn:\n"
        "1) CALC: <pure numeric expression>\n"
        "2) PYTHON:\n```python\n<Python snippet printing the exact answer>\n```\n"
        "3) ANSWER: <clear concise final answer>\n"
        "Check units carefully before computing (e.g. hours->minutes *60, kW->W *1000)."
    )
    import re
    ev: list[str] = []
    trace: list[dict[str, Any]] = []
    seen_tools: dict[tuple[str, str], str] = {}
    warned_exprs: set[str] = set()
    t0 = time.perf_counter()
    tot_tok = 0
    ans = ""
    for step in range(1, max_steps + 1):
        hint = "Emit ANSWER: now." if step == max_steps else "Emit CALC:, PYTHON, or ANSWER:."
        ev_blk = "\n".join(ev) if ev else "(none yet)"
        user_p = f"QUESTION: {query}\n\nTOOL_RESULTS:\n{ev_blk}\n\nSTEP {step}/{max_steps}: {hint}"
        res = srv.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens, temperature=0.0, seed=42,
            chat_template_kwargs={"enable_thinking": enable_thinking},
            cache_prompt=True, timeout_s=420.0,
        )
        tot_tok += int(res["completion_tokens"])
        raw = strip_think_tags(res["content"] or "").strip()
        parsed = parse_raw_action(raw)
        act = parsed["action"]
        if act == "CALC":
            expr = parsed["payload"].strip()
            key = ("CALC", re.sub(r"\s+", " ", expr))
            if key in seen_tools:
                ans = seen_tools[key]
                trace.append({"step": step, "action": "LOOP_GUARD", "summary": f"stopped duplicate CALC -> {ans}"})
                break
            val = safe_eval_symbolic(expr)
            if val is not None:
                val_s = str(val)
                seen_tools[key] = val_s
                uh = check_unit_and_decimal_hints("\n".join(ev), expr, query) if expr not in warned_exprs else []
                if uh:
                    warned_exprs.add(expr)
                    ev.append(f"[CALC] {expr} = {val}\n" + "\n".join(uh))
                    trace.append({"step": step, "action": "UNIT_CHECK", "summary": f"{expr} -> {val} ({uh[0][:50]})"})
                else:
                    ev.append(f"[CALC] {expr} = {val} -> Done! Emit ANSWER: {val}")
                    trace.append({"step": step, "action": "CALC", "summary": f"{expr} -> {val}"})
                    ans = val_s
            else:
                ev.append(f"[CALC_ERR] Could not evaluate: {expr}")
                trace.append({"step": step, "action": "CALC_ERR", "summary": expr[:80]})
            continue
        if act == "PYTHON":
            code = parsed["payload"].strip()
            key = ("PYTHON", re.sub(r"\s+", " ", code))
            if key in seen_tools:
                ans = seen_tools[key]
                trace.append({"step": step, "action": "LOOP_GUARD", "summary": f"stopped duplicate PYTHON -> {ans[:60]}"})
                break
            ok, out = exec_symbolic_python(code, timeout_s=6.0)
            tag = "PYTHON_OK" if ok else "PYTHON_ERR"
            if ok and out.strip():
                seen_tools[key] = out.strip()
                ans = out.strip()
            ev.append(f"[{tag}] {out}" + (" -> Done! Emit ANSWER:." if ok else " -> Fix and retry."))
            trace.append({"step": step, "action": tag, "summary": out[:100]})
            continue
        ans = (parsed.get("answer") or raw).strip()
        trace.append({"step": step, "action": "ANSWER", "summary": ans[:80]})
        break
    return {"answer": ans, "tokens": tot_tok, "latency_s": round(time.perf_counter() - t0, 2), "trace": trace}


def _ensure_memory(state: dict[str, Any], embed_path: Path | None, llama_bin: Path, threads: int, mem_dir: Path) -> tuple[Any, Any]:
    if state.get("seeker") is not None:
        return state["memory"], state["seeker"]
    if embed_path is None or not embed_path.exists():
        raise FileNotFoundError("Embedder GGUF (all-MiniLM-L6-v2-Q8_0.gguf) not found in ./models. Download it or use /mode chat, /mode tools, or /mode docs.")
    from src.epistemic_loop import Mark1ActiveSeeker
    from src.memory import TriMemory

    embed_srv = LlamaServer("interact_embed", embed_path, PORTS["embedder"], ctx_size=512, threads=threads, embedding=True, n_gpu_layers=0, binary_path=llama_bin)
    embed_srv.start()
    mem_dir.mkdir(parents=True, exist_ok=True)
    pb_dir = PLAYBOOKS_DIR if PLAYBOOKS_DIR.exists() else (mem_dir / "playbooks")
    pb_dir.mkdir(parents=True, exist_ok=True)
    mem = TriMemory(mem_dir / "semantic.db", mem_dir / "episodic.faiss", mem_dir / "episodic_meta.jsonl", pb_dir, mem_dir / "snapshots", embedder=embed_srv)
    seeker = Mark1ActiveSeeker(state["reasoner"], mem, max_steps=5, max_step_tokens=240, cache_prompt=True, seed=42)
    state["embed_srv"] = embed_srv
    state["memory"] = mem
    state["seeker"] = seeker
    return mem, seeker


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenCortex Unified Interactive CLI (chat / tools / 1M+ docs / memory)")
    ap.add_argument("--mode", choices=["auto", "chat", "tools", "docs", "memory"], default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--embedder", default="")
    ap.add_argument("--llama-bin", default="")
    ap.add_argument("--dataset-dir", default="")
    ap.add_argument("--load", default="", help="File or folder to ingest into Virtual Context OS on startup")
    ap.add_argument("--db", default="", help="Existing PagedContextStore SQLite DB path to open")
    ap.add_argument("--ask", default="", help="Optional single question (non-interactive one-shot mode)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ngl", type=int, default=-1, help="-1 auto (99 if NVIDIA GPU present, else 0)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--memory-dir", default=str(MEMORY_DIR / "interact_store"))
    args = ap.parse_args()

    assets = discover_assets(args.model, args.embedder, args.llama_bin, args.dataset_dir)
    model_path, embed_path, llama_bin = assets["reasoner"], assets["embedder"], assets["llama_bin"]
    if not model_path or not model_path.exists():
        print("ERROR: Could not find Nanbeige4.3-3B GGUF. Pass --model /path/to/model.gguf or place it in ./models/.", file=sys.stderr)
        sys.exit(1)
    if not llama_bin or not llama_bin.exists():
        print("ERROR: Could not find llama-server binary. Pass --llama-bin /path/to/llama-server or place it in ./bin/.", file=sys.stderr)
        sys.exit(1)

    ngl = (99 if _detect_gpu() else 0) if args.ngl < 0 else args.ngl
    mem_dir = Path(args.memory_dir)
    db_path = Path(args.db) if args.db else (mem_dir / "interact_archive.db")

    print(f"Starting OpenCortex ({model_path.name}, ctx={args.ctx}, ngl={ngl}, mode={args.mode}) ...", flush=True)
    srv = LlamaServer("interact_nb", model_path, PORTS["reasoner"], ctx_size=args.ctx, threads=args.threads, kv_cache_type="q8_0", n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256"])
    srv.start()

    store = PagedContextStore(db_path, page_tokens=220, overlap_chars=120, digest_group_pages=40)
    tool_reg = ToolRegistry(mem_dir / "tools")
    skills_dir = MEMORY_DIR / "skills"
    skill_lib = SkillLibrary(skills_dir) if skills_dir.exists() else None
    state: dict[str, Any] = {
        "mode": args.mode,
        "think": bool(args.think),
        "max_tokens": args.max_tokens,
        "trace": not args.no_trace,
        "history": [],
        "reasoner": srv,
        "embed_srv": None,
        "memory": None,
        "seeker": None,
        "store": store,
        "tool_registry": tool_reg,
        "skill_lib": skill_lib,
    }

    try:
        if args.load:
            rep = _ingest_path(store, Path(args.load))
            print(f"Loaded: {rep}", flush=True)
        elif args.db:
            print(f"Opened archive DB: {store.stats()}", flush=True)

        print(f"Ready in {srv.load_time_s:.1f}s! Type /help for commands, /exit to quit.\n", flush=True)

        def _answer_query(q: str) -> None:
            mode = state["mode"]
            if mode == "auto":
                # Auto-load existing persistent Tri-Memory only if semantic.db already exists
                if state["memory"] is None and (mem_dir / "semantic.db").exists() and embed_path and embed_path.exists():
                    try:
                        _ensure_memory(state, embed_path, llama_bin, args.threads, mem_dir)
                    except Exception:
                        pass
                def _lazy_mem() -> Any:
                    m, _ = _ensure_memory(state, embed_path, llama_bin, args.threads, mem_dir)
                    return m
                cortex = UnifiedOpenCortex(
                    srv,
                    memory=state["memory"],
                    skill_lib=state["skill_lib"],
                    tool_registry=state["tool_registry"],
                    store=state["store"],
                    self_card=_load_self_card(),
                    ctx_window=args.ctx,
                    max_tokens=state["max_tokens"],
                    enable_thinking=state["think"],
                )
                out = cortex.handle(
                    q,
                    history=state["history"],
                    ensure_memory_fn=_lazy_mem if (embed_path and embed_path.exists()) else None,
                )
                ans = out["answer"]
                state["history"].append({"role": "user", "content": q})
                state["history"].append({"role": "assistant", "content": ans})
                print(f"\nOpenCortex [auto -> {out['route']}]> {ans}\n")
                if state["trace"]:
                    for tr in out.get("trace", []):
                        print(f"  [STEP {tr.get('step', 0)}] {tr.get('action', '')}: {tr.get('summary', '')}")
                    print(f"  [META] reason={out['route_reason']} prov={out['provenance']} tok={out['completion_tokens']} lat={out['latency_s']:.2f}s\n")

            elif mode == "chat":
                self_card = _load_self_card()
                sys_prompt = (
                    "You are OpenCortex. Answer concisely and honestly in the user's language (English or Hinglish).\n"
                    "Ground any answer about yourself strictly in the verified facts below:\n"
                    f"{self_card}"
                )
                msgs = [{"role": "system", "content": sys_prompt}]
                msgs.extend(state["history"][-10:])
                msgs.append({"role": "user", "content": q})
                res = srv.chat(
                    msgs, max_tokens=state["max_tokens"], temperature=0.2 if state["think"] else 0.0,
                    seed=42, chat_template_kwargs={"enable_thinking": state["think"]},
                    cache_prompt=True, timeout_s=420.0,
                )
                ans = strip_think_tags(res["content"] or "").strip()
                state["history"].append({"role": "user", "content": q})
                state["history"].append({"role": "assistant", "content": ans})
                print(f"\nOpenCortex [{mode}]> {ans}\n")
                if state["trace"]:
                    print(f"  [META] tok={res['completion_tokens']} pt={res['prompt_tokens']} lat={res['latency_s']:.2f}s\n")

            elif mode == "tools":
                out = _solve_tools(srv, q, max_steps=4, max_tokens=state["max_tokens"], enable_thinking=state["think"])
                print(f"\nOpenCortex [tools]> {out['answer']}\n")
                if state["trace"]:
                    for tr in out["trace"]:
                        print(f"  [STEP {tr['step']}] {tr['action']}: {tr['summary']}")
                    print(f"  [META] tok={out['tokens']} lat={out['latency_s']:.2f}s\n")

            elif mode == "docs":
                st = state["store"].stats()
                if st["pages"] == 0:
                    print("\nNo documents loaded yet. Run `/load <file_or_folder>` or `/db <path.db>` first.\n")
                    return
                agent = VirtualContextAgent(srv, state["store"], ctx_window=args.ctx, max_steps=6, max_step_tokens=min(512, state["max_tokens"]))
                out = agent.solve(q)
                print(f"\nOpenCortex [docs]> {out['answer']}\n")
                if state["trace"]:
                    for tr in out["trace"]:
                        print(f"  [STEP {tr['step']}] {tr['action']}: {tr['summary']}")
                    print(
                        f"  [META] corpus={out['corpus_tokens']:,}t max_pt={out['max_prompt_tokens']}t "
                        f"({out['compression_ratio_x']}x) inj_blk={out['injections_blocked']} "
                        f"tok={out['completion_tokens']} lat={out['latency_s']:.2f}s\n"
                    )

            else:  # memory
                try:
                    _, seeker = _ensure_memory(state, embed_path, llama_bin, args.threads, mem_dir)
                except Exception as exc:
                    print(f"\nERROR: {exc}\n")
                    return
                out = seeker.solve(q)
                print(f"\nOpenCortex [memory]> {out['answer']}\n")
                if state["trace"]:
                    for h in out.get("seek_history", []):
                        print(f"  [SEEK #{h['step']}] {h['query']!r} -> found={h['found_n']} rej={h['rejected_n']} inj_blk={h['injections_blocked']}")
                    print(f"  [META] act={out['action']} tok={out['completion_tokens']} lat={out['latency_s']:.2f}s\n")

        if args.ask:
            _answer_query(args.ask)
            return

        while True:
            try:
                line = input(f"You [{state['mode']}]> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not line:
                continue
            if line.startswith("/"):
                parts = line.split(None, 1)
                cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
                if cmd in ("/exit", "/quit", "/q"):
                    print("Bye!")
                    break
                if cmd == "/help":
                    print(HELP_TEXT + "\n")
                elif cmd == "/mode":
                    if arg in ("auto", "chat", "tools", "docs", "memory"):
                        state["mode"] = arg
                        print(f"Switched mode -> {arg}\n")
                    else:
                        print("Usage: /mode auto|chat|tools|docs|memory\n")
                elif cmd == "/tools":
                    tools = state["tool_registry"].list_tools()
                    print("\n".join(f"  - {t['id']}: params={t['params']} uses={t['uses']} avg_ms={t['avg_ms']}" for t in tools) or "(no compiled tools yet)")
                    print()
                elif cmd == "/api":
                    if "|" not in arg:
                        print("Usage: /api <doc_file> | <request>\n")
                    else:
                        fp_s, req = [x.strip() for x in arg.split("|", 1)]
                        fp = Path(fp_s).expanduser()
                        if not fp.exists():
                            print(f"Doc file not found: {fp}\n")
                        else:
                            cortex = UnifiedOpenCortex(srv, memory=state["memory"], skill_lib=state["skill_lib"], tool_registry=state["tool_registry"], store=state["store"], self_card=_load_self_card(), ctx_window=args.ctx, max_tokens=state["max_tokens"])
                            out = cortex.handle(req, api_doc=fp.read_text(encoding="utf-8", errors="ignore"))
                            print(f"OpenCortex [auto -> {out['route']}]> {out['answer']}\n  [META] prov={out['provenance']} lat={out['latency_s']:.2f}s\n")
                elif cmd == "/mission":
                    if not arg:
                        print("Usage: /mission <goal>  OR  /mission <Nm> | <goal>\n")
                    else:
                        budget_s = 3600.0
                        goal_txt = arg
                        if "|" in arg:
                            lhs, rhs = [x.strip() for x in arg.split("|", 1)]
                            import re as _re
                            mm = _re.fullmatch(r"(\d+(?:\.\d+)?)\s*m(?:in)?", lhs, _re.I)
                            if mm and rhs:
                                budget_s = max(30.0, float(mm.group(1)) * 60.0)
                                goal_txt = rhs
                        m_dir = mem_dir / "missions"
                        m_dir.mkdir(parents=True, exist_ok=True)
                        ckpt = m_dir / f"mission_{int(time.time())}.json"
                        cortex = UnifiedOpenCortex(srv, memory=state["memory"], skill_lib=state["skill_lib"], tool_registry=state["tool_registry"], store=state["store"], self_card=_load_self_card(), ctx_window=args.ctx, max_tokens=state["max_tokens"], enable_thinking=state["think"])
                        runner = Mark7HorizonRunner(cortex, ckpt, on_event=lambda m: print(f"  {m}", flush=True))
                        res = runner.run(goal_txt, wall_budget_s=budget_s, persist_to_memory=(state["memory"] is not None))
                        print(f"\n{res['report']}\n")
                elif cmd == "/mission-resume":
                    ckpt = Path(arg).expanduser()
                    if not ckpt.exists():
                        print(f"Checkpoint not found: {ckpt}\n")
                    else:
                        cortex = UnifiedOpenCortex(srv, memory=state["memory"], skill_lib=state["skill_lib"], tool_registry=state["tool_registry"], store=state["store"], self_card=_load_self_card(), ctx_window=args.ctx, max_tokens=state["max_tokens"], enable_thinking=state["think"])
                        runner = Mark7HorizonRunner(cortex, ckpt, on_event=lambda m: print(f"  {m}", flush=True))
                        res = runner.run(resume=True, persist_to_memory=(state["memory"] is not None))
                        print(f"\n{res['report']}\n")
                elif cmd == "/mission-status":
                    ckpt = Path(arg).expanduser()
                    if not ckpt.exists():
                        print(f"Checkpoint not found: {ckpt}\n")
                    else:
                        st = MissionState.load(ckpt)
                        print(f"Mission {st.mission_id} [{st.status}] elapsed={st.elapsed_s:.1f}s/{st.wall_budget_s:.0f}s attempts={st.total_attempts}/{st.max_total_attempts} tok={st.total_tokens}")
                        for sg in st.subgoals:
                            print(f"  - [{sg.status}] {sg.id}: {sg.title} (att={sg.attempts}, err={sg.last_error[:60]})")
                        print()
                elif cmd == "/load":
                    if not arg:
                        print("Usage: /load <file_or_folder>\n")
                    else:
                        rep = _ingest_path(state["store"], Path(arg).expanduser())
                        print(f"Archive updated: {rep}\n")
                        if rep.get("ok"):
                            state["mode"] = "docs"
                elif cmd == "/db":
                    p = Path(arg).expanduser()
                    if not p.exists():
                        print(f"DB not found: {p}\n")
                    else:
                        state["store"].close()
                        state["store"] = PagedContextStore(p, page_tokens=220, overlap_chars=120, digest_group_pages=40)
                        print(f"Opened DB: {state['store'].stats()}\n")
                        state["mode"] = "docs"
                elif cmd == "/docs":
                    print(f"Archive stats: {state['store'].stats()}\n")
                elif cmd == "/grep":
                    gr = state["store"].grep(arg, max_matches=12)
                    print(f"GREP '{arg}': {gr['total_matches']} matches across {gr['matched_pages']} pages ({gr['corpus_tokens']:,} tokens)")
                    for s in gr["samples"][:8]:
                        print(f"  [P{s['page_id']} | {s['doc_id']}] {s['snippet']}")
                    print()
                elif cmd == "/scan":
                    pat, flt, agg = _parse_map_scan_args(arg)
                    mr = state["store"].map_scan(pat, filter_contains=flt, agg=agg)
                    print(f"MAP_SCAN: count={mr['count']}" + (f" sum={mr['sum']}" if "sum" in mr else "") + f" samples={len(mr['samples'])}")
                    for s in mr["samples"][:6]:
                        print(f"  [P{s['page_id']}] {s['line']}")
                    print()
                elif cmd == "/think":
                    state["think"] = arg.lower() in ("on", "true", "1")
                    print(f"Thinking mode -> {'ON' if state['think'] else 'OFF'}\n")
                elif cmd == "/tokens":
                    if arg.isdigit():
                        state["max_tokens"] = max(32, min(4096, int(arg)))
                    print(f"max_tokens -> {state['max_tokens']}\n")
                elif cmd == "/trace":
                    state["trace"] = arg.lower() in ("on", "true", "1")
                    print(f"Trace -> {'ON' if state['trace'] else 'OFF'}\n")
                elif cmd == "/clear":
                    state["history"].clear()
                    print("Chat history cleared.\n")
                elif cmd == "/self":
                    sp = ROOT / "OPENCORTEX_SELF.md"
                    print((sp.read_text(encoding="utf-8") if sp.exists() else "OPENCORTEX_SELF.md not found.") + "\n")
                elif cmd == "/mem":
                    py_mb = read_proc_memory_mb()["rss_mb"]
                    r_mb = srv.memory_mb()["rss_mb"]
                    e_mb = state["embed_srv"].memory_mb()["rss_mb"] if state["embed_srv"] and state["embed_srv"].is_running else 0.0
                    print(f"RAM RSS: python={py_mb:.1f}MB reasoner={r_mb:.1f}MB embed={e_mb:.1f}MB total={(py_mb+r_mb+e_mb)/1024:.2f}GB\n")
                elif cmd in ("/teach", "/note", "/facts", "/sleep"):
                    try:
                        mem, seeker = _ensure_memory(state, embed_path, llama_bin, args.threads, mem_dir)
                    except Exception as exc:
                        print(f"ERROR: {exc}\n")
                        continue
                    if cmd == "/teach":
                        parsed = parse_teach_payload(arg)
                        if not parsed:
                            print("Usage: /teach Subject | predicate | object\n")
                        else:
                            res = seeker.learn_fact(*parsed, source="user_chat")
                            print(f"Saved: {parsed} -> {res}\n")
                    elif cmd == "/note":
                        res = mem.add_episode(arg, source="user_chat")
                        print(f"Note saved: {res}\n")
                    elif cmd == "/facts":
                        facts = mem.get_all_facts(active_only=True)
                        print("\n".join(f"  #{f['id']} {f['subject']} | {f['predicate']} | {f['object']}" for f in facts) or "(none)")
                        print()
                    elif cmd == "/sleep":
                        from src.sleep_cycle import run_sleep_cycle
                        print(f"Sleep cycle: {run_sleep_cycle(mem)}\n")
                else:
                    print(f"Unknown command {cmd!r}. Type /help.\n")
                continue

            _answer_query(line)
    finally:
        state["store"].close()
        if state.get("memory") is not None:
            state["memory"].close()
        srv.stop()
        if state.get("embed_srv") is not None:
            state["embed_srv"].stop()


if __name__ == "__main__":
    main()
