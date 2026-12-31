"""Interactive terminal chat CLI for OpenCortex Mark-I.1 (CPU or GPU).

Features:
- Dataset-first auto-discovery: checks --model / --dataset-dir / /kaggle/input/** / ./models
- Persistent Tri-Memory (SQLite semantic facts + FAISS episodic logs + Markdown playbooks)
- Live epistemic trace showing [SEEK], [REJECT], [BLOCKED_INJ], [CALC], [ASK_USER]
- Zero-retraining live teaching: /teach Subject | predicate | object
- Slash commands:
    /teach Subject | predicate | object   Save a verified semantic triple
    /note <text>                          Save a timestamped episodic memory
    /facts                                List active semantic facts
    /episodes                             List episodic notes
    /sleep                                Run offline sleep cycle (distill/prune/conflicts/snapshot)
    /rollback <snapshot_id>               Roll back memory to a snapshot
    /mem                                  Show real process RSS + disk footprint
    /trace on|off                         Toggle step-by-step epistemic trace
    /cache on|off                         Toggle llama.cpp KV-prefix prompt caching
    /reset                                Clear semantic & episodic memory (keeps playbooks)
    /help                                 Show commands
    /exit                                 Quit cleanly and stop llama-server
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import LLAMA_SERVER_BIN, MEMORY_DIR, MODEL_PATHS, PLAYBOOKS_DIR, PORTS, SNAPSHOTS_DIR
from src.epistemic_loop import Mark1ActiveSeeker
from src.llm_runtime import LlamaServer
from src.memory import TriMemory
from src.metrics import read_proc_memory_mb
from src.sleep_cycle import run_sleep_cycle

HELP_TEXT = """
Commands:
  /teach Subject | predicate | object   Save a verified semantic fact (zero retraining)
  /note <text>                          Save an episodic log entry
  /facts                                List active semantic facts
  /episodes                             List stored episodic logs
  /sleep                                Run sleep cycle (distill, prune, conflicts, snapshot)
  /rollback <snap_id>                   Restore memory from a sleep-cycle snapshot
  /mem                                  Show real RSS/HWM RAM + disk usage
  /trace on|off                         Toggle live SEEK/REJECT/CALC reasoning trace
  /cache on|off                         Toggle KV-prefix prompt caching (default: on)
  /reset                                Wipe semantic + episodic memory (playbooks kept)
  /help                                 Show this help
  /exit                                 Exit cleanly
""".strip()


def discover_file(patterns: list[str], search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = sorted(root.rglob(pat))
            for m in matches:
                if m.is_file():
                    return m
    return None


def discover_assets(
    model_override: str = "",
    embed_override: str = "",
    llama_override: str = "",
    dataset_dir: str = "",
    prefer_quant: str = "Q4_K_M",
) -> dict[str, Path | None]:
    """Find models & llama-server under explicit overrides, dataset_dir, /kaggle/input, or local repo."""
    roots: list[Path] = []
    if dataset_dir:
        roots.append(Path(dataset_dir))
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        roots.append(kaggle_in)
    roots.append(ROOT / "models")
    roots.append(ROOT / "bin")

    if prefer_quant.upper() == "Q6_K":
        reasoner_pats = ["*Nanbeige*Q6_K*.gguf", "*nanbeige*q6_k*.gguf", "*Nanbeige*Q4_K_M*.gguf", "*nanbeige*.gguf"]
    else:
        reasoner_pats = ["*Nanbeige*Q4_K_M*.gguf", "*nanbeige*q4_k_m*.gguf", "*Nanbeige*Q6_K*.gguf", "*nanbeige*.gguf"]

    reasoner = Path(model_override) if model_override else discover_file(reasoner_pats, roots)
    if reasoner is None and MODEL_PATHS["reasoner"].exists():
        reasoner = MODEL_PATHS["reasoner"]

    embedder = Path(embed_override) if embed_override else discover_file(
        ["*all-MiniLM*Q8_0*.gguf", "*MiniLM*.gguf", "*minilm*.gguf"], roots
    )
    if embedder is None and MODEL_PATHS["embedder"].exists():
        embedder = MODEL_PATHS["embedder"]

    llama_bin = Path(llama_override) if llama_override else None
    if llama_bin is None:
        if LLAMA_SERVER_BIN.exists():
            llama_bin = LLAMA_SERVER_BIN
        else:
            llama_bin = discover_file(["llama-server.exe", "llama-server"], roots)

    return {"reasoner": reasoner, "embedder": embedder, "llama_bin": llama_bin}


def parse_teach_payload(raw: str) -> tuple[str, str, str] | None:
    """Parse 'Subject | predicate | object' cleanly."""
    parts = [p.strip() for p in (raw or "").split("|")]
    if len(parts) == 3 and all(parts):
        return parts[0], parts[1], parts[2]
    # Also allow "Subject predicate is object" natural shorthand
    m = re.match(r"^(.+?)\s+([a-zA-Z0-9_]+)\s+(?:is|=)\s+(.+)$", (raw or "").strip())
    if m:
        return m.group(1).strip(), m.group(2).strip(), m.group(3).strip().rstrip(".")
    return None


def print_trace(out: dict[str, Any]) -> None:
    for h in out.get("seek_history", []):
        print(f"  [SEEK #{h['step']}] target={h['target_entity']!r} query={h['query']!r} -> found={h['found_n']} rejected={h['rejected_n']} inj_blocked={h['injections_blocked']}")
        if h.get("thought"):
            print(f"           thought: {h['thought']}")
        for rj in h.get("rejected", []):
            print(f"           [REJECT] {rj['item']} ({rj['reason']})")
    for ev in out.get("verified_evidence", []):
        if ev.startswith("[PYTHON_CALC"):
            print(f"  [CALC]   {ev}")
    print(f"  [META]   action={out['action']} seeks={out['seeks_count']} tokens={out['completion_tokens']} latency={out['latency_s']:.2f}s")


def handle_command(
    line: str,
    memory: TriMemory,
    seeker: Mark1ActiveSeeker,
    embed_srv: LlamaServer | None,
    reasoner_srv: LlamaServer | None,
    state: dict[str, Any],
) -> tuple[bool, str]:
    """Process a slash command. Returns (should_exit, message)."""
    parts = line.strip().split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        return True, "Bye!"
    if cmd == "/help":
        return False, HELP_TEXT
    if cmd == "/teach":
        parsed = parse_teach_payload(arg)
        if not parsed:
            return False, "Usage: /teach Subject | predicate | object"
        subj, pred, obj = parsed
        res = seeker.learn_fact(subj, pred, obj, source="user_chat")
        if res.get("written"):
            c_note = " [CONFLICT FLAGGED]" if res.get("conflict") else ""
            return False, f"Saved: {subj} | {pred} | {obj}{c_note}"
        return False, f"Not saved ({res.get('reason')})."
    if cmd == "/note":
        if not arg:
            return False, "Usage: /note <text>"
        res = memory.add_episode(arg, source="user_chat")
        tag = " [QUARANTINED: injection detected]" if res.get("quarantined_injection") else ""
        return False, (f"Saved episode #{res.get('id')}{tag}." if res.get("written") else f"Not saved ({res.get('reason')}).")
    if cmd == "/facts":
        facts = memory.get_all_facts(active_only=True)
        if not facts:
            return False, "(No semantic facts stored yet.)"
        lines = [f"  #{f['id']} {f['subject']} | {f['predicate']} | {f['object']}{' [CONFLICT]' if f.get('conflict_flag') else ''}" for f in facts]
        return False, "Active semantic facts:\n" + "\n".join(lines)
    if cmd == "/episodes":
        eps = memory.get_all_episodes()
        if not eps:
            return False, "(No episodic logs stored yet.)"
        lines = [f"  #{e['id']} [{e.get('timestamp','')}] {'[QUAR] ' if e.get('quarantined_injection') else ''}{e['text'][:100]}" for e in eps[-20:]]
        return False, f"Episodic logs (showing last {len(lines)}/{len(eps)}):\n" + "\n".join(lines)
    if cmd == "/sleep":
        rep = run_sleep_cycle(memory)
        return False, (
            f"Sleep cycle done (snapshot={rep['snapshot_id']}): "
            f"distilled={rep['distilled_facts']} blocked_inj={rep['blocked_injections']} "
            f"pruned_noise={rep['pruned_noise']} pruned_dupes={rep['pruned_dupes']} "
            f"active_conflicts={len(rep['total_active_conflicts'])}"
        )
    if cmd == "/rollback":
        if not arg:
            return False, "Usage: /rollback <snapshot_id>"
        ok = memory.rollback(arg)
        return False, (f"Rolled back to {arg}." if ok else f"Snapshot {arg!r} not found.")
    if cmd == "/mem":
        py_rss = read_proc_memory_mb()["rss_mb"]
        e_rss = embed_srv.memory_mb()["rss_mb"] if embed_srv and embed_srv.is_running else 0.0
        r_rss = reasoner_srv.memory_mb()["rss_mb"] if reasoner_srv and reasoner_srv.is_running else 0.0
        tot = py_rss + e_rss + r_rss
        disk = memory.disk_overhead_mb()["total_disk_mb"]
        return False, f"RSS: python={py_rss:.1f}MB embed={e_rss:.1f}MB reasoner={r_rss:.1f}MB total={tot/1024:.2f}GB | memory_disk={disk:.3f}MB"
    if cmd == "/trace":
        if arg.lower() in ("on", "true", "1"):
            state["trace"] = True
        elif arg.lower() in ("off", "false", "0"):
            state["trace"] = False
        return False, f"Trace is now {'ON' if state['trace'] else 'OFF'}."
    if cmd == "/cache":
        if arg.lower() in ("on", "true", "1"):
            seeker.cache_prompt = True
        elif arg.lower() in ("off", "false", "0"):
            seeker.cache_prompt = False
        return False, f"Prompt caching is now {'ON' if seeker.cache_prompt else 'OFF'}."
    if cmd == "/reset":
        memory.reset()
        return False, "Semantic + episodic memory cleared (Markdown playbooks preserved)."
    return False, f"Unknown command {cmd!r}. Type /help."


def run_chat(
    memory_dir: Path,
    model_path: Path,
    embed_path: Path,
    llama_bin: Path,
    n_gpu_layers: int = 99,
    ctx_size: int = 4096,
    threads: int = 4,
    kv_cache_type: str = "q8_0",
    trace: bool = True,
    cache_prompt: bool = True,
    max_steps: int = 5,
    max_step_tokens: int = 220,
    seed: int = 42,
    preload_facts: list[tuple[str, str, str]] | None = None,
) -> None:
    memory_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = memory_dir / "snapshots"
    pb_dir = PLAYBOOKS_DIR if PLAYBOOKS_DIR.exists() else (memory_dir / "playbooks")
    pb_dir.mkdir(parents=True, exist_ok=True)

    # Keep embedder on CPU (only ~54 MB) so GPU VRAM goes 100% to the reasoner!
    embed_srv = LlamaServer(
        name="chat_embedder",
        model_path=embed_path,
        port=PORTS["embedder"],
        ctx_size=512,
        threads=threads,
        embedding=True,
        n_gpu_layers=0,
        binary_path=llama_bin,
    )
    reasoner_srv = LlamaServer(
        name="chat_reasoner",
        model_path=model_path,
        port=PORTS["reasoner"],
        ctx_size=ctx_size,
        threads=threads,
        kv_cache_type=kv_cache_type,
        n_gpu_layers=n_gpu_layers,
        binary_path=llama_bin,
        extra_args=["-b", "512", "-ub", "256"],
    )

    print(f"Starting OpenCortex Mark-I.1 Chat...", flush=True)
    print(f"  Reasoner: {model_path.name} (ngl={n_gpu_layers}, ctx={ctx_size}, kv={kv_cache_type}, cache_prompt={cache_prompt})", flush=True)
    print(f"  Embedder: {embed_path.name} (CPU, 54 MB est.)", flush=True)
    print(f"  Memory:   {memory_dir}", flush=True)
    embed_srv.start()
    reasoner_srv.start()
    print(f"Ready! (embed load={embed_srv.load_time_s:.2f}s, reasoner load={reasoner_srv.load_time_s:.2f}s)\nType /help for commands or /exit to quit.\n", flush=True)

    memory = TriMemory(
        semantic_db_path=memory_dir / "semantic.db",
        episodic_index_path=memory_dir / "episodic.faiss",
        episodic_meta_path=memory_dir / "episodic_meta.jsonl",
        playbooks_dir=pb_dir,
        snapshots_dir=snap_dir,
        embedder=embed_srv,
    )
    if preload_facts:
        for s, p, o in preload_facts:
            memory.add_fact(s, p, o, source="preload")

    seeker = Mark1ActiveSeeker(
        server=reasoner_srv,
        memory=memory,
        max_steps=max_steps,
        max_step_tokens=max_step_tokens,
        use_entity_gate=True,
        use_injection_gate=True,
        cache_prompt=cache_prompt,
        seed=seed,
    )
    state = {"trace": trace}

    try:
        while True:
            try:
                user_in = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_in:
                continue
            if user_in.startswith("/"):
                should_exit, msg = handle_command(user_in, memory, seeker, embed_srv, reasoner_srv, state)
                print(f"Sys> {msg}\n")
                if should_exit:
                    break
                continue
            # Also accept bare "Remember: ..." or "Teach: ..." directly in chat
            m_teach = re.match(r"^(?:teach|remember)\s*:\s*(.+)$", user_in, re.I)
            if m_teach:
                parsed = parse_teach_payload(m_teach.group(1))
                if parsed:
                    res = seeker.learn_fact(*parsed, source="user_chat")
                    print(f"Sys> Saved: {parsed[0]} | {parsed[1]} | {parsed[2]}\n" if res.get("written") else f"Sys> Not saved ({res.get('reason')}).\n")
                else:
                    res = memory.add_episode(m_teach.group(1).strip(), source="user_chat")
                    print(f"Sys> Saved episodic note #{res.get('id')}.\n" if res.get("written") else f"Sys> Not saved ({res.get('reason')}).\n")
                continue

            out = seeker.solve(user_in)
            if state["trace"]:
                print_trace(out)
            label = "OpenCortex [ASK_USER]>" if out["action"] == "ASK_USER" else "OpenCortex>"
            print(f"{label} {out['answer']}\n", flush=True)
    finally:
        reasoner_srv.stop()
        embed_srv.stop()
        memory.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive OpenCortex Mark-I.1 Chat (CPU/GPU)")
    ap.add_argument("--dataset-dir", default="", help="Optional Kaggle dataset folder to search first")
    ap.add_argument("--model", default="", help="Path to Nanbeige GGUF file")
    ap.add_argument("--embed", default="", help="Path to MiniLM embedding GGUF file")
    ap.add_argument("--llama-bin", default="", help="Path to llama-server binary")
    ap.add_argument("--quant", default="Q4_K_M", choices=["Q4_K_M", "Q6_K"])
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers (-ngl 99 for GPU, 0 for CPU)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--memory-dir", default=str(MEMORY_DIR / "chat_store"))
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--max-step-tokens", type=int, default=220)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    found = discover_assets(
        model_override=args.model,
        embed_override=args.embed,
        llama_override=args.llama_bin,
        dataset_dir=args.dataset_dir,
        prefer_quant=args.quant,
    )
    missing = [k for k, v in found.items() if v is None]
    if missing:
        print(f"ERROR: Could not find required assets: {missing}")
        print(f"Looked in: --dataset-dir={args.dataset_dir!r}, /kaggle/input, {ROOT / 'models'}, {ROOT / 'bin'}")
        sys.exit(1)

    run_chat(
        memory_dir=Path(args.memory_dir),
        model_path=found["reasoner"],
        embed_path=found["embedder"],
        llama_bin=found["llama_bin"],
        n_gpu_layers=args.ngl,
        ctx_size=args.ctx,
        threads=min(args.threads, 8),
        kv_cache_type=args.kv,
        trace=not args.no_trace,
        cache_prompt=not args.no_cache,
        max_steps=args.max_steps,
        max_step_tokens=args.max_step_tokens,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
