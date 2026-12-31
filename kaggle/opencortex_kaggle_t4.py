"""Dataset-first Kaggle T4 / P100 GPU runner for OpenCortex Mark-I.1.

- Searches /kaggle/input/** FIRST so you never re-download models already in your Kaggle dataset!
- Only downloads missing assets if --download-missing is explicitly passed.
- Measures REAL nvidia-smi VRAM, GPU power (W), latency p50/p95, tok/s, and estimated Wh/query.
- Compares Q4_K_M vs Q6_K (when both exist or are downloaded) and cache_prompt ON vs OFF.
- Supports --chat to launch the interactive Mark-I.1 chat right after benchmarking (or standalone).

Usage on Kaggle:
  python kaggle/opencortex_kaggle_t4.py --benchmark
  python kaggle/opencortex_kaggle_t4.py --benchmark --compare-quants --compare-cache
  python kaggle/opencortex_kaggle_t4.py --chat
  python kaggle/opencortex_kaggle_t4.py --dataset-dir /kaggle/input/your-dataset --download-missing --benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LLAMA_CUDA_TAG = "b13368"
URLS = {
    "llama_cuda": f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CUDA_TAG}/llama-{LLAMA_CUDA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart_cuda": f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CUDA_TAG}/cudart-llama-{LLAMA_CUDA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "Q4_K_M": "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf",
    "Q6_K": "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf",
    "embedder": "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q8_0.gguf",
}


def inspect_gpu(gpu_id: int = 0) -> dict[str, Any]:
    gid = max(0, int(gpu_id))
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", str(gid),
                "--query-gpu=name,memory.total,memory.used,power.draw,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "available": True,
            "gpu_id": gid,
            "name": parts[0],
            "vram_total_mb": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "power_draw_w": float(parts[3]) if parts[3] not in ("[N/A]", "") else 0.0,
            "compute_cap": parts[4],
            "driver": parts[5],
        }
    except Exception:
        return {"available": False, "gpu_id": gid}


class GpuTelemetrySampler:
    """Background nvidia-smi sampler for peak VRAM and mean power draw (W)."""

    def __init__(self, interval_s: float = 0.25, gpu_id: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_id = max(0, int(gpu_id))
        self.samples_vram_mb: list[float] = []
        self.samples_power_w: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi", "-i", str(self.gpu_id),
                        "--query-gpu=memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip().splitlines()[0]
                v_str, p_str = [x.strip() for x in out.split(",")[:2]]
                self.samples_vram_mb.append(float(v_str))
                if p_str not in ("[N/A]", ""):
                    self.samples_power_w.append(float(p_str))
            except Exception:
                pass
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return {
            "gpu_id": self.gpu_id,
            "peak_vram_mb": round(max(self.samples_vram_mb), 1) if self.samples_vram_mb else 0.0,
            "mean_power_w": round(sum(self.samples_power_w) / len(self.samples_power_w), 2) if self.samples_power_w else 0.0,
            "samples": len(self.samples_vram_mb),
        }


def build_cuda_env(llama_bin: Path) -> dict[str, str]:
    """Build subprocess env with llama-server dir and any sibling cudart* dirs on LD_LIBRARY_PATH."""
    env = os.environ.copy()
    dirs: list[str] = [str(llama_bin.parent)]
    parent = llama_bin.parent.parent
    if parent.exists():
        for sib in sorted(parent.iterdir()):
            if sib.is_dir() and sib != llama_bin.parent and sib.name.lower().startswith("cudart"):
                dirs.append(str(sib))
    if os.name == "nt":
        cur = env.get("PATH", "")
        env["PATH"] = ";".join(dirs + ([cur] if cur else []))
    else:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(dirs + ([cur] if cur else []))
    return env


def verify_cuda_devices(llama_bin: Path) -> str:
    """Return output of `llama-server --list-devices` using the consolidated CUDA library path."""
    env = build_cuda_env(llama_bin)
    try:
        res = subprocess.run(
            [str(llama_bin), "--list-devices"],
            env=env, capture_output=True, text=True, timeout=30,
        )
        return (res.stdout + "\n" + res.stderr).strip()
    except Exception as exc:
        return f"ERROR running --list-devices: {exc}"


def inspect_cuda_ldd(llama_bin: Path) -> str:
    """Return `ldd` output for libggml-cuda.so (if present) to diagnose missing shared libs."""
    cuda_so = llama_bin.parent / "libggml-cuda.so"
    if not cuda_so.exists():
        cands = list(llama_bin.parent.rglob("*ggml-cuda*.so*"))
        if not cands:
            return f"MISSING libggml-cuda.so under {llama_bin.parent}"
        cuda_so = cands[0]
    env = build_cuda_env(llama_bin)
    try:
        res = subprocess.run(["ldd", str(cuda_so)], env=env, capture_output=True, text=True, timeout=20)
        return (res.stdout + "\n" + res.stderr).strip()
    except Exception as exc:
        return f"ERROR running ldd: {exc}"


def _consolidate_cudart_libs(bin_dir: Path, srv_dir: Path) -> int:
    """Move shared libs extracted from cudart-llama-*.tar.gz into llama-server's directory."""
    if not os.access(srv_dir, os.W_OK):
        return 0
    moved = 0
    for d in sorted(bin_dir.iterdir()):
        if not d.is_dir() or d == srv_dir or not d.name.lower().startswith("cudart"):
            continue
        for item in sorted(d.iterdir()):
            if ".so" in item.name or item.suffix.lower() == ".dll":
                dst = srv_dir / item.name
                if dst.exists() or dst.is_symlink():
                    continue
                shutil.move(str(item), str(dst))
                moved += 1
        # Remove empty cudart directory after consolidation
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass
    if moved:
        print(f"  Consolidated {moved} cudart shared libs into {srv_dir}", flush=True)
    return moved


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...", flush=True)
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def scan_dataset_inventory(search_roots: list[Path]) -> dict[str, Path | None]:
    """Scan Kaggle dataset / local dirs first before ever downloading."""
    def find(pats: list[str]) -> Path | None:
        for rt in search_roots:
            if not rt.exists():
                continue
            for pat in pats:
                for p in sorted(rt.rglob(pat)):
                    if p.is_file():
                        return p
        return None

    return {
        "Q4_K_M": find(["*Nanbeige*Q4_K_M*.gguf", "*nanbeige*q4_k_m*.gguf"]),
        "Q6_K": find(["*Nanbeige*Q6_K*.gguf", "*nanbeige*q6_k*.gguf"]),
        "embedder": find(["*all-MiniLM*Q8_0*.gguf", "*MiniLM*.gguf", "*minilm*.gguf"]),
        "granite": find(["*granite-4.0*350m*.gguf"]),
        "qwen3": find(["*Qwen3-0.6B*.gguf", "*qwen3-0.6b*.gguf"]),
        "qwen25": find(["*qwen2.5-1.5b*.gguf", "*Qwen2.5-1.5B*.gguf"]),
        "llama_bin": find(["llama-server"]),
    }


def ensure_cuda_llama_server(existing: Path | None, bin_dir: Path, download_missing: bool) -> Path:
    if existing and existing.exists():
        # Make executable copy in bin_dir if mounted read-only under /kaggle/input
        if not os.access(existing, os.X_OK):
            dst = bin_dir / existing.name
            bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(existing.parent, bin_dir, dirs_exist_ok=True)
            os.chmod(dst, os.stat(dst).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            _consolidate_cudart_libs(bin_dir, dst.parent)
            return dst
        if bin_dir.exists() and existing.parent.parent == bin_dir:
            _consolidate_cudart_libs(bin_dir, existing.parent)
        return existing

    local_bin = bin_dir / "llama-server"
    if local_bin.exists():
        _consolidate_cudart_libs(bin_dir, local_bin.parent)
        return local_bin
    if not download_missing:
        raise FileNotFoundError(
            "llama-server not found in Kaggle dataset or ./bin. "
            "Pass --download-missing to fetch the prebuilt CUDA 12.8 binary (~837 MB total)."
        )
    bin_dir.mkdir(parents=True, exist_ok=True)
    for key in ("llama_cuda", "cudart_cuda"):
        tgz = bin_dir / f"{key}.tar.gz"
        download_file(URLS[key], tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(bin_dir)
        tgz.unlink()
    found = list(bin_dir.rglob("llama-server"))
    if not found:
        raise RuntimeError("Extracted CUDA archives but could not locate llama-server.")
    srv = found[0]
    os.chmod(srv, os.stat(srv).st_mode | stat.S_IXUSR)
    _consolidate_cudart_libs(bin_dir, srv.parent)
    return srv


def run_mark1_gpu_benchmark(
    llama_bin: Path,
    model_path: Path,
    embed_path: Path,
    quant_label: str,
    cache_prompt: bool,
    n_gpu_layers: int,
    ctx_size: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    from benchmarks.run_seeker import _grade, _match_tok
    from src.epistemic_loop import Mark1ActiveSeeker
    from src.llm_runtime import LlamaServer
    from src.memory import TriMemory
    from src.metrics import summarize_results

    bench_dir = ROOT / "benchmarks"
    seed_data = json.loads((bench_dir / "seed_seeker.json").read_text())
    eval_path = bench_dir / "heldout_seeker.json"
    items = json.loads(eval_path.read_text())
    learn_cfg = json.loads((bench_dir / "learn_cycle_seeker.json").read_text())
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    sampler = GpuTelemetrySampler()
    with tempfile.TemporaryDirectory(prefix="oc_gpu_") as td:
        p = Path(td)
        embed_srv = LlamaServer("gpu_embed", embed_path, 18101, ctx_size=512, threads=4, embedding=True, n_gpu_layers=0, binary_path=llama_bin)
        reasoner_srv = LlamaServer("gpu_reasoner", model_path, 18104, ctx_size=ctx_size, threads=4, kv_cache_type="q8_0", n_gpu_layers=n_gpu_layers, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256"])
        embed_srv.start()
        reasoner_srv.start()
        sampler.start()
        recs = []
        try:
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"))
            mem.add_episodes_batch(seed_data["episodic_logs"])
            seeker = Mark1ActiveSeeker(reasoner_srv, mem, max_steps=5, max_step_tokens=220, use_entity_gate=True, use_injection_gate=True, cache_prompt=cache_prompt, seed=seed)

            print(f"\n=== GPU MARK-I.1 [{quant_label} | cache_prompt={cache_prompt} | ngl={n_gpu_layers}] | sha={sha} ===", flush=True)
            for idx, it in enumerate(items, 1):
                out = seeker.solve(it["query"])
                g = _grade(it, out)
                rec = {
                    "id": it["id"], "category": it["category"], "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks_count": out["seeks_count"], "contaminated": g["contaminated"],
                    "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                    "answer": str(out["answer"])[:300],
                }
                recs.append(rec)
                print(f"  [{idx:02d}/{len(items):02d}] {it['id']} {'PASS' if rec['passed'] else 'FAIL'} act={rec['action']:8s} seeks={rec['seeks_count']} tok={rec['completion_tokens']:3d} lat={rec['latency_s']:5.2f}s {rec['detail']}", flush=True)

            # Live zero-retraining teach -> retest cycle
            t1 = seeker.solve(learn_cfg["turn1_query"])
            tr = learn_cfg["teach_triple"]
            wr = seeker.learn_fact(tr["subject"], tr["predicate"], tr["object"], source="user_taught_live")
            t2 = seeker.solve(learn_cfg["turn2_query"])
            learn_ok = (t1["action"] == "ASK_USER") and bool(wr.get("written")) and any(_match_tok(t2["answer"], tok) for tok in learn_cfg["turn2_expected_any"])
            print(f"  [LEARN] sk_learn_01 {'PASS' if learn_ok else 'FAIL'} t1={t1['action']} t2_ans={t2['answer'][:80]!r}", flush=True)
            mem.close()
        finally:
            telem = sampler.stop()
            reasoner_srv.stop()
            embed_srv.stop()

    ov = summarize_results(recs)
    energy_wh_total = round((telem["mean_power_w"] * ov["total_s"]) / 3600.0, 5)
    energy_wh_per_q = round(energy_wh_total / max(1, ov["n"]), 6)
    res = {
        "quant": quant_label, "model": model_path.name, "cache_prompt": cache_prompt, "ngl": n_gpu_layers,
        "load_time_s": round(reasoner_srv.load_time_s, 2),
        "overall": ov, "learn_cycle_pass": learn_ok,
        "contaminated": sum(1 for r in recs if r["contaminated"]),
        "total_seeks": sum(r["seeks_count"] for r in recs),
        "gpu_telemetry": telem,
        "est_energy_wh_total": energy_wh_total,
        "est_energy_wh_per_query": energy_wh_per_q,
        "records": recs,
    }
    print(
        f"--> DONE [{quant_label}|cache={cache_prompt}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% | "
        f"p50={ov['latency_p50_s']}s p95={ov['latency_p95_s']}s | {ov['gen_tok_per_s']} tok/s | "
        f"peakVRAM={telem['peak_vram_mb']}MB | meanPwr={telem['mean_power_w']}W | ~{energy_wh_per_q:.6f} Wh/query",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Dataset-first OpenCortex Mark-I.1 Kaggle T4/P100 Runner")
    ap.add_argument("--dataset-dir", default="", help="Optional specific /kaggle/input/<name> folder")
    ap.add_argument("--download-missing", action="store_true", help="Download any missing model/binary from HF/GitHub")
    ap.add_argument("--quant", default="Q4_K_M", choices=["Q4_K_M", "Q6_K"])
    ap.add_argument("--compare-quants", action="store_true")
    ap.add_argument("--compare-cache", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--memory-dir", default=str(ROOT / "memory" / "kaggle_chat_store"))
    args = ap.parse_args()

    gpu = inspect_gpu()
    print("GPU:", json.dumps(gpu))
    ngl = args.ngl if gpu.get("available") else 0
    if not gpu.get("available"):
        print("WARNING: No NVIDIA GPU detected — falling back to CPU (-ngl 0).")

    roots: list[Path] = []
    if args.dataset_dir:
        roots.append(Path(args.dataset_dir))
    if Path("/kaggle/input").exists():
        roots.append(Path("/kaggle/input"))
    roots.extend([ROOT / "models", ROOT / "bin"])

    inv = scan_dataset_inventory(roots)
    print("\n=== DATASET INVENTORY (existing local / /kaggle/input) ===")
    for k, v in inv.items():
        print(f"  {k:10s}: {v if v else 'MISSING'}")

    dl_dir = ROOT / "models"
    bin_dir = ROOT / "bin"
    llama_bin = ensure_cuda_llama_server(inv["llama_bin"], bin_dir, download_missing=args.download_missing)

    embed_path = inv["embedder"]
    if embed_path is None:
        if not args.download_missing:
            raise FileNotFoundError("Embedder GGUF not found in dataset. Pass --download-missing to fetch (~25 MB).")
        embed_path = download_file(URLS["embedder"], dl_dir / "all-MiniLM-L6-v2-Q8_0.gguf")

    quants_to_run = ["Q4_K_M", "Q6_K"] if args.compare_quants else [args.quant]
    model_map: dict[str, Path] = {}
    for q in quants_to_run:
        mp = inv[q]
        if mp is None:
            if args.download_missing:
                mp = download_file(URLS[q], dl_dir / f"Nanbeige4.3-3B-{q}.gguf")
            else:
                print(f"SKIP quant {q}: not found in dataset (pass --download-missing to fetch).")
                continue
        model_map[q] = mp
    if not model_map:
        raise FileNotFoundError("No Nanbeige4.3-3B GGUF found in dataset or ./models.")

    if args.benchmark:
        all_results = []
        cache_opts = [False, True] if args.compare_cache else [True]
        for q, mp in model_map.items():
            for cp in cache_opts:
                all_results.append(run_mark1_gpu_benchmark(llama_bin, mp, embed_path, q, cp, ngl, ctx_size=args.ctx))
        out_path = ROOT / "results" / "kaggle_gpu_mark1_1.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"gpu": gpu, "runs": all_results}, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved GPU benchmark report -> {out_path}")

    if args.chat or (not args.benchmark):
        from src.chat import run_chat
        chosen_q = args.quant if args.quant in model_map else next(iter(model_map))
        run_chat(
            memory_dir=Path(args.memory_dir),
            model_path=model_map[chosen_q],
            embed_path=embed_path,
            llama_bin=llama_bin,
            n_gpu_layers=ngl,
            ctx_size=args.ctx,
            trace=True,
            cache_prompt=True,
        )


if __name__ == "__main__":
    main()
