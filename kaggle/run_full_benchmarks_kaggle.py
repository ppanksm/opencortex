"""Full unmodified public LLM benchmark runner for OpenCortex on Kaggle T4/P100/A100 GPU.

Runs the EXACT unmodified official public test splits (zero cherry-picking):
- ARC-Challenge (allenai/ai2_arc, ARC-Challenge/test, n=1,172)
- MMLU          (cais/mmlu, all/test, n=14,042; supports 0-shot & 5-shot from dev split)
- GSM8K         (openai/gsm8k, main/test, n=1,319; paired Solo vs OpenCortex + CALC/PYTHON)
- HumanEval     (openai/human-eval, n=164; paired Solo vs OpenCortex + self-test/debug)

Key features:
- Dataset-first: reuses GGUF models, llama-server binary, and HumanEval.jsonl.gz from /kaggle/input/**.
- Fast exact MCQ scoring: --mcq-mode grammar1 uses 1-token GBNF-constrained argmax (zero truncation!).
- Dual-GPU sharding: --num-shards 2 --shard-id {0,1} + --gpu-id {0,1} halves wall time on Kaggle 2xT4.
- Crash/timeout safe: appends every item immediately to JSONL and respects --max-wall-minutes.
- Real GPU telemetry: nvidia-smi peak VRAM (MB), mean power (W), tok/s, and est. Wh/query.
- Honest reporting: logs dataset SHA-256, Wilson 95% CIs, paired McNemar flips, raw failure samples,
  and marks runs 'complete' vs 'partial' explicitly.

Usage on Kaggle:
  python3 kaggle/run_full_benchmarks_kaggle.py --download-missing
  python3 kaggle/run_full_benchmarks_kaggle.py --only mmlu --mmlu-fewshot 5 --download-missing
  python3 kaggle/run_full_benchmarks_kaggle.py --only gsm8k,humaneval --download-missing
  python3 kaggle/run_full_benchmarks_kaggle.py --dry-run --local-official
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_standard_eval import (
    LETTERS,
    _extract_choice,
    _extract_gsm8k_gold,
    _extract_gsm8k_pred,
    _extract_py_code,
    _run_humaneval_test,
    _solve_gsm8k_opencortex,
    _solve_humaneval_opencortex,
)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from opencortex_kaggle_t4 import (
    URLS,
    GpuTelemetrySampler,
    download_file,
    ensure_cuda_llama_server,
    inspect_cuda_ldd,
    inspect_gpu,
    scan_dataset_inventory,
    verify_cuda_devices,
)
from src.llm_runtime import LlamaServer
from src.metrics import summarize_results

HUMANEVAL_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
EXPECTED_COUNTS = {"arc_c": 1172, "mmlu": 14042, "gsm8k": 1319, "humaneval": 164}


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _default_out_dir() -> Path:
    kw = Path("/kaggle/working")
    if kw.exists() and os.access(kw, os.W_OK):
        return kw / "opencortex_results"
    return ROOT / "results" / "kaggle_full"


def _find_in_roots(roots: list[Path], patterns: list[str]) -> Path | None:
    for rt in roots:
        if not rt.exists():
            continue
        for pat in patterns:
            for p in sorted(rt.rglob(pat)):
                if p.is_file():
                    return p
    return None


def _ensure_datasets_pkg() -> Any:
    try:
        import datasets  # type: ignore

        return datasets
    except ImportError as exc:
        raise RuntimeError(
            "Python package 'datasets' is required to load full ARC-C/MMLU/GSM8K splits. "
            "Install it with: pip install -q datasets"
        ) from exc


def load_full_dataset(
    bench: str,
    cache_dir: Path,
    search_roots: list[Path],
    local_official: bool = False,
    mmlu_fewshot: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], str]:
    """Load unmodified official split (or local benchmarks/official subset when --local-official)."""
    off_dir = ROOT / "benchmarks" / "official"
    if local_official:
        fmap = {
            "arc_c": "arc_c_30.json",
            "mmlu": "mmlu_30.json",
            "gsm8k": "gsm8k_25.json",
            "humaneval": "humaneval_15.json",
        }
        fp = off_dir / fmap[bench]
        return json.loads(fp.read_text(encoding="utf-8")), {}, _sha256_file(fp)

    cache_dir.mkdir(parents=True, exist_ok=True)
    if bench == "humaneval":
        gz = _find_in_roots(search_roots + [off_dir, cache_dir], ["HumanEval.jsonl.gz"])
        if gz is None:
            gz = cache_dir / "HumanEval.jsonl.gz"
            print(f"Downloading HumanEval.jsonl.gz from {HUMANEVAL_URL} ...", flush=True)
            urllib.request.urlretrieve(HUMANEVAL_URL, gz)
        rows: list[dict[str, Any]] = []
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rows.append(json.loads(ln))
        return rows, {}, _sha256_file(gz)

    ds_mod = _ensure_datasets_pkg()
    fewshot_bank: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if bench == "arc_c":
        ds = ds_mod.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", cache_dir=str(cache_dir))
        items = [{"orig_idx": i, "row": dict(r)} for i, r in enumerate(ds)]
    elif bench == "mmlu":
        ds = ds_mod.load_dataset("cais/mmlu", "all", split="test", cache_dir=str(cache_dir))
        items = [{"orig_idx": i, "row": dict(r)} for i, r in enumerate(ds)]
        if mmlu_fewshot > 0:
            dev = ds_mod.load_dataset("cais/mmlu", "all", split="dev", cache_dir=str(cache_dir))
            for r in dev:
                rd = dict(r)
                subj = rd["subject"]
                if len(fewshot_bank[subj]) < mmlu_fewshot:
                    fewshot_bank[subj].append(rd)
    elif bench == "gsm8k":
        ds = ds_mod.load_dataset("openai/gsm8k", "main", split="test", cache_dir=str(cache_dir))
        items = [{"orig_idx": i, "row": dict(r)} for i, r in enumerate(ds)]
    else:
        raise ValueError(f"Unknown benchmark: {bench}")

    return items, dict(fewshot_bank), _sha256_obj([it.get("row", it) for it in items[:200]]) + f"_n{len(items)}"


def build_mcq_prompt(
    bench: str,
    row: dict[str, Any],
    fewshot_rows: list[dict[str, Any]] | None = None,
) -> tuple[str, str, list[str]]:
    """Return (prompt, gold_letter, valid_letters) matching standard MCQ format."""
    if bench == "arc_c":
        labels = [str(x).strip().upper() for x in row["choices"]["label"]]
        texts = row["choices"]["text"]
        n = min(len(texts), len(LETTERS))
        valid = LETTERS[:n]
        gold_raw = str(row["answerKey"]).strip().upper()
        gold = LETTERS[labels.index(gold_raw)] if gold_raw in labels and labels.index(gold_raw) < n else gold_raw
        opts = "\n".join(f"{LETTERS[j]}) {texts[j]}" for j in range(n))
        prompt = f"Answer with ONLY the single letter ({', '.join(valid)}).\n\nQuestion: {row['question']}\n{opts}\nAnswer:"
        return prompt, gold, valid

    # mmlu
    n = min(len(row["choices"]), len(LETTERS))
    valid = LETTERS[:n]
    gold = LETTERS[int(row["answer"])]
    subj_human = str(row.get("subject", "")).replace("_", " ")
    parts = [f"The following are multiple choice questions (with answers) about {subj_human}. Answer with ONLY the single letter ({', '.join(valid)})."]
    for ex in (fewshot_rows or []):
        ex_opts = "\n".join(f"{LETTERS[j]}) {ex['choices'][j]}" for j in range(min(len(ex["choices"]), len(LETTERS))))
        ex_ans = LETTERS[int(ex["answer"])]
        parts.append(f"Question: {ex['question']}\n{ex_opts}\nAnswer: {ex_ans}")
    opts = "\n".join(f"{LETTERS[j]}) {row['choices'][j]}" for j in range(n))
    parts.append(f"Question: {row['question']}\n{opts}\nAnswer:")
    return "\n\n".join(parts), gold, valid


def build_mcq_grammar(valid_letters: list[str]) -> str:
    alts = " | ".join(f'"{c}"' for c in valid_letters)
    return f"root ::= {alts}"


def chat_mcq_grammar1(
    srv: LlamaServer,
    prompt: str,
    valid_letters: list[str],
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """1-token GBNF-constrained argmax over valid choice letters (zero truncation)."""
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
        "grammar": build_mcq_grammar(valid_letters),
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": True,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = srv._session.post(f"{srv.base_url}/v1/chat/completions", json=payload, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        raise RuntimeError(f"grammar1 HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    content = (data["choices"][0].get("message", {}).get("content") or "").strip().upper()
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "content": content,
        "completion_tokens": int(usage.get("completion_tokens", 1)),
        "latency_s": dt,
        "prompt_per_second": float(timings.get("prompt_per_second", 0.0)),
        "predicted_per_second": float(timings.get("predicted_per_second", 0.0)),
    }


def _item_id(bench: str, raw_it: dict[str, Any]) -> str:
    if bench == "humaneval":
        return str(raw_it["task_id"])
    if bench == "arc_c":
        return str(raw_it["row"]["id"])
    return f"{bench}_{raw_it['orig_idx']}"


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            done[str(rec["id"])] = rec
    return done


def _mcnemar_flips(solo_rows: list[dict[str, Any]], oc_rows: list[dict[str, Any]]) -> dict[str, Any]:
    sm = {r["id"]: bool(r["passed"]) for r in solo_rows}
    om = {r["id"]: bool(r["passed"]) for r in oc_rows}
    shared = sorted(set(sm) & set(om))
    both_pass = sum(1 for k in shared if sm[k] and om[k])
    both_fail = sum(1 for k in shared if not sm[k] and not om[k])
    oc_win = [k for k in shared if (not sm[k]) and om[k]]
    solo_win = [k for k in shared if sm[k] and (not om[k])]
    return {
        "paired_n": len(shared),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "opencortex_only_pass": len(oc_win),
        "solo_only_pass": len(solo_win),
        "oc_flipped_ids": oc_win[:30],
        "solo_only_ids": solo_win[:30],
    }


def _mmlu_subject_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_subj: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        subj = str(r.get("subject", "unknown"))
        by_subj[subj].append(bool(r["passed"]))
    if not by_subj:
        return {}
    per_subj = {s: round(100.0 * sum(vs) / len(vs), 2) for s, vs in sorted(by_subj.items())}
    macro = round(sum(per_subj.values()) / len(per_subj), 2)
    return {"num_subjects": len(per_subj), "macro_avg_pct": macro, "per_subject_pct": per_subj}


def _write_summary_and_report(
    out_dir: Path,
    gpu: dict[str, Any],
    quant: str,
    model_name: str,
    args: argparse.Namespace,
    run_meta: dict[str, Any],
) -> None:
    summary: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu,
        "quant": quant,
        "model": model_name,
        "mcq_mode": args.mcq_mode,
        "mmlu_fewshot": args.mmlu_fewshot,
        "local_official_subset": bool(args.local_official),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "runs": run_meta,
    }
    # Compute paired flips when both solo and opencortex completed on the same bench
    paired: dict[str, Any] = {}
    for b in ("gsm8k", "humaneval"):
        sk = f"{b}_solo"
        ok = f"{b}_opencortex"
        if sk in run_meta and ok in run_meta:
            s_rows = list(_load_jsonl_map(Path(run_meta[sk]["ckpt_path"])).values())
            o_rows = list(_load_jsonl_map(Path(run_meta[ok]["ckpt_path"])).values())
            paired[b] = _mcnemar_flips(s_rows, o_rows)
    summary["paired_comparisons"] = paired

    shard_sfx = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    tag_sfx = f"_{args.summary_tag}" if getattr(args, "summary_tag", "") else ""
    sfx = tag_sfx or shard_sfx
    sum_path = out_dir / f"kaggle_full_benchmark_summary{sfx}.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# OpenCortex Full Kaggle GPU Benchmark Report ({quant})",
        "",
        f"- **Generated (UTC):** {summary['timestamp_utc']}",
        f"- **Model:** `{model_name}` (`100%` frozen, zero LoRA/retraining, `kv_cache=q8_0`, `-ngl {args.ngl}`, `-np 1`)",
        f"- **GPU:** `{gpu.get('name', 'CPU-only')}` (id `{gpu.get('gpu_id', 0)}`, {gpu.get('vram_total_mb', 0):.0f} MB VRAM)",
        f"- **Protocol:** `MCQ={args.mcq_mode}`, `MMLU few-shot={args.mmlu_fewshot}`, `local_subset={bool(args.local_official)}`, `shards={args.shard_id}/{args.num_shards}`",
        "",
        "| Benchmark | Mode | Status | `n` / Expected | Accuracy | 95% Wilson CI | p50 | Total Tok | Peak VRAM | Mean W | Est. Wh/q |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for key, m in run_meta.items():
        ov = m["overall"]
        tel = m.get("gpu_telemetry", {})
        lines.append(
            f"| `{m['bench']}` | `{m['mode']}` | `{m['status']}` | `{ov['n']}` / `{m['expected_n']}` | "
            f"**`{ov['acc_pct']}%`** | `{ov['ci_95_low_pct']}–{ov['ci_95_high_pct']}%` | "
            f"`{ov['latency_p50_s']}s` | `{ov['completion_tokens']}` | "
            f"`{tel.get('peak_vram_mb', 0)} MB` | `{tel.get('mean_power_w', 0)} W` | `{m.get('est_energy_wh_per_query', 0):.6f}` |"
        )
    if paired:
        lines.extend(["", "## Paired Solo vs OpenCortex Flips"])
        for b, p in paired.items():
            lines.append(
                f"- **{b}** (`n={p['paired_n']}`): both pass `{p['both_pass']}`, both fail `{p['both_fail']}`, "
                f"**OpenCortex-only pass `{p['opencortex_only_pass']}`**, Solo-only pass `{p['solo_only_pass']}`"
            )
    rep_path = out_dir / f"KAGGLE_FULL_REPORT{sfx}.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {sum_path}\nSaved report  -> {rep_path}", flush=True)


def run_one(
    bench: str,
    mode: str,
    items: list[dict[str, Any]],
    fewshot_bank: dict[str, list[dict[str, Any]]],
    data_sha: str,
    srv: LlamaServer,
    out_dir: Path,
    quant: str,
    args: argparse.Namespace,
    deadline_t: float | None,
) -> dict[str, Any]:
    shard_sfx = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    fs_sfx = f"_fs{args.mmlu_fewshot}" if bench == "mmlu" else ""
    ckpt = out_dir / f"full_{quant}_{bench}_{mode}{fs_sfx}{shard_sfx}.jsonl"
    done = _load_jsonl_map(ckpt) if args.resume else {}
    if not args.resume:
        ckpt.write_text("", encoding="utf-8")

    # Deterministic shard slice across full dataset
    sharded = [it for idx, it in enumerate(items) if (idx % args.num_shards) == args.shard_id]
    if args.limit > 0:
        sharded = sharded[: args.limit]
    expected_n = len(sharded)

    print(
        f"\n=== FULL KAGGLE [{quant} | {bench} | {mode}{fs_sfx}{shard_sfx}] "
        f"total={expected_n} already_done={len(done)} sha={data_sha} ===",
        flush=True,
    )
    sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=max(0, args.gpu_id))
    sampler.start()
    stopped_early = False
    t_start = time.perf_counter()
    try:
        with open(ckpt, "a", encoding="utf-8") as cf:
            for pos, raw_it in enumerate(sharded, 1):
                iid = _item_id(bench, raw_it)
                if iid in done:
                    continue
                if deadline_t is not None and time.perf_counter() >= deadline_t:
                    print(f"  [TIME_BUDGET] Reached --max-wall-minutes; stopping cleanly at {pos-1}/{expected_n}.", flush=True)
                    stopped_early = True
                    break

                tools = 0
                trace: list[dict[str, Any]] = []
                extra: dict[str, Any] = {}

                if bench in ("arc_c", "mmlu"):
                    row = raw_it["row"]
                    fs_rows = fewshot_bank.get(row.get("subject", ""), []) if bench == "mmlu" else None
                    prompt, gold, valid = build_mcq_prompt(bench, row, fs_rows)
                    if args.mcq_mode == "grammar1":
                        res = chat_mcq_grammar1(srv, prompt, valid)
                        pred = _extract_choice(res["content"])
                        if pred not in valid and res["content"] in valid:
                            pred = res["content"]
                    else:
                        res = srv.chat(
                            [{"role": "user", "content": prompt}],
                            max_tokens=160, temperature=0.0, seed=42,
                            chat_template_kwargs={"enable_thinking": False},
                            cache_prompt=False, timeout_s=120.0,
                        )
                        pred = _extract_choice(res["content"])
                    passed = (pred == gold)
                    tok = int(res["completion_tokens"])
                    lat = round(float(res["latency_s"]), 3)
                    detail = f"pred={pred},gold={gold}"
                    if bench == "mmlu":
                        extra["subject"] = str(row.get("subject", "unknown"))

                elif bench == "gsm8k":
                    row = raw_it["row"]
                    gold = _extract_gsm8k_gold(row["answer"])
                    if mode == "solo":
                        prompt = f"Solve step by step and end with exact line `#### <number>`.\n\nProblem: {row['question']}"
                        res = srv.chat(
                            [{"role": "user", "content": prompt}],
                            max_tokens=512, temperature=0.0, seed=42,
                            chat_template_kwargs={"enable_thinking": False},
                            cache_prompt=False, timeout_s=180.0,
                        )
                        ans_txt, tok, lat = res["content"], int(res["completion_tokens"]), round(float(res["latency_s"]), 3)
                    else:
                        ans_txt, tok, lat, tools, trace = _solve_gsm8k_opencortex(srv, row["question"])
                    pred = _extract_gsm8k_pred(ans_txt)
                    passed = (gold is not None and pred is not None and abs(pred - gold) < 1e-4)
                    detail = f"pred={pred},gold={gold}"

                else:  # humaneval
                    he_prompt = raw_it["prompt"]
                    ep = raw_it["entry_point"]
                    if mode == "solo":
                        prompt = (
                            "Complete the following Python function. Output ONLY one ```python ... ``` "
                            f"code block containing the complete function.\n\n```python\n{he_prompt}\n```"
                        )
                        res = srv.chat(
                            [{"role": "user", "content": prompt}],
                            max_tokens=512, temperature=0.0, seed=42,
                            chat_template_kwargs={"enable_thinking": False},
                            cache_prompt=False, timeout_s=180.0,
                        )
                        ans_txt, tok, lat = res["content"], int(res["completion_tokens"]), round(float(res["latency_s"]), 3)
                    else:
                        ans_txt, tok, lat, tools, trace = _solve_humaneval_opencortex(srv, he_prompt, ep)
                    code = _extract_py_code(ans_txt, he_prompt, ep)
                    passed, msg = _run_humaneval_test(he_prompt, code, raw_it["test"], ep)
                    detail = msg

                rec: dict[str, Any] = {
                    "id": iid, "passed": bool(passed), "tok": tok, "lat": lat,
                    "tools": tools, "detail": detail, "trace": trace, **extra,
                }
                done[iid] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if pos == 1 or pos % args.log_every == 0 or pos == expected_n:
                    cf.flush()
                    cur_pass = sum(1 for r in done.values() if r["passed"])
                    cur_n = len(done)
                    elapsed = time.perf_counter() - t_start
                    rate = max(1e-6, cur_n) / max(1e-6, elapsed) if not args.resume else max(1e-6, pos) / max(1e-6, elapsed)
                    print(
                        f"  [{pos:05d}/{expected_n:05d}] {iid:22s} {'PASS' if passed else 'FAIL'} "
                        f"running={cur_pass}/{cur_n} ({100.0*cur_pass/cur_n:.1f}%) tl={tools} "
                        f"tok={tok:3d} lat={lat:5.2f}s rate={rate:.2f}it/s {detail}",
                        flush=True,
                    )
    finally:
        telem = sampler.stop()

    rows = list(done.values())
    ov = summarize_results([{"passed": r["passed"], "latency_s": r["lat"], "completion_tokens": r["tok"]} for r in rows])
    status = "complete" if (not stopped_early and len(rows) >= expected_n) else "partial"
    energy_wh_total = round((telem["mean_power_w"] * ov["total_s"]) / 3600.0, 5)
    energy_wh_q = round(energy_wh_total / max(1, ov["n"]), 6)
    res: dict[str, Any] = {
        "bench": bench,
        "mode": mode,
        "status": status,
        "expected_n": expected_n,
        "dataset_sha": data_sha,
        "ckpt_path": str(ckpt),
        "overall": ov,
        "gpu_telemetry": telem,
        "est_energy_wh_total": energy_wh_total,
        "est_energy_wh_per_query": energy_wh_q,
    }
    if bench == "mmlu":
        res["mmlu_subjects"] = _mmlu_subject_breakdown(rows)
    if mode == "opencortex":
        res["tool_used_items"] = sum(1 for r in rows if int(r.get("tools", 0)) > 0)
    print(
        f"--> DONE [{bench}|{mode}|{status}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% "
        f"(CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) | p50={ov['latency_p50_s']}s | "
        f"peakVRAM={telem['peak_vram_mb']}MB | meanPwr={telem['mean_power_w']}W",
        flush=True,
    )
    return res


def _run_optional_opencortex_suites(llama_bin: Path, model_path: Path, embed_path: Path | None, quant: str, ngl: int) -> None:
    if embed_path is not None:
        print("\n=== OPTIONAL: Running Mark-I.1 Active Seeker GPU Suite ===", flush=True)
        from opencortex_kaggle_t4 import run_mark1_gpu_benchmark

        run_mark1_gpu_benchmark(llama_bin, model_path, embed_path, quant, cache_prompt=True, n_gpu_layers=ngl)
    else:
        print("SKIP optional Mark-I.1 suite: embedder GGUF not found.", flush=True)


def _merge_shards(out_dir: Path, quant: str, bench: str, mode: str, mmlu_fewshot: int, num_shards: int) -> dict[str, Any]:
    fs_sfx = f"_fs{mmlu_fewshot}" if bench == "mmlu" else ""
    merged: dict[str, dict[str, Any]] = {}
    for sid in range(num_shards):
        p = out_dir / f"full_{quant}_{bench}_{mode}{fs_sfx}_s{sid}of{num_shards}.jsonl"
        if not p.exists():
            print(f"  MISSING shard file: {p}", flush=True)
            continue
        merged.update(_load_jsonl_map(p))
    out_jsonl = out_dir / f"full_{quant}_{bench}_{mode}{fs_sfx}_MERGED.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged.values()) + "\n", encoding="utf-8")
    rows = list(merged.values())
    ov = summarize_results([{"passed": r["passed"], "latency_s": r["lat"], "completion_tokens": r["tok"]} for r in rows])
    print(f"MERGED [{bench}|{mode}] {ov['passed']}/{ov['n']} = {ov['acc_pct']}% (CI {ov['ci_95_low_pct']}-{ov['ci_95_high_pct']}%) -> {out_jsonl}")
    return {"bench": bench, "mode": mode, "overall": ov, "merged_path": str(out_jsonl)}


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenCortex Full Unmodified Public Benchmark Runner (Kaggle GPU)")
    ap.add_argument("--only", default="arc_c,mmlu,gsm8k,humaneval", help="Comma list: arc_c,mmlu,gsm8k,humaneval")
    ap.add_argument("--modes", default="both", choices=["both", "solo", "opencortex"], help="Applies to gsm8k & humaneval")
    ap.add_argument("--mcq-mode", default="grammar1", choices=["grammar1", "gen"])
    ap.add_argument("--mmlu-fewshot", type=int, default=0, help="0 (0-shot) or 5 (standard leaderboard 5-shot from dev split)")
    ap.add_argument("--quant", default="Q4_K_M", choices=["Q4_K_M", "Q6_K"])
    ap.add_argument("--compare-quants", action="store_true")
    ap.add_argument("--dataset-dir", default="")
    ap.add_argument("--download-missing", action="store_true")
    ap.add_argument("--local-official", action="store_true", help="Use bundled benchmarks/official/ subsets instead of HF downloads")
    ap.add_argument("--dry-run", action="store_true", help="Validate dataset loading, prompts, grammar & config without starting llama-server")
    ap.add_argument("--prefetch-only", action="store_true", help="Download missing CUDA llama-server and GGUF weights then exit (safe before 2xT4 sharding)")
    ap.add_argument("--gpu-probe-only", action="store_true", help="Probe CUDA configs (fa/kv), verify VRAM delta + grammar1 speed, write best_gpu_cfg.json, and exit")
    ap.add_argument("--allow-cpu-fallback", action="store_true", help="Allow continuing even if NVIDIA GPU offload verification fails")
    ap.add_argument("--flash-attn", default="auto", choices=["on", "off", "auto"], help="Flash Attention mode for llama-server")
    ap.add_argument("--kv-cache-type", default="q8_0", help="KV cache type (q8_0, f16, etc.; ignored when flash-attn=off)")
    ap.add_argument("--gpu-cfg-file", default="", help="Optional JSON file produced by --gpu-probe-only to override --flash-attn/--kv-cache-type")
    ap.add_argument("--summary-tag", default="", help="Optional suffix for summary JSON/MD to avoid collisions on parallel GPUs")
    ap.add_argument("--limit", type=int, default=0, help="0 = full unmodified split")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--max-wall-minutes", type=float, default=480.0, help="Clean stop before Kaggle 9h session limit")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--gpu-id", type=int, default=-1, help="Sets CUDA_VISIBLE_DEVICES when >= 0")
    ap.add_argument("--port", type=int, default=18204)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--include-opencortex-suites", action="store_true")
    ap.add_argument("--merge-shards", action="store_true")
    args = ap.parse_args()

    mon_gpu_id = max(0, args.gpu_id)
    if args.gpu_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    benches = [b.strip() for b in args.only.split(",") if b.strip()]
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "hf_cache"

    if args.gpu_cfg_file and Path(args.gpu_cfg_file).exists():
        cfg = json.loads(Path(args.gpu_cfg_file).read_text(encoding="utf-8"))
        src_cfg = cfg.get("best", cfg)
        args.flash_attn = str(src_cfg.get("flash_attn", args.flash_attn))
        args.kv_cache_type = str(src_cfg.get("kv_cache_type") or "")
        print(f"Loaded GPU cfg from {args.gpu_cfg_file}: flash_attn={args.flash_attn} kv={args.kv_cache_type or 'f16'}", flush=True)

    if args.merge_shards:
        merged_out = []
        for b in benches:
            modes = ["solo"] if b in ("arc_c", "mmlu") else (["solo", "opencortex"] if args.modes == "both" else [args.modes])
            for m in modes:
                merged_out.append(_merge_shards(out_dir, args.quant, b, m, args.mmlu_fewshot, args.num_shards))
        (out_dir / "kaggle_merged_summary.json").write_text(json.dumps(merged_out, indent=2) + "\n", encoding="utf-8")
        return

    roots: list[Path] = []
    if args.dataset_dir:
        roots.append(Path(args.dataset_dir))
    if Path("/kaggle/input").exists():
        roots.append(Path("/kaggle/input"))
    roots.extend([ROOT / "models", ROOT / "bin"])

    loaded: dict[str, tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], str]] = {}
    for b in benches:
        if args.gpu_probe_only:
            break
        items, fs_bank, sha = load_full_dataset(
            b, cache_dir=cache_dir, search_roots=roots,
            local_official=args.local_official, mmlu_fewshot=args.mmlu_fewshot,
        )
        loaded[b] = (items, fs_bank, sha)
        exp = EXPECTED_COUNTS[b]
        note = " (LOCAL SUBSET)" if args.local_official else (" (FULL MATCH)" if len(items) == exp else f" (expected {exp})")
        print(f"Loaded [{b:9s}]: {len(items):5d} items{note} | sha={sha} | fs_subjects={len(fs_bank)}", flush=True)

    if args.dry_run:
        print("\n=== DRY-RUN PROMPT & GRAMMAR CHECK ===")
        for b in benches:
            items, fs_bank, _ = loaded[b]
            raw = items[0]
            if b in ("arc_c", "mmlu"):
                p, gold, valid = build_mcq_prompt(b, raw["row"], fs_bank.get(raw["row"].get("subject", ""), []))
                print(f"  [{b}] gold={gold} valid={valid} grammar={build_mcq_grammar(valid)!r} prompt_chars={len(p)}")
            elif b == "gsm8k":
                print(f"  [{b}] gold={_extract_gsm8k_gold(raw['row']['answer'])} q_chars={len(raw['row']['question'])}")
            else:
                print(f"  [{b}] task_id={raw['task_id']} entry_point={raw['entry_point']} prompt_chars={len(raw['prompt'])}")
        print("DRY-RUN OK — no LLM server started.")
        return

    gpu = inspect_gpu(mon_gpu_id)
    print("GPU:", json.dumps(gpu), flush=True)
    ngl = args.ngl if gpu.get("available") else 0
    if not gpu.get("available"):
        print("WARNING: No NVIDIA GPU detected — running CPU (-ngl 0).", flush=True)

    inv = scan_dataset_inventory(roots)
    print("Inventory:", {k: (str(v) if v else "MISSING") for k, v in inv.items()}, flush=True)
    llama_bin = ensure_cuda_llama_server(inv["llama_bin"], ROOT / "bin", download_missing=args.download_missing)

    quants = ["Q4_K_M", "Q6_K"] if args.compare_quants else [args.quant]
    deadline_t = (time.perf_counter() + args.max_wall_minutes * 60.0) if args.max_wall_minutes > 0 else None

    if args.prefetch_only:
        for q in quants:
            if inv[q] is None and args.download_missing:
                download_file(URLS[q], ROOT / "models" / f"Nanbeige4.3-3B-{q}.gguf")
        if args.include_opencortex_suites and inv["embedder"] is None and args.download_missing:
            download_file(URLS["embedder"], ROOT / "models" / "all-MiniLM-L6-v2-Q8_0.gguf")
        print("CUDA devices:\n" + verify_cuda_devices(llama_bin), flush=True)
        print("PREFETCH OK — binaries and models ready.")
        return

    def _dump_srv_logs(srv: LlamaServer, label: str, tail: int = 2500) -> str:
        combined_txt = ""
        for fp_name in ("log_path", "stderr_path"):
            fp = getattr(srv, fp_name, None)
            if fp and Path(fp).exists():
                txt = Path(fp).read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    combined_txt += f"\n--- {label} ({fp_name}: {fp}) ---\n" + txt[-tail:]
        return combined_txt

    def _probe_server(srv: LlamaServer, before_vram: float, warmup_timeout: float = 120.0) -> dict[str, Any]:
        log_txt = ""
        if srv.log_path.exists():
            log_txt += srv.log_path.read_text(encoding="utf-8", errors="replace")
        err_p = getattr(srv, "stderr_path", None)
        if err_p and Path(err_p).exists() and err_p != srv.log_path:
            log_txt += "\n" + Path(err_p).read_text(encoding="utf-8", errors="replace")
        interesting = [
            ln for ln in log_txt.splitlines()
            if any(tok in ln.lower() for tok in ("cuda", "offload", "vram", "kv buffer", "flash", "graph", "error", "failed", "warning"))
        ]
        print("=== LLAMA-SERVER GPU INIT LOG ===", flush=True)
        for ln in interesting[:30]:
            print(" ", ln[:220], flush=True)
        after_info = inspect_gpu(mon_gpu_id)
        after_vram = float(after_info.get("vram_used_mb", 0.0))
        delta_vram = after_vram - float(before_vram)
        print(
            f"=== GPU VRAM CHECK (gpu_id={mon_gpu_id}): before={before_vram:.1f} MB after={after_vram:.1f} MB "
            f"delta={delta_vram:.1f} MB load_time={srv.load_time_s:.2f}s ===",
            flush=True,
        )
        if delta_vram < 1000.0 and not args.allow_cpu_fallback:
            print(_dump_srv_logs(srv, "LOW_VRAM"), flush=True)
            print("=== LDD libggml-cuda.so ===", flush=True)
            print(inspect_cuda_ldd(llama_bin), flush=True)
            raise RuntimeError(f"VRAM delta only {delta_vram:.1f} MB (< 1000 MB) — CPU fallback!")

        probe_prompt = "Answer with ONLY the single letter (A, B).\n\nQuestion: What is 2 + 2?\nA) 3\nB) 4\nAnswer:"
        w = chat_mcq_grammar1(srv, probe_prompt, ["A", "B"], timeout_s=warmup_timeout)
        p1 = chat_mcq_grammar1(srv, probe_prompt.replace("2 + 2", "5 + 5").replace("3", "9").replace("4", "10"), ["A", "B"], timeout_s=30.0)
        p2 = chat_mcq_grammar1(srv, probe_prompt.replace("2 + 2", "3 + 6").replace("3", "8").replace("4", "9"), ["A", "B"], timeout_s=30.0)
        mean_lat = 0.5 * (p1["latency_s"] + p2["latency_s"])
        print(
            f"=== GPU PROBE OK: warmup={w['latency_s']:.3f}s ({w['content']}) | "
            f"p1={p1['latency_s']:.3f}s pp={p1['prompt_per_second']:.0f}t/s tg={p1['predicted_per_second']:.1f}t/s ({p1['content']}) | "
            f"p2={p2['latency_s']:.3f}s pp={p2['prompt_per_second']:.0f}t/s tg={p2['predicted_per_second']:.1f}t/s ({p2['content']}) ===",
            flush=True,
        )
        return {"delta_vram_mb": delta_vram, "load_time_s": round(srv.load_time_s, 2), "warmup_s": round(w["latency_s"], 3), "mean_lat_s": round(mean_lat, 4), "p1_s": round(p1["latency_s"], 4), "p2_s": round(p2["latency_s"], 4), "pp_tps": round(p1["prompt_per_second"], 1)}

    for q in quants:
        mp = inv[q]
        if mp is None:
            if not args.download_missing:
                raise FileNotFoundError(f"Model {q} not found. Pass --download-missing to fetch from HuggingFace.")
            mp = download_file(URLS[q], ROOT / "models" / f"Nanbeige4.3-3B-{q}.gguf")

        if gpu.get("available") and ngl > 0:
            cuda_env_vars = {k: v for k, v in os.environ.items() if "CUDA" in k.upper() or "NVIDIA" in k.upper()}
            print("CUDA env:", json.dumps(cuda_env_vars), flush=True)
            devs = verify_cuda_devices(llama_bin)
            print(f"=== CUDA DEVICE CHECK (gpu_id={mon_gpu_id}) ===\n{devs}", flush=True)

        if args.gpu_probe_only:
            # Test safe f16 first, then Flash Attention f16, then Flash Attention + q8_0 KV; pick fastest working config!
            candidates = [
                ("safe_f16", "off", None, 120.0),
                ("fa_f16", "on", None, 60.0),
                ("fa_q8", "on", "q8_0", 60.0),
            ]
            results: list[dict[str, Any]] = []
            for label, fa_mode, kv_type, w_to in candidates:
                print(f"\n>>> PROBING CONFIG [{label}]: flash_attn={fa_mode} kv={kv_type or 'f16'} <<<", flush=True)
                before_vram = inspect_gpu(mon_gpu_id).get("vram_used_mb", 0.0) if gpu.get("available") else 0.0
                psrv = LlamaServer(
                    f"probe_{label}_{mon_gpu_id}", mp, args.port,
                    ctx_size=args.ctx, threads=4, kv_cache_type=kv_type,
                    n_gpu_layers=ngl, binary_path=llama_bin,
                    extra_args=["-b", "512", "-ub", "256", "-np", "1"],
                    verbose_log=True, flash_attn=fa_mode,
                )
                try:
                    psrv.start(timeout_s=150.0)
                    metrics = _probe_server(psrv, before_vram, warmup_timeout=w_to)
                    if metrics["mean_lat_s"] > 2.5:
                        print(f"  [{label}] TOO SLOW: {metrics['mean_lat_s']:.2f}s", flush=True)
                        print(_dump_srv_logs(psrv, label, tail=1500), flush=True)
                        results.append({"label": label, "flash_attn": fa_mode, "kv_cache_type": kv_type, "ok": False, "err": f"slow {metrics['mean_lat_s']:.2f}s", **metrics})
                    else:
                        results.append({"label": label, "flash_attn": fa_mode, "kv_cache_type": kv_type, "ok": True, **metrics})
                except Exception as exc:
                    print(f"  [{label}] FAILED: {type(exc).__name__}: {exc}", flush=True)
                    print(_dump_srv_logs(psrv, label, tail=2500), flush=True)
                    results.append({"label": label, "flash_attn": fa_mode, "kv_cache_type": kv_type, "ok": False, "err": str(exc)})
                finally:
                    psrv.stop()

            ok_cfgs = [r for r in results if r.get("ok")]
            if not ok_cfgs:
                print("=== ALL GPU PROBE CONFIGS FAILED — LDD ===", flush=True)
                print(inspect_cuda_ldd(llama_bin), flush=True)
                raise RuntimeError(f"All GPU probe configs failed: {json.dumps(results)}")
            best = sorted(ok_cfgs, key=lambda r: r["mean_lat_s"])[0]
            cfg_out = out_dir / "best_gpu_cfg.json"
            cfg_out.write_text(json.dumps({"best": best, "all": results}, indent=2) + "\n", encoding="utf-8")
            print(f"\nGPU-PROBE-ONLY PASSED — BEST CONFIG: {json.dumps(best)} (saved -> {cfg_out})", flush=True)
            return

        before_vram = inspect_gpu(mon_gpu_id).get("vram_used_mb", 0.0) if gpu.get("available") else 0.0
        kv_arg = args.kv_cache_type if args.kv_cache_type else None
        srv = LlamaServer(
            f"kfull_{q}_{args.shard_id}_{mon_gpu_id}", mp, args.port,
            ctx_size=args.ctx, threads=4, kv_cache_type=kv_arg,
            n_gpu_layers=ngl, binary_path=llama_bin,
            extra_args=["-b", "512", "-ub", "256", "-np", "1"],
            verbose_log=True, flash_attn=args.flash_attn,
        )
        run_meta: dict[str, Any] = {}
        srv.start(timeout_s=150.0)
        try:
            if gpu.get("available") and ngl > 0:
                try:
                    metrics = _probe_server(srv, before_vram, warmup_timeout=120.0)
                except Exception:
                    print(_dump_srv_logs(srv, "STARTUP_PROBE_FAIL", tail=3000), flush=True)
                    raise
                if metrics["mean_lat_s"] > 2.5 and not args.allow_cpu_fallback:
                    print(_dump_srv_logs(srv, "TOO_SLOW", tail=2000), flush=True)
                    raise RuntimeError(f"GPU PROBE TOO SLOW ({metrics['mean_lat_s']:.2f}s > 2.5s for 1 token!).")

            for b in benches:
                items, fs_bank, sha = loaded[b]
                modes = ["solo"] if b in ("arc_c", "mmlu") else (["solo", "opencortex"] if args.modes == "both" else [args.modes])
                for m in modes:
                    key = f"{b}_{m}"
                    run_meta[key] = run_one(b, m, items, fs_bank, sha, srv, out_dir, q, args, deadline_t)
                    _write_summary_and_report(out_dir, gpu, q, mp.name, args, run_meta)
        finally:
            srv.stop()

        if args.include_opencortex_suites:
            embed_path = inv["embedder"]
            if embed_path is None and args.download_missing:
                embed_path = download_file(URLS["embedder"], ROOT / "models" / "all-MiniLM-L6-v2-Q8_0.gguf")
            _run_optional_opencortex_suites(llama_bin, mp, embed_path, q, ngl)


if __name__ == "__main__":
    main()
