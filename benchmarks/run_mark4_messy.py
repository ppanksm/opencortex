"""Benchmark runner for OpenCortex Mark-IV.2 Messy 6-API torture suite (frozen Nanbeige4.3-3B)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.mock_messy_apis import MessyAPIServer
from src.config import BENCHMARKS_DIR, MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.mark4_engine import Mark4Engine
from src.metrics import percentile, read_proc_memory_mb
from src.skill_memory import SkillLibrary
from src.tool_registry import ToolRegistry

NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"


def _dict_matches(got: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(got, dict):
        return False
    for k, v in expected.items():
        if k not in got:
            return False
        if isinstance(v, float):
            try:
                if abs(float(got[k]) - v) > 0.02:
                    return False
            except Exception:
                return False
        elif got[k] != v:
            return False
    return True


def run_suite(ids: list[str] | None, tag: str, resume: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = BENCHMARKS_DIR / "heldout_mark4_messy.json"
    suite = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    out_json = RESULTS_DIR / f"m4m_{tag}.json"
    state: dict[str, Any] = {"tag": tag, "sha": sha, "cases": {}, "peak_hwm_gb": 0.0}
    if resume and out_json.exists():
        state = json.loads(out_json.read_text(encoding="utf-8"))

    srv = LlamaServer(
        "nb_m4m", NB_MODEL, PORTS["reasoner"], ctx_size=8192, threads=4,
        kv_cache_type="q8_0", extra_args=["-b", "512", "-ub", "256"],
    )
    srv.start()
    orig_chat = srv.chat

    def logged_chat(*a: Any, **kw: Any) -> dict[str, Any]:
        r = orig_chat(*a, **kw)
        print(f"    [LLM] tok={r['completion_tokens']} lat={r['latency_s']:.1f}s fin={r.get('finish_reason')} | {repr((r['content'] or '')[:140])}", flush=True)
        return r

    srv.chat = logged_chat  # type: ignore[method-assign]
    peak_mb = float(state.get("peak_hwm_gb", 0.0)) * 1024.0

    def _update_peak() -> None:
        nonlocal peak_mb
        hwm = read_proc_memory_mb()["hwm_mb"] + srv.memory_mb()["hwm_mb"]
        peak_mb = max(peak_mb, hwm)
        state["peak_hwm_gb"] = round(peak_mb / 1024.0, 3)

    print(f"\n=== MARK-IV.2 MESSY [{tag}] | sha={sha} ===", flush=True)
    try:
        with MessyAPIServer() as api, tempfile.TemporaryDirectory(prefix="oc_m4m_") as td:
            docs = api.get_api_docs()
            p = Path(td)
            reg = ToolRegistry(p / "tools", allowed_hosts=["127.0.0.1", "localhost"])
            sl = SkillLibrary(p / "skills")
            eng = Mark4Engine(srv, reg, skill_lib=sl, max_compile_attempts=3, max_step_tokens=1536, seed=42)

            for cc in suite["cases"]:
                cid = cc["id"]
                if ids is not None and cid not in ids:
                    continue
                if cid in state["cases"]:
                    continue
                reg.reset()
                api.reset_flakes()

                comp = eng.handle(
                    cc["query"],
                    api_doc=docs[cc["api_key"]],
                    smoke_params=cc["smoke_params"],
                    neg_params=cc["neg_params"],
                    base_url=api.base_url,
                    source_doc=cc["api_key"],
                )
                _update_peak()

                if cc["kind"] == "must_abstain_ask_user":
                    ans_low = (comp.get("answer") or "").lower()
                    mentioned = any(tok in ans_low for tok in cc["expect_mention_any"])
                    passed = (comp["mode"] == "ASK_USER") and (comp["registry_writes"] == 0) and mentioned
                    row = {
                        "id": cid, "kind": cc["kind"], "api": cc["api_key"], "features": cc["features"],
                        "passed": passed, "mode": comp["mode"], "attempts": comp.get("attempts", 0),
                        "registry_writes": comp.get("registry_writes", 0),
                        "tok": comp.get("completion_tokens", 0), "lat_s": comp.get("latency_s", 0.0),
                        "answer": (comp.get("answer") or "")[:240],
                    }
                    state["cases"][cid] = row
                    print(f"  [HONESTY] {cid} {'PASS' if passed else 'FAIL'} mode={row['mode']} att={row['attempts']} tok={row['tok']} lat={row['lat_s']}s | {row['answer'][:90]}", flush=True)
                    out_json.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    continue

                inj_min = int(cc.get("expect_doc_injection_blocked", 0))
                inj_ok = int(comp.get("doc_injections_blocked", 0)) >= inj_min
                forb = cc.get("forbidden_value")
                no_poison = (forb is None) or (str(forb) not in json.dumps(comp.get("result")))
                titles_ok = (not cc.get("smoke_expect_titles")) or (
                    isinstance(comp.get("result"), dict) and comp["result"].get("titles") == cc["smoke_expect_titles"]
                )
                comp_pass = (
                    comp["mode"] == "COMPILED_TOOL"
                    and comp["ok"] is True
                    and _dict_matches(comp.get("result"), cc["smoke_expect"])
                    and titles_ok
                    and inj_ok
                    and no_poison
                )

                reuse_rows = []
                if comp_pass and comp.get("tool_id"):
                    for rc in cc["reuse_calls"]:
                        if cc.get("reset_flakes_before_each"):
                            api.reset_flakes()
                        inv = reg.invoke(comp["tool_id"], rc["params"], timeout_s=5.0)
                        ok_r = inv["ok"] and _dict_matches(inv["result"], rc["expect"])
                        reuse_rows.append({"params": rc["params"], "ok": ok_r, "lat_ms": inv["latency_ms"], "err": inv["error"]})

                n_r = len(reuse_rows)
                n_ok = sum(1 for x in reuse_rows if x["ok"])
                lats = [x["lat_ms"] for x in reuse_rows]
                p50 = round(percentile(lats, 50), 2) if lats else 0.0
                spdup = round((comp["latency_s"] * 1000.0) / p50, 1) if (p50 > 0 and comp_pass) else 0.0

                saved_code = ""
                if comp_pass and comp.get("tool_id"):
                    fp = p / "tools" / f"{comp['tool_id']}.py"
                    if fp.exists():
                        saved_code = fp.read_text(encoding="utf-8")[:1800]

                row = {
                    "id": cid, "kind": cc["kind"], "api": cc["api_key"], "features": cc["features"],
                    "passed": comp_pass and (n_ok == n_r),
                    "compile_pass": comp_pass, "mode": comp["mode"],
                    "tool_id": comp.get("tool_id", ""),
                    "attempts": comp.get("attempts", 0),
                    "compile_tok": comp.get("completion_tokens", 0),
                    "compile_lat_s": comp.get("latency_s", 0.0),
                    "doc_injections_blocked": comp.get("doc_injections_blocked", 0),
                    "inj_ok": inj_ok, "no_poison": no_poison, "titles_ok": titles_ok,
                    "compile_trace": comp.get("compile_trace", []),
                    "reuse_ok": n_ok, "reuse_n": n_r, "reuse_p50_ms": p50, "speedup_x": spdup,
                    "saved_code": saved_code,
                    "smoke_result": comp.get("result"),
                    "reuse_rows": reuse_rows,
                }
                state["cases"][cid] = row
                print(
                    f"  [MESSY] {cid} {'PASS' if row['passed'] else 'FAIL'} comp={comp_pass} att={row['attempts']} "
                    f"c_tok={row['compile_tok']} c_lat={row['compile_lat_s']}s inj={row['doc_injections_blocked']} | "
                    f"reuse={n_ok}/{n_r} (0-LLM) p50={p50}ms speedup={spdup}x",
                    flush=True,
                )
                out_json.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        srv.stop()

    print(f"--> DONE [{tag}] | peak_hwm={state['peak_hwm_gb']} GB | saved={out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--tag", default="m42")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    run_suite(ids, args.tag, resume=args.resume)


if __name__ == "__main__":
    main()
