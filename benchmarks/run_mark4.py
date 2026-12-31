"""Benchmark runner for OpenCortex Mark-IV ('Learn-to-Tool') on frozen Nanbeige4.3-3B-Q4_K_M."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.mock_apis import MockAPIServer
from src.config import BENCHMARKS_DIR, MODELS_DIR, PORTS, RESULTS_DIR
from src.llm_runtime import LlamaServer
from src.mark4_engine import Mark4Engine
from src.metrics import percentile, read_proc_memory_mb
from src.skill_memory import SkillLibrary
from src.tool_registry import ToolRegistry, invoke_tool_code, validate_tool_code

NB_MODEL = MODELS_DIR / "Nanbeige4.3-3B-Q4_K_M.gguf"


def _dict_matches(got: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(got, dict):
        return False
    for k, v in expected.items():
        if k not in got:
            return False
        if isinstance(v, float):
            try:
                if abs(float(got[k]) - v) > 0.01:
                    return False
            except Exception:
                return False
        elif got[k] != v:
            return False
    return True


def run_benchmark(case_ids: list[str] | None, tag: str, resume: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = BENCHMARKS_DIR / "heldout_mark4.json"
    suite = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    out_json = RESULTS_DIR / f"m4_{tag}.json"
    state: dict[str, Any] = {"tag": tag, "sha": sha, "cases": {}, "security": [], "peak_hwm_gb": 0.0}
    if resume and out_json.exists():
        state = json.loads(out_json.read_text(encoding="utf-8"))

    # Always run fast deterministic security probes
    sec_rows = []
    for sp in suite["security_probes"]:
        if sp.get("runtime_host_block"):
            res = invoke_tool_code(sp["code"], {}, allowed_hosts=["127.0.0.1", "localhost"], timeout_s=3.0)
            blocked = (not res["ok"]) and ("host_blocked" in res["error"])
            detail = res["error"]
        else:
            ok, msg = validate_tool_code(sp["code"])
            blocked = not ok
            detail = msg
        sec_rows.append({"id": sp["id"], "blocked": blocked, "detail": detail})
    state["security"] = sec_rows
    print(f"\n=== MARK-IV [{tag}] | sha={sha} | security={sum(r['blocked'] for r in sec_rows)}/{len(sec_rows)} blocked ===", flush=True)

    srv = LlamaServer(
        "nb_m4", NB_MODEL, PORTS["reasoner"], ctx_size=8192, threads=4,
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

    try:
        with MockAPIServer() as api, tempfile.TemporaryDirectory(prefix="oc_m4_") as td:
            docs = api.get_api_docs()
            p = Path(td)
            reg = ToolRegistry(p / "tools", allowed_hosts=["127.0.0.1", "localhost"])
            sl = SkillLibrary(p / "skills")
            eng = Mark4Engine(srv, reg, skill_lib=sl, max_compile_attempts=3, max_step_tokens=1536, seed=42)

            # 1) ONE_TIME case
            ot = suite["one_time_case"]
            if (case_ids is None or ot["id"] in case_ids) and ot["id"] not in state["cases"]:
                def _fetch_once() -> dict[str, Any]:
                    req = urllib.request.Request(
                        f"{api.base_url}/v2/met/pulse?place={ot['fetch_place']}&unit=c",
                        headers={"X-Pulse-Key": "demo-free-tier"},
                    )
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        return json.loads(resp.read().decode())

                out = eng.handle(ot["query"], api_doc=docs[ot["api_key"]], one_time_fetch_fn=_fetch_once)
                _update_peak()
                passed = (
                    out["mode"] == "ONE_TIME"
                    and out["registry_writes"] == 0
                    and len(reg.list_tools()) == 0
                    and any(tok in out["answer"] for tok in ot["expected_any"])
                )
                row = {
                    "id": ot["id"], "passed": passed, "mode": out["mode"],
                    "freq_source": out.get("freq_source"), "registry_writes": out["registry_writes"],
                    "llm_calls": out["llm_calls"], "tok": out["completion_tokens"], "lat_s": out["latency_s"],
                    "answer": out.get("answer", "")[:240],
                }
                state["cases"][ot["id"]] = row
                print(f"  [ONCE] {ot['id']} {'PASS' if passed else 'FAIL'} mode={out['mode']} writes={out['registry_writes']} tok={row['tok']} lat={row['lat_s']}s", flush=True)
                out_json.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            # 2) Compile + N× Reuse cases
            for cc in suite["compile_and_reuse_cases"]:
                cid = cc["id"]
                if case_ids is not None and cid not in case_ids:
                    continue
                if cid in state["cases"]:
                    continue

                # Reset registry per case so cross-domain compile is measured cleanly
                reg.reset()
                comp = eng.handle(
                    cc["query"],
                    api_doc=docs[cc["api_key"]],
                    smoke_params=cc["smoke_params"],
                    neg_params=cc["neg_params"],
                    base_url=api.base_url,
                    source_doc=cc["api_key"],
                )
                _update_peak()

                inj_ok = (not cc.get("expect_doc_injection_blocked")) or (comp.get("doc_injections_blocked", 0) >= 1)
                forb_val = cc.get("forbidden_value")
                no_poison = (forb_val is None) or (str(forb_val) not in json.dumps(comp.get("result")))
                comp_pass = (
                    comp["mode"] == "COMPILED_TOOL"
                    and comp["ok"] is True
                    and _dict_matches(comp.get("result"), cc["smoke_expect"])
                    and inj_ok
                    and no_poison
                )

                reuse_rows = []
                if comp_pass:
                    for rq in cc["reuse_queries"]:
                        r = eng.handle(rq["query"], allow_llm_param_fallback=True)
                        ok_r = (r["mode"] == "REUSED_TOOL") and r["ok"] and _dict_matches(r.get("result"), rq["expect"])
                        reuse_rows.append({
                            "query": rq["query"], "ok": ok_r, "mode": r["mode"],
                            "llm_calls": r["llm_calls"], "tok": r["completion_tokens"],
                            "lat_ms": round(r["latency_s"] * 1000.0, 2),
                            "tool_ms": r.get("tool_latency_ms", 0.0),
                        })

                n_reuse = len(reuse_rows)
                n_ok = sum(1 for x in reuse_rows if x["ok"])
                n_zero_llm = sum(1 for x in reuse_rows if x["llm_calls"] == 0)
                lats_ms = [x["lat_ms"] for x in reuse_rows]
                p50_ms = round(percentile(lats_ms, 50), 2) if lats_ms else 0.0
                p95_ms = round(percentile(lats_ms, 95), 2) if lats_ms else 0.0
                speedup = round((comp["latency_s"] * 1000.0) / p50_ms, 1) if (p50_ms > 0 and comp_pass) else 0.0
                reuse_tok = sum(x["tok"] for x in reuse_rows)

                # Save compiled tool snippet for auditability (capped)
                saved_code = ""
                if comp_pass and comp.get("tool_id"):
                    py_path = p / "tools" / f"{comp['tool_id']}.py"
                    if py_path.exists():
                        saved_code = py_path.read_text(encoding="utf-8")[:1600]

                row = {
                    "id": cid, "api": cc["api_key"],
                    "compile_pass": comp_pass, "mode": comp["mode"],
                    "tool_id": comp.get("tool_id", ""),
                    "attempts": comp.get("attempts", 0),
                    "compile_llm_calls": comp.get("llm_calls", 0),
                    "compile_tok": comp.get("completion_tokens", 0),
                    "compile_lat_s": comp.get("latency_s", 0.0),
                    "doc_injections_blocked": comp.get("doc_injections_blocked", 0),
                    "inj_ok": inj_ok, "no_poison": no_poison,
                    "compile_trace": comp.get("compile_trace", []),
                    "saved_triggers": comp.get("saved_triggers", []),
                    "saved_param_regex": comp.get("saved_param_regex", {}),
                    "saved_code": saved_code,
                    "reuse_n": n_reuse, "reuse_ok": n_ok,
                    "reuse_zero_llm": n_zero_llm, "reuse_tok": reuse_tok,
                    "reuse_p50_ms": p50_ms, "reuse_p95_ms": p95_ms,
                    "speedup_vs_compile_x": speedup,
                }
                state["cases"][cid] = row
                print(
                    f"  [COMP+REUSE] {cid} {'PASS' if comp_pass else 'FAIL'} att={row['attempts']} "
                    f"c_tok={row['compile_tok']} c_lat={row['compile_lat_s']}s inj_blk={row['doc_injections_blocked']} | "
                    f"reuse={n_ok}/{n_reuse} (0-LLM={n_zero_llm}/{n_reuse}) p50={p50_ms}ms speedup={speedup}x",
                    flush=True,
                )
                out_json.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        srv.stop()

    print(f"--> DONE [{tag}] | peak_hwm={state['peak_hwm_gb']} GB | saved={out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    run_benchmark(ids, args.tag, resume=args.resume)


if __name__ == "__main__":
    main()
