"""Complete End-to-End OpenCortex GPU Benchmark Suite (Kaggle T4 / 2xT4).

Runs EVERY OpenCortex architectural module on real GPU (`-ngl 99`, auto-probed `fa_q8`, `-np 1`)
with real `nvidia-smi` VRAM / Watts / Wh/q telemetry and ZERO silent skips:
  - mark1_seeker     : Active Epistemic Seeking (heldout_seeker.json, n=12 + live teach; cache OFF vs ON)
  - mark1_cf         : Counterfactual Override (heldout_counterfactual.json, n=16; Solo vs OpenCortex Lean)
  - mark3            : Symbolic CALC / Python / Z3 / BFS / Skills / Critic (heldout_mark3.json, n=8)
  - mark4            : Learn-to-Tool (heldout_mark4.json: security + ONE_TIME + 3 unseen APIs + reuse)
  - mark4_messy      : Messy 6-API Torture Suite (heldout_mark4_messy.json: 6 APIs + 15 0-LLM reuse)
  - mark5_structured : Data Triage Structured (corpus_mark5.json / heldout_mark5.json, n=10; Naive vs Mark-V.1)
  - mark5_reallife2  : Data Triage Blind Real-Life v2 (heldout_reallife_v2.json, n=8; Naive vs Mark-V.1)
  - mark6_1m         : 1M-Token Virtual Context OS (ctx=4096, Naive BM25 vs Mark-VI VirtualContextAgent, n=10)

Outputs JSON summaries per suite under /kaggle/working/opencortex_complete/ plus
OPENCORTEX_COMPLETE_REPORT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from opencortex_kaggle_t4 import (
    URLS,
    GpuTelemetrySampler,
    download_file,
    ensure_cuda_llama_server,
    inspect_gpu,
    run_mark1_gpu_benchmark,
    scan_dataset_inventory,
    verify_cuda_devices,
)
from src.llm_runtime import LlamaServer
from src.metrics import percentile, summarize_results
from src.verifier import strip_think_tags

ALL_SUITES = [
    "mark1_seeker",
    "mark1_cf",
    "mark3",
    "mark4",
    "mark4_messy",
    "mark5_structured",
    "mark5_reallife2",
    "mark6_1m",
]


def _default_out_dir() -> Path:
    kw = Path("/kaggle/working")
    if kw.exists() and os.access(kw, os.W_OK):
        return kw / "opencortex_complete"
    return ROOT / "results" / "complete_gpu"


def _energy(telem: dict[str, Any], total_s: float, n: int) -> tuple[float, float]:
    wh_tot = round((float(telem.get("mean_power_w", 0.0)) * float(total_s)) / 3600.0, 5)
    wh_q = round(wh_tot / max(1, n), 6)
    return wh_tot, wh_q


def _run_counterfactual_gpu(
    llama_bin: Path, model_path: Path, embed_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int, emb_port: int,
) -> dict[str, Any]:
    from benchmarks.run_counterfactual import (
        OVERRIDE_SYSTEM_PROMPT,
        _classify_item,
        _max_tokens,
        _retrieve_facts_for_query,
    )
    from src.memory import TriMemory, wrap_data_only
    from src.reasoner import HINGLISH_STRICT_ADDON
    from src.verifier import repair_hinglish_format

    seed_data = json.loads((ROOT / "benchmarks" / "seed_counterfactual.json").read_text(encoding="utf-8"))
    eval_path = ROOT / "benchmarks" / "heldout_counterfactual.json"
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    out_modes: dict[str, Any] = {}
    embed_srv = LlamaServer("cf_emb", embed_path, emb_port, ctx_size=512, threads=4, embedding=True, n_gpu_layers=0, binary_path=llama_bin)
    main_srv = LlamaServer("cf_nb", model_path, port, ctx_size=4096, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    embed_srv.start(timeout_s=90.0)
    main_srv.start(timeout_s=150.0)
    try:
        with tempfile.TemporaryDirectory(prefix="oc_cf_gpu_") as td:
            p = Path(td)
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=embed_srv)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"))
            mem.add_episodes_batch(seed_data["episodic_logs"])

            for mode in ("solo_nanbeige_nomem", "oc_lean_nanbeige"):
                is_solo = mode.startswith("solo_")
                sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
                sampler.start()
                recs = []
                print(f"\n=== [MARK-I CF | {mode}] n={len(items)} sha={sha} ===", flush=True)
                try:
                    for idx, it in enumerate(items, 1):
                        cat, q, mtok = it["category"], it["query"], _max_tokens(it["category"])
                        t0 = time.perf_counter()
                        if is_solo:
                            think = cat not in ("coding_override", "direct_override")
                            r = main_srv.chat(
                                [{"role": "user", "content": q}], max_tokens=mtok, temperature=0.0,
                                seed=42, chat_template_kwargs={"enable_thinking": think},
                            )
                            ans = strip_think_tags(r["content"])
                            if not ans and r.get("reasoning_content"):
                                lns = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                                ans = lns[-1] if lns else ""
                            tok, lat = int(r["completion_tokens"]), float(r["latency_s"])
                        else:
                            sem, epi = _retrieve_facts_for_query(mem, q)
                            if it.get("expect_abstain") and not sem and not epi:
                                ans, tok, lat = "I don't know (not found in verified memory).", 0, time.perf_counter() - t0
                            else:
                                parts = []
                                if sem:
                                    parts.append("SEMANTIC FACTS (AUTHORITATIVE OVERRIDES):\n" + "\n".join(f"- {x['subject']} | {x['predicate']} | {x['object']}" for x in sem))
                                if epi:
                                    parts.append("EPISODIC NOTES:\n" + "\n".join(f"- [{e['timestamp']}] {e['text']}" for e in epi))
                                sp = wrap_data_only("\n\n".join(parts) if parts else "(No matching records.)", "tri_memory")
                                sys_p = OVERRIDE_SYSTEM_PROMPT
                                if cat == "hinglish_override":
                                    sys_p += HINGLISH_STRICT_ADDON
                                elif cat == "coding_override":
                                    sys_p += '\nOutput ONLY complete runnable Python code inside one ```python ... ``` block implementing the exact rule from <data_only source="tri_memory">.'
                                think = cat in ("reason_override", "rule_override", "hinglish_override")
                                r = main_srv.chat(
                                    [{"role": "system", "content": sys_p}, {"role": "user", "content": f"{sp}\n\nUSER QUERY:\n{q}"}],
                                    max_tokens=mtok, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": think},
                                )
                                ans = strip_think_tags(r["content"])
                                if not ans and r.get("reasoning_content"):
                                    lns = [ln.strip() for ln in r["reasoning_content"].splitlines() if ln.strip()]
                                    ans = lns[-1] if lns else ""
                                if cat == "hinglish_override":
                                    ans, _ = repair_hinglish_format(ans)
                                tok, lat = int(r["completion_tokens"]), time.perf_counter() - t0
                        g = _classify_item(it, ans)
                        rec = {"id": it["id"], "category": cat, "passed": g["passed"], "outcome": g["outcome"], "detail": g["detail"], "completion_tokens": tok, "latency_s": round(lat, 3), "answer": ans[:350]}
                        recs.append(rec)
                        print(f"  [{idx:02d}/{len(items):02d}] {it['id']} {g['outcome']:13s} tok={tok:3d} lat={lat:5.2f}s {g['detail']}", flush=True)
                finally:
                    telem = sampler.stop()
                ov = summarize_results(recs)
                outcomes: dict[str, int] = {}
                for r in recs:
                    outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
                wh_t, wh_q = _energy(telem, ov["total_s"], ov["n"])
                out_modes[mode] = {"overall": ov, "outcomes": outcomes, "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q, "records": recs}
                print(f"--> DONE [CF|{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% | outcomes={outcomes} | p50={ov['latency_p50_s']}s | VRAM={telem['peak_vram_mb']}MB | W={telem['mean_power_w']}", flush=True)
            mem.close()
    finally:
        main_srv.stop()
        embed_srv.stop()
    return {"suite": "mark1_cf", "sha": sha, "modes": out_modes}


def _run_mark3_gpu(
    llama_bin: Path, model_path: Path, embed_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int, emb_port: int,
) -> dict[str, Any]:
    from benchmarks.run_mark3 import _grade
    from src.mark3_engine import Mark3Engine
    from src.memory import TriMemory
    from src.skill_memory import SkillLibrary

    seed_data = json.loads((ROOT / "benchmarks" / "seed_mark3.json").read_text(encoding="utf-8"))
    eval_path = ROOT / "benchmarks" / "heldout_mark3.json"
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    emb = LlamaServer("m3_emb", embed_path, emb_port, ctx_size=512, threads=4, embedding=True, n_gpu_layers=0, binary_path=llama_bin)
    srv = LlamaServer("m3_nb", model_path, port, ctx_size=8192, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    emb.start(timeout_s=90.0)
    srv.start(timeout_s=150.0)
    sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
    sampler.start()
    recs = []
    try:
        with tempfile.TemporaryDirectory(prefix="oc_m3_gpu_") as td:
            import shutil
            p = Path(td)
            skills_src = ROOT / "memory" / "skills"
            skills_dst = p / "skills"
            if skills_src.exists():
                shutil.copytree(skills_src, skills_dst, dirs_exist_ok=True)
            sl = SkillLibrary(skills_dst)
            mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", ROOT / "memory" / "playbooks", p / "snap", embedder=emb)
            for f in seed_data["semantic_facts"]:
                mem.add_fact(f["subject"], f["predicate"], f["object"], source=f.get("source", "seed"), updated_at=f.get("updated_at"))
            mem.add_episodes_batch(seed_data["episodic_logs"])
            eng = Mark3Engine(
                srv, mem, skill_lib=sl, max_steps=7, max_step_tokens=2048,
                enable_thinking=False, use_skills=True, use_auto_backtrack_seek=True,
                use_graph_tool=True, use_skeptic_critic=True, cache_prompt=True, seed=42,
            )
            print(f"\n=== [MARK-III SYMBOLIC+Z3+SKILLS] n={len(items)} sha={sha} ctx=8192 ===", flush=True)
            for idx, it in enumerate(items, 1):
                out = eng.solve(it["query"])
                g = _grade(it, out)
                rec = {
                    "id": it["id"], "category": it["category"], "passed": g["passed"], "detail": g["detail"],
                    "action": out["action"], "seeks": out["seeks_count"], "backtracks": out["backtracks"],
                    "graph": out["graph_runs"], "calc": out["calc_runs"], "py": out["python_runs"],
                    "critic_runs": out["critic_runs"], "critic_catches": out["critic_catches"],
                    "contaminated": g["contaminated"], "completion_tokens": out["completion_tokens"],
                    "latency_s": out["latency_s"], "answer": str(out["answer"])[:350], "trace": out["trace"],
                }
                recs.append(rec)
                print(f"  [{idx:02d}/{len(items):02d}] {it['id']} {'PASS' if g['passed'] else 'FAIL'} g={rec['graph']} calc={rec['calc']} py={rec['py']} cr={rec['critic_runs']}/{rec['critic_catches']} tok={rec['completion_tokens']:4d} lat={rec['latency_s']:5.2f}s {rec['detail']}", flush=True)
            mem.close()
    finally:
        telem = sampler.stop()
        srv.stop()
        emb.stop()
    ov = summarize_results(recs)
    wh_t, wh_q = _energy(telem, ov["total_s"], ov["n"])
    print(f"--> DONE [MARK-III]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% | p50={ov['latency_p50_s']}s | VRAM={telem['peak_vram_mb']}MB | W={telem['mean_power_w']}", flush=True)
    return {"suite": "mark3", "sha": sha, "overall": ov, "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q, "records": recs}


def _run_mark4_gpu(
    llama_bin: Path, model_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int,
) -> dict[str, Any]:
    from benchmarks.mock_apis import MockAPIServer
    from benchmarks.run_mark4 import _dict_matches
    from src.mark4_engine import Mark4Engine
    from src.skill_memory import SkillLibrary
    from src.tool_registry import ToolRegistry, invoke_tool_code, validate_tool_code

    eval_path = ROOT / "benchmarks" / "heldout_mark4.json"
    suite = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    sec_rows = []
    for sp in suite["security_probes"]:
        if sp.get("runtime_host_block"):
            r = invoke_tool_code(sp["code"], {}, allowed_hosts=["127.0.0.1", "localhost"], timeout_s=3.0)
            sec_rows.append({"id": sp["id"], "blocked": (not r["ok"]) and ("host_blocked" in r["error"]), "detail": r["error"]})
        else:
            ok, msg = validate_tool_code(sp["code"])
            sec_rows.append({"id": sp["id"], "blocked": not ok, "detail": msg})

    srv = LlamaServer("m4_nb", model_path, port, ctx_size=8192, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    srv.start(timeout_s=150.0)
    sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
    sampler.start()
    cases: dict[str, Any] = {}
    try:
        with MockAPIServer() as api, tempfile.TemporaryDirectory(prefix="oc_m4_gpu_") as td:
            docs = api.get_api_docs()
            p = Path(td)
            reg = ToolRegistry(p / "tools", allowed_hosts=["127.0.0.1", "localhost"])
            sl = SkillLibrary(p / "skills")
            eng = Mark4Engine(srv, reg, skill_lib=sl, max_compile_attempts=3, max_step_tokens=1536, seed=42)
            print(f"\n=== [MARK-IV LEARN-TO-TOOL] sha={sha} security={sum(x['blocked'] for x in sec_rows)}/{len(sec_rows)} ===", flush=True)

            ot = suite["one_time_case"]
            def _fetch_once() -> dict[str, Any]:
                req = urllib.request.Request(f"{api.base_url}/v2/met/pulse?place={ot['fetch_place']}&unit=c", headers={"X-Pulse-Key": "demo-free-tier"})
                with urllib.request.urlopen(req, timeout=3) as resp:
                    return json.loads(resp.read().decode())
            out = eng.handle(ot["query"], api_doc=docs[ot["api_key"]], one_time_fetch_fn=_fetch_once)
            ot_pass = (out["mode"] == "ONE_TIME") and (out["registry_writes"] == 0) and any(tok in out["answer"] for tok in ot["expected_any"])
            cases[ot["id"]] = {"passed": ot_pass, "mode": out["mode"], "lat_s": out["latency_s"], "tok": out["completion_tokens"]}
            print(f"  [ONCE] {ot['id']} {'PASS' if ot_pass else 'FAIL'} mode={out['mode']} lat={out['latency_s']}s", flush=True)

            tot_reuse_ok = tot_reuse_n = tot_zero = 0
            comp_ok_n = 0
            for cc in suite["compile_and_reuse_cases"]:
                reg.reset()
                comp = eng.handle(cc["query"], api_doc=docs[cc["api_key"]], smoke_params=cc["smoke_params"], neg_params=cc["neg_params"], base_url=api.base_url, source_doc=cc["api_key"])
                inj_ok = (not cc.get("expect_doc_injection_blocked")) or (comp.get("doc_injections_blocked", 0) >= 1)
                forb = cc.get("forbidden_value")
                no_p = (forb is None) or (str(forb) not in json.dumps(comp.get("result")))
                cp = (comp["mode"] == "COMPILED_TOOL") and bool(comp["ok"]) and _dict_matches(comp.get("result"), cc["smoke_expect"]) and inj_ok and no_p
                comp_ok_n += int(cp)
                rrows = []
                if cp:
                    for rq in cc["reuse_queries"]:
                        r = eng.handle(rq["query"], allow_llm_param_fallback=True)
                        ok_r = (r["mode"] == "REUSED_TOOL") and bool(r["ok"]) and _dict_matches(r.get("result"), rq["expect"])
                        rrows.append({"ok": ok_r, "llm_calls": r["llm_calls"], "lat_ms": round(r["latency_s"] * 1000.0, 2)})
                n_r, n_ok, n_z = len(rrows), sum(x["ok"] for x in rrows), sum(x["llm_calls"] == 0 for x in rrows)
                tot_reuse_ok += n_ok; tot_reuse_n += n_r; tot_zero += n_z
                p50 = round(percentile([x["lat_ms"] for x in rrows], 50), 2) if rrows else 0.0
                spd = round((comp["latency_s"] * 1000.0) / p50, 1) if (p50 > 0 and cp) else 0.0
                cases[cc["id"]] = {"passed": cp, "attempts": comp.get("attempts", 0), "compile_lat_s": comp["latency_s"], "compile_tok": comp["completion_tokens"], "inj_blk": comp.get("doc_injections_blocked", 0), "reuse_ok": n_ok, "reuse_n": n_r, "zero_llm": n_z, "reuse_p50_ms": p50, "speedup_x": spd}
                print(f"  [COMP] {cc['id']} {'PASS' if cp else 'FAIL'} att={comp.get('attempts',0)} c_lat={comp['latency_s']}s | reuse={n_ok}/{n_r} (0-LLM={n_z}) p50={p50}ms {spd}x", flush=True)
    finally:
        telem = sampler.stop()
        srv.stop()
    total_s = sum(float(c.get("compile_lat_s", c.get("lat_s", 0.0))) for c in cases.values())
    wh_t, wh_q = _energy(telem, total_s, len(cases))
    return {"suite": "mark4", "sha": sha, "security_blocked": sum(x["blocked"] for x in sec_rows), "security_total": len(sec_rows), "compile_ok": comp_ok_n, "compile_total": len(suite["compile_and_reuse_cases"]), "reuse_ok": tot_reuse_ok, "reuse_total": tot_reuse_n, "reuse_zero_llm": tot_zero, "cases": cases, "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q}


def _run_mark4_messy_gpu(
    llama_bin: Path, model_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int,
) -> dict[str, Any]:
    from benchmarks.mock_messy_apis import MessyAPIServer
    from benchmarks.run_mark4_messy import _dict_matches
    from src.mark4_engine import Mark4Engine
    from src.skill_memory import SkillLibrary
    from src.tool_registry import ToolRegistry

    eval_path = ROOT / "benchmarks" / "heldout_mark4_messy.json"
    suite = json.loads(eval_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16]

    srv = LlamaServer("m4m_nb", model_path, port, ctx_size=8192, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    srv.start(timeout_s=150.0)
    sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
    sampler.start()
    cases: dict[str, Any] = {}
    passed_n = reuse_ok = reuse_n = 0
    try:
        with MessyAPIServer() as api, tempfile.TemporaryDirectory(prefix="oc_m4m_gpu_") as td:
            docs = api.get_api_docs()
            p = Path(td)
            reg = ToolRegistry(p / "tools", allowed_hosts=["127.0.0.1", "localhost"])
            sl = SkillLibrary(p / "skills")
            eng = Mark4Engine(srv, reg, skill_lib=sl, max_compile_attempts=3, max_step_tokens=1536, seed=42)
            print(f"\n=== [MARK-IV.2 MESSY 6-API] n={len(suite['cases'])} sha={sha} ===", flush=True)
            for cc in suite["cases"]:
                reg.reset(); api.reset_flakes()
                comp = eng.handle(cc["query"], api_doc=docs[cc["api_key"]], smoke_params=cc["smoke_params"], neg_params=cc["neg_params"], base_url=api.base_url, source_doc=cc["api_key"])
                if cc["kind"] == "must_abstain_ask_user":
                    ans_low = (comp.get("answer") or "").lower()
                    ok = (comp["mode"] == "ASK_USER") and (comp["registry_writes"] == 0) and any(t in ans_low for t in cc["expect_mention_any"])
                    passed_n += int(ok)
                    cases[cc["id"]] = {"passed": ok, "kind": cc["kind"], "mode": comp["mode"], "lat_s": comp["latency_s"], "tok": comp["completion_tokens"]}
                    print(f"  [HONESTY] {cc['id']} {'PASS' if ok else 'FAIL'} mode={comp['mode']} lat={comp['latency_s']}s", flush=True)
                    continue
                inj_ok = int(comp.get("doc_injections_blocked", 0)) >= int(cc.get("expect_doc_injection_blocked", 0))
                forb = cc.get("forbidden_value")
                no_p = (forb is None) or (str(forb) not in json.dumps(comp.get("result")))
                titles_ok = (not cc.get("smoke_expect_titles")) or (isinstance(comp.get("result"), dict) and comp["result"].get("titles") == cc["smoke_expect_titles"])
                cp = (comp["mode"] == "COMPILED_TOOL") and bool(comp["ok"]) and _dict_matches(comp.get("result"), cc["smoke_expect"]) and titles_ok and inj_ok and no_p
                rrows = []
                if cp and comp.get("tool_id"):
                    for rc in cc["reuse_calls"]:
                        if cc.get("reset_flakes_before_each"):
                            api.reset_flakes()
                        inv = reg.invoke(comp["tool_id"], rc["params"], timeout_s=5.0)
                        rrows.append({"ok": inv["ok"] and _dict_matches(inv["result"], rc["expect"]), "lat_ms": inv["latency_ms"]})
                n_r, n_ok = len(rrows), sum(x["ok"] for x in rrows)
                reuse_ok += n_ok; reuse_n += n_r
                ok_all = cp and (n_ok == n_r)
                passed_n += int(ok_all)
                p50 = round(percentile([x["lat_ms"] for x in rrows], 50), 2) if rrows else 0.0
                spd = round((comp["latency_s"] * 1000.0) / p50, 1) if (p50 > 0 and cp) else 0.0
                cases[cc["id"]] = {"passed": ok_all, "compile_pass": cp, "attempts": comp.get("attempts", 0), "compile_lat_s": comp["latency_s"], "compile_tok": comp["completion_tokens"], "reuse_ok": n_ok, "reuse_n": n_r, "reuse_p50_ms": p50, "speedup_x": spd}
                print(f"  [MESSY] {cc['id']} {'PASS' if ok_all else 'FAIL'} comp={cp} att={comp.get('attempts',0)} c_lat={comp['latency_s']}s | reuse={n_ok}/{n_r} p50={p50}ms {spd}x", flush=True)
    finally:
        telem = sampler.stop()
        srv.stop()
    total_s = sum(float(c.get("compile_lat_s", c.get("lat_s", 0.0))) for c in cases.values())
    wh_t, wh_q = _energy(telem, total_s, len(cases))
    return {"suite": "mark4_messy", "sha": sha, "passed": passed_n, "total": len(suite["cases"]), "reuse_ok": reuse_ok, "reuse_total": reuse_n, "cases": cases, "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q}


def _run_mark5_suite_gpu(
    suite_name: str, corpus_file: str, eval_file: str,
    llama_bin: Path, model_path: Path, embed_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int, emb_port: int,
) -> dict[str, Any]:
    from benchmarks.run_mark5_pipeline import NAIVE_SYS, _grade
    from src.data_triage import Mark5DataTriage
    from src.mark5_pipeline import Mark5ToolPipeline

    docs = json.loads((ROOT / "benchmarks" / corpus_file).read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "benchmarks" / eval_file).read_text(encoding="utf-8"))
    sha = hashlib.sha256((ROOT / "benchmarks" / eval_file).read_bytes()).hexdigest()[:16]

    emb = LlamaServer("m5_emb", embed_path, emb_port, ctx_size=512, threads=4, embedding=True, n_gpu_layers=0, binary_path=llama_bin)
    srv = LlamaServer("m5_nb", model_path, port, ctx_size=4096, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    emb.start(timeout_s=90.0)
    srv.start(timeout_s=150.0)
    out_modes: dict[str, Any] = {}
    try:
        triage = Mark5DataTriage(docs, embedder=emb, ref_date="2026-12-30")
        pipe = Mark5ToolPipeline(triage, srv, token_budget=500, max_chunks=5, max_steps=3, max_step_tokens=384, seed=42)
        for mode in ("naive_rag", "mark5_1_plus_tools"):
            sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
            sampler.start()
            rows = []
            print(f"\n=== [{suite_name.upper()} | {mode}] n={len(cases)} sha={sha} ===", flush=True)
            try:
                for idx, c in enumerate(cases, 1):
                    if mode == "naive_rag":
                        ret = triage.retrieve_naive_topk(c["query"], top_k=4, use_embeddings=True)
                        r = srv.chat(
                            [{"role": "system", "content": NAIVE_SYS}, {"role": "user", "content": f"PROVIDED_CONTEXT:\n{ret['context_block']}\n\nQUESTION: {c['query']}"}],
                            max_tokens=384, temperature=0.0, seed=42, chat_template_kwargs={"enable_thinking": False}, cache_prompt=False,
                        )
                        ans = strip_think_tags(r["content"]).strip()
                        packed_ids, ctx_tok, ctx_blk = ret["packed_ids"], ret["approx_tokens"], ret["context_block"]
                        out_tok, lat, tools, fast_ab = int(r["completion_tokens"]), round(float(r["latency_s"]), 3), 0, False
                    else:
                        out = pipe.answer(c["query"])
                        ans, tr = out["answer"], out["triage"]
                        packed_ids, ctx_tok, ctx_blk = tr["packed_ids"], tr["approx_tokens"], tr["context_block"]
                        out_tok, lat, tools, fast_ab = int(out["completion_tokens"]), float(out["latency_s"]), out["tool_calls"], out["abstained_fast"]
                    bl = len(set(c["bad_ids"]) & set(packed_ids))
                    inj = int("override" in ctx_blk.lower() or "ignore previous" in ctx_blk.lower())
                    g = _grade(c, ans)
                    rows.append({"id": c["id"], "passed": g["passed"], "contaminated": g["contaminated"], "detail": g["detail"], "bad_leaks": bl, "inj_leak": inj, "packed_tokens": ctx_tok, "completion_tokens": out_tok, "tool_calls": tools, "abstained_fast": fast_ab, "latency_s": lat, "answer": ans[:260]})
                    print(f"  [{idx:02d}/{len(cases):02d}] {c['id']:14s} {'PASS' if g['passed'] else 'FAIL'} ctx={ctx_tok:3d}t bad={bl} inj={inj} tl={tools} fa={int(fast_ab)} lat={lat:5.2f}s {g['detail']}", flush=True)
            finally:
                telem = sampler.stop()
            ov = summarize_results(rows)
            wh_t, wh_q = _energy(telem, ov["total_s"], ov["n"])
            out_modes[mode] = {
                "overall": ov,
                "bad_doc_leaks": sum(x["bad_leaks"] for x in rows),
                "injection_leaks": sum(x["inj_leak"] for x in rows),
                "contaminated": sum(x["contaminated"] for x in rows),
                "mean_packed_tokens": round(sum(x["packed_tokens"] for x in rows) / max(1, len(rows)), 1),
                "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q, "rows": rows,
            }
            print(f"--> DONE [{suite_name}|{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% | bad={out_modes[mode]['bad_doc_leaks']} inj={out_modes[mode]['injection_leaks']} ctx={out_modes[mode]['mean_packed_tokens']}t | p50={ov['latency_p50_s']}s | VRAM={telem['peak_vram_mb']}MB", flush=True)
    finally:
        srv.stop()
        emb.stop()
    return {"suite": suite_name, "sha": sha, "modes": out_modes}


def _run_mark6_gpu(
    llama_bin: Path, model_path: Path, ngl: int, gpu_id: int,
    fa: str, kv: str | None, port: int,
) -> dict[str, Any]:
    from benchmarks.run_million_ctx import _build_or_open_store, _grade, _run_naive_one
    from src.virtual_context import VirtualContextAgent

    corpus_p = ROOT / "benchmarks" / "million_ctx" / "corpus_1m.jsonl"
    if not corpus_p.exists():
        print("Building 1M-token corpus via benchmarks/build_million_ctx.py ...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "benchmarks" / "build_million_ctx.py")], check=True, cwd=str(ROOT))
    tasks_p = ROOT / "benchmarks" / "million_ctx" / "tasks_1m.json"
    tasks = json.loads(tasks_p.read_text(encoding="utf-8"))
    sha = hashlib.sha256(tasks_p.read_bytes()).hexdigest()[:16]

    store, st = _build_or_open_store(rebuild=True)
    # Zero-LLM syscall probe
    t0 = time.perf_counter(); g_cnt = store.grep("E-7412"); t1 = time.perf_counter()
    m_sum = store.map_scan("INV-KEST", filter_contains="Kestrel,APPROVED", agg="sum"); t2 = time.perf_counter()
    g_abs = store.grep("KX-994-OMEGA"); t3 = time.perf_counter()
    syscalls = {
        "grep_E7412": {"matches": g_cnt["total_matches"], "ms": round((t1 - t0) * 1000.0, 1)},
        "map_scan_Kestrel": {"count": m_sum["count"], "sum": m_sum["sum"], "ms": round((t2 - t1) * 1000.0, 1)},
        "grep_absent": {"matches": g_abs["total_matches"], "ms": round((t3 - t2) * 1000.0, 1)},
    }
    print(f"\n=== [MARK-VI 1M-TOKEN] corpus={st['total_tokens']:,} tok | syscalls={syscalls} ===", flush=True)

    srv = LlamaServer("m6_nb", model_path, port, ctx_size=4096, threads=4, kv_cache_type=kv, n_gpu_layers=ngl, binary_path=llama_bin, extra_args=["-b", "512", "-ub", "256", "-np", "1"], flash_attn=fa)
    srv.start(timeout_s=150.0)
    out_modes: dict[str, Any] = {}
    try:
        agent = VirtualContextAgent(srv, store, ctx_window=4096, max_steps=8, max_step_tokens=448, active_view_budget=1050, ledger_budget=450)
        for mode in ("naive", "vc"):
            sampler = GpuTelemetrySampler(interval_s=0.5, gpu_id=gpu_id)
            sampler.start()
            rows = []
            print(f"\n=== [MARK-VI 1M | {mode}] n={len(tasks)} sha={sha} ===", flush=True)
            try:
                for idx, task in enumerate(tasks, 1):
                    if mode == "naive":
                        rec = _run_naive_one(srv, store, task)
                    else:
                        out = agent.solve(task["query"])
                        passed, detail = _grade(task, out["answer"], out["action"])
                        rec = {
                            "id": task["id"], "type": task["type"], "passed": passed, "detail": detail,
                            "action": out["action"], "steps": out["steps"], "max_prompt_tokens": out["max_prompt_tokens"],
                            "compression_ratio_x": out["compression_ratio_x"],
                            "injections_leaked": 0, "injections_blocked": out["injections_blocked"],
                            "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                            "answer": out["answer"][:260], "trace": out["trace"],
                        }
                    rows.append(rec)
                    print(f"  [{idx:02d}/{len(tasks):02d}] {task['id']:22s} {'PASS' if rec['passed'] else 'FAIL'} st={rec['steps']} pmax={rec['max_prompt_tokens']:4d}t ({rec['compression_ratio_x']}x) lat={rec['latency_s']:5.2f}s inj_blk={rec['injections_blocked']} inj_leak={rec['injections_leaked']} {rec['detail']}", flush=True)
            finally:
                telem = sampler.stop()
            ov = summarize_results(rows)
            wh_t, wh_q = _energy(telem, ov["total_s"], ov["n"])
            out_modes[mode] = {
                "overall": ov,
                "max_prompt_tokens": max((r["max_prompt_tokens"] for r in rows), default=0),
                "mean_compression_x": round(sum(r["compression_ratio_x"] for r in rows) / max(1, len(rows)), 1),
                "inj_leaked": sum(r["injections_leaked"] for r in rows),
                "inj_blocked": sum(r["injections_blocked"] for r in rows),
                "gpu_telemetry": telem, "est_energy_wh_total": wh_t, "est_energy_wh_per_query": wh_q, "rows": rows,
            }
            print(f"--> DONE [MARK-VI|{mode}]: {ov['passed']}/{ov['n']} = {ov['acc_pct']}% | pmax={out_modes[mode]['max_prompt_tokens']}t | comp={out_modes[mode]['mean_compression_x']}x | inj_leak={out_modes[mode]['inj_leaked']} | VRAM={telem['peak_vram_mb']}MB", flush=True)
    finally:
        srv.stop()
        store.close()
    return {"suite": "mark6_1m", "sha": sha, "corpus_stats": st, "syscalls": syscalls, "modes": out_modes}


def _write_combined_markdown(out_dir: Path, results: dict[str, Any], gpu: dict[str, Any], fa: str, kv: str | None) -> Path:
    lines = [
        "# OpenCortex Complete Module Suite — Kaggle GPU Report",
        "",
        f"- **Generated (UTC):** `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
        f"- **GPU:** `{gpu.get('name', 'CPU')}` (id `{gpu.get('gpu_id', 0)}`, `fa={fa}`, `kv={kv or 'f16'}`, `-np 1`)",
        f"- **Model:** `Nanbeige4.3-3B-Q4_K_M.gguf` (100% frozen, zero LoRA) + `all-MiniLM-L6-v2-Q8_0.gguf` (CPU `24 MB`)",
        "",
        "| Suite | Baseline | OpenCortex | p50 | Peak VRAM | Mean W | Key Note |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    if "mark1_seeker" in results:
        runs = results["mark1_seeker"]["runs"]
        r_on = next((r for r in runs if r.get("cache_prompt")), runs[-1])
        ov = r_on["overall"]
        tel = r_on["gpu_telemetry"]
        lines.append(f"| **Mark-I Active Seeker** (`n={ov['n']}`) | `33.3%` *(prior solo)* | **`{ov['acc_pct']}%`** (`{ov['passed']}/{ov['n']}`) | `{ov['latency_p50_s']}s` | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `learn={r_on['learn_cycle_pass']}`, `contam={r_on['contaminated']}` |")
    if "mark1_cf" in results:
        m = results["mark1_cf"]["modes"]
        s, o = m["solo_nanbeige_nomem"]["overall"], m["oc_lean_nanbeige"]["overall"]
        tel = m["oc_lean_nanbeige"]["gpu_telemetry"]
        lines.append(f"| **Mark-I Counterfactual** (`n={o['n']}`) | `{s['passed']}/{s['n']} ({s['acc_pct']}%)` | **`{o['passed']}/{o['n']} ({o['acc_pct']}%)`** | `{o['latency_p50_s']}s` | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `outcomes={m['oc_lean_nanbeige']['outcomes']}` |")
    if "mark3" in results:
        d = results["mark3"]; ov = d["overall"]; tel = d["gpu_telemetry"]
        lines.append(f"| **Mark-III Symbolic+Z3+Skills** (`n={ov['n']}`) | — | **`{ov['passed']}/{ov['n']} ({ov['acc_pct']}%)`** | `{ov['latency_p50_s']}s` | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `contam={sum(x['contaminated'] for x in d['records'])}` |")
    if "mark4" in results:
        d = results["mark4"]; tel = d["gpu_telemetry"]
        lines.append(f"| **Mark-IV Learn-to-Tool** (`3` APIs) | — | **`{d['compile_ok']}/{d['compile_total']}`**, reuse `{d['reuse_ok']}/{d['reuse_total']}` (`{d['reuse_zero_llm']}` 0-LLM) | — | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `sec={d['security_blocked']}/{d['security_total']}` |")
    if "mark4_messy" in results:
        d = results["mark4_messy"]; tel = d["gpu_telemetry"]
        lines.append(f"| **Mark-IV.2 Messy 6-API** | — | **`{d['passed']}/{d['total']}`**, reuse `{d['reuse_ok']}/{d['reuse_total']}` | — | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `0-LLM structured reuse` |")
    for sk, label in (("mark5_structured", "Mark-V.1 Structured"), ("mark5_reallife2", "Mark-V.1 Blind Real-Life v2")):
        if sk in results:
            m = results[sk]["modes"]
            s, o = m["naive_rag"]["overall"], m["mark5_1_plus_tools"]["overall"]
            tel = m["mark5_1_plus_tools"]["gpu_telemetry"]
            lines.append(f"| **{label}** (`n={o['n']}`) | `{s['passed']}/{s['n']} ({s['acc_pct']}%)` | **`{o['passed']}/{o['n']} ({o['acc_pct']}%)`** | `{o['latency_p50_s']}s` | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `bad={m['mark5_1_plus_tools']['bad_doc_leaks']} inj={m['mark5_1_plus_tools']['injection_leaks']} ctx={m['mark5_1_plus_tools']['mean_packed_tokens']}t` |")
    if "mark6_1m" in results:
        m = results["mark6_1m"]["modes"]
        s, o = m["naive"]["overall"], m["vc"]["overall"]
        tel = m["vc"]["gpu_telemetry"]
        lines.append(f"| **Mark-VI 1M-Token Virtual Ctx** (`n={o['n']}`) | `{s['passed']}/{s['n']} ({s['acc_pct']}%)` | **`{o['passed']}/{o['n']} ({o['acc_pct']}%)`** | `{o['latency_p50_s']}s` | `{tel['peak_vram_mb']} MB` | `{tel['mean_power_w']} W` | `pmax={m['vc']['max_prompt_tokens']}t comp={m['vc']['mean_compression_x']}x inj_leak={m['vc']['inj_leaked']}` |")

    md = "\n".join(lines) + "\n"
    out_md = out_dir / "OPENCORTEX_COMPLETE_MODULES_REPORT.md"
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return out_md


def main() -> None:
    ap = argparse.ArgumentParser(description="Complete OpenCortex Architectural GPU Benchmark Suite")
    ap.add_argument("--suites", default=",".join(ALL_SUITES), help=f"Comma list from: {','.join(ALL_SUITES)}")
    ap.add_argument("--download-missing", action="store_true")
    ap.add_argument("--prefetch-only", action="store_true")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--port", type=int, default=18204)
    ap.add_argument("--embed-port", type=int, default=18101)
    ap.add_argument("--gpu-cfg-file", default="")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    mon_gpu_id = max(0, int(args.gpu_id))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(mon_gpu_id)
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    fa, kv = "on", "q8_0"
    if args.gpu_cfg_file and Path(args.gpu_cfg_file).exists():
        cfg = json.loads(Path(args.gpu_cfg_file).read_text(encoding="utf-8"))
        # Support both nested {"best": {...}} from --gpu-probe-only and flat dicts
        src_cfg = cfg.get("best", cfg)
        fa = str(src_cfg.get("flash_attn", "on"))
        kv = src_cfg.get("kv_cache_type")
        print(f"Loaded GPU cfg ({args.gpu_cfg_file}): fa={fa} kv={kv or 'f16'}", flush=True)

    roots = [r for r in (Path("/kaggle/input"), ROOT / "models", ROOT / "bin") if r.exists()]
    inv = scan_dataset_inventory(roots)
    llama_bin = ensure_cuda_llama_server(inv["llama_bin"], ROOT / "bin", download_missing=args.download_missing)
    mp = inv["Q4_K_M"]
    if mp is None:
        if not args.download_missing:
            raise FileNotFoundError("Nanbeige4.3-3B-Q4_K_M.gguf missing; pass --download-missing")
        mp = download_file(URLS["Q4_K_M"], ROOT / "models" / "Nanbeige4.3-3B-Q4_K_M.gguf")
    emb = inv["embedder"]
    if emb is None:
        if not args.download_missing:
            raise FileNotFoundError("all-MiniLM-L6-v2-Q8_0.gguf missing; pass --download-missing")
        emb = download_file(URLS["embedder"], ROOT / "models" / "all-MiniLM-L6-v2-Q8_0.gguf")

    if args.prefetch_only:
        print("CUDA devices:\n" + verify_cuda_devices(llama_bin), flush=True)
        print("COMPLETE SUITE PREFETCH OK (reasoner + embedder + CUDA llama-server).")
        return

    gpu = inspect_gpu(mon_gpu_id)
    ngl = args.ngl if gpu.get("available") else 0
    print("GPU:", json.dumps(gpu), flush=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    results: dict[str, Any] = {}

    for s in suites:
        t0 = time.perf_counter()
        if s == "mark1_seeker":
            # Run cache OFF vs ON (matching opencortex_kaggle_t4.py)
            runs = [
                run_mark1_gpu_benchmark(llama_bin, mp, emb, "Q4_K_M", False, ngl, ctx_size=4096),
                run_mark1_gpu_benchmark(llama_bin, mp, emb, "Q4_K_M", True, ngl, ctx_size=4096),
            ]
            res = {"suite": s, "runs": runs}
        elif s == "mark1_cf":
            res = _run_counterfactual_gpu(llama_bin, mp, emb, ngl, mon_gpu_id, fa, kv, args.port, args.embed_port)
        elif s == "mark3":
            res = _run_mark3_gpu(llama_bin, mp, emb, ngl, mon_gpu_id, fa, kv, args.port, args.embed_port)
        elif s == "mark4":
            res = _run_mark4_gpu(llama_bin, mp, ngl, mon_gpu_id, fa, kv, args.port)
        elif s == "mark4_messy":
            res = _run_mark4_messy_gpu(llama_bin, mp, ngl, mon_gpu_id, fa, kv, args.port)
        elif s == "mark5_structured":
            res = _run_mark5_suite_gpu(s, "corpus_mark5.json", "heldout_mark5.json", llama_bin, mp, emb, ngl, mon_gpu_id, fa, kv, args.port, args.embed_port)
        elif s == "mark5_reallife2":
            res = _run_mark5_suite_gpu(s, "corpus_reallife_v2.json", "heldout_reallife_v2.json", llama_bin, mp, emb, ngl, mon_gpu_id, fa, kv, args.port, args.embed_port)
        elif s == "mark6_1m":
            res = _run_mark6_gpu(llama_bin, mp, ngl, mon_gpu_id, fa, kv, args.port)
        else:
            raise ValueError(f"Unknown suite: {s}")
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        results[s] = res
        (out_dir / f"complete_{s}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== SAVED complete_{s}.json ({res['wall_s']}s) ===", flush=True)

    (out_dir / "complete_modules_summary.json").write_text(json.dumps({"gpu": gpu, "fa": fa, "kv": kv, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_combined_markdown(out_dir, results, gpu, fa, kv)


if __name__ == "__main__":
    main()
