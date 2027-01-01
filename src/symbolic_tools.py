"""Formal symbolic prosthetics & Tri-Memory graph pathfinder for OpenCortex Mark-III.

Includes:
- Isolated Python 3 execution with SymPy + Z3 pre-imported (no network, temp dir, timeout)
- Exact SymPy helper (equations, simplify, factor, rational arithmetic)
- BFS multi-hop graph pathfinder over SQLite semantic triples (eliminates hop entity errors!)
- Self-repairing fallback entity extraction when SEEK returns 0 matches
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from collections import deque
from typing import Any

from .memory import TriMemory
from .verifier import detect_injection, detect_semantic_conflicts

_FORBIDDEN_RE = re.compile(
    r"\b(socket|urllib|requests|http|subprocess|shutil|ctypes|os\.system|os\.popen|open\s*\(\s*['\"](/|http))\b",
    re.IGNORECASE,
)

_PRO_PREAMBLE = (
    "import math, itertools, heapq, collections\n"
    "from fractions import Fraction\n"
    "from math import comb, perm, gcd, lcm, sqrt, ceil, floor, factorial\n"
    "try:\n"
    "    import sympy as sp\n"
    "    from sympy import symbols, Symbol, Eq, solve, simplify, expand, factor, Rational, diff, integrate\n"
    "except Exception:\n"
    "    pass\n"
    "try:\n"
    "    import z3\n"
    "    from z3 import Int, Ints, Real, Reals, Bool, Bools, Solver, And, Or, Not, Implies, Distinct, Sum, If, sat, unsat\n"
    "except Exception:\n"
    "    pass\n"
)


def exec_symbolic_python(code: str, timeout_s: float = 6.0) -> tuple[bool, str]:
    """Run Python 3 with SymPy + Z3 preloaded in an isolated temp directory."""
    src = (code or "").strip()
    if not src:
        return False, "empty_code"
    if _FORBIDDEN_RE.search(src):
        return False, "blocked_unsafe_import_or_io"
    full = f"{_PRO_PREAMBLE}\n# --- USER/MODEL SCRIPT ---\n{src}\n"
    with tempfile.TemporaryDirectory(prefix="oc_m3_py_") as td:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", full],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0:
                return True, (out[:800] if out else "(ok, no stdout)")
            return False, (err[-700:] if err else (out[-700:] if out else f"exit_{proc.returncode}"))
        except subprocess.TimeoutExpired:
            return False, f"timeout_after_{timeout_s}s"
        except Exception as exc:
            return False, f"exec_error:{exc}"


def extract_fallback_entities(query: str, memory: TriMemory) -> list[str]:
    """Find known SQLite semantic subjects mentioned anywhere inside the user query.

    Used by auto-backtracking SEEK when the LLM accidentally passes an attribute word
    (e.g. 'backup_vault') instead of the true root entity (e.g. 'Cluster Ganga').
    """
    q_low = (query or "").lower()
    seen: set[str] = set()
    hits: list[tuple[int, str]] = []
    for r in memory.get_all_facts(active_only=True):
        subj = str(r["subject"]).strip()
        sl = subj.lower()
        if len(sl) >= 4 and sl in q_low and sl not in seen:
            seen.add(sl)
            hits.append((len(sl), subj))
    # Longest exact entity match first
    hits.sort(key=lambda x: -x[0])
    return [h[1] for h in hits]


def graph_walk(memory: TriMemory, start_entity: str, target_predicate: str = "", max_hops: int = 4) -> dict[str, Any]:
    """Deterministic BFS multi-hop traversal over active SQLite semantic triples.

    Follows object -> subject edges up to max_hops, quarantine-checks injections,
    and flags any [CONFLICT] along visited nodes.
    """
    facts = [r for r in memory.get_all_facts(active_only=True) if not detect_injection(f"{r['subject']} {r['predicate']} {r['object']}")]
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for r in facts:
        by_subj.setdefault(str(r["subject"]).strip().lower(), []).append(r)

    start_low = (start_entity or "").strip().lower()
    # Match exact or substring fallback if possessive text passed
    roots = [start_low] if start_low in by_subj else [k for k in by_subj if len(k) >= 4 and k in start_low]
    if not roots:
        return {"found": False, "edges": [], "conflicts": [], "terminal_value": ""}

    visited_nodes: set[str] = set(roots)
    q: deque[tuple[str, int, list[dict[str, Any]]]] = deque((r, 0, []) for r in roots)
    collected_edges: list[dict[str, Any]] = []
    seen_edge_ids: set[int] = set()
    target_pred_low = (target_predicate or "").strip().lower()
    target_hits: list[dict[str, Any]] = []

    while q:
        node, depth, path = q.popleft()
        if depth >= max_hops:
            continue
        for edge in by_subj.get(node, []):
            eid = int(edge["id"])
            if eid not in seen_edge_ids:
                collected_edges.append(edge)
                seen_edge_ids.add(eid)
            new_path = path + [edge]
            if target_pred_low and (target_pred_low in edge["predicate"].lower() or edge["predicate"].lower() in target_pred_low):
                target_hits.append({"value": edge["object"], "path": new_path, "hops": depth + 1})
            nxt = str(edge["object"]).strip().lower()
            if nxt in by_subj and nxt not in visited_nodes:
                visited_nodes.add(nxt)
                q.append((nxt, depth + 1, new_path))

    conflicts = detect_semantic_conflicts(collected_edges)
    term = target_hits[0]["value"] if target_hits else (collected_edges[-1]["object"] if collected_edges else "")
    return {
        "found": bool(collected_edges),
        "edges": collected_edges,
        "target_hits": target_hits,
        "conflicts": conflicts,
        "terminal_value": term,
    }


def check_unit_and_decimal_hints(context_text: str, expr: str, query: str = "") -> list[str]:
    """Deterministic unit/decimal sanity checks before accepting a CALC result.

    Catches two recurring 3B failure modes generically without hardcoding tasks:
    1. Scaling/decimal slip: e.g. context states '1.5 kW' (no '1500' anywhere), expr uses '1500'.
    2. Rate-vs-duration time-unit mismatch: e.g. 'per_min'/'/min' with 'hours'/'_hours'
       without multiplying by 60 (or sec<->min *60, sec<->hr *3600, hr<->day *24).
    """
    src = f"{context_text}\n{query}"
    src_low = src.lower()
    expr_s = expr or ""
    hints: list[str] = []

    # 1) Check decimal * 1000 / decimal * 100 slip next to kilo/mega-like units (kW, kg, km, kWh, MB, etc.)
    ctx_nums = {float(m.replace(",", "")) for m in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", src)}
    expr_nums = [m for m in re.findall(r"(?<![A-Za-z0-9_\.])(\d+(?:\.\d+)?)(?![A-Za-z0-9_\.])", expr_s)]
    kilo_decimals = re.findall(r"\b(\d+\.\d+)\s*(?:kW|kWh|kg|km|kHz|kB|MB|GB|L|m)\b", src, re.I)
    seen_warn: set[str] = set()
    for ds in kilo_decimals:
        try:
            dval = float(ds)
        except ValueError:
            continue
        scaled_1000 = round(dval * 1000.0, 6)
        if scaled_1000 in ctx_nums:
            continue
        for es in expr_nums:
            try:
                eval_n = float(es)
            except ValueError:
                continue
            if abs(eval_n - scaled_1000) < 1e-6 and ds not in seen_warn:
                seen_warn.add(ds)
                hints.append(
                    f"[UNIT_CHECK] Context states '{ds}' (NOT '{es}'). Verify you did not accidentally multiply '{ds}' by 1000; retry CALC using '{ds}' if matching the original unit (e.g. kWh/kW)."
                )

    # 2) Rate vs duration time-unit mismatch (handles both prose and snake_case identifiers)
    has_per_min = bool(re.search(r"(?:/\s*min\b|(?:^|[\s_\-])per[_\s]+min(?:ute)?(?:$|[\s_\-\b])|_per_min\b)", src_low))
    has_per_sec = bool(re.search(r"(?:/\s*sec\b|(?:^|[\s_\-])per[_\s]+sec(?:ond)?(?:$|[\s_\-\b])|_per_sec\b|/s\b)", src_low))
    has_per_hr = bool(re.search(r"(?:/\s*h(?:r|our)?\b|(?:^|[\s_\-])per[_\s]+h(?:r|our)(?:$|[\s_\-\b])|_per_h(?:r|our)\b)", src_low))
    has_hours = bool(re.search(r"(?:(?:^|[\s_\-])hours?\b|(?:^|[\s_\-])hrs?\b|\bghante\b)", src_low))
    has_mins = bool(re.search(r"(?:(?:^|[\s_\-])minutes?\b|(?:^|[\s_\-])mins?\b)", src_low))
    has_days = bool(re.search(r"(?:(?:^|[\s_\-])days?\b|\bdin\b)", src_low))

    has_60 = bool(re.search(r"(?<!\d)60(?!\d)", expr_s))
    has_3600 = bool(re.search(r"(?<!\d)3600(?!\d)", expr_s))
    has_24 = bool(re.search(r"(?<!\d)24(?!\d)", expr_s))
    has_mul = "*" in expr_s

    if has_mul and has_per_min and has_hours and (not has_60) and (not has_3600):
        hints.append(
            "[UNIT_CHECK] Rate is per-minute while duration is in hours, but '* 60' is missing! Convert hours to minutes (* 60) and re-run CALC."
        )
    elif has_mul and has_per_sec and has_mins and (not has_60) and (not has_3600):
        hints.append(
            "[UNIT_CHECK] Rate is per-second while duration is in minutes, but '* 60' is missing! Convert minutes to seconds (* 60) and re-run CALC."
        )
    elif has_mul and has_per_sec and has_hours and (not has_3600) and (not has_60):
        hints.append(
            "[UNIT_CHECK] Rate is per-second while duration is in hours, but '* 3600' is missing! Convert hours to seconds (* 3600) and re-run CALC."
        )
    elif has_mul and has_per_hr and has_days and (not has_24):
        hints.append(
            "[UNIT_CHECK] Rate is per-hour while duration is in days, but '* 24' is missing! Convert days to hours (* 24) and re-run CALC."
        )
    return hints

