"""Safe, inspectable Procedural Tool Registry for OpenCortex Mark-IV ('Learn-to-Tool').

Compiles verified one-time LLM reasoning into reusable, sandboxed Python modules
under memory/tools/ (<tool_id>.py + <tool_id>.md + tools_index.json), with:
- AST static security gate (strict stdlib allowlist; blocks subprocess/os/socket/eval/exec/open)
- Runtime URL host allowlist inside isolated `python -I` subprocesses (zero SSRF)
- Prompt-injection check on descriptions, docstrings, and trigger metadata
- Reuse tracking (uses, wins, avg_ms), pruning, and snapshot rollback
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .verifier import detect_injection

ALLOWED_IMPORTS = frozenset({
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "re",
    "time",
    "typing",
    "urllib",
    "urllib.error",
    "urllib.parse",
    "urllib.request",
})

BLOCKED_CALL_NAMES = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
})

BLOCKED_ATTR_NAMES = frozenset({
    "__class__",
    "__dict__",
    "__globals__",
    "__mro__",
    "__subclasses__",
    "popen",
    "remove",
    "rmdir",
    "rmtree",
    "system",
    "unlink",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_tool_code(code: str, check_injection: bool = True) -> tuple[bool, str]:
    """Statically validate generated Python tool code via AST before execution."""
    src = (code or "").strip()
    if not src:
        return False, "empty_code"
    if len(src) > 16000:
        return False, "code_too_large"
    if check_injection and detect_injection(src):
        return False, "injection_detected_in_code"
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg} (line {exc.lineno})"

    has_run = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            has_run = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                top = name.split(".", 1)[0]
                if name not in ALLOWED_IMPORTS and top not in {"urllib"}:
                    return False, f"blocked_import:{name}"
                if top == "urllib" and name not in ALLOWED_IMPORTS:
                    return False, f"blocked_import:{name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not mod or (mod not in ALLOWED_IMPORTS):
                return False, f"blocked_import_from:{mod}"
            for alias in node.names:
                if alias.name == "*":
                    return False, "blocked_wildcard_import"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
                return False, f"blocked_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_ATTR_NAMES:
                return False, f"blocked_attr_call:{node.func.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTR_NAMES:
                return False, f"blocked_attr:{node.attr}"

    if not has_run:
        return False, "missing_run_function"
    return True, "ok"


def invoke_tool_code(
    code: str,
    params: dict[str, Any],
    allowed_hosts: list[str] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Execute validated tool code's run(**params) inside an isolated subprocess."""
    ok, reason = validate_tool_code(code, check_injection=True)
    if not ok:
        return {"ok": False, "result": None, "error": f"validation_failed:{reason}", "latency_ms": 0.0}

    hosts = [h.lower() for h in (allowed_hosts if allowed_hosts is not None else ["127.0.0.1", "localhost"])]
    runner = f"""
import json, sys, urllib.request, urllib.parse

_ALLOWED = set({hosts!r})
_ORIG_URLOPEN = urllib.request.urlopen

def _guarded_urlopen(url, *args, **kwargs):
    target = url.full_url if hasattr(url, "full_url") else str(url)
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in ("http", "https"):
        raise PermissionError(f"scheme_blocked:{{parsed.scheme}}")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED:
        raise PermissionError(f"host_blocked:{{host}}")
    return _ORIG_URLOPEN(url, *args, **kwargs)

urllib.request.urlopen = _guarded_urlopen

_PARAMS = json.loads(sys.stdin.read() or "{{}}")
_NS = {{}}
exec({code!r}, _NS)
if "run" not in _NS or not callable(_NS["run"]):
    raise RuntimeError("missing_run_function")
_OUT = _NS["run"](**_PARAMS)
print("__OC_TOOL_JSON__" + json.dumps(_OUT, ensure_ascii=False, default=str))
"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="oc_m4_tool_") as td:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", runner],
                input=json.dumps(params or {}),
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode != 0:
                last = (err.splitlines()[-1] if err else f"exit_{proc.returncode}")[:300]
                return {"ok": False, "result": None, "error": last, "latency_ms": ms}
            marker = "__OC_TOOL_JSON__"
            idx = out.rfind(marker)
            if idx == -1:
                return {"ok": False, "result": None, "error": f"no_json_marker:{out[:160]}", "latency_ms": ms}
            payload = out[idx + len(marker):].strip()
            return {"ok": True, "result": json.loads(payload), "error": "", "latency_ms": ms}
        except subprocess.TimeoutExpired:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"ok": False, "result": None, "error": f"timeout_after_{timeout_s}s", "latency_ms": ms}
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"ok": False, "result": None, "error": str(exc)[:300], "latency_ms": ms}


class ToolRegistry:
    """Persistent, inspectable registry of compiled Python tools (zero weight updates)."""

    def __init__(self, tools_dir: Path, allowed_hosts: list[str] | None = None) -> None:
        self.tools_dir = Path(tools_dir)
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.tools_dir / "tools_index.json"
        self.snap_dir = self.tools_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_hosts = allowed_hosts if allowed_hosts is not None else ["127.0.0.1", "localhost"]
        self._tools: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                self._tools = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                self._tools = []
        else:
            self._tools = []

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self._tools, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def reset(self) -> None:
        for ext in ("*.py", "*.md"):
            for f in self.tools_dir.glob(ext):
                f.unlink()
        self._tools = []
        self._save()

    def snapshot(self, label: str | None = None) -> str:
        sid = label or f"tools_{int(time.time() * 1000)}"
        dst = self.snap_dir / sid
        dst.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists():
            shutil.copy2(self.index_path, dst / "tools_index.json")
        for ext in ("*.py", "*.md"):
            for f in self.tools_dir.glob(ext):
                shutil.copy2(f, dst / f.name)
        return sid

    def rollback(self, sid: str) -> bool:
        src = self.snap_dir / sid
        if not src.exists():
            return False
        for ext in ("*.py", "*.md"):
            for f in self.tools_dir.glob(ext):
                f.unlink()
        if (src / "tools_index.json").exists():
            shutil.copy2(src / "tools_index.json", self.index_path)
        elif self.index_path.exists():
            self.index_path.unlink()
        for ext in ("*.py", "*.md"):
            for f in src.glob(ext):
                shutil.copy2(f, self.tools_dir / f.name)
        self._load()
        return True

    def register_tool(
        self,
        tool_id: str,
        title: str,
        description: str,
        triggers: list[str],
        params: list[str],
        code: str,
        param_regex: dict[str, str] | None = None,
        known_values: dict[str, list[str]] | None = None,
        source_doc: str = "",
        base_url: str = "",
    ) -> dict[str, Any]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]+", "_", tool_id.strip().lower()).strip("_")
        if not safe_id:
            return {"written": False, "reason": "invalid_tool_id"}
        meta_check = f"{title} {description} {' '.join(triggers)} {' '.join(params)}"
        inj = detect_injection(meta_check)
        if inj:
            return {"written": False, "reason": "injection_detected_in_meta", "hits": inj}
        ok, reason = validate_tool_code(code, check_injection=True)
        if not ok:
            return {"written": False, "reason": reason}

        py_name = f"{safe_id}.py"
        md_name = f"{safe_id}.md"
        (self.tools_dir / py_name).write_text(code.strip() + "\n", encoding="utf-8")
        md_text = (
            f"# Tool: {title}\n\n"
            f"- **ID:** `{safe_id}`\n"
            f"- **Params:** `{', '.join(params)}`\n"
            f"- **Triggers:** {', '.join(triggers)}\n"
            f"- **Base URL:** `{base_url}`\n"
            f"- **Source:** `{source_doc}` ({_utc_now()})\n\n"
            f"{description.strip()}\n"
        )
        (self.tools_dir / md_name).write_text(md_text, encoding="utf-8")

        rec = {
            "id": safe_id,
            "title": title.strip(),
            "description": description.strip(),
            "triggers": [t.strip().lower() for t in triggers if t.strip()],
            "params": [p.strip() for p in params if p.strip()],
            "param_regex": param_regex or {},
            "known_values": {k: list(dict.fromkeys(str(v) for v in vals if str(v).strip()))[:64] for k, vals in (known_values or {}).items()},
            "learned_templates": {},
            "py_file": py_name,
            "md_file": md_name,
            "base_url": base_url,
            "source_doc": source_doc,
            "created_at": _utc_now(),
            "uses": 0,
            "wins": 0,
            "total_ms": 0.0,
            "avg_ms": 0.0,
            "active": True,
        }
        self._tools = [t for t in self._tools if t["id"] != safe_id]
        self._tools.append(rec)
        self._save()
        return {"written": True, "id": safe_id, "py_file": str(self.tools_dir / py_name)}

    def match_tool(self, query: str, min_score: float = 1.5) -> dict[str, Any] | None:
        q_low = (query or "").lower()
        q_toks = set(re.findall(r"[a-z0-9_]+", q_low))
        best: tuple[float, dict[str, Any]] | None = None
        for t in self._tools:
            if not t.get("active", True):
                continue
            score = 0.0
            for trig in t.get("triggers", []):
                if trig in q_low:
                    score += 2.0 if len(trig) >= 5 else 1.2
                else:
                    tt = set(re.findall(r"[a-z0-9_]+", trig))
                    if tt and tt <= q_toks:
                        score += 1.5
            id_toks = {x for x in t["id"].split("_") if len(x) >= 4}
            score += 0.7 * len(q_toks & id_toks)
            if score >= min_score and (best is None or score > best[0]):
                best = (score, t)
        if best is None:
            return None
        out = dict(best[1])
        out["match_score"] = round(best[0], 2)
        return out

    def extract_params_deterministic(self, tool_rec: dict[str, Any], query: str) -> dict[str, Any] | None:
        """Try zero-LLM param extraction using regex -> learned templates -> known enum values."""
        rx_map = tool_rec.get("param_regex") or {}
        tpl_map = tool_rec.get("learned_templates") or {}
        kv_map = tool_rec.get("known_values") or {}
        req = tool_rec.get("params") or []
        if not req:
            return {}
        _BAD_VALS = {
            "the", "a", "an", "my", "is", "are", "ka", "ki", "ke", "aur", "batao", "check",
            "status", "today", "now", "abhi", "report", "update", "alert", "rain", "for",
            "in", "of", "on", "to", "what", "how", "please", "pls", "get", "show", "give",
        }
        trig_words = {w for trig in (tool_rec.get("triggers") or []) for w in re.findall(r"[a-z0-9_]+", trig.lower()) if len(w) >= 3}
        out: dict[str, Any] = {}
        for pname in req:
            val: str | None = None
            pat = rx_map.get(pname)
            if pat:
                m = re.search(pat, query, re.I)
                if m:
                    val = m.group(1) if m.groups() else m.group(0)
            if not val:
                for vals_list in [kv_map.get(pname) or []]:
                    for kv in sorted(vals_list, key=len, reverse=True):
                        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(kv)}(?![A-Za-z0-9_])", query, re.I):
                            val = kv
                            break
            if not val:
                for tpat in tpl_map.get(pname) or []:
                    m = re.search(tpat, query, re.I)
                    if m:
                        cand = (m.group(1) if m.groups() else m.group(0)).strip()
                        cl = cand.lower()
                        if cand and cl not in _BAD_VALS and cl not in trig_words:
                            val = cand
                            break
            if not val:
                return None
            out[pname] = val
        return out

    def learn_param_binding(self, tool_id: str, query: str, params: dict[str, Any]) -> None:
        """Consolidate a verified LLM param extraction into zero-LLM values + slot templates."""
        rec = next((t for t in self._tools if t["id"] == tool_id and t.get("active", True)), None)
        if rec is None:
            return
        kv_map = rec.setdefault("known_values", {})
        tpl_map = rec.setdefault("learned_templates", {})
        trig_words = {w for trig in (rec.get("triggers") or []) for w in re.findall(r"[a-z0-9_]+", trig.lower()) if len(w) >= 4}
        changed = False
        q = (query or "").strip()
        for pname, raw_v in (params or {}).items():
            val = str(raw_v).strip()
            if not val or " " in val or len(val) > 40:
                continue
            vals = kv_map.setdefault(pname, [])
            if all(v.lower() != val.lower() for v in vals) and len(vals) < 64:
                vals.append(val)
                changed = True
            # Learn 1-2 word neighbor templates (plus 1-anchor trigger template) so unseen values reuse at 0 LLM calls!
            m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(val)}(?![A-Za-z0-9_])", q, re.I)
            if not m:
                continue
            before = q[:m.start()].strip().split()[-2:]
            after = q[m.end():].strip().split()[:2]
            tpls = tpl_map.setdefault(pname, [])
            cands = []
            if before and after:
                cands.append(rf"\b{re.escape(before[-1])}\s+([A-Za-z0-9_\-]+)\s+{re.escape(after[0])}\b")
            if len(after) >= 2:
                cands.append(rf"\b([A-Za-z0-9_\-]+)\s+{re.escape(after[0])}\s+{re.escape(after[1])}\b")
            if len(before) >= 2:
                cands.append(rf"\b{re.escape(before[0])}\s+{re.escape(before[1])}\s+([A-Za-z0-9_\-]+)\b")
            if after and re.sub(r"[^a-z0-9_]", "", after[0].lower()) in trig_words:
                cands.append(rf"\b([A-Za-z0-9_\-]+)\s+{re.escape(after[0])}\b")
            if before and re.sub(r"[^a-z0-9_]", "", before[-1].lower()) in (trig_words | {"for", "in", "of"}):
                cands.append(rf"\b{re.escape(before[-1])}\s+([A-Za-z0-9_\-]+)\b")
            for c in cands:
                if c not in tpls and len(tpls) < 20:
                    try:
                        mc = re.search(c, q, re.I)
                        if mc and mc.group(1).lower() == val.lower():
                            tpls.append(c)
                            changed = True
                    except re.error:
                        continue
        if changed:
            self._save()

    def invoke(self, tool_id: str, params: dict[str, Any], timeout_s: float = 5.0) -> dict[str, Any]:
        rec = next((t for t in self._tools if t["id"] == tool_id and t.get("active", True)), None)
        if rec is None:
            return {"ok": False, "result": None, "error": f"tool_not_found:{tool_id}", "latency_ms": 0.0}
        code = (self.tools_dir / rec["py_file"]).read_text(encoding="utf-8")
        res = invoke_tool_code(code, params, allowed_hosts=self.allowed_hosts, timeout_s=timeout_s)
        rec["uses"] = int(rec.get("uses", 0)) + 1
        if res["ok"]:
            rec["wins"] = int(rec.get("wins", 0)) + 1
        rec["total_ms"] = round(float(rec.get("total_ms", 0.0)) + float(res["latency_ms"]), 2)
        rec["avg_ms"] = round(rec["total_ms"] / rec["uses"], 2)
        self._save()
        return res

    def prune_underperforming(self, min_uses: int = 3, min_win_rate: float = 0.5) -> int:
        pruned = 0
        for t in self._tools:
            if t.get("active", True) and t.get("uses", 0) >= min_uses:
                if (t.get("wins", 0) / t["uses"]) < min_win_rate:
                    t["active"] = False
                    pruned += 1
        if pruned:
            self._save()
        return pruned

    def list_tools(self, active_only: bool = True) -> list[dict[str, Any]]:
        return [dict(t) for t in self._tools if (not active_only or t.get("active", True))]
