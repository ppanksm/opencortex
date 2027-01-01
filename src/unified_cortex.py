"""OpenCortex Unified Auto-Router — connects Mark-I, Mark-III, Mark-IV, Mark-V.1, and Mark-VI.

Design rule: deterministic gates first (0 LLM tokens, ~0 ms), every module does only
the job it is measurably best at:
  1. MARK4_TOOL          -> explicit api_doc compilation OR registered tool 0-LLM reuse
  2. MARK3_MEMORY_EXACT  -> exact taught SQLite entity / Tri-Memory recall / conflict checks
  3. MARK6_DOCS          -> loaded PagedContextStore archive (Mark-V.1 triage + Mark-VI Virtual Context OS)
  4. MARK3_SYMBOLIC_CODE -> math, percentages, Hinglish finance, Z3/constraints, coding (SymPy/Z3/Critic/Skills)
  5. SELF_CHAT           -> OpenCortex identity grounded strictly in OPENCORTEX_SELF.md
  6. CHAT_GENERAL        -> general conversation / world knowledge on frozen 3B (labeled weights_only)

Never invents web search, unverified memory, or hidden capabilities.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable

from .llm_runtime import LlamaServer
from .mark3_engine import Mark3Engine
from .mark4_engine import Mark4Engine
from .memory import TriMemory
from .skill_memory import SkillLibrary
from .symbolic_tools import extract_fallback_entities
from .tool_registry import ToolRegistry
from .verifier import strip_think_tags
from .virtual_context import PagedContextStore, VirtualContextAgent

_SELF_RE = re.compile(
    r"\b(who\s+are\s+you|what\s+are\s+you|tum\s+kaun|aap\s+kaun|your\s+(capabilities|limits|architecture|modules|scope|improvement)|"
    r"scope\s+of\s+improvement|opencortex|apne\s+baare|khud\s+ke\s+baare|what\s+can\s+you\s+do|kya\s+kar\s+sakte)\b",
    re.I,
)
_CODE_RE = re.compile(
    r"(```|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bwrite\s+(?:a\s+|an\s+)?(?:python|function|script|code|program|regex|sql)|"
    r"\b(algorithm|debug|refactor|traceback|syntaxerror|nameerror|unittest|pytest|leetcode)\b)",
    re.I,
)
_SYMBOLIC_MATH_RE = re.compile(
    r"(\bz3\b|\bsympy\b|\bunique\s+slot\b|\bconstraints?\b|\bsolve\s+for\b|\bequation\b|\bderivative\b|\bintegral\b|"
    r"\bfactorial\b|\bcombinator|\bprobability\b|\bgcd\b|\blcm\b|\bperimeter\b|\barea\s+of\b|\bvolume\s+of\b|"
    r"\d+\s*[\+\-\*/%^×÷]\s*\d+|\d+\s*%|\b(discount|gst|tax|interest|emi|profit|loss|rupaye|rs\.?|₹|ratio|percentage|average)\b)",
    re.I,
)
_MEMORY_CUE_RE = re.compile(
    r"\b(remember|recall|saved\s+fact|what\s+did\s+i\s+teach|maine\s+kya\s+bataya|yaad\s+hai|my\s+saved|tri[\-\s]?memory|conflict\s+between)\b",
    re.I,
)
_DOC_CUE_RE = re.compile(
    r"\b(doc|docs|document|documents|file|files|pdf|log|logs|archive|report|clause|page|pages|contract|loaded|"
    r"grep|count|sum|how\s+many|kitne\s+(?:baar|log|record|entries|match)|across\s+all|in\s+the\s+repo)\b",
    re.I,
)
_ID_RE = re.compile(r"\b[A-Za-z]{1,6}[-_][A-Za-z0-9]{1,8}(?:[-_][A-Za-z0-9]{1,8})?\b")


def route_query(
    query: str,
    *,
    has_api_doc: bool = False,
    tool_registry: ToolRegistry | None = None,
    memory: TriMemory | None = None,
    store: PagedContextStore | None = None,
) -> dict[str, Any]:
    """Deterministic zero-LLM router returning {route, reason, matched_tool, memory_entities}."""
    q = (query or "").strip()
    if not q:
        return {"route": "CHAT_GENERAL", "reason": "empty_query", "matched_tool": None, "memory_entities": []}

    # 1) Mark-IV: explicit API doc compile OR registered tool reuse
    if has_api_doc:
        return {"route": "MARK4_TOOL", "reason": "explicit_api_doc", "matched_tool": None, "memory_entities": []}
    if tool_registry is not None:
        mt = tool_registry.match_tool(q)
        if mt is not None:
            return {"route": "MARK4_TOOL", "reason": f"registered_tool:{mt['id']}", "matched_tool": mt["id"], "memory_entities": []}

    # 2) Mark-I/III exact Tri-Memory match (taught SQLite subject or explicit memory cue)
    mem_hits: list[str] = []
    if memory is not None:
        try:
            mem_hits = extract_fallback_entities(q, memory)
        except Exception:
            mem_hits = []
        if mem_hits:
            return {"route": "MARK3_MEMORY_EXACT", "reason": f"memory_subject:{mem_hits[0]}", "matched_tool": None, "memory_entities": mem_hits}
        if _MEMORY_CUE_RE.search(q):
            return {"route": "MARK3_MEMORY_EXACT", "reason": "memory_cue", "matched_tool": None, "memory_entities": []}

    # 3) Mark-V.1 / Mark-VI Virtual Context OS (only when archive DB actually has pages)
    if store is not None:
        try:
            st = store.stats()
            has_pages = int(st.get("pages", 0)) > 0
        except Exception:
            has_pages = False
        if has_pages:
            if _DOC_CUE_RE.search(q) and not _SELF_RE.search(q):
                return {"route": "MARK6_DOCS", "reason": "doc_cue_with_loaded_archive", "matched_tool": None, "memory_entities": []}
            # Check exact IDs (e.g. E-7412, Node-BGL-404) against archive via instant FTS/grep
            for cid in _ID_RE.findall(q)[:3]:
                if len(cid) >= 4:
                    try:
                        gr = store.grep(cid, max_matches=1)
                        if gr.get("total_matches", 0) > 0:
                            return {"route": "MARK6_DOCS", "reason": f"archive_id_hit:{cid}", "matched_tool": None, "memory_entities": []}
                    except Exception:
                        pass
            # Non-self, non-pure-code/math query with actual archive lexical hits
            if not _SELF_RE.search(q) and not _CODE_RE.search(q):
                try:
                    sr = store.search(q, k=2, budget_tokens=400)
                    if sr.get("pages"):
                        top_score = max(float(p.get("score", 0.0)) for p in sr["pages"])
                        if top_score > 0.0:
                            return {"route": "MARK6_DOCS", "reason": f"archive_lexical_hit:{top_score:.2f}", "matched_tool": None, "memory_entities": []}
                except Exception:
                    pass

    # 4) Mark-III Symbolic / Math / Z3 / Coding
    if _CODE_RE.search(q):
        return {"route": "MARK3_SYMBOLIC_CODE", "reason": "coding_cue", "matched_tool": None, "memory_entities": []}
    if _SYMBOLIC_MATH_RE.search(q):
        return {"route": "MARK3_SYMBOLIC_CODE", "reason": "symbolic_math_cue", "matched_tool": None, "memory_entities": []}

    # 5) Self-knowledge grounded in OPENCORTEX_SELF.md
    if _SELF_RE.search(q):
        return {"route": "SELF_CHAT", "reason": "self_identity_cue", "matched_tool": None, "memory_entities": []}

    # 6) General world knowledge / conversation on frozen 3B (honestly labeled weights_only)
    return {"route": "CHAT_GENERAL", "reason": "general_query_no_tool_doc_memory_hit", "matched_tool": None, "memory_entities": []}


class UnifiedOpenCortex:
    """Single entry-point orchestrating Mark-I through Mark-VI modules with honest provenance."""

    def __init__(
        self,
        server: LlamaServer,
        *,
        memory: TriMemory | None = None,
        skill_lib: SkillLibrary | None = None,
        tool_registry: ToolRegistry | None = None,
        store: PagedContextStore | None = None,
        self_card: str = "",
        ctx_window: int = 4096,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        mark3_max_steps: int = 5,
        mark6_max_steps: int = 6,
        seed: int = 42,
    ) -> None:
        self.server = server
        self.memory = memory
        self.skill_lib = skill_lib
        self.tool_registry = tool_registry
        self.store = store
        self.self_card = self_card or "You are OpenCortex, a concise, honest AI assistant."
        self.ctx_window = ctx_window
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.mark3_max_steps = mark3_max_steps
        self.mark6_max_steps = mark6_max_steps
        self.seed = seed

    def handle(
        self,
        query: str,
        *,
        history: list[dict[str, str]] | None = None,
        api_doc: str | None = None,
        smoke_params: dict[str, Any] | None = None,
        neg_params: dict[str, Any] | None = None,
        one_time_fetch_fn: Callable[[], dict[str, Any]] | None = None,
        base_url: str = "",
        ensure_memory_fn: Callable[[], TriMemory] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        decision = route_query(
            query,
            has_api_doc=bool(api_doc),
            tool_registry=self.tool_registry,
            memory=self.memory,
            store=self.store,
        )
        route = decision["route"]

        if route == "MARK4_TOOL" and self.tool_registry is not None:
            m4 = Mark4Engine(self.server, self.tool_registry, skill_lib=self.skill_lib, seed=self.seed)
            out = m4.handle(
                query,
                api_doc=api_doc,
                smoke_params=smoke_params,
                neg_params=neg_params,
                one_time_fetch_fn=one_time_fetch_fn,
                base_url=base_url,
            )
            ans = out.get("answer") or (f"Tool `{out.get('tool_id')}` -> {out.get('result')}" if out.get("ok") else f"Tool error: {out.get('error')}")
            return {
                "route": route,
                "route_reason": decision["reason"],
                "provenance": f"mark4:{out.get('mode')}",
                "answer": ans,
                "completion_tokens": int(out.get("completion_tokens", 0)),
                "latency_s": round(time.perf_counter() - t0, 3),
                "trace": [{"step": 1, "action": out.get("mode", "MARK4"), "summary": f"tool={out.get('tool_id','')} llm_calls={out.get('llm_calls',0)}"}],
                "raw": out,
            }

        if route == "MARK6_DOCS" and self.store is not None:
            agent = VirtualContextAgent(
                self.server,
                self.store,
                ctx_window=self.ctx_window,
                max_steps=self.mark6_max_steps,
                max_step_tokens=min(512, self.max_tokens),
                seed=self.seed,
            )
            out = agent.solve(query)
            return {
                "route": route,
                "route_reason": decision["reason"],
                "provenance": f"mark6_virtual_ctx:{out.get('corpus_tokens', 0)}t",
                "answer": out["answer"],
                "completion_tokens": int(out.get("completion_tokens", 0)),
                "latency_s": round(time.perf_counter() - t0, 3),
                "trace": out.get("trace", []),
                "raw": out,
            }

        if route in ("MARK3_MEMORY_EXACT", "MARK3_SYMBOLIC_CODE"):
            mem = self.memory
            if route == "MARK3_MEMORY_EXACT" and mem is None and ensure_memory_fn is not None:
                mem = ensure_memory_fn()
                self.memory = mem
            if mem is None:
                # Fallback lightweight ephemeral-free symbolic run using a tiny in-memory dummy? Keep honest: require TriMemory only if needed
                import tempfile
                from pathlib import Path
                from .config import PLAYBOOKS_DIR

                with tempfile.TemporaryDirectory(prefix="oc_auto_mem_") as td:
                    p = Path(td)
                    tmp_mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", PLAYBOOKS_DIR, p / "snap", embedder=None)
                    eng = Mark3Engine(
                        self.server, tmp_mem, skill_lib=self.skill_lib,
                        max_steps=self.mark3_max_steps, max_step_tokens=min(1024, max(512, self.max_tokens)),
                        enable_thinking=self.enable_thinking, use_skills=(self.skill_lib is not None),
                        use_auto_backtrack_seek=False, use_graph_tool=False,
                        use_skeptic_critic=True, seed=self.seed,
                    )
                    out = eng.solve(query)
                    tmp_mem.close()
            else:
                eng = Mark3Engine(
                    self.server, mem, skill_lib=self.skill_lib,
                    max_steps=self.mark3_max_steps, max_step_tokens=min(1024, max(512, self.max_tokens)),
                    enable_thinking=self.enable_thinking, use_skills=(self.skill_lib is not None),
                    use_auto_backtrack_seek=True, use_graph_tool=True,
                    use_skeptic_critic=True, seed=self.seed,
                )
                out = eng.solve(query)
            return {
                "route": route,
                "route_reason": decision["reason"],
                "provenance": f"mark3:{out.get('action')}",
                "answer": out["answer"],
                "completion_tokens": int(out.get("completion_tokens", 0)),
                "latency_s": round(time.perf_counter() - t0, 3),
                "trace": out.get("trace", []),
                "raw": out,
            }

        # SELF_CHAT or CHAT_GENERAL -> direct frozen 3B with honest provenance label
        sys_prompt = (
            "You are OpenCortex. Answer concisely and honestly in the user's language (English or Hinglish).\n"
            "Ground any answer about yourself strictly in the verified facts below:\n"
            f"{self.self_card}"
        ) if route == "SELF_CHAT" else (
            "You are OpenCortex (frozen Nanbeige4.3-3B-Q4_K_M). Answer concisely and honestly in the user's language (English or Hinglish). "
            "If you are uncertain about a specific fact, say you are not sure instead of guessing."
        )
        msgs = [{"role": "system", "content": sys_prompt}]
        if history:
            msgs.extend(history[-10:])
        msgs.append({"role": "user", "content": query})
        res = self.server.chat(
            msgs,
            max_tokens=self.max_tokens,
            temperature=0.2 if self.enable_thinking else 0.0,
            seed=self.seed,
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
            cache_prompt=True,
            timeout_s=420.0,
        )
        ans = strip_think_tags(res["content"] or "").strip()
        prov = "self_card_grounded" if route == "SELF_CHAT" else "frozen_weights_only (no matching tool/doc/memory)"
        return {
            "route": route,
            "route_reason": decision["reason"],
            "provenance": prov,
            "answer": ans,
            "completion_tokens": int(res["completion_tokens"]),
            "latency_s": round(time.perf_counter() - t0, 3),
            "trace": [{"step": 1, "action": route, "summary": f"reason={decision['reason']} pt={res.get('prompt_tokens',0)}"}],
            "raw": res,
        }
