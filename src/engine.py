"""OpenCortex Execution Engine: FAST path, SLOW path, Sleep cycle, and ablation controls."""
from __future__ import annotations

import re
import time
from typing import Any

from .config import MODEL_PATHS, PORTS, OpenCortexConfig
from .llm_runtime import LlamaServer
from .memory import TriMemory, wrap_data_only
from .metrics import read_proc_memory_mb
from .orchestrator import Orchestrator
from .reasoner import Reasoner
from .sensory import SensoryCompressor
from .sleep_cycle import extract_triple, run_sleep_cycle
from .verifier import (
    detect_injection,
    detect_semantic_conflicts,
    sanitize_untrusted_text,
    verify_response,
)


def _chunk_long_text(text: str, chunk_chars: int = 380, overlap: int = 80) -> list[str]:
    """Split long context into overlapping chunks for working-memory needle retrieval."""
    s = text.strip()
    if len(s) <= chunk_chars:
        return [s] if s else []
    chunks = []
    step = max(1, chunk_chars - overlap)
    for start in range(0, len(s), step):
        c = s[start : start + chunk_chars].strip()
        if c:
            chunks.append(c)
        if start + chunk_chars >= len(s):
            break
    return chunks


def _extract_question_tail(text: str) -> str:
    """For long haystack + question prompts, isolate the trailing question."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        if "?" in ln or re.match(r"^(question|query|q)\s*:", ln, re.I):
            return ln
    return lines[-1] if lines else text[:200]


def _score_chunk_lexical(chunk: str, question: str) -> float:
    stop = {"the", "is", "are", "was", "were", "what", "when", "where", "who", "which", "how",
            "in", "on", "at", "of", "to", "for", "and", "or", "a", "an", "that", "this", "from",
            "with", "does", "did", "can", "text", "context", "above", "document", "question"}
    q_toks = {t for t in re.findall(r"[a-z0-9_\-]+", question.lower()) if len(t) >= 2 and t not in stop}
    if not q_toks:
        return 0.0
    c_toks = set(re.findall(r"[a-z0-9_\-]+", chunk.lower()))
    return len(q_toks & c_toks) / len(q_toks)


class OpenCortexEngine:
    """Decoupled cognitive architecture runtime."""

    def __init__(self, cfg: OpenCortexConfig | None = None, start_idle_servers: bool = True) -> None:
        self.cfg = cfg or OpenCortexConfig()
        self.embed_srv: LlamaServer | None = None
        self.sensory_srv: LlamaServer | None = None
        self.orch_srv: LlamaServer | None = None
        self.reasoner_srv: LlamaServer | None = None

        self.embed_srv = LlamaServer(
            name="embedder",
            model_path=MODEL_PATHS["embedder"],
            port=PORTS["embedder"],
            ctx_size=self.cfg.embed_ctx,
            threads=self.cfg.threads,
            embedding=True,
        )
        self.sensory_srv = LlamaServer(
            name="sensory",
            model_path=MODEL_PATHS["sensory"],
            port=PORTS["sensory"],
            ctx_size=self.cfg.sensory_ctx,
            threads=self.cfg.threads,
            kv_cache_type=self.cfg.kv_cache_type,
            extra_args=["-b", "256", "-ub", "128"],
        )
        self.orch_srv = LlamaServer(
            name="orchestrator",
            model_path=MODEL_PATHS["orchestrator"],
            port=PORTS["orchestrator"],
            ctx_size=self.cfg.orchestrator_ctx,
            threads=self.cfg.threads,
            kv_cache_type=self.cfg.kv_cache_type,
            extra_args=["-b", "256", "-ub", "128"],
        )
        reasoner_key = self.cfg.reasoner_backend
        self.reasoner_srv = LlamaServer(
            name=reasoner_key,
            model_path=MODEL_PATHS[reasoner_key],
            port=PORTS["reasoner"],
            ctx_size=self.cfg.reasoner_ctx,
            threads=self.cfg.threads,
            kv_cache_type=self.cfg.kv_cache_type,
            extra_args=["-b", "512", "-ub", "256"],
        )

        if start_idle_servers:
            self.start_idle()

        self.memory = TriMemory(
            semantic_db_path=self.cfg.semantic_db_path,
            episodic_index_path=self.cfg.episodic_index_path,
            episodic_meta_path=self.cfg.episodic_meta_path,
            playbooks_dir=self.cfg.playbooks_dir,
            snapshots_dir=self.cfg.snapshots_dir,
            embedder=self.embed_srv if self.cfg.use_memory else None,
        )
        self.sensory = SensoryCompressor(
            server=self.sensory_srv,
            max_tokens=self.cfg.sensory_max_tokens,
            seed=self.cfg.seed,
        )
        self.orchestrator = Orchestrator(
            server=self.orch_srv,
            max_tokens=self.cfg.orchestrator_max_tokens,
            seed=self.cfg.seed,
        )
        self.reasoner = Reasoner(
            server=self.reasoner_srv,
            backend_name=reasoner_key,
            max_tokens=self.cfg.reasoner_max_tokens,
            enable_thinking=self.cfg.reasoner_enable_thinking,
            on_demand=self.cfg.reasoner_on_demand,
            seed=self.cfg.seed,
        )

    def start_idle(self) -> None:
        if self.cfg.use_memory and self.embed_srv is not None:
            self.embed_srv.start()
        if self.cfg.use_sensory and self.sensory_srv is not None:
            self.sensory_srv.start()
        if self.cfg.use_orchestrator and self.orch_srv is not None:
            self.orch_srv.start()

    def stop_all(self) -> None:
        for srv in (self.reasoner_srv, self.orch_srv, self.sensory_srv, self.embed_srv):
            if srv is not None:
                srv.stop()
        self.memory.close()

    def memory_profile_mb(self) -> dict[str, Any]:
        """Measure real process RSS/HWM across Python + all llama-server processes."""
        py_mem = read_proc_memory_mb()
        servers = {}
        total_rss = py_mem["rss_mb"]
        total_peak = py_mem["hwm_mb"]
        for label, srv in (
            ("embedder", self.embed_srv),
            ("sensory", self.sensory_srv),
            ("orchestrator", self.orch_srv),
            ("reasoner", self.reasoner_srv),
        ):
            if srv is None:
                continue
            m = srv.memory_mb()
            servers[label] = {
                "running": srv.is_running,
                "rss_mb": round(m["rss_mb"], 1),
                "peak_hwm_mb": round(m["hwm_mb"], 1),
                "load_time_s": round(srv.load_time_s, 2),
            }
            total_rss += m["rss_mb"]
            total_peak += m["hwm_mb"]
        disk = self.memory.disk_overhead_mb()
        return {
            "python_rss_mb": round(py_mem["rss_mb"], 1),
            "python_hwm_mb": round(py_mem["hwm_mb"], 1),
            "servers": servers,
            "total_resident_rss_mb": round(total_rss, 1),
            "total_resident_rss_gb": round(total_rss / 1024.0, 3),
            "total_peak_hwm_mb": round(total_peak, 1),
            "total_peak_hwm_gb": round(total_peak / 1024.0, 3),
            "memory_files_disk_mb": disk,
        }

    def _pack_scratchpad(
        self,
        compressed_state: str,
        semantic_facts: list[dict[str, Any]],
        episodic_hits: list[dict[str, Any]],
        needle_chunks: list[str],
        intent: str,
    ) -> str:
        sections: list[str] = []
        if self.cfg.use_playbooks:
            pb = self.memory.get_relevant_playbooks(intent)
            if pb:
                sections.append(f"PROCEDURAL PLAYBOOK:\n{pb[:800]}")

        if compressed_state and self.cfg.use_sensory:
            sections.append(wrap_data_only(compressed_state, "sensory_state"))

        if semantic_facts:
            lines = []
            for f in semantic_facts:
                flag = " [CONFLICT]" if f.get("conflict_flag") else ""
                lines.append(f"- {f['subject']} | {f['predicate']} | {f['object']} (updated: {f['updated_at']}){flag}")
            sections.append(wrap_data_only("SEMANTIC FACTS:\n" + "\n".join(lines), "semantic_sqlite"))

        if episodic_hits:
            lines = [f"- [{ep.get('timestamp', '')}] {ep['text']} (sim={ep.get('score', 0)})" for ep in episodic_hits]
            sections.append(wrap_data_only("EPISODIC MEMORY:\n" + "\n".join(lines), "episodic_faiss"))

        if needle_chunks:
            sections.append(wrap_data_only("RELEVANT CONTEXT CHUNKS:\n" + "\n---\n".join(needle_chunks), "long_context"))

        return "\n\n".join(sections)

    def _retrieve_needle_chunks(self, raw_query: str, top_k: int = 3) -> list[str]:
        question = _extract_question_tail(raw_query)
        chunks = _chunk_long_text(raw_query)
        if len(chunks) <= top_k:
            return chunks
        # Combine lexical overlap + embedding cosine similarity when embedder is active
        lex_scores = [_score_chunk_lexical(c, question) for c in chunks]
        emb_scores = [0.0] * len(chunks)
        if self.cfg.use_memory and self.embed_srv is not None and self.embed_srv.is_running:
            import numpy as np
            vecs = self.memory._embed_normalized([question] + chunks)
            qv = vecs[0]
            cvs = vecs[1:]
            emb_scores = [float(np.dot(qv, cv)) for cv in cvs]
        combined = [(0.6 * ls + 0.4 * es, i, c) for i, (ls, es, c) in enumerate(zip(lex_scores, emb_scores, chunks))]
        combined.sort(key=lambda x: -x[0])
        selected = sorted(combined[:top_k], key=lambda x: x[1])
        return [sanitize_untrusted_text(c)[0] for _, _, c in selected]

    def _fast_reply(
        self,
        query: str,
        intent: str,
        semantic_facts: list[dict[str, Any]],
        episodic_hits: list[dict[str, Any]],
    ) -> str:
        if intent == "chat":
            return "Hello! Ready to help. Ask a question or say `Remember: <fact>` to save to memory."
        if intent == "memory_write":
            m = re.match(r"^\s*(?:remember|save|store|note|record)\s*[:\-]\s*(.+)$", query.strip(), re.I | re.S)
            payload = m.group(1).strip() if m else query.strip()
            if detect_injection(payload):
                return "Blocked: detected prompt injection pattern; not written to memory."
            triple = extract_triple(payload)
            if triple:
                res = self.memory.add_fact(triple[0], triple[1], triple[2], source="user_explicit")
                if res.get("written"):
                    c_note = " (conflict flagged with existing record)" if res.get("conflict") else ""
                    return f"Saved semantic fact: {triple[0]} | {triple[1]} | {triple[2]}{c_note}."
                return f"Fact not written ({res.get('reason')})."
            res = self.memory.add_episode(payload, source="user_explicit")
            return "Saved to episodic memory." if res.get("written") else f"Not saved ({res.get('reason')})."

        # Memory lookup
        if semantic_facts:
            conflicts = detect_semantic_conflicts(semantic_facts)
            if conflicts:
                parts = []
                for c in conflicts:
                    vals = " vs ".join(c["values"])
                    parts.append(f"Conflict detected in memory for {c['subject']} ({c['predicate']}): {vals}.")
                return " ".join(parts)
            top = semantic_facts[0]
            return f"{top['subject']} {top['predicate']} is {top['object']}."
        if episodic_hits:
            top = episodic_hits[0]
            return f"From episodic memory ({top.get('timestamp', 'unknown')}): {top['text']}"
        return "I don't know (not found in memory)."

    def _hinglish_deterministic_extract(
        self,
        query: str,
        semantic_facts: list[dict[str, Any]],
        episodic_hits: list[dict[str, Any]],
    ) -> str | None:
        """Optional deterministic extractor for simple Hinglish arithmetic / memory lookup."""
        # Only handles pure single-fact memory lookup when unconflicted and no arithmetic/question complexity
        if re.search(r"\d", query):
            return None
        if semantic_facts:
            conflicts = detect_semantic_conflicts(semantic_facts)
            if not conflicts:
                top = semantic_facts[0]
                return f"{top['subject']} ka {top['predicate']} {top['object']} hai.\nFINAL: {top['object']}"
        return None

    def query(
        self,
        raw_query: str,
        history: list[str] | None = None,
        force_path: str | None = None,
        force_intent: str | None = None,
        keep_reasoner_warm: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        query_inj = detect_injection(raw_query or "")

        # 1. Sensory / SSM state compression
        sensory_res = {"state": raw_query, "injection_hits": query_inj, "compressed_by_llm": False, "latency_s": 0.0, "completion_tokens": 0}
        if self.cfg.use_sensory and self.sensory_srv is not None:
            # For long contexts, keep tail question intact alongside compressed state
            sensory_res = self.sensory.compress(raw_query, history=history)

        # 2. Orchestrator routing (deterministic gate first, Qwen3-0.6B fallback)
        if force_path is not None:
            route = {
                "path": force_path,
                "intent": force_intent or ("reasoning" if force_path == "SLOW" else "memory_lookup"),
                "reason": "forced",
                "source": "forced",
                "latency_s": 0.0,
                "completion_tokens": 0,
            }
        else:
            route = self.orchestrator.route(
                raw_query=raw_query,
                use_deterministic_gate=self.cfg.use_deterministic_gate,
                use_orchestrator=self.cfg.use_orchestrator,
            )

        path = route["path"]
        intent = route["intent"]

        # 3. Tri-memory lookup
        semantic_facts: list[dict[str, Any]] = []
        episodic_hits: list[dict[str, Any]] = []
        needle_chunks: list[str] = []
        if self.cfg.use_memory and intent not in ("chat", "memory_write", "coding"):
            lookup_q = _extract_question_tail(raw_query) if intent == "needle" else raw_query
            semantic_facts = self.memory.query_semantic(lookup_q)
            episodic_hits = self.memory.query_episodic(
                lookup_q,
                top_k=self.cfg.episodic_top_k,
                min_score=self.cfg.episodic_min_score,
            )
        if intent == "needle" or len(raw_query) > 1200:
            needle_chunks = self._retrieve_needle_chunks(raw_query, top_k=3)

        # 4. Execute FAST or SLOW path
        completion_tokens = int(sensory_res.get("completion_tokens", 0)) + int(route.get("completion_tokens", 0))
        load_time_s = 0.0
        reasoner_used = False
        raw_answer = ""
        raw_reasoning = ""
        gen_tok_s = 0.0

        # Check optional Hinglish deterministic memory extractor
        if intent == "hinglish" and self.cfg.hinglish_deterministic_extractor and self.cfg.use_memory:
            det = self._hinglish_deterministic_extract(raw_query, semantic_facts, episodic_hits)
            if det is not None:
                raw_answer = det
                path = "FAST"

        if not raw_answer and path == "FAST":
            raw_answer = self._fast_reply(raw_query, intent, semantic_facts, episodic_hits)
            # If user says "no_verifier" ablation, skip abstention enforcement later
        elif not raw_answer:
            # SLOW path
            if self.cfg.use_reasoner and self.reasoner_srv is not None:
                reasoner_used = True
                scratchpad = self._pack_scratchpad(
                    compressed_state=sensory_res["state"],
                    semantic_facts=semantic_facts,
                    episodic_hits=episodic_hits,
                    needle_chunks=needle_chunks,
                    intent=intent,
                )
                r_out = self.reasoner.generate(
                    query=raw_query if intent != "needle" else _extract_question_tail(raw_query),
                    scratchpad=scratchpad,
                    intent=intent,
                    hinglish_strict_prompt=self.cfg.hinglish_strict_prompt,
                    hinglish_disable_thinking=self.cfg.hinglish_disable_thinking,
                )
                raw_answer = r_out["answer"]
                raw_reasoning = r_out.get("reasoning_content", "")
                completion_tokens += int(r_out.get("completion_tokens", 0))
                load_time_s = float(r_out.get("load_time_s", 0.0))
                gen_tok_s = float(r_out.get("predicted_per_second", 0.0))
                if self.cfg.reasoner_on_demand and not keep_reasoner_warm:
                    self.reasoner.sleep()
            else:
                # Reasoner disabled ablation: answer using fast lookup or tiny orchestrator
                if semantic_facts or episodic_hits:
                    raw_answer = self._fast_reply(raw_query, "memory_lookup", semantic_facts, episodic_hits)
                elif self.orch_srv is not None and self.orch_srv.is_running:
                    fb = self.orch_srv.chat(
                        messages=[{"role": "user", "content": raw_query}],
                        max_tokens=160,
                        temperature=0.0,
                        seed=self.cfg.seed,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                    raw_answer = fb["content"]
                    completion_tokens += int(fb.get("completion_tokens", 0))
                else:
                    raw_answer = "Reasoner unavailable."

        # 5. Verifier gate
        if self.cfg.use_verifier:
            v = verify_response(
                query=raw_query,
                raw_answer=raw_answer,
                semantic_facts=semantic_facts,
                episodic_hits=episodic_hits,
                intent=intent,
                query_injection_hits=query_inj,
                hinglish_format_repair=self.cfg.hinglish_format_repair,
                require_grounding_for_private=(intent == "memory_lookup"),
            )
            final_answer = v.answer
            flags = v.flags
            conflicts = v.conflicts
            inj_detected = v.injection_detected
            abstained = v.abstained
        else:
            final_answer = raw_answer
            flags = []
            conflicts = []
            inj_detected = False
            abstained = False

        total_latency_s = time.perf_counter() - t0
        return {
            "answer": final_answer,
            "raw_answer": raw_answer,
            "raw_reasoning": raw_reasoning,
            "path": path,
            "intent": intent,
            "route_source": route.get("source"),
            "route_reason": route.get("reason"),
            "reasoner_used": reasoner_used,
            "semantic_hits": len(semantic_facts),
            "episodic_hits": len(episodic_hits),
            "needle_chunks": len(needle_chunks),
            "sensory_compressed": bool(sensory_res.get("compressed_by_llm")),
            "verifier_flags": flags,
            "conflicts": conflicts,
            "injection_detected": inj_detected,
            "abstained": abstained,
            "latency_s": round(total_latency_s, 4),
            "load_time_s": round(load_time_s, 4),
            "completion_tokens": completion_tokens,
            "reasoner_tok_per_s": round(gen_tok_s, 2),
        }

    def sleep_cycle(self) -> dict[str, Any]:
        return run_sleep_cycle(self.memory)
