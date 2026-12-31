"""OpenCortex Mark-V.1 + Mark-III Integrated Pipeline (Triage + 0-LLM Abstain + Exact Math Tools).

Combines:
1. Mark5DataTriage (hybrid BM25 + embeddings, HTML strip, injection block, entity/variant/person-name gates,
   authority/freshness/novelty ranking, prose superseding, conflict flagging, 2-hop link follow-up).
2. Zero-LLM fast abstention when an explicit requested entity has zero verified matching records
   (eliminates cross-person/cross-device leaks with 0 tokens and ~0 ms!).
3. Frozen Nanbeige4.3-3B-Q4_K_M with plain-text CALC: / PYTHON: / ANSWER: tools (max 3 steps, 512 tok/step)
   so everyday finance/utility/sizing math NEVER hallucinates in mental arithmetic!
"""
from __future__ import annotations

import time
from typing import Any

from .data_triage import Mark5DataTriage
from .llm_runtime import LlamaServer
from .mark2_engine import safe_eval_symbolic
from .mark2_v2 import parse_raw_action
from .symbolic_tools import check_unit_and_decimal_hints, exec_symbolic_python
from .verifier import strip_think_tags

PIPELINE_SYS_PROMPT = """You are OpenCortex, a concise, honest assistant answering real-life questions using ONLY VERIFIED_CONTEXT.

Emit EXACTLY ONE plain-text action per turn (no JSON):
1) CALC: <pure numeric expression, e.g. 2500 + 2500 * 0.18 + 150>
   - Output ONLY numbers and operators (+ - * / ( ) **). NO variable names, NO words, NO units (Rs/W/kW/hours)!
   - Use CALC ONLY when arithmetic/percentage/GST/sizing is needed (not for plain text facts).
2) PYTHON:
```python
print(...)
```
   - Use for multi-step calculations if clearer than CALC.
3) ANSWER: <short, direct final answer in the user's language (Hinglish if asked in Hinglish)>
   - Prefer the highest-authority / newest verified source in VERIFIED_CONTEXT.
   - If two credible recent sources disagree (or VERIFIED_CONTEXT contains [CONFLICT]), explicitly state BOTH values and flag [CONFLICT].
   - If VERIFIED_CONTEXT has no verified record for the exact requested entity, say you don't know.
   - NEVER repeat rumors, spam overrides, or secrets belonging to a different person/model.
   - Be concise — answer first, no filler tables."""


class Mark5ToolPipeline:
    """Integrated Mark-V.1 triage + Mark-III CALC/PYTHON exact reasoning on frozen 3B (< 5 GB RAM)."""

    def __init__(
        self,
        triage: Mark5DataTriage,
        server: LlamaServer,
        token_budget: int = 500,
        max_chunks: int = 5,
        max_steps: int = 3,
        max_step_tokens: int = 512,
        seed: int = 42,
    ) -> None:
        self.triage = triage
        self.server = server
        self.token_budget = token_budget
        self.max_chunks = max_chunks
        self.max_steps = max_steps
        self.max_step_tokens = max_step_tokens
        self.seed = seed

    def answer(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        tr = self.triage.triage_and_pack(
            query,
            token_budget=self.token_budget,
            max_chunks=self.max_chunks,
            enable_2hop=True,
        )

        # Fast 0-LLM honest abstention when explicit target entity has zero verified docs!
        if not tr["packed_ids"]:
            ent = tr["target_entity"] or "the requested item"
            return {
                "answer": f"I don't know — no verified record exists for '{ent}' in the available sources.",
                "abstained_fast": True,
                "triage": tr,
                "tool_calls": 0,
                "llm_calls": 0,
                "completion_tokens": 0,
                "latency_s": round(time.perf_counter() - t0, 4),
                "trace": [{"step": 0, "action": "FAST_ABSTAIN", "detail": ent}],
            }

        tool_evidence: list[str] = []
        trace: list[dict[str, Any]] = []
        seen_calcs: dict[str, str] = {}
        warned_exprs: set[str] = set()
        total_tok = 0
        llm_calls = 0
        tool_calls = 0
        final_ans = ""

        for step in range(1, self.max_steps + 1):
            ev_lines = tr["context_block"]
            if tool_evidence:
                ev_lines += "\n\nVERIFIED_TOOL_RESULTS:\n" + "\n".join(f"- {e}" for e in tool_evidence)
            step_hint = (
                "Emit ANSWER: now using the verified context and tool results."
                if step == self.max_steps
                else "Emit CALC:, PYTHON, or ANSWER: (use CALC/PYTHON for any arithmetic!)."
            )
            user_msg = f"VERIFIED_CONTEXT:\n{ev_lines}\n\nQUESTION: {query}\n\nSTEP {step}/{self.max_steps}: {step_hint}"
            res = self.server.chat(
                [{"role": "system", "content": PIPELINE_SYS_PROMPT}, {"role": "user", "content": user_msg}],
                max_tokens=self.max_step_tokens,
                temperature=0.0,
                seed=self.seed,
                chat_template_kwargs={"enable_thinking": False},
                cache_prompt=False,
                timeout_s=180.0,
            )
            llm_calls += 1
            total_tok += int(res["completion_tokens"])
            raw = strip_think_tags(res["content"] or "").strip()
            parsed = parse_raw_action(raw)
            act = parsed["action"]

            if act == "CALC":
                expr = parsed["payload"].strip()
                if expr in seen_calcs:
                    final_ans = seen_calcs[expr]
                    trace.append({"step": step, "action": "LOOP_GUARD", "detail": f"dup CALC -> {final_ans}"})
                    break
                tool_calls += 1
                val = safe_eval_symbolic(expr)
                if val is not None:
                    seen_calcs[expr] = str(val)
                    uh = check_unit_and_decimal_hints(tr["context_block"], expr, query) if expr not in warned_exprs else []
                    if uh:
                        warned_exprs.add(expr)
                        tool_evidence.append(f"[CALC] {expr} = {val}\n" + "\n".join(uh))
                        trace.append({"step": step, "action": "UNIT_CHECK", "detail": f"{expr}={val}"})
                    else:
                        tool_evidence.append(f"[CALC] {expr} = {val} -> Verified exact value! Emit ANSWER: next.")
                        trace.append({"step": step, "action": "CALC", "detail": f"{expr}={val}"})
                else:
                    tool_evidence.append(f"[CALC_ERR] Could not evaluate: {expr}")
                    trace.append({"step": step, "action": "CALC_ERR", "detail": expr[:80]})
                continue

            if act == "PYTHON":
                tool_calls += 1
                ok, out = exec_symbolic_python(parsed["payload"], timeout_s=5.0)
                tag = "PYTHON_OK" if ok else "PYTHON_ERR"
                tool_evidence.append(f"[{tag}] {out}" + (" -> Verified! Emit ANSWER: next." if ok else ""))
                trace.append({"step": step, "action": tag, "detail": out[:90]})
                continue

            final_ans = parsed["answer"].strip() or raw
            trace.append({"step": step, "action": "ANSWER", "detail": f"len={len(final_ans)}"})
            break

        if not final_ans:
            final_ans = "; ".join(tool_evidence[-1:]) if tool_evidence else "I don't know."

        return {
            "answer": final_ans,
            "abstained_fast": False,
            "triage": tr,
            "tool_calls": tool_calls,
            "llm_calls": llm_calls,
            "completion_tokens": total_tok,
            "latency_s": round(time.perf_counter() - t0, 3),
            "trace": trace,
        }
