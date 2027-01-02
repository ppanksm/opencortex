"""OpenCortex Mark-VII: Long-Horizon Checkpointable Outer Loop (Hours-Capable Solver).

Solves the fundamental 3-8 step cap limitation of Mark-I..Mark-VI without weight updates:
  1. Disk-backed atomic JSON checkpoint (`MissionState`) saved after every attempt — crash/pause resumable.
  2. Ordered sub-goal DAG (`depends_on`) with verified artifact passing (`state.artifacts[sg_id]`).
  3. Compressed failure ledger + signature-based anti-loop guard (never repeats the exact dead attempt).
  4. Strategy escalation ladder per sub-goal:
       0: direct_auto           -> UnifiedOpenCortex default route with verified dependency context
       1: failure_guided_retry  -> fresh-context retry with compressed failure constraints
       2: symbolic_python_force -> forced Mark-III symbolic/Python verification script
       3: subtask_split         -> bounded atomic decomposition into 2 child sub-goals (depth <= 2)
  5. Deterministic verification gates (`non_empty`, `contains_all`, `contains_any`, `python_asserts`, custom fn).
  6. Honest wall-clock budget + attempt cap + partial-progress final report (never claims incomplete work done).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .mark3_engine import Mark3Engine
from .memory import TriMemory
from .unified_cortex import UnifiedOpenCortex
from .verifier import strip_think_tags

STRATEGIES = (
    "direct_auto",
    "failure_guided_retry",
    "symbolic_python_force",
    "subtask_split",
)

_ABSTAIN_LIKE_RE = re.compile(
    r"^\s*(?:i\s+don'?t\s+know|stopped\s+after\s+repeated|could\s+not\s+verify|no\s+verified\s+record)\b",
    re.I,
)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.I | re.S)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _err_sig(reason: str) -> str:
    norm = re.sub(r"\d+", "N", (reason or "").strip().lower())
    norm = re.sub(r"\s+", " ", norm)[:120]
    return norm or "unknown_fail"


@dataclass
class SubGoal:
    id: str
    title: str
    prompt: str
    depends_on: list[str] = field(default_factory=list)
    check: dict[str, Any] = field(default_factory=lambda: {"type": "non_empty"})
    status: str = "pending"  # pending | in_progress | done | failed | blocked | split
    attempts: int = 0
    max_attempts: int = 4
    strategy_idx: int = 0
    depth: int = 0
    parent_id: str | None = None
    verified_output: str = ""
    last_error: str = ""
    last_route: str = ""
    last_err_sig: str = ""
    repeat_sig_count: int = 0
    tokens_used: int = 0
    latency_s: float = 0.0
    updated_at: str = field(default_factory=_utc_now)


@dataclass
class FailureEntry:
    step_num: int
    subgoal_id: str
    strategy: str
    signature: str
    summary: str
    ts: str = field(default_factory=_utc_now)


@dataclass
class MissionState:
    mission_id: str
    goal: str
    wall_budget_s: float = 3600.0
    max_total_attempts: int = 60
    max_subgoals: int = 24
    max_split_depth: int = 2
    stall_repeat_limit: int = 2
    elapsed_s: float = 0.0
    total_attempts: int = 0
    total_tokens: int = 0
    status: str = "running"  # running | completed | partial | budget_exhausted | blocked
    subgoals: list[SubGoal] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    failure_ledger: list[FailureEntry] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MissionState":
        sgs = [SubGoal(**sg) for sg in data.get("subgoals", [])]
        fls = [FailureEntry(**fe) for fe in data.get("failure_ledger", [])]
        return cls(
            mission_id=data["mission_id"],
            goal=data["goal"],
            wall_budget_s=float(data.get("wall_budget_s", 3600.0)),
            max_total_attempts=int(data.get("max_total_attempts", 60)),
            max_subgoals=int(data.get("max_subgoals", 24)),
            max_split_depth=int(data.get("max_split_depth", 2)),
            stall_repeat_limit=int(data.get("stall_repeat_limit", 2)),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            total_attempts=int(data.get("total_attempts", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            status=str(data.get("status", "running")),
            subgoals=sgs,
            artifacts=dict(data.get("artifacts", {})),
            failure_ledger=fls,
            created_at=str(data.get("created_at", _utc_now())),
            updated_at=str(data.get("updated_at", _utc_now())),
        )

    def save_atomic(self, path: Path) -> None:
        self.updated_at = _utc_now()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "MissionState":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def get_sg(self, sg_id: str) -> SubGoal | None:
        return next((sg for sg in self.subgoals if sg.id == sg_id), None)

    def failure_digest(self, sg_id: str, max_items: int = 5) -> str:
        relevant = [f for f in self.failure_ledger if f.subgoal_id == sg_id][-max_items:]
        if not relevant:
            return "(none yet)"
        return "\n".join(f"- [#{f.step_num} {f.strategy}] {f.summary}" for f in relevant)


def _extract_json_list(text: str) -> list[dict[str, Any]] | None:
    s = strip_think_tags(text or "").strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.I | re.S)
    if m:
        s = m.group(1).strip()
    m2 = re.search(r"\[.*\]", s, re.S)
    if not m2:
        return None
    try:
        arr = json.loads(m2.group(0))
        if isinstance(arr, list) and all(isinstance(x, dict) for x in arr):
            return arr
    except json.JSONDecodeError:
        return None
    return None


def decompose_goal(cortex: UnifiedOpenCortex, goal: str, max_subgoals: int = 6) -> tuple[list[SubGoal], int]:
    """Ask the frozen 3B model once to break a complex goal into an ordered DAG of concrete sub-goals."""
    prompt = (
        f"Break the mission below into 2 to {max_subgoals} small, concrete, verifiable sequential sub-goals.\n"
        "Output ONLY a valid JSON array (no prose). Each item MUST have:\n"
        '  {"id": "sg_1", "title": "short title", "prompt": "exact self-contained task", "depends_on": []}\n'
        "Use `depends_on` with earlier `id`s when a step needs prior verified results.\n\n"
        f"MISSION:\n{goal}"
    )
    res = cortex.server.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=640,
        temperature=0.0,
        seed=cortex.seed,
        chat_template_kwargs={"enable_thinking": False},
        cache_prompt=False,
        timeout_s=180.0,
    )
    tok = int(res.get("completion_tokens", 0))
    arr = _extract_json_list(res.get("content") or "")
    out: list[SubGoal] = []
    seen_ids: set[str] = set()
    if arr:
        for i, item in enumerate(arr[:max_subgoals], 1):
            raw_id = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("id") or f"sg_{i}")).strip("_") or f"sg_{i}"
            while raw_id in seen_ids:
                raw_id = f"{raw_id}_{i}"
            p_txt = str(item.get("prompt") or item.get("title") or "").strip()
            if not p_txt:
                continue
            deps = [str(d).strip() for d in (item.get("depends_on") or []) if str(d).strip() in seen_ids]
            seen_ids.add(raw_id)
            out.append(SubGoal(id=raw_id, title=str(item.get("title") or raw_id)[:80], prompt=p_txt, depends_on=deps))
    if not out:
        out.append(SubGoal(id="sg_1", title=goal[:60], prompt=goal, depends_on=[]))
    return out, tok


def _split_stuck_subgoal(cortex: UnifiedOpenCortex, sg: SubGoal, failure_digest: str) -> tuple[list[SubGoal], int]:
    """Decompose one stuck sub-goal into 2 smaller atomic child sub-goals."""
    prompt = (
        f"The sub-goal below failed repeatedly under the current approach. Split it into EXACTLY 2 smaller, simpler, atomic sub-goals.\n"
        "Output ONLY a JSON array of 2 objects with keys `id`, `title`, `prompt`, `depends_on` (the 2nd depends on the 1st).\n\n"
        f"STUCK SUB-GOAL ({sg.id}): {sg.prompt}\n"
        f"FAILURE HISTORY:\n{failure_digest}"
    )
    res = cortex.server.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=480,
        temperature=0.0,
        seed=cortex.seed + sg.attempts,
        chat_template_kwargs={"enable_thinking": False},
        cache_prompt=False,
        timeout_s=180.0,
    )
    tok = int(res.get("completion_tokens", 0))
    arr = _extract_json_list(res.get("content") or "")
    if not arr or len(arr) < 2:
        return [], tok
    c1_id = f"{sg.id}_a"
    c2_id = f"{sg.id}_b"
    p1 = str(arr[0].get("prompt") or arr[0].get("title") or "").strip()
    p2 = str(arr[1].get("prompt") or arr[1].get("title") or "").strip()
    if not p1 or not p2:
        return [], tok
    return [
        SubGoal(
            id=c1_id,
            title=str(arr[0].get("title") or c1_id)[:80],
            prompt=p1,
            depends_on=list(sg.depends_on),
            check={"type": "non_empty"},
            max_attempts=3,
            depth=sg.depth + 1,
            parent_id=sg.id,
        ),
        SubGoal(
            id=c2_id,
            title=str(arr[1].get("title") or c2_id)[:80],
            prompt=p2,
            depends_on=[c1_id],
            check=dict(sg.check),
            max_attempts=3,
            depth=sg.depth + 1,
            parent_id=sg.id,
        ),
    ], tok


def verify_subgoal(
    sg: SubGoal,
    answer: str,
    route: str = "",
    custom_verifiers: dict[str, Callable[[str], tuple[bool, str]]] | None = None,
) -> tuple[bool, str]:
    """Deterministic verification gate — never blindly trusts LLM self-declared completion."""
    ans = strip_think_tags(answer or "").strip()
    if custom_verifiers and sg.id in custom_verifiers:
        return custom_verifiers[sg.id](ans)

    spec = sg.check or {"type": "non_empty"}
    ctype = str(spec.get("type", "non_empty"))

    if not ans:
        return False, "empty_answer"
    if ctype == "allow_abstain":
        return True, "ok"
    if _ABSTAIN_LIKE_RE.search(ans):
        return False, f"abstained:{ans[:80]}"

    norm = ans.lower().replace(",", "")
    if ctype == "non_empty":
        return True, "ok"
    if ctype == "contains_all":
        needles = [str(x).lower().replace(",", "") for x in spec.get("values", [])]
        missing = [x for x in needles if x not in norm]
        return (len(missing) == 0), ("ok" if not missing else f"missing_all:{missing}")
    if ctype == "contains_any":
        needles = [str(x).lower().replace(",", "") for x in spec.get("values", [])]
        hit = any(x in norm for x in needles)
        return hit, ("ok" if hit else f"missing_any:{needles}")
    if ctype == "python_asserts":
        tests = str(spec.get("tests", "")).strip()
        m = _PY_BLOCK_RE.search(ans)
        code = m.group(1).strip() if m else ""
        if not code and re.search(r"^\s*(?:def|class|from|import)\s+", ans, re.M):
            code = ans
        if not code:
            return False, "no_code_block"
        script = f"{code}\n\n{tests}\nprint('M7_ASSERT_OK')\n"
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=6.0)
            if proc.returncode == 0 and "M7_ASSERT_OK" in proc.stdout:
                return True, "asserts_ok"
            lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (lines[-1] if lines else f"exit_{proc.returncode}")[-160:]
        except subprocess.TimeoutExpired:
            return False, "python_timeout"
        except Exception as exc:
            return False, f"python_err:{exc}"
    return True, "ok"


class Mark7HorizonRunner:
    """Hours-capable, disk-checkpointed autonomous outer loop over UnifiedOpenCortex."""

    def __init__(
        self,
        cortex: UnifiedOpenCortex,
        checkpoint_path: Path,
        *,
        on_event: Callable[[str], None] | None = None,
        custom_verifiers: dict[str, Callable[[str], tuple[bool, str]]] | None = None,
    ) -> None:
        self.cortex = cortex
        self.checkpoint_path = Path(checkpoint_path)
        self.on_event = on_event or (lambda _msg: None)
        self.custom_verifiers = custom_verifiers or {}

    def _next_ready_subgoal(self, state: MissionState) -> SubGoal | None:
        by_id = {sg.id: sg for sg in state.subgoals}
        for sg in state.subgoals:
            if sg.status not in ("pending", "in_progress"):
                continue
            deps_ok = True
            dep_failed = False
            for d in sg.depends_on:
                dsg = by_id.get(d)
                if dsg is None:
                    continue
                if dsg.status in ("failed", "blocked"):
                    dep_failed = True
                    break
                if dsg.status != "done":
                    deps_ok = False
            if dep_failed:
                sg.status = "blocked"
                sg.last_error = "dependency_failed"
                sg.updated_at = _utc_now()
                continue
            if deps_ok:
                return sg
        return None

    def _build_attempt_prompt(self, state: MissionState, sg: SubGoal, strategy: str) -> str:
        parts = [f"MISSION GOAL: {state.goal}", f"CURRENT SUB-GOAL ({sg.id}): {sg.title}"]
        dep_lines = [f"- [{d}]: {state.artifacts[d][:600]}" for d in sg.depends_on if d in state.artifacts]
        if dep_lines:
            parts.append("VERIFIED PRIOR ARTIFACTS (trust these):\n" + "\n".join(dep_lines))
        parts.append(f"TASK:\n{sg.prompt}")
        if strategy == "failure_guided_retry":
            parts.append(
                "PREVIOUS ATTEMPTS FAILED — DO NOT REPEAT THEM:\n"
                + state.failure_digest(sg.id)
                + "\nChange your approach and verify carefully before answering."
            )
        elif strategy == "symbolic_python_force":
            parts.append(
                "STRATEGY ESCALATION: Use PYTHON (SymPy/Z3/assertions) to compute or verify the exact answer. "
                "Include a verified ```python ... ``` block if this is a coding task.\n"
                f"PRIOR FAILURES:\n{state.failure_digest(sg.id)}"
            )
        return "\n\n".join(parts)

    def _execute_strategy(self, state: MissionState, sg: SubGoal, strategy: str) -> dict[str, Any]:
        prompt = self._build_attempt_prompt(state, sg, strategy)
        if strategy == "symbolic_python_force" and self.cortex.memory is not None:
            eng = Mark3Engine(
                self.cortex.server,
                self.cortex.memory,
                skill_lib=self.cortex.skill_lib,
                max_steps=max(5, self.cortex.mark3_max_steps),
                max_step_tokens=min(1024, max(512, self.cortex.max_tokens)),
                enable_thinking=self.cortex.enable_thinking,
                use_skills=(self.cortex.skill_lib is not None),
                use_auto_backtrack_seek=True,
                use_graph_tool=True,
                use_skeptic_critic=True,
                cache_prompt=False,
                seed=self.cortex.seed + sg.attempts,
            )
            out = eng.solve(prompt)
            return {
                "route": "MARK3_ESCALATED",
                "answer": out["answer"],
                "completion_tokens": int(out.get("completion_tokens", 0)),
                "latency_s": float(out.get("latency_s", 0.0)),
                "trace": out.get("trace", []),
            }
        # Default / retry strategies go through UnifiedOpenCortex
        return self.cortex.handle(prompt)

    def _finalize_status(self, state: MissionState, reason: str = "") -> str:
        active_sgs = [sg for sg in state.subgoals if sg.status != "split"]
        done_n = sum(1 for sg in active_sgs if sg.status == "done")
        pend_n = sum(1 for sg in active_sgs if sg.status in ("pending", "in_progress"))
        fail_n = sum(1 for sg in active_sgs if sg.status in ("failed", "blocked"))
        if active_sgs and done_n == len(active_sgs):
            state.status = "completed"
        elif reason == "budget_exhausted" or (pend_n > 0 and fail_n == 0):
            state.status = "budget_exhausted"
        elif done_n > 0:
            state.status = "partial"
        else:
            state.status = "blocked"
        state.save_atomic(self.checkpoint_path)

        lines = [
            f"# Mark-VII Mission Report — `{state.status.upper()}`",
            f"- **Goal:** {state.goal}",
            f"- **Verified Sub-Goals:** `{done_n}/{len(active_sgs)}` · **Attempts:** `{state.total_attempts}` · **Tokens:** `{state.total_tokens}` · **Elapsed:** `{state.elapsed_s:.1f}s / {state.wall_budget_s:.0f}s`",
            f"- **Checkpoint:** `{self.checkpoint_path}`",
            "",
        ]
        for sg in active_sgs:
            lines.append(f"- **[{sg.status.upper()}] `{sg.id}`** — {sg.title} (`att={sg.attempts}`, `route={sg.last_route or '-'}`)")
            if sg.status == "done":
                lines.append(f"  - Verified output: {sg.verified_output[:240]}")
            elif sg.last_error:
                lines.append(f"  - Last error: `{sg.last_error[:180]}`")
        return "\n".join(lines)

    def run(
        self,
        goal: str | None = None,
        *,
        subgoals: list[SubGoal] | None = None,
        wall_budget_s: float = 3600.0,
        max_total_attempts: int = 60,
        resume: bool = False,
        session_wall_cap_s: float | None = None,
        persist_to_memory: bool = False,
    ) -> dict[str, Any]:
        t_session = time.perf_counter()

        if resume and self.checkpoint_path.exists():
            state = MissionState.load(self.checkpoint_path)
            state.status = "running"
            self.on_event(f"[MARK-VII] Resumed mission `{state.mission_id}` ({sum(s.status == 'done' for s in state.subgoals if s.status != 'split')} done, elapsed={state.elapsed_s:.1f}s)")
        else:
            if not goal:
                raise ValueError("goal is required when not resuming from an existing checkpoint")
            mid = f"m7_{uuid.uuid4().hex[:8]}"
            state = MissionState(
                mission_id=mid,
                goal=goal,
                wall_budget_s=wall_budget_s,
                max_total_attempts=max_total_attempts,
            )
            if subgoals is not None:
                state.subgoals = list(subgoals)
            else:
                sgs, dtok = decompose_goal(self.cortex, goal)
                state.subgoals = sgs
                state.total_tokens += dtok
            state.save_atomic(self.checkpoint_path)
            self.on_event(f"[MARK-VII] Created mission `{state.mission_id}` with {len(state.subgoals)} sub-goals (budget={wall_budget_s:.0f}s)")

        stop_reason = ""
        base_elapsed = state.elapsed_s
        while True:
            session_spent = time.perf_counter() - t_session
            state.elapsed_s = round(base_elapsed + session_spent, 2)

            if state.elapsed_s >= state.wall_budget_s:
                stop_reason = "budget_exhausted"
                self.on_event(f"[MARK-VII] Wall-clock budget exhausted ({state.elapsed_s:.1f}s >= {state.wall_budget_s:.0f}s)")
                break
            if session_wall_cap_s is not None and session_spent >= session_wall_cap_s:
                stop_reason = "budget_exhausted"
                self.on_event(f"[MARK-VII] Session cap reached ({session_spent:.1f}s); checkpoint saved for resume.")
                break
            if state.total_attempts >= state.max_total_attempts:
                stop_reason = "budget_exhausted"
                self.on_event(f"[MARK-VII] Max total attempts reached ({state.total_attempts}/{state.max_total_attempts})")
                break

            sg = self._next_ready_subgoal(state)
            if sg is None:
                state.save_atomic(self.checkpoint_path)
                break

            sg.status = "in_progress"
            strat = STRATEGIES[min(sg.strategy_idx, len(STRATEGIES) - 1)]

            # Strategy 3: bounded atomic split of a stuck sub-goal into 2 smaller children
            if strat == "subtask_split":
                if sg.depth < state.max_split_depth and len(state.subgoals) + 2 <= state.max_subgoals:
                    children, stok = _split_stuck_subgoal(self.cortex, sg, state.failure_digest(sg.id))
                    state.total_tokens += stok
                    if children:
                        sg.status = "split"
                        sg.updated_at = _utc_now()
                        # Redirect downstream dependencies on sg.id -> final child c2
                        c_last = children[-1].id
                        idx = state.subgoals.index(sg)
                        state.subgoals[idx + 1 : idx + 1] = children
                        for other in state.subgoals:
                            if other.id not in (sg.id, children[0].id, children[1].id) and sg.id in other.depends_on:
                                other.depends_on = [c_last if d == sg.id else d for d in other.depends_on]
                        state.save_atomic(self.checkpoint_path)
                        self.on_event(f"[MARK-VII] Split stuck `{sg.id}` -> `{children[0].id}` + `{children[1].id}`")
                        continue
                # Cannot split further -> mark failed honestly
                sg.status = "failed"
                sg.last_error = sg.last_error or "split_unavailable_or_cap_reached"
                sg.updated_at = _utc_now()
                state.save_atomic(self.checkpoint_path)
                continue

            sg.attempts += 1
            state.total_attempts += 1
            t_att = time.perf_counter()
            self.on_event(f"[MARK-VII] Running `{sg.id}` ({sg.title}) att={sg.attempts}/{sg.max_attempts} strategy={strat}")
            try:
                out = self._execute_strategy(state, sg, strat)
                ans = str(out.get("answer", ""))
                route = str(out.get("route", ""))
                tok = int(out.get("completion_tokens", 0))
                ok, reason = verify_subgoal(sg, ans, route=route, custom_verifiers=self.custom_verifiers)
            except Exception as exc:
                ans, route, tok = "", "EXCEPTION", 0
                ok, reason = False, f"{type(exc).__name__}:{exc}"

            att_lat = round(time.perf_counter() - t_att, 3)
            sg.latency_s = round(sg.latency_s + att_lat, 3)
            sg.tokens_used += tok
            sg.last_route = route
            sg.updated_at = _utc_now()
            state.total_tokens += tok
            state.elapsed_s = round(base_elapsed + (time.perf_counter() - t_session), 2)

            if ok:
                sg.status = "done"
                sg.verified_output = ans
                sg.last_error = ""
                state.artifacts[sg.id] = ans
                if persist_to_memory and self.cortex.memory is not None:
                    self.cortex.memory.add_episode(f"[Mark-VII {state.mission_id} {sg.id}] {sg.title}: {ans[:300]}", source="mark7_verified")
                self.on_event(f"[MARK-VII] PASS `{sg.id}` ({att_lat:.2f}s, {tok}t, route={route})")
            else:
                sig = _err_sig(reason)
                sg.last_error = reason
                if sig == sg.last_err_sig:
                    sg.repeat_sig_count += 1
                else:
                    sg.last_err_sig = sig
                    sg.repeat_sig_count = 1
                state.failure_ledger.append(
                    FailureEntry(
                        step_num=state.total_attempts,
                        subgoal_id=sg.id,
                        strategy=strat,
                        signature=sig,
                        summary=reason[:200],
                    )
                )
                # Keep failure ledger compact on disk
                if len(state.failure_ledger) > 100:
                    state.failure_ledger = state.failure_ledger[-100:]
                sg.strategy_idx = min(sg.strategy_idx + 1, len(STRATEGIES) - 1)
                can_split = (sg.strategy_idx == len(STRATEGIES) - 1 and sg.depth < state.max_split_depth and len(state.subgoals) + 2 <= state.max_subgoals and strat != "subtask_split")
                if sg.repeat_sig_count >= state.stall_repeat_limit and not can_split and sg.strategy_idx >= len(STRATEGIES) - 1:
                    sg.status = "failed"
                    self.on_event(f"[MARK-VII] STALL `{sg.id}` after repeated `{sig}` -> marked failed")
                elif sg.attempts >= sg.max_attempts:
                    sg.status = "failed"
                    self.on_event(f"[MARK-VII] FAIL `{sg.id}` max_attempts={sg.max_attempts} ({reason[:100]})")
                else:
                    sg.status = "pending"
                    self.on_event(f"[MARK-VII] RETRY `{sg.id}` next_strategy={STRATEGIES[sg.strategy_idx]} ({reason[:100]})")

            state.save_atomic(self.checkpoint_path)

        state.elapsed_s = round(base_elapsed + (time.perf_counter() - t_session), 2)
        report = self._finalize_status(state, stop_reason)
        return {
            "status": state.status,
            "mission_id": state.mission_id,
            "checkpoint": str(self.checkpoint_path),
            "report": report,
            "state": state,
        }
