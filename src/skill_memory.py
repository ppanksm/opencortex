"""Procedural Skill Memory & Skill-Distilling Sleep Cycle for OpenCortex Mark-III.

Stores reusable problem-solving strategies and edge-case gotchas (NOT trivia facts!)
in human-readable Markdown + JSON index. Supports gated writes, trigger retrieval,
win/use tracking, pruning, and snapshot rollback.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .verifier import detect_injection


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SkillLibrary:
    """Editable procedural skill store (zero weight updates)."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.skills_dir / "skills_index.json"
        self.snap_dir = self.skills_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self._skills: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                self._skills = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                self._skills = []
        else:
            self._skills = []

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self._skills, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def reset(self) -> None:
        for f in self.skills_dir.glob("*.md"):
            f.unlink()
        self._skills = []
        self._save()

    def snapshot(self, label: str | None = None) -> str:
        sid = label or f"skills_{int(time.time() * 1000)}"
        dst = self.snap_dir / sid
        dst.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists():
            shutil.copy2(self.index_path, dst / "skills_index.json")
        for f in self.skills_dir.glob("*.md"):
            shutil.copy2(f, dst / f.name)
        return sid

    def rollback(self, sid: str) -> bool:
        src = self.snap_dir / sid
        if not src.exists():
            return False
        for f in self.skills_dir.glob("*.md"):
            f.unlink()
        if (src / "skills_index.json").exists():
            shutil.copy2(src / "skills_index.json", self.index_path)
        for f in src.glob("*.md"):
            shutil.copy2(f, self.skills_dir / f.name)
        self._load()
        return True

    def add_skill(
        self,
        skill_id: str,
        title: str,
        domain: str,
        triggers: list[str],
        lesson: str,
        source_task: str = "sleep_distill",
    ) -> dict[str, Any]:
        """Gated write of a reusable strategy/gotcha into Markdown + JSON index."""
        text_check = f"{title} {domain} {' '.join(triggers)} {lesson}"
        inj = detect_injection(text_check)
        if inj:
            return {"written": False, "reason": "injection_detected", "hits": inj}
        if not lesson.strip() or len(lesson.strip()) < 12:
            return {"written": False, "reason": "too_short"}

        # Dedupe by skill_id or normalized title
        norm_title = re.sub(r"\s+", " ", title.strip().lower())
        for s in self._skills:
            if s["id"] == skill_id or re.sub(r"\s+", " ", s["title"].lower()) == norm_title:
                return {"written": False, "reason": "duplicate", "id": s["id"]}

        md_name = f"{re.sub(r'[^a-zA-Z0-9_\-]+', '_', skill_id)}.md"
        md_path = self.skills_dir / md_name
        md_content = (
            f"# {title}\n\n"
            f"- **ID:** `{skill_id}`\n"
            f"- **Domain:** `{domain}`\n"
            f"- **Triggers:** {', '.join(triggers)}\n"
            f"- **Source:** `{source_task}` ({_utc_now()})\n\n"
            f"{lesson.strip()}\n"
        )
        md_path.write_text(md_content, encoding="utf-8")

        rec = {
            "id": skill_id,
            "title": title.strip(),
            "domain": domain.strip().lower(),
            "triggers": [t.strip().lower() for t in triggers if t.strip()],
            "lesson": lesson.strip(),
            "md_file": md_name,
            "source_task": source_task,
            "created_at": _utc_now(),
            "uses": 0,
            "wins": 0,
            "active": True,
        }
        self._skills.append(rec)
        self._save()
        return {"written": True, "id": skill_id, "md_file": str(md_path)}

    def retrieve(self, query: str, top_k: int = 2, min_score: float = 1.0) -> list[dict[str, Any]]:
        """Retrieve relevant active skills using trigger/token overlap (zero extra RAM)."""
        q_low = (query or "").lower()
        q_toks = set(re.findall(r"[a-z0-9_]+", q_low))
        scored: list[tuple[float, dict[str, Any]]] = []
        for s in self._skills:
            if not s.get("active", True):
                continue
            score = 0.0
            for trig in s.get("triggers", []):
                if trig in q_low:
                    score += 2.0 if len(trig) >= 5 else 1.2
                else:
                    tt = set(re.findall(r"[a-z0-9_]+", trig))
                    if tt and tt <= q_toks:
                        score += 1.5
            title_toks = {t for t in re.findall(r"[a-z0-9_]+", s.get("title", "").lower()) if len(t) >= 4}
            score += 0.5 * len(q_toks & title_toks)
            if score >= min_score:
                scored.append((score, s))
        scored.sort(key=lambda x: (-x[0], -x[1].get("wins", 0)))
        out = []
        for sc, s in scored[:top_k]:
            sc_rec = dict(s)
            sc_rec["match_score"] = round(sc, 2)
            out.append(sc_rec)
        return out

    def record_outcome(self, skill_ids: list[str], won: bool) -> None:
        changed = False
        id_set = set(skill_ids)
        for s in self._skills:
            if s["id"] in id_set:
                s["uses"] = int(s.get("uses", 0)) + 1
                if won:
                    s["wins"] = int(s.get("wins", 0)) + 1
                changed = True
        if changed:
            self._save()

    def prune_underperforming(self, min_uses: int = 3, min_win_rate: float = 0.25) -> int:
        pruned = 0
        for s in self._skills:
            if s.get("active", True) and s.get("uses", 0) >= min_uses:
                if (s.get("wins", 0) / s["uses"]) < min_win_rate:
                    s["active"] = False
                    pruned += 1
        if pruned:
            self._save()
        return pruned

    def list_skills(self, active_only: bool = True) -> list[dict[str, Any]]:
        return [dict(s) for s in self._skills if (not active_only or s.get("active", True))]


def distill_skill_from_lesson_llm(server, task_query: str, trace_summary: str, verified_fix: str, skill_lib: SkillLibrary, task_id: str) -> dict[str, Any]:
    """Use the frozen engine during offline sleep cycle to extract one reusable skill heuristic."""
    prompt = (
        "Extract ONE short, general, reusable rule/gotcha from this solved experience (do NOT include task-specific numbers or names!).\n"
        "Output plain text with EXACTLY 3 lines:\n"
        "TITLE: <short 3-6 word name>\n"
        "TRIGGERS: <comma-separated general keywords, 3-6 items>\n"
        "LESSON: <1-2 concise sentences explaining the general strategy or edge-case trap>\n\n"
        f"TASK TYPE/QUERY: {task_query[:260]}\n"
        f"WHAT FAILED/NEEDED CHECK: {trace_summary[:260]}\n"
        f"VERIFIED SOLUTION SUMMARY: {verified_fix[:320]}"
    )
    res = server.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=160,
        temperature=0.0,
        seed=42,
        chat_template_kwargs={"enable_thinking": False},
    )
    raw = (res.get("content") or "").strip()
    m_t = re.search(r"TITLE\s*:\s*(.+)", raw, re.I)
    m_g = re.search(r"TRIGGERS\s*:\s*(.+)", raw, re.I)
    m_l = re.search(r"LESSON\s*:\s*(.+)", raw, re.I | re.S)
    if not (m_t and m_g and m_l):
        return {"written": False, "reason": "parse_failed", "raw": raw[:200]}
    title = m_t.group(1).strip()
    triggers = [x.strip() for x in m_g.group(1).split(",") if x.strip()]
    lesson = m_l.group(1).strip().splitlines()[0].strip()
    sid = f"skill_{task_id}"
    return skill_lib.add_skill(sid, title, "procedural", triggers, lesson, source_task=task_id)
