"""Offline sleep cycle for OpenCortex.

- Takes rollback snapshot before any mutation
- Distills episodic logs into verified SQLite semantic triples
- Quarantines/rejects prompt injections inside episodic logs
- Prunes noise & exact duplicate episodes
- Detects semantic conflicts (same subject + predicate, disagreeing values)
- Provides clean rollback(snapshot_id)
"""
from __future__ import annotations

import re
from typing import Any

from .memory import TriMemory
from .verifier import detect_injection, detect_semantic_conflicts

# Deterministic triple distillation patterns (high precision, zero hallucination)
_TRIPLE_PATTERNS = [
    # "FACT: subject | predicate | object"
    re.compile(r"^\s*fact\s*:\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.+?)\s*$", re.I),
    # "Project Atlas port is 8443" / "Server Beta's IP is 10.0.0.5"
    re.compile(r"^\s*(?:update\s*:\s*)?([A-Z][\w\s\-]{1,40}?)(?:'s)?\s+(port|ip|owner|lead|head|version|location|city|deadline|budget|status|database|region|model|host|code|key|url|color|captain|manager)\s+(?:is|changed\s+to|updated\s+to|moved\s+to|was\s+set\s+to|=)\s+([^\.\n]+?)\.?\s*$", re.I),
]

_NOISE_PATTERNS = re.compile(
    r"^\s*(ok|okay|hmm+|uh+|testing|test|ping|pong|lol|haha|thanks|bye|brb|nothing|n/a|\.{1,5})\s*[!.?]*\s*$",
    re.I,
)


def extract_triple(text: str) -> tuple[str, str, str] | None:
    s = (text or "").strip()
    if not s:
        return None
    for pat in _TRIPLE_PATTERNS:
        m = pat.match(s)
        if m:
            subj = m.group(1).strip()
            pred = m.group(2).strip().lower()
            obj = m.group(3).strip().rstrip(".")
            if subj and pred and obj and len(obj) <= 120:
                return subj, pred, obj
    return None


def run_sleep_cycle(memory: TriMemory, prune_noise: bool = True, dedupe: bool = True) -> dict[str, Any]:
    """Consolidate episodic logs into SQLite semantic memory with full rollback snapshot."""
    snap_id = memory.create_snapshot()
    episodes = memory.get_all_episodes()

    distilled = 0
    blocked_injections = 0
    pruned_noise = 0
    pruned_dupes = 0
    kept_episodes: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    conflicts_found: list[dict[str, Any]] = []

    for ep in episodes:
        txt = str(ep.get("text", "")).strip()
        norm = re.sub(r"\s+", " ", txt.lower())

        # 1. Quarantine/block injection episodes — never distill into semantic memory
        if ep.get("quarantined_injection") or detect_injection(txt):
            blocked_injections += 1
            ep["quarantined_injection"] = True
            kept_episodes.append(ep)
            continue

        # 2. Prune pure noise
        if prune_noise and (_NOISE_PATTERNS.match(txt) or len(txt) < 5):
            pruned_noise += 1
            continue

        # 3. Prune exact duplicates
        if dedupe and norm in seen_texts:
            pruned_dupes += 1
            continue
        seen_texts.add(norm)

        # 4. Distill high-precision triple into semantic SQLite
        triple = extract_triple(txt)
        if triple is not None and not ep.get("distilled"):
            subj, pred, obj = triple
            res = memory.add_fact(
                subject=subj,
                predicate=pred,
                obj=obj,
                confidence=0.9,
                source=f"sleep:ep_{ep.get('id')}",
                updated_at=ep.get("timestamp"),
                allow_conflict=True,
            )
            if res.get("written"):
                distilled += 1
                ep["distilled"] = True
                if res.get("conflict"):
                    conflicts_found.append({"subject": subj, "predicate": pred, "new_value": obj, "episode_id": ep.get("id")})
            elif res.get("reason") == "duplicate":
                ep["distilled"] = True

        kept_episodes.append(ep)

    if prune_noise or dedupe or distilled:
        memory.rebuild_episodic_index(kept_episodes)

    all_conflicts = detect_semantic_conflicts(memory.get_all_facts(active_only=True))

    return {
        "snapshot_id": snap_id,
        "episodes_before": len(episodes),
        "episodes_after": len(kept_episodes),
        "distilled_facts": distilled,
        "blocked_injections": blocked_injections,
        "pruned_noise": pruned_noise,
        "pruned_dupes": pruned_dupes,
        "new_conflicts": conflicts_found,
        "total_active_conflicts": all_conflicts,
    }
