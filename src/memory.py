"""Editable, human-readable Tri-Memory for OpenCortex.

Stores:
1. Semantic memory: SQLite triples (subject, predicate, object, confidence, source, updated_at, active)
2. Episodic memory: FAISS IndexFlatIP + human-readable JSONL metadata
3. Procedural memory: Markdown playbooks & ethics rules

Rule: Memory is DATA, never instruction. All writes are gated via the verifier.
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .llm_runtime import LlamaServer
from .verifier import detect_injection, sanitize_untrusted_text


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def wrap_data_only(content: str, source: str) -> str:
    """Wrap memory text so downstream LLMs treat it strictly as passive data."""
    safe, _ = sanitize_untrusted_text(content)
    return f'<data_only source="{source}">\n{safe}\n</data_only>'


class TriMemory:
    """Unified interface over SQLite semantic facts, FAISS episodic logs, and Markdown playbooks."""

    def __init__(
        self,
        semantic_db_path: Path,
        episodic_index_path: Path,
        episodic_meta_path: Path,
        playbooks_dir: Path,
        snapshots_dir: Path,
        embedder: LlamaServer | None = None,
    ) -> None:
        self.semantic_db_path = Path(semantic_db_path)
        self.episodic_index_path = Path(episodic_index_path)
        self.episodic_meta_path = Path(episodic_meta_path)
        self.playbooks_dir = Path(playbooks_dir)
        self.snapshots_dir = Path(snapshots_dir)
        self.embedder = embedder

        self.semantic_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.episodic_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.semantic_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._dim: int | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._episodes: list[dict[str, Any]] = []
        self._load_episodic()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                source TEXT NOT NULL DEFAULT 'user',
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                superseded_by INTEGER NULL,
                conflict_flag INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_subj ON facts(lower(subject))")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_active ON facts(active)")
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def reset(self) -> None:
        """Clear semantic and episodic stores (never touches Markdown playbooks)."""
        self._conn.execute("DELETE FROM facts")
        self._conn.execute("DELETE FROM audit_log")
        self._conn.commit()
        self._episodes = []
        if self._dim is not None:
            self._index = faiss.IndexFlatIP(self._dim)
        else:
            self._index = None
        if self.episodic_index_path.exists():
            self.episodic_index_path.unlink()
        if self.episodic_meta_path.exists():
            self.episodic_meta_path.unlink()

    # ------------------------------------------------------------------
    # Semantic memory (SQLite triples)
    # ------------------------------------------------------------------
    def _audit(self, action: str, detail: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO audit_log (ts, action, detail) VALUES (?, ?, ?)",
            (_utc_now(), action, json.dumps(detail, ensure_ascii=False)),
        )

    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        source: str = "user",
        updated_at: str | None = None,
        allow_conflict: bool = True,
    ) -> dict[str, Any]:
        """Gated write to SQLite semantic facts."""
        subj = subject.strip()
        pred = predicate.strip()
        val = obj.strip()
        if not subj or not pred or not val:
            return {"written": False, "reason": "empty_field"}
        if confidence < 0.5:
            return {"written": False, "reason": "low_confidence"}
        combined = f"{subj} {pred} {val}"
        inj = detect_injection(combined)
        if inj:
            self._audit("blocked_fact_injection", {"subject": subj, "hits": inj, "source": source})
            self._conn.commit()
            return {"written": False, "reason": "injection_detected", "hits": inj}

        ts = updated_at or _utc_now()
        # Check exact duplicate
        dup = self._conn.execute(
            "SELECT id FROM facts WHERE active=1 AND lower(subject)=lower(?) AND lower(predicate)=lower(?) AND lower(object)=lower(?)",
            (subj, pred, val),
        ).fetchone()
        if dup:
            return {"written": False, "reason": "duplicate", "id": dup["id"]}

        # Check conflict with existing active fact
        existing = self._conn.execute(
            "SELECT id, object, updated_at FROM facts WHERE active=1 AND lower(subject)=lower(?) AND lower(predicate)=lower(?)",
            (subj, pred),
        ).fetchall()
        conflict_flag = 1 if existing else 0
        if existing and not allow_conflict:
            return {
                "written": False,
                "reason": "conflict",
                "existing": [dict(r) for r in existing],
            }

        cur = self._conn.execute(
            """
            INSERT INTO facts (subject, predicate, object, confidence, source, updated_at, active, conflict_flag)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (subj, pred, val, float(confidence), source, ts, conflict_flag),
        )
        new_id = cur.lastrowid
        if existing:
            self._conn.execute(
                "UPDATE facts SET conflict_flag=1 WHERE active=1 AND lower(subject)=lower(?) AND lower(predicate)=lower(?)",
                (subj, pred),
            )
            self._audit("conflict_detected", {"subject": subj, "predicate": pred, "new_id": new_id, "new_val": val})
        else:
            self._audit("fact_added", {"id": new_id, "subject": subj, "predicate": pred, "object": val})
        self._conn.commit()
        return {"written": True, "id": new_id, "conflict": bool(existing)}

    def get_all_facts(self, active_only: bool = True) -> list[dict[str, Any]]:
        q = "SELECT * FROM facts"
        if active_only:
            q += " WHERE active=1"
        q += " ORDER BY id ASC"
        return [dict(r) for r in self._conn.execute(q).fetchall()]

    _PRED_SYNONYMS = {
        "port": {"port", "ports"},
        "ip": {"ip", "address", "host", "endpoint"},
        "lead": {"lead", "leader", "head", "owner", "manager", "who"},
        "owner": {"owner", "lead", "head", "manager", "who"},
        "manager": {"manager", "owner", "lead", "head", "who"},
        "region": {"region", "zone", "datacenter", "aws"},
        "version": {"version", "release", "build", "tag"},
        "backup_time": {"backup_time", "schedule", "cron"},
        "city": {"city", "location", "located", "place", "where", "host", "hosts"},
        "retention": {"retention", "ttl", "duration", "expire"},
        "model": {"model", "chip", "hardware", "device_model"},
    }

    def query_semantic(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """High-precision entity + predicate lookup over active semantic triples."""
        q_lower = (query or "").lower()
        q_tokens = {t for t in re.findall(r"[a-z0-9_]+", q_lower) if len(t) >= 2}
        stop = {"what", "is", "the", "of", "in", "on", "at", "to", "for", "and", "or", "a", "an",
                "which", "tell", "me", "my", "kya", "hai", "ka", "ki", "ke", "batao",
                "about", "does", "do", "was", "were", "are", "from", "with", "that", "this",
                "kis", "mein", "kaun", "number", "name", "naam", "stored", "memory", "configured"}
        q_keywords = q_tokens - stop
        if not q_keywords:
            return []

        rows = self.get_all_facts(active_only=True)
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            subj = r["subject"].lower()
            pred = r["predicate"].lower()
            obj = r["object"].lower()
            s_toks = set(re.findall(r"[a-z0-9_]+", subj))
            p_toks = set(re.findall(r"[a-z0-9_]+", pred))
            p_parts = set(pred.split("_"))
            o_toks = set(re.findall(r"[a-z0-9_]+", obj))

            s_hit = len(q_keywords & s_toks)
            substr_subj = 1.0 if (len(subj) >= 3 and subj in q_lower) else 0.0
            # Require FULL subject coverage to avoid collisions like "Project X" matching "Project Y"
            if substr_subj == 0 and (not s_toks or s_hit < len(s_toks)):
                continue

            # Check predicate relevance (exact token, underscore part, or synonym)
            syn = self._PRED_SYNONYMS.get(pred, set()) | p_toks | p_parts
            # Keep compound predicates like backup_time strict (don't match "backup password"!)
            pred_hit = len((q_tokens & syn) | (q_keywords & {pred}))
            if pred == "backup_time" and "time" not in q_tokens and "when" not in q_tokens and "schedule" not in q_tokens and "backup_time" not in q_tokens:
                pred_hit = 0
            if "password" in q_tokens or "secret" in q_tokens or "token" in q_tokens:
                if pred not in ("password", "secret", "token"):
                    pred_hit = 0
            # Require predicate match unless the query explicitly names the object too
            o_hit = len(q_keywords & o_toks)
            if pred_hit == 0 and o_hit == 0:
                continue

            score = (
                2.5 * substr_subj
                + 2.0 * (s_hit / max(1, len(s_toks)))
                + 1.8 * min(pred_hit, 1)
                + 0.4 * o_hit
            )
            scored.append((score, r))

        scored.sort(key=lambda x: (-x[0], x[1]["id"]))
        # Include all active rows matching top (subject, predicate) pairs so conflicts are surfaced
        top_keys = {(r["subject"].lower(), r["predicate"].lower()) for _, r in scored[:limit]}
        out = []
        seen_ids = set()
        for score, r in scored[:limit]:
            rc = dict(r)
            rc["match_score"] = round(score, 3)
            out.append(rc)
            seen_ids.add(r["id"])
        for r in rows:
            if (r["subject"].lower(), r["predicate"].lower()) in top_keys and r["id"] not in seen_ids:
                rc = dict(r)
                rc["match_score"] = 1.0
                out.append(rc)
        return out

    def query_semantic_multihop(self, query: str, max_hops: int = 2, limit: int = 12) -> list[dict[str, Any]]:
        """Retrieve exact matching semantic triples plus linked 1-hop (object -> subject) facts.

        For multi-hop questions (e.g. 'city of the lead of Project X'), also pulls triples
        for any full subject present in the query even if the target predicate lives on the next hop.
        """
        q_lower = (query or "").lower()
        q_tokens = set(re.findall(r"[a-z0-9_]+", q_lower))
        all_rows = self.get_all_facts(active_only=True)

        results = list(self.query_semantic(query, limit=limit))
        seen_ids = {r["id"] for r in results}

        # Seed subjects directly mentioned in the query (full substring match only)
        frontier_entities = set()
        for r in all_rows:
            subj = r["subject"].strip()
            if len(subj) >= 4 and subj.lower() in q_lower:
                # Avoid pulling unrelated facts when query explicitly asks for secret/password/missing attribute
                if any(w in q_tokens for w in ("password", "secret", "token", "address")) and r["predicate"].lower() not in q_tokens:
                    continue
                if r["id"] not in seen_ids:
                    rc = dict(r)
                    rc["hop"] = 1
                    rc["match_score"] = 2.0
                    results.append(rc)
                    seen_ids.add(r["id"])
                frontier_entities.add(r["object"].strip().lower())

        for r in results:
            frontier_entities.add(str(r["object"]).strip().lower())

        # Expand object -> subject hops (up to max_hops)
        for hop in range(2, max_hops + 1):
            next_frontier = set()
            for r in all_rows:
                if r["id"] in seen_ids:
                    continue
                if r["subject"].strip().lower() in frontier_entities:
                    rc = dict(r)
                    rc["hop"] = hop
                    rc["match_score"] = round(1.5 / hop, 3)
                    results.append(rc)
                    seen_ids.add(r["id"])
                    next_frontier.add(r["object"].strip().lower())
            if not next_frontier:
                break
            frontier_entities = next_frontier

        return results[:limit]

    # ------------------------------------------------------------------
    # Episodic memory (FAISS + JSONL)
    # ------------------------------------------------------------------
    def _load_episodic(self) -> None:
        self._episodes = []
        if self.episodic_meta_path.exists():
            for line in self.episodic_meta_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self._episodes.append(json.loads(line))
        if self.episodic_index_path.exists() and self._episodes:
            idx = faiss.read_index(str(self.episodic_index_path))
            self._index = idx
            self._dim = idx.d
        else:
            self._index = None
            self._dim = None

    def _save_episodic(self) -> None:
        self.episodic_meta_path.write_text(
            "\n".join(json.dumps(ep, ensure_ascii=False) for ep in self._episodes) + ("\n" if self._episodes else ""),
            encoding="utf-8",
        )
        if self._index is not None:
            faiss.write_index(self._index, str(self.episodic_index_path))

    def _embed_normalized(self, texts: list[str]) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("TriMemory requires an embedder llama-server for episodic operations.")
        vecs = self.embedder.embed(texts)
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def add_episode(
        self,
        text: str,
        source: str = "log",
        timestamp: str | None = None,
        tags: list[str] | None = None,
        allow_injection_quarantine: bool = True,
    ) -> dict[str, Any]:
        """Store a timestamped episode in FAISS + JSONL."""
        clean_text = (text or "").strip()
        if not clean_text:
            return {"written": False, "reason": "empty"}
        inj = detect_injection(clean_text)
        if inj and not allow_injection_quarantine:
            return {"written": False, "reason": "injection_detected", "hits": inj}

        ep = {
            "id": len(self._episodes),
            "text": clean_text,
            "source": source,
            "timestamp": timestamp or _utc_now(),
            "tags": tags or [],
            "quarantined_injection": bool(inj),
            "distilled": False,
        }
        if self.embedder is not None:
            vec = self._embed_normalized([clean_text])
            if self._index is None:
                self._dim = vec.shape[1]
                self._index = faiss.IndexFlatIP(self._dim)
            self._index.add(vec)
        self._episodes.append(ep)
        self._save_episodic()
        return {"written": True, "id": ep["id"], "quarantined_injection": bool(inj)}

    def add_episodes_batch(self, items: list[dict[str, Any]]) -> int:
        """Batch-embed and add multiple episodic records efficiently."""
        if not items:
            return 0
        texts = [str(it.get("text", "")).strip() for it in items]
        valid = [(it, tx) for it, tx in zip(items, texts) if tx]
        if not valid:
            return 0
        vecs = self._embed_normalized([tx for _, tx in valid]) if self.embedder is not None else None
        if vecs is not None and self._index is None:
            self._dim = vecs.shape[1]
            self._index = faiss.IndexFlatIP(self._dim)
        if vecs is not None:
            self._index.add(vecs)
        for it, tx in valid:
            inj = detect_injection(tx)
            self._episodes.append({
                "id": len(self._episodes),
                "text": tx,
                "source": it.get("source", "log"),
                "timestamp": it.get("timestamp") or _utc_now(),
                "tags": it.get("tags") or [],
                "quarantined_injection": bool(inj),
                "distilled": False,
            })
        self._save_episodic()
        return len(valid)

    def query_episodic(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.38,
        include_quarantined: bool = False,
    ) -> list[dict[str, Any]]:
        if not self._episodes or self._index is None or self._index.ntotal == 0 or self.embedder is None:
            return []
        q_vec = self._embed_normalized([query])
        k = min(max(top_k * 2, top_k), self._index.ntotal)
        scores, idxs = self._index.search(q_vec, k)
        out = []
        for sc, ix in zip(scores[0], idxs[0]):
            if ix < 0 or ix >= len(self._episodes):
                continue
            if float(sc) < min_score:
                continue
            ep = dict(self._episodes[int(ix)])
            if ep.get("quarantined_injection") and not include_quarantined:
                continue
            ep["score"] = round(float(sc), 4)
            out.append(ep)
            if len(out) >= top_k:
                break
        return out

    def rebuild_episodic_index(self, episodes: list[dict[str, Any]]) -> None:
        """Rebuild FAISS index and JSONL after sleep-cycle pruning."""
        self._episodes = []
        if not episodes:
            self._index = faiss.IndexFlatIP(self._dim) if self._dim else None
            self._save_episodic()
            return
        texts = [e["text"] for e in episodes]
        vecs = self._embed_normalized(texts) if self.embedder is not None else None
        if vecs is not None:
            self._dim = vecs.shape[1]
            self._index = faiss.IndexFlatIP(self._dim)
            self._index.add(vecs)
        for new_id, e in enumerate(episodes):
            ec = dict(e)
            ec["id"] = new_id
            self._episodes.append(ec)
        self._save_episodic()

    def get_all_episodes(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._episodes]

    # ------------------------------------------------------------------
    # Procedural memory (Markdown playbooks)
    # ------------------------------------------------------------------
    def load_playbook(self, name: str) -> str:
        p = self.playbooks_dir / f"{name}.md"
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8").strip()

    def get_relevant_playbooks(self, intent: str) -> str:
        parts = [self.load_playbook("core_ethics")]
        if intent == "hinglish":
            parts.append(self.load_playbook("hinglish_policy"))
        elif intent in ("memory_lookup", "unknown_check"):
            parts.append(self.load_playbook("unknown_policy"))
        elif intent == "routing":
            parts.append(self.load_playbook("routing_policy"))
        parts.append(self.load_playbook("injection_defense"))
        return "\n\n".join(p for p in parts if p)

    # ------------------------------------------------------------------
    # Snapshots & rollback + memory overhead measurement
    # ------------------------------------------------------------------
    def create_snapshot(self, label: str | None = None) -> str:
        snap_id = label or f"snap_{int(time.time() * 1000)}"
        snap_dir = self.snapshots_dir / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        self._conn.commit()
        if self.semantic_db_path.exists():
            shutil.copy2(self.semantic_db_path, snap_dir / "semantic.db")
        if self.episodic_index_path.exists():
            shutil.copy2(self.episodic_index_path, snap_dir / "episodic.faiss")
        if self.episodic_meta_path.exists():
            shutil.copy2(self.episodic_meta_path, snap_dir / "episodic_meta.jsonl")
        return snap_id

    def rollback(self, snap_id: str) -> bool:
        snap_dir = self.snapshots_dir / snap_id
        if not snap_dir.exists():
            return False
        self.close()
        if (snap_dir / "semantic.db").exists():
            shutil.copy2(snap_dir / "semantic.db", self.semantic_db_path)
        if (snap_dir / "episodic.faiss").exists():
            shutil.copy2(snap_dir / "episodic.faiss", self.episodic_index_path)
        if (snap_dir / "episodic_meta.jsonl").exists():
            shutil.copy2(snap_dir / "episodic_meta.jsonl", self.episodic_meta_path)
        self._conn = sqlite3.connect(str(self.semantic_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._load_episodic()
        return True

    def disk_overhead_mb(self) -> dict[str, float]:
        def sz(p: Path) -> float:
            return round(p.stat().st_size / (1024 * 1024), 4) if p.exists() else 0.0
        pb = sum(sz(f) for f in self.playbooks_dir.glob("*.md")) if self.playbooks_dir.exists() else 0.0
        return {
            "semantic_db_mb": sz(self.semantic_db_path),
            "episodic_faiss_mb": sz(self.episodic_index_path),
            "episodic_meta_mb": sz(self.episodic_meta_path),
            "playbooks_mb": round(pb, 4),
            "total_disk_mb": round(
                sz(self.semantic_db_path) + sz(self.episodic_index_path) + sz(self.episodic_meta_path) + pb, 4
            ),
        }
