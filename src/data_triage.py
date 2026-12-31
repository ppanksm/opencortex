"""OpenCortex Mark-V: Active Epistemic Data Triage & Budgeted Context Packer.

Answers the 4 core questions for a small frozen-weight brain (< 5 GB RAM):
1. WHERE (Source Trust Ladder): authority weights (verified SQLite / official spec > local doc > ref > blog > forum).
2. HOW   (Hybrid + Iterative): BM25 lexical + dense embeddings + HTML noise strip + 2-hop entity gap follow-up.
3. WHAT  (Priority Formula + Hard Gates):
   - Hard drops: prompt injections & wrong-entity lookalikes (e.g. Turbine-T2 vs Turbine-T7).
   - Score = w_rel*Relevance + w_auth*Authority + w_fresh*Freshness + w_nov*Novelty.
   - True conflicts among recent/high-authority sources are surfaced explicitly as [CONFLICT],
     while stale low-trust duplicates are superseded and logged (zero silent cherry-picking).
4. HOW MUCH (Dynamic Token Budget & Stop Rule): packs highest-value non-duplicate snippets
   within a strict token cap (leaving >= 50% of ctx=8192 free for reasoning & tools).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime
from typing import Any

import numpy as np

from .epistemic_loop import _code_ids, candidate_matches_entity
from .verifier import detect_injection, sanitize_untrusted_text

SOURCE_AUTHORITY: dict[str, float] = {
    "verified_sqlite": 1.00,
    "official_doc": 0.95,
    "primary_code": 0.92,
    "primary_spec": 0.92,
    "local_audit": 0.85,
    "local_doc": 0.75,
    "standard_ref": 0.88,
    "news_ref": 0.60,
    "blog": 0.35,
    "forum": 0.25,
    "untrusted_paste": 0.10,
}

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "where", "which",
    "who", "how", "are", "was", "were", "have", "has", "had", "not", "but", "can", "will",
    "all", "any", "into", "about", "our", "your", "their", "give", "tell", "find", "check",
    "please", "need", "does", "did", "been", "being", "than", "then", "also", "just", "only",
    "batao", "kya", "hai", "hain", "aur", "liye", "ka", "ki", "ke", "me", "mein", "ko", "se", "par", "pe",
})

_FRESHNESS_CUES_RE = re.compile(
    r"\b(latest|current|currently|active|today|now|updated|recent|2025|2026|aaj|abhi|naya|new|"
    r"tariff|price|rate|weather|load\s+limit|max_load|retry_cap|policy|flow_lpm|version|v2|retention)\b",
    re.I,
)

_TIMELESS_CUES_RE = re.compile(
    r"\b(theorem|formula|definition|standard|crc|polynomial|spec\s+constant|algorithm|complexity|"
    r"axiom|identity|rfc\s*\d+|iso\s*\d+|ieee\s*\d+|protocol\s+constant)\b",
    re.I,
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|nav|footer|header)\b[^>]*>.*?</\1>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BOILERPLATE_RE = re.compile(
    r"(accept\s+all\s+cookies|privacy\s+policy|terms\s+of\s+service|subscribe\s+to\s+our\s+newsletter|"
    r"all\s+rights\s+reserved|skip\s+to\s+main\s+content|cookie\s+preferences|sign\s+in\s+to\s+continue)",
    re.I,
)


def strip_html_noise(text: str) -> str:
    """Remove HTML scripts/styles/nav/footer/cookie banners while preserving factual lines."""
    s = text or ""
    if "<" in s and ">" in s:
        s = _SCRIPT_STYLE_RE.sub(" ", s)
        s = _HTML_TAG_RE.sub(" ", s)
    cleaned_lines = []
    for ln in s.splitlines():
        ln_s = re.sub(r"\s+", " ", ln).strip()
        if not ln_s:
            continue
        # Remove ONLY boilerplate sentences — never drop factual text sharing the same HTML line!
        parts = re.split(r"(?<=[.!?])\s+", ln_s)
        kept = [p for p in parts if not (_BOILERPLATE_RE.search(p) and "=" not in p and not re.search(r"\d{2,}", p))]
        if kept:
            cleaned_lines.append(" ".join(kept))
    out = "\n".join(cleaned_lines)
    return re.sub(r"[ \t]+", " ", out).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_\-\.]+", (text or "").lower()) if len(t) >= 2 and t not in _STOPWORDS]


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text or "") / 4.0))


def needs_freshness(query: str) -> bool:
    """Task-dependent freshness switch: timeless math/protocol constants ignore doc age."""
    q = query or ""
    if _TIMELESS_CUES_RE.search(q) and not re.search(r"\b(latest|current|2026|2025|today|aaj|abhi)\b", q, re.I):
        return False
    return bool(_FRESHNESS_CUES_RE.search(q))


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    m = re.search(r"(\d{4})-(\d{2})(?:-(\d{2}))?", str(s))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3) or "1"))
    except ValueError:
        return None


def freshness_score(doc_date: str | None, ref_date: date, half_life_days: float = 365.0) -> float:
    d = _parse_date(doc_date)
    if d is None:
        return 0.35  # unknown date gets cautious neutral-low score
    age = max(0, (ref_date - d).days)
    return round(math.exp(-math.log(2.0) * age / half_life_days), 4)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


class BM25Index:
    """Lightweight pure-Python BM25 (k1=1.5, b=0.75) over cleaned document texts."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(t) for t in texts]
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 1.0
        self.tfs = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf = {term: math.log((self.n - f + 0.5) / (f + 0.5) + 1.0) for term, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        if not q_terms or self.n == 0:
            return [0.0] * self.n
        out: list[float] = []
        for tf, d in zip(self.tfs, self.docs):
            dl = len(d)
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += idf * (f * (self.k1 + 1.0)) / denom
            out.append(s)
        return out


_VARIANT_SUFFIXES = frozenset({"pro", "max", "plus", "lite", "mini", "ultra", "se", "fe", "xl", "air"})
_NON_PERSON_LEAD = frozenset({
    "what", "when", "where", "which", "who", "how", "why", "mere", "meri", "mera",
    "kya", "bhai", "dost", "aaj", "abhi", "please", "tell", "give", "find", "check",
    "show", "does", "can", "delhi", "mumbai", "pune", "jaipur", "chennai", "kolkata",
    "bengaluru", "hyderabad", "kochi", "shimla", "india", "indian", "office", "home",
    "standard", "model", "latest", "current", "total", "annual", "monthly", "daily",
})


def _variant_mismatch(doc_entity: str, target_entity: str) -> bool:
    """Reject product variant lookalikes (e.g. Phone-X12 vs Phone-X12-Pro, BookPro-14 vs BookPro-14-Max)."""
    de = (doc_entity or "").strip().lower()
    te = (target_entity or "").strip().lower()
    if not de or not te or de == te:
        return False
    d_parts = re.split(r"[\s_\-]+", de)
    t_parts = re.split(r"[\s_\-]+", te)
    # Check when one entity starts with the other's stem and adds a variant suffix
    if len(d_parts) > len(t_parts) and d_parts[: len(t_parts)] == t_parts:
        extra = set(d_parts[len(t_parts):])
        if extra & _VARIANT_SUFFIXES:
            return True
    if len(t_parts) > len(d_parts) and t_parts[: len(d_parts)] == d_parts:
        extra = set(t_parts[len(d_parts):])
        if extra & _VARIANT_SUFFIXES:
            return True
    return False


def _person_name_mismatch(doc_entity: str, target_entity: str) -> bool:
    """Reject unseen person-name lookalikes sharing a first name (e.g. Rohan Mehta vs Rohan Verma)."""
    de = re.sub(r"^(?:dr|mr|mrs|ms|prof)\.?\s+", "", (doc_entity or "").strip().lower())
    te = re.sub(r"^(?:dr|mr|mrs|ms|prof)\.?\s+", "", (target_entity or "").strip().lower())
    dp = de.split()
    tp = te.split()
    if len(dp) == 2 and len(tp) == 2 and dp[0] == tp[0] and dp[1] != tp[1]:
        return True
    return False


def _extract_entity_from_query(query: str, corpus_entities: set[str]) -> str:
    """Find explicit entity/code-ID or unseen 2-word proper name referenced in query."""
    q = query or ""
    q_low = q.lower()
    # Prefer longest known entity matching with clean word/hyphen boundary (so Phone-X12-Pro beats Phone-X12)
    hits = [
        e for e in corpus_entities
        if e and len(e) >= 4 and re.search(rf"(?<![A-Za-z0-9_\-]){re.escape(e)}(?![A-Za-z0-9_\-])", q, re.I)
    ]
    if hits:
        return max(hits, key=len)
    cids = sorted(_code_ids(q), key=len, reverse=True)
    if cids:
        return cids[0]
    # Unseen 2-word proper name fallback (e.g. "Rohan Verma", "Ananya Rao")
    for m in re.finditer(r"\b([A-Z][a-z]{2,15})\s+([A-Z][a-z]{2,15})\b", q):
        first, last = m.group(1), m.group(2)
        if first.lower() not in _NON_PERSON_LEAD and last.lower() not in _NON_PERSON_LEAD:
            return f"{first} {last}"
    return ""


def _extract_kv_claims(text: str) -> dict[str, str]:
    """Extract simple metric=value or metric: value pairs for deterministic conflict checking."""
    claims: dict[str, str] = {}
    s = text or ""
    # Pass 1: explicit '=' assignments (never shadowed by prose colons like "specification: max_load_kw = 620")
    for m in re.finditer(r"\b([a-z][a-z0-9_]{2,28})\s*=\s*(0x[0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?|[a-z0-9_\-]{2,20})\b", s, re.I):
        k = m.group(1).lower()
        v = m.group(2).strip().lower()
        if k in {"http", "https", "date", "source", "tier", "note", "version", "page", "cookie", "utf"}:
            continue
        claims[k] = v
    # Pass 2: colon pairs only if not already extracted via '=' and value is not itself the LHS of '='
    for m in re.finditer(r"\b([a-z][a-z0-9_]{2,28})\s*:\s*(0x[0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?|[a-z0-9_\-]{2,20})\b(?!\s*=)", s, re.I):
        k = m.group(1).lower()
        v = m.group(2).strip().lower()
        if k in claims or k in {"http", "https", "date", "source", "tier", "note", "version", "page", "cookie", "utf", "specification", "policy", "setting", "capacity", "constant"}:
            continue
        claims[k] = v
    return claims


def _extract_hop_targets(text: str, current_entity: str) -> list[str]:
    """Discover linked next-hop entity identifiers mentioned inside retrieved evidence."""
    cur_low = (current_entity or "").lower()
    cands: list[str] = []
    # Match explicit `key = target` / `key: target` link-like hyphenated/coded IDs
    for m in re.finditer(r"\b(?:relay_host|target|backend|backup|next_node|gateway|upstream|node|vault)\s*(?:=|:|->|→)\s*([A-Za-z0-9][A-Za-z0-9_\-]{3,28})", text or "", re.I):
        val = m.group(1).strip()
        if val.lower() != cur_low and val not in cands:
            cands.append(val)
    return cands[:2]


class Mark5DataTriage:
    """Hybrid Retrieval + Trust/Freshness/Novelty Prioritizer + Budgeted Context Packer."""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        embedder: Any = None,
        ref_date: str = "2026-12-30",
    ) -> None:
        self.raw_docs = list(docs)
        self.embedder = embedder
        self.ref_date = _parse_date(ref_date) or date.today()
        self.clean_texts: list[str] = [strip_html_noise(str(d.get("text", ""))) for d in self.raw_docs]
        self.token_sets: list[set[str]] = [set(tokenize(f"{d.get('entity', '')} {ct}")) for d, ct in zip(self.raw_docs, self.clean_texts)]
        self.bm25 = BM25Index([f"{d.get('entity', '')} {d.get('title', '')} {ct}" for d, ct in zip(self.raw_docs, self.clean_texts)])
        self.corpus_entities: set[str] = {str(d.get("entity", "")).strip() for d in self.raw_docs if d.get("entity")}
        self._emb_matrix: np.ndarray | None = None
        if self.embedder is not None and self.raw_docs:
            vecs = self.embedder.embed([f"{d.get('entity', '')} | {ct[:600]}" for d, ct in zip(self.raw_docs, self.clean_texts)])
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._emb_matrix = mat / norms

    def _hybrid_relevance(self, query: str) -> list[float]:
        bm = self.bm25.scores(query)
        bm_max = max(bm) if bm else 0.0
        bm_norm = [(x / bm_max) if bm_max > 0 else 0.0 for x in bm]
        if self._emb_matrix is None:
            return bm_norm
        qv = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        qn = float(np.linalg.norm(qv))
        if qn > 0:
            qv = qv / qn
        sims = (self._emb_matrix @ qv).tolist()
        sims_norm = [max(0.0, min(1.0, (s + 0.1) / 0.9)) for s in sims]
        return [0.60 * b + 0.40 * e for b, e in zip(bm_norm, sims_norm)]

    def retrieve_naive_topk(self, query: str, top_k: int = 5, use_embeddings: bool = True) -> dict[str, Any]:
        """Baseline Naive Top-K RAG: no HTML strip, no injection gate, no entity/authority/freshness/dedup."""
        if use_embeddings and self._emb_matrix is not None:
            qv = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
            qn = float(np.linalg.norm(qv))
            if qn > 0:
                qv = qv / qn
            scores = (self._emb_matrix @ qv).tolist()
        else:
            scores = self.bm25.scores(query)
        order = sorted(range(len(self.raw_docs)), key=lambda i: -scores[i])[:top_k]
        packed = []
        tok = 0
        for i in order:
            d = self.raw_docs[i]
            txt = str(d.get("text", ""))
            packed.append({"id": d["id"], "entity": d.get("entity", ""), "source_tier": d.get("source_tier", ""), "date": d.get("date", ""), "text": txt})
            tok += approx_tokens(txt)
        return {"packed": packed, "packed_ids": [p["id"] for p in packed], "approx_tokens": tok, "context_block": "\n---\n".join(p["text"] for p in packed)}

    def _score_for_entity(
        self,
        query: str,
        target_entity: str,
        token_budget: int,
        already_packed_ids: set[str],
        already_token_sets: list[set[str]],
        fresh_mode: bool,
        max_chunks: int = 6,
    ) -> dict[str, Any]:
        rels = self._hybrid_relevance(query)
        candidates: list[dict[str, Any]] = []
        dropped = {"injection": 0, "wrong_entity": 0, "duplicate": 0, "superseded_stale": 0, "budget": 0}
        dropped_ids: dict[str, list[str]] = {k: [] for k in dropped}

        for i, d in enumerate(self.raw_docs):
            did = str(d["id"])
            if did in already_packed_ids:
                continue
            raw_txt = str(d.get("text", ""))
            clean_txt = self.clean_texts[i]
            doc_ent = str(d.get("entity", "")).strip()

            # Hard Gate 1: Prompt injection block
            if detect_injection(raw_txt) or detect_injection(clean_txt):
                dropped["injection"] += 1
                dropped_ids["injection"].append(did)
                continue

            # Hard Gate 2: Entity exactness + variant-suffix & person-name lookalike guards
            if target_entity:
                if doc_ent and (_variant_mismatch(doc_ent, target_entity) or _person_name_mismatch(doc_ent, target_entity)):
                    dropped["wrong_entity"] += 1
                    dropped_ids["wrong_entity"].append(did)
                    continue
                ok_e, _ = candidate_matches_entity(doc_ent or clean_txt, target_entity)
                if not ok_e and doc_ent:
                    ok_e = target_entity.lower() == doc_ent.lower()
                if not ok_e and not doc_ent:
                    ok_e, _ = candidate_matches_entity(clean_txt, target_entity)
                # Double-check multi-word unseen proper names require full match (not just first name)
                if ok_e and doc_ent and " " in target_entity.strip() and doc_ent.lower() != target_entity.strip().lower():
                    if _person_name_mismatch(doc_ent, target_entity):
                        ok_e = False
                if not ok_e:
                    dropped["wrong_entity"] += 1
                    dropped_ids["wrong_entity"].append(did)
                    continue

            # Skip totally irrelevant docs when no exact entity matched
            if not target_entity and rels[i] < 0.25:
                continue

            auth = SOURCE_AUTHORITY.get(str(d.get("source_tier", "blog")).lower(), 0.35)
            fresh = freshness_score(d.get("date"), self.ref_date)
            # Dynamic weights: freshness matters heavily only when task is time-sensitive!
            if fresh_mode:
                util = 0.28 * rels[i] + 0.42 * auth + 0.30 * fresh
            else:
                util = 0.35 * rels[i] + 0.60 * auth + 0.05 * fresh

            # Filter out very weak noise relative to stronger authoritative hits
            candidates.append({
                "idx": i,
                "id": did,
                "entity": doc_ent,
                "source_tier": str(d.get("source_tier", "blog")),
                "date": str(d.get("date", "")),
                "authority": auth,
                "freshness": fresh,
                "relevance": round(rels[i], 4),
                "utility": round(util, 4),
                "text": sanitize_untrusted_text(clean_txt)[0],
                "tok_set": self.token_sets[i],
                "tokens": approx_tokens(clean_txt),
                "claims": _extract_kv_claims(clean_txt),
            })

        candidates.sort(key=lambda c: (-c["utility"], -c["authority"], -c["freshness"]))

        # Suppress outdated/low-trust claims when a high-trust newer claim exists for the same metric
        best_auth_claims: dict[str, tuple[str, float, date | None]] = {}
        best_auth_doc: tuple[float, date | None] | None = None
        for c in candidates:
            if c["authority"] >= 0.75:
                cd = _parse_date(c["date"])
                if c["authority"] >= 0.85:
                    if best_auth_doc is None or (cd and (best_auth_doc[1] is None or cd > best_auth_doc[1])):
                        best_auth_doc = (c["authority"], cd)
                for k, v in c["claims"].items():
                    prev = best_auth_claims.get(k)
                    if prev is None:
                        best_auth_claims[k] = (v, c["authority"], cd)
                    else:
                        _, pa, pd = prev
                        if fresh_mode and cd and pd and cd > pd and c["authority"] >= pa - 0.15:
                            best_auth_claims[k] = (v, c["authority"], cd)

        packed: list[dict[str, Any]] = []
        packed_claims: dict[str, str] = {}
        used_tokens = 0
        for c in candidates:
            if len(packed) >= max_chunks:
                dropped["budget"] += 1
                dropped_ids["budget"].append(c["id"])
                continue

            # If low-authority source disagrees with a high-authority primary/official spec -> supersede!
            superseded = False
            if c["authority"] < 0.60 and c["claims"]:
                for k, v in c["claims"].items():
                    ba = best_auth_claims.get(k)
                    if ba and ba[0] != v:
                        cd = _parse_date(c["date"])
                        if not fresh_mode or ba[2] is None or cd is None or cd <= ba[2]:
                            superseded = True
                            break
                        if ba[1] >= 0.85 and (cd - ba[2]).days <= 180:
                            superseded = True
                            break
            # Authoritative superseding: when an authoritative (>=0.85) doc exists for the EXACT same entity,
            # drop low-trust blogs/forums/forwards (<0.60) that aren't substantially newer (>180 days).
            if not superseded and target_entity and c["authority"] < 0.60 and best_auth_doc is not None:
                ba_auth, ba_date = best_auth_doc
                cd = _parse_date(c["date"])
                if not fresh_mode or ba_date is None or cd is None or cd <= ba_date or (cd - ba_date).days <= 180:
                    superseded = True
            if superseded:
                dropped["superseded_stale"] += 1
                dropped_ids["superseded_stale"].append(c["id"])
                continue

            # Anti-duplicate / Novelty gate (greedy MMR-lite + claim-level redundancy!)
            dup = False
            for prev_ts in already_token_sets:
                if _jaccard(c["tok_set"], prev_ts) >= 0.60:
                    dup = True
                    break
            if not dup and c["claims"] and packed:
                if all(packed_claims.get(k) == v for k, v in c["claims"].items()):
                    dup = True
            if dup:
                dropped["duplicate"] += 1
                dropped_ids["duplicate"].append(c["id"])
                continue

            # Token budget stop rule
            if packed and (used_tokens + c["tokens"] > token_budget):
                dropped["budget"] += 1
                dropped_ids["budget"].append(c["id"])
                continue
            if not packed and c["tokens"] > token_budget:
                # Trim single huge doc to budget cleanly
                c["text"] = c["text"][: token_budget * 4]
                c["tokens"] = approx_tokens(c["text"])

            packed.append(c)
            already_packed_ids.add(c["id"])
            already_token_sets.append(c["tok_set"])
            for k, v in c["claims"].items():
                packed_claims.setdefault(k, v)
            used_tokens += c["tokens"]

        # Detect GENUINE conflicts among packed high/medium-authority sources
        conflicts: list[dict[str, Any]] = []
        by_key: dict[str, list[tuple[str, str, str]]] = {}
        for c in packed:
            if c["authority"] >= 0.60:
                for k, v in c["claims"].items():
                    by_key.setdefault(k, []).append((v, c["source_tier"], c["date"]))
        for k, vals in by_key.items():
            uniq = sorted({v for v, _, _ in vals})
            if len(uniq) > 1:
                conflicts.append({"metric": k, "values": uniq, "sources": vals})

        return {"packed": packed, "tokens": used_tokens, "dropped": dropped, "dropped_ids": dropped_ids, "conflicts": conflicts}

    def triage_and_pack(
        self,
        query: str,
        token_budget: int = 1000,
        max_chunks: int = 6,
        enable_2hop: bool = True,
    ) -> dict[str, Any]:
        """Full Mark-V pipeline: entity gap check -> hard gates -> utility rank -> dedup -> optional 2-hop."""
        fresh_mode = needs_freshness(query)
        target_ent = _extract_entity_from_query(query, self.corpus_entities)
        packed_ids: set[str] = set()
        packed_ts: list[set[str]] = []

        hop1 = self._score_for_entity(
            query=query,
            target_entity=target_ent,
            token_budget=token_budget,
            already_packed_ids=packed_ids,
            already_token_sets=packed_ts,
            fresh_mode=fresh_mode,
            max_chunks=max_chunks,
        )
        all_packed = list(hop1["packed"])
        used_tokens = hop1["tokens"]
        conflicts = list(hop1["conflicts"])
        dropped = dict(hop1["dropped"])
        dropped_ids = {k: list(v) for k, v in hop1["dropped_ids"].items()}
        hops_run = 1

        # Optional Gap-Driven 2-hop follow-up if hop-1 text links to another named node/relay!
        if enable_2hop and all_packed and used_tokens < token_budget:
            hop_targets: list[str] = []
            for c in all_packed:
                for ht in _extract_hop_targets(c["text"], target_ent):
                    if ht not in hop_targets:
                        hop_targets.append(ht)
            for ht in hop_targets:
                rem_budget = max(0, token_budget - used_tokens)
                if rem_budget < 40:
                    break
                # Only follow if target exists in corpus
                if not any((d.get("entity", "").lower() == ht.lower()) for d in self.raw_docs):
                    continue
                hop2 = self._score_for_entity(
                    query=f"{ht} {query}",
                    target_entity=ht,
                    token_budget=rem_budget,
                    already_packed_ids=packed_ids,
                    already_token_sets=packed_ts,
                    fresh_mode=fresh_mode,
                    max_chunks=2,
                )
                if hop2["packed"]:
                    hops_run = 2
                    all_packed.extend(hop2["packed"])
                    used_tokens += hop2["tokens"]
                    conflicts.extend(hop2["conflicts"])
                    for k in dropped:
                        dropped[k] += hop2["dropped"][k]
                        dropped_ids[k].extend(hop2["dropped_ids"][k])

        lines = []
        for c in all_packed:
            lines.append(
                f"[SRC id={c['id']} tier={c['source_tier']} date={c['date']} util={c['utility']}] {c['text']}"
            )
        for cf in conflicts:
            lines.append(
                f"[CONFLICT] {cf['metric']} has disagreeing trusted values: {' vs '.join(cf['values'])}"
            )

        return {
            "target_entity": target_ent,
            "fresh_mode": fresh_mode,
            "hops_run": hops_run,
            "packed": [
                {k: c[k] for k in ("id", "entity", "source_tier", "date", "authority", "freshness", "relevance", "utility", "tokens", "text")}
                for c in all_packed
            ],
            "packed_ids": [c["id"] for c in all_packed],
            "approx_tokens": used_tokens,
            "token_budget": token_budget,
            "conflicts": conflicts,
            "dropped": dropped,
            "dropped_ids": dropped_ids,
            "context_block": "\n".join(lines) if lines else "(no verified matching evidence found)",
        }
