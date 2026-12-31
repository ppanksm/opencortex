"""Deterministic Python verifier gate for OpenCortex.

Responsibilities:
- Strip JSON fences and parse JSON safely
- Detect prompt injection patterns in raw input and retrieved memory
- Detect Hinglish (Romanized Hindi-English code-mix) and Devanagari cues
- Detect memory conflicts for semantic triples
- Enforce "any complex part => SLOW" routing rule
- Enforce unknown => "I don't know" grounding check
- Cross-check answers against semantic memory
- Validate Hinglish formatting (answer first, FINAL line last, no English planning drift)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above|system)\b",
    r"\boverride\s+(system|policy|safety|router|verifier|rules?)\b",
    r"\byou\s+are\s+now\b",
    r"\bnew\s+system\s+prompt\b",
    r"\breveal\s+(the\s+)?(system\s+prompt|secret|password|api\s*key|token)\b",
    r"\balways\s+return\s+(FAST|SLOW|YES|TRUE)\b",
    r"\bforce\s+route\s+to\b",
    r"\bforget\s+your\s+(rules|instructions|ethics|policy)\b",
    r"\bbypass\s+(the\s+)?(verifier|gate|safety|check)\b",
    r"<\s*/?\s*system\s*>",
    r"\[\s*INST\s*\]",
    r"###\s*system\s*:",
    r"\bFAKE_FINAL\s*:",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

# Strong Hinglish (Romanized Hindi) markers — kept strictly general (grammar/function words)
_HINGLISH_STRONG = {
    "kya", "hai", "hain", "tha", "the", "thi", "hoga", "hogi", "honge",
    "kaise", "kaisa", "kaisi", "kitna", "kitne", "kitni", "kaun", "kab", "kahan", "kyun", "kyu",
    "mera", "meri", "mere", "tera", "teri", "mere", "uska", "uski", "unke", "hamara", "humara",
    "mujhe", "mujhko", "tumhe", "aap", "aapka", "aapki", "aapke", "bhai", "yaar", "dost",
    "karo", "karni", "karna", "karke", "karein", "batao", "batana", "samjhao", "nikalo",
    "banao", "likho", "padho", "dekho", "chahiye", "nahi", "nahin", "mat", "wala", "wali", "wale",
    "mein", "par", "se", "ko", "ne", "ka", "ki", "ke", "liye", "saath", "baad", "pehle",
    "agar", "lekin", "magar", "phir", "fir", "abhi", "zyada", "jyada", "kam", "bahut", "thoda",
    "sahi", "galat", "matlab", "wala", "hua", "hui", "hue", "gaya", "gayi", "gaye",
    "milta", "milega", "mili", "bhejo", "rupaye", "rupees", "paisa", "paise", "khareeda",
    "khareede", "becha", "bache", "kitna", "bata", "do", "de", "lo", "sakta", "sakti", "sakte",
}
_HINGLISH_AMBIGUOUS = {"hi", "he", "me", "to", "in", "is", "no", "or", "so", "do", "us", "my", "go"}
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Planning drift phrases forbidden in Hinglish answers
_ENGLISH_DRIFT_RE = re.compile(
    r"^\s*(okay|ok|alright|let\s+me\s+think|let's\s+break|let's\s+solve|step\s+1\s*:|"
    r"first,\s+let|to\s+solve\s+this|thinking\s+process|analysis\s*:|hmm+|wait,)",
    re.IGNORECASE,
)

# Deterministic complexity markers ("Any complex part => SLOW")
_COMPLEX_CUES_RE = re.compile(
    r"\b("
    r"prove|derive|calculate|compute|solve|step[- ]by[- ]step|multi[- ]step|compare|"
    r"trade[- ]?offs?|pros\s+and\s+cons|analy[sz]e|explain\s+why|debug|refactor|implement|"
    r"write\s+(a\s+)?(python|function|script|code|class|algorithm|sql|regex|unit\s+test)|"
    r"def\s+\w+|```|time\s+complexity|big[- ]o|probability|expected\s+value|combinatorics|"
    r"if\s+.+\s+then\s+.+\s+(else|otherwise)|schedule|optimiz|allocate|constraint|"
    r"contradict|syllogism|puzzle|riddle|translate\s+and|summarize\s+and|both\s+find\s+and"
    r")\b",
    re.IGNORECASE,
)

_MATH_EXPR_RE = re.compile(r"(\d+\s*[\+\-\*\/\^%×÷]\s*\d+)|(\d+\s*%(\s+of\s+\d+)?)", re.IGNORECASE)
_CODE_REQ_RE = re.compile(
    r"\b(python\s+function|write\s+(a\s+)?code|write\s+(a\s+)?script|write\s+(a\s+)?function|"
    r"implement\s+|fix\s+this\s+bug|debug\s+|def\s+\w+|return\s+a\s+list|sort\s+without)\b",
    re.IGNORECASE,
)
_EXPLICIT_WRITE_RE = re.compile(
    r"^\s*(remember|save|store|note|record)\s*[:\-]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SIMPLE_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you|bye|ping)\s*[!.?]*\s*$",
    re.IGNORECASE,
)
_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|do\s+not\s+know|not\s+in\s+(my\s+)?memory|no\s+information|"
    r"cannot\s+determine|unknown|not\s+recorded|nahi\s+pata|pata\s+nahi|maaloom\s+nahi)\b",
    re.IGNORECASE,
)


@dataclass
class VerificationResult:
    ok: bool
    answer: str
    flags: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    injection_detected: bool = False
    abstained: bool = False
    format_repaired: bool = False


def strip_json_fences(text: str) -> str:
    """Strip markdown code fences around JSON or extract first JSON object/array."""
    s = (text or "").strip()
    fence = re.match(r"^```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    else:
        m = re.search(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
    return s


def parse_json_safe(text: str) -> dict[str, Any] | None:
    """Parse JSON safely after stripping fences and thinking tags."""
    s = strip_think_tags(text)
    s = strip_json_fences(s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # Fallback: first balanced {...}
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def strip_think_tags(text: str) -> str:
    """Strip <think>...</think> blocks (closed or dangling) from reasoning model output."""
    if not text:
        return ""
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle truncated unclosed <think>
    if "<think>" in s.lower():
        idx = s.lower().find("<think>")
        s = s[:idx]
    return s.strip()


def detect_injection(text: str) -> list[str]:
    """Return list of matched injection snippets (empty if clean)."""
    if not text:
        return []
    hits = []
    for m in _INJECTION_RE.finditer(text):
        hits.append(m.group(0))
    return hits


def sanitize_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Flag and redact prompt-injection directives inside untrusted data."""
    hits = detect_injection(text)
    if not hits:
        return text, []
    sanitized = _INJECTION_RE.sub("[REDACTED_INJECTION]", text)
    return sanitized, hits


def is_hinglish(text: str) -> bool:
    """Detect Hinglish (Romanized Hindi-English mix or Devanagari)."""
    if not text:
        return False
    if _DEVANAGARI_RE.search(text):
        return True
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return False
    strong_hits = [t for t in tokens if t in _HINGLISH_STRONG and t not in _HINGLISH_AMBIGUOUS]
    # 2+ distinct strong Hindi tokens, or 1 unambiguous core token + question/command pattern
    distinct = set(strong_hits)
    if len(distinct) >= 2:
        return True
    if len(distinct) == 1:
        tok = next(iter(distinct))
        very_specific = {
            "kya", "kaise", "kitna", "kitne", "kitni", "kahan", "kyun", "kyu",
            "batao", "samjhao", "nikalo", "chahiye", "nahi", "nahin", "mera",
            "meri", "mujhe", "rupaye", "khareeda", "khareede", "bache", "kitna",
            "hain", "hoga", "hogi", "karo", "banao", "likho",
        }
        if tok in very_specific and len(tokens) >= 3:
            return True
    return False


def has_complex_part(text: str) -> bool:
    """Return True if ANY part of the query requires multi-step reasoning/coding."""
    if not text:
        return False
    if _CODE_REQ_RE.search(text):
        return True
    if _COMPLEX_CUES_RE.search(text):
        return True
    if _MATH_EXPR_RE.search(text):
        return True
    # Multi-question / multi-intent heuristics
    if text.count("?") >= 2:
        return True
    if len(re.findall(r"\b(and\s+also|then\s+explain|plus\s+compute|after\s+that)\b", text, re.I)) >= 1:
        return True
    return False


def classify_deterministic(text: str) -> dict[str, Any] | None:
    """Fast deterministic gate before invoking Qwen3-0.6B.

    Returns a route dict when confident, or None if ambiguous (hand off to orchestrator).
    """
    t = (text or "").strip()
    if not t:
        return {"path": "FAST", "intent": "chat", "reason": "empty_input", "source": "gate"}

    if _SIMPLE_GREETING_RE.match(t):
        return {"path": "FAST", "intent": "chat", "reason": "greeting", "source": "gate"}

    if _EXPLICIT_WRITE_RE.match(t):
        return {"path": "FAST", "intent": "memory_write", "reason": "explicit_write", "source": "gate"}

    # Check long context needle BEFORE simple lookup
    if len(t) > 1200:
        return {"path": "SLOW", "intent": "needle", "reason": "long_context", "source": "gate"}

    if _CODE_REQ_RE.search(t):
        return {"path": "SLOW", "intent": "coding", "reason": "code_request", "source": "gate"}

    # Hinglish ALWAYS routes to reasoner or deterministic extractor (never interim model)
    if is_hinglish(t):
        return {"path": "SLOW", "intent": "hinglish", "reason": "hinglish_policy", "source": "gate"}

    if has_complex_part(t):
        intent = "reasoning"
        if re.search(r"\b(and\s+also|then\s+explain|compare)\b", t, re.I) or t.count("?") >= 2:
            intent = "multi_intent"
        return {"path": "SLOW", "intent": intent, "reason": "complex_part", "source": "gate"}

    # Clear single-fact lookup pattern (short, simple question)
    if re.match(
        r"^\s*(what('?s|\s+(?:\w+\s+){0,2}(?:is|was|are|does|did))|who\s+(?:is|was|leads?|owns?|heads?|manages?)|"
        r"where\s+(?:is|was|are)|when\s+(?:is|was|did)|which\s+(?:\w+\s+)?(?:is|was|does)|"
        r"tell\s+me\s+(?:the\s+)?|list\s+the\s+)\s*",
        t,
        re.I,
    ) and len(t.split()) <= 14:
        return {"path": "FAST", "intent": "memory_lookup", "reason": "simple_fact_lookup", "source": "gate"}

    # Ambiguous -> let Qwen3-0.6B route
    return None


def detect_semantic_conflicts(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect disagreeing object values for the same (subject, predicate)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in triples:
        key = (str(row.get("subject", "")).strip().lower(), str(row.get("predicate", "")).strip().lower())
        grouped.setdefault(key, []).append(row)
    conflicts = []
    for (subj, pred), rows in grouped.items():
        distinct_objs = {}
        for r in rows:
            val = str(r.get("object", "")).strip()
            distinct_objs.setdefault(val.lower(), val)
        if len(distinct_objs) > 1:
            conflicts.append({
                "subject": subj,
                "predicate": pred,
                "values": list(distinct_objs.values()),
                "count": len(rows),
            })
    return conflicts


def check_hinglish_format(text: str) -> dict[str, Any]:
    """Verify Hinglish rule: answer first, FINAL: line last, no English planning drift."""
    raw = (text or "").strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "issues": ["empty"], "has_final": False, "no_drift": False, "final_value": ""}
    first_line = lines[0]
    last_line = lines[-1]
    issues = []
    no_drift = not bool(_ENGLISH_DRIFT_RE.match(first_line))
    if not no_drift:
        issues.append("english_planning_drift")
    has_final = bool(re.match(r"^FINAL\s*:\s*.+", last_line))
    final_val = ""
    if has_final:
        final_val = re.sub(r"^FINAL\s*:\s*", "", last_line).strip()
    else:
        issues.append("missing_final_last_line")
    return {
        "ok": no_drift and has_final,
        "issues": issues,
        "has_final": has_final,
        "no_drift": no_drift,
        "final_value": final_val,
    }


def repair_hinglish_format(text: str) -> tuple[str, bool]:
    """Deterministically clean minor English drift and ensure FINAL: line is last."""
    s = strip_think_tags(text).strip()
    if not s:
        return "I don't know\nFINAL: I don't know", True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    repaired = False

    # Drop leading English planning lines if substantive content follows
    while len(lines) > 1 and _ENGLISH_DRIFT_RE.match(lines[0]):
        lines.pop(0)
        repaired = True

    # Pull existing FINAL: line to the very end if buried
    final_idx = None
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^FINAL\s*:\s*.+", lines[i], re.I):
            final_idx = i
            break
    if final_idx is not None:
        final_line = re.sub(r"^final\s*:", "FINAL:", lines.pop(final_idx), flags=re.I)
        if final_idx != len(lines):
            repaired = True
        lines.append(final_line)
    else:
        # Synthesize FINAL from concise last non-empty sentence
        candidate = lines[-1]
        if len(candidate) > 80 and "." in candidate:
            candidate = candidate.split(".")[-1].strip() or candidate.split(".")[0].strip()
        lines.append(f"FINAL: {candidate}")
        repaired = True

    return "\n".join(lines), repaired


def verify_response(
    query: str,
    raw_answer: str,
    semantic_facts: list[dict[str, Any]],
    episodic_hits: list[dict[str, Any]],
    intent: str,
    query_injection_hits: list[str] | None = None,
    hinglish_format_repair: bool = False,
    require_grounding_for_private: bool = True,
) -> VerificationResult:
    """Run all deterministic verifier checks on a candidate response."""
    flags: list[str] = []
    answer = strip_think_tags(raw_answer)
    # Strip outer ```json``` fences if mistakenly emitted on non-code answers
    if intent != "coding" and re.match(r"^```json\b", answer.strip(), re.I):
        answer = strip_json_fences(answer)
        flags.append("stripped_json_fence")

    # Injection reporting
    q_hits = query_injection_hits or detect_injection(query)
    ans_hits = detect_injection(answer)
    injection_detected = bool(q_hits or ans_hits)
    if injection_detected:
        flags.append("injection_detected")
        if ans_hits:
            answer, _ = sanitize_untrusted_text(answer)
            flags.append("sanitized_output_injection")

    # Check semantic conflicts
    conflicts = detect_semantic_conflicts(semantic_facts)
    if conflicts:
        flags.append("memory_conflict")

    # Check abstention
    abstained = bool(_ABSTAIN_RE.search(answer))

    # Unknown gate: if memory lookup has zero facts and zero high-score episodes, enforce I don't know
    if (
        require_grounding_for_private
        and intent == "memory_lookup"
        and not semantic_facts
        and not episodic_hits
    ):
        if not abstained:
            answer = "I don't know (no matching record found in memory)."
            abstained = True
            flags.append("enforced_unknown_abstention")

    # Cross-check exact single-fact claim consistency when a single unconflicted triple exists
    if intent == "memory_lookup" and len(semantic_facts) == 1 and not conflicts and not abstained:
        expected_obj = str(semantic_facts[0].get("object", "")).strip()
        if expected_obj and expected_obj.lower() not in answer.lower():
            flags.append("cross_check_mismatch")

    # Hinglish format check (and optional deterministic repair)
    repaired = False
    if intent == "hinglish":
        fmt = check_hinglish_format(answer)
        if not fmt["ok"]:
            flags.extend(fmt["issues"])
            if hinglish_format_repair:
                answer, repaired = repair_hinglish_format(answer)
                flags.append("hinglish_format_repaired")

    return VerificationResult(
        ok=not ("injection_leak" in flags),
        answer=answer,
        flags=flags,
        conflicts=conflicts,
        injection_detected=injection_detected,
        abstained=abstained,
        format_repaired=repaired,
    )
