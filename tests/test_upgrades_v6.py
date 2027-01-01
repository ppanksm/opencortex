"""Regression tests for deterministic v6.1 upgrades:
1. HumanEval helper-def preservation + symtable undefined-name detection.
2. Mark-VI UNIT_CHECK ANSWER blocker, LOOP_GUARD fix, and reordered SEARCH dedup.
3. Mark-I Counterfactual _ABSTAIN_RE ('Not specified.').
4. Mark-IV generic 1-anchor trigger template learning for 0-LLM reuse.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.run_counterfactual import _ABSTAIN_RE
from benchmarks.run_standard_eval import _find_undefined_names, _run_humaneval_test, _verify_humaneval_candidate
from src.tool_registry import ToolRegistry
from src.virtual_context import PagedContextStore, VirtualContextAgent


def test_humaneval_preserves_helper_defs_and_catches_undefined_names():
    prompt = (
        "def encode_helper(s: str) -> str:\n"
        "    return s[::-1]\n\n"
        "def decode_helper(s: str) -> str:\n"
        '    """Reverse back."""\n'
    )
    # Model outputs ONLY decode_helper (like HumanEval/38 and HumanEval/50)
    code = "def decode_helper(s: str) -> str:\n    return encode_helper(s)\n"
    test_src = "def check(fn):\n    assert fn(encode_helper('abc')) == 'abc'\n"
    ok_dt, msg_dt, _ = _verify_humaneval_candidate(prompt, code, "decode_helper", [])
    assert ok_dt is True, (ok_dt, msg_dt)
    ok_run, msg_run = _run_humaneval_test(prompt, code, test_src, "decode_helper")
    assert ok_run is True, (ok_run, msg_run)

    # Missing import (like HumanEval/101 `re` and HumanEval/144 `gcd`) caught BEFORE hidden tests!
    bad_p = "def use_re(s: str):\n    '''Split words.'''\n"
    bad_c = "def use_re(s: str):\n    return re.split(r'\\s+', s)\n"
    ok_b, msg_b, _ = _verify_humaneval_candidate(bad_p, bad_c, "use_re", [])
    assert ok_b is False and "re" in msg_b and "NameError" in msg_b, (ok_b, msg_b)

    # Valid closures/comprehensions/lambdas must NOT trigger false positives
    good_c = (
        "from typing import List\n"
        "def foo(xs: List[int]) -> List[int]:\n"
        "    k = 2\n"
        "    f = lambda v: v * k\n"
        "    return [f(x) for x in xs if x > 0]\n"
    )
    assert _find_undefined_names(good_c) == []
    # Star-import skipped cleanly
    assert _find_undefined_names("from math import *\ndef g(x): return gcd(x, 6)\n") == []


def test_mark6_unit_check_blocks_premature_answer_and_dedups_reordered_search():
    with tempfile.TemporaryDirectory() as td:
        store = PagedContextStore(Path(td) / "vc.db", page_tokens=200, overlap_chars=20)
        store.ingest_document(
            "d1",
            "Hydra-Pipeline sustained_items_per_min = 420. Approved run_window_hours = 6 hours.",
            title="Hydra spec",
            source_type="verified_sqlite",
            doc_date="2026-10-01",
            entity="Hydra-Pipeline",
            commit=True,
        )
        replies = [
            "CALC: 420 * 6",          # step 1 -> UNIT_CHECK rejected, suggests (420 * 6) * 60
            "CALC: 420 * 6",          # step 2 -> LOOP_GUARD warns REJECTED (NOT emit ANSWER!)
            "ANSWER: 25,200 items",   # step 3 -> ANSWER_BLOCKED_UNIT_CHECK!
            "CALC: (420 * 6) * 60",   # step 4 -> CALC_OK 151200, clears block
            "ANSWER: 151200 items [P0]",
        ]
        seen_prompts: list[str] = []

        class _FakeSrv:
            def __init__(self):
                self.i = 0

            def chat(self, messages, *args, **kwargs):
                seen_prompts.append(messages[-1]["content"])
                txt = replies[min(self.i, len(replies) - 1)]
                self.i += 1
                return {"content": txt, "completion_tokens": 10, "prompt_tokens": 300, "latency_s": 0.01}

        agent = VirtualContextAgent(_FakeSrv(), store, ctx_window=4096, max_steps=6)
        out = agent.solve("How many items can Hydra-Pipeline process in one approved run_window_hours window?")
        assert out["action"] == "ANSWER" and "151200" in out["answer"]
        acts = [t["action"] for t in out["trace"]]
        assert acts == ["UNIT_CHECK", "LOOP_GUARD", "ANSWER_BLOCKED_UNIT", "CALC", "ANSWER"], acts
        assert "Try: CALC: (420 * 6) * 60" in seen_prompts[1]
        assert "REJECTED by UNIT_CHECK" in seen_prompts[2]
        assert "ANSWER_BLOCKED_UNIT_CHECK" in seen_prompts[3]

        # Reordered SEARCH tokens caught by normalized dedup
        r2 = ["SEARCH: Hydra-Pipeline approved run_window_hours", "SEARCH: run_window_hours approved Hydra-Pipeline", "ABSTAIN: done"]

        class _FakeSrv2:
            def __init__(self):
                self.i = 0

            def chat(self, *args, **kwargs):
                txt = r2[min(self.i, len(r2) - 1)]
                self.i += 1
                return {"content": txt, "completion_tokens": 5, "prompt_tokens": 200, "latency_s": 0.01}

        out2 = VirtualContextAgent(_FakeSrv2(), store, ctx_window=4096, max_steps=4).solve("Hydra-Pipeline")
        assert [t["action"] for t in out2["trace"]] == ["SEARCH", "LOOP_GUARD", "ABSTAIN"]
        store.close()


def test_counterfactual_abstain_re_matches_not_specified():
    assert _ABSTAIN_RE.search("Boiling point of Planet Zorbon's liquid nitrogen in this simulation: Not specified.")
    assert _ABSTAIN_RE.search("This value is unspecified in the record.")
    assert _ABSTAIN_RE.search("Cannot verify without memory.")
    assert not _ABSTAIN_RE.search("The boiling point is 77 K.")


def test_mark4_1anchor_trigger_template_generalizes_zero_llm():
    with tempfile.TemporaryDirectory() as td:
        reg = ToolRegistry(Path(td) / "tools")
        res = reg.register_tool(
            tool_id="wx_pulse",
            title="Weather Pulse",
            description="Fetch weather and rain alert",
            triggers=["weather", "rain alert"],
            params=["city"],
            code="def run(params, allowed_hosts):\n    return {'ok': True, 'city': params['city']}\n",
            known_values={"city": ["Jaipur"]},
        )
        assert res["written"] is True
        # Before learning, unseen city in new phrasing misses
        assert reg.extract_params_deterministic(reg.list_tools()[0], "Bengaluru weather today") is None
        # Learn from one verified LLM binding ("Delhi weather check") -> learns 1-anchor '<val> weather'
        reg.learn_param_binding("wx_pulse", "Delhi weather check", {"city": "Delhi"})
        t = reg.list_tools()[0]
        assert reg.extract_params_deterministic(t, "Bengaluru weather today") == {"city": "Bengaluru"}
        assert reg.extract_params_deterministic(t, "Kochi weather rain alert") == {"city": "Kochi"}
        # Filler/trigger words must never be falsely captured as city
        assert reg.extract_params_deterministic(t, "check weather today") is None
        assert reg.extract_params_deterministic(t, "weather report") is None
