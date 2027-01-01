"""Unit tests for GSM8K OpenCortex v6 labeled-scratchpad and stale-anchor fixes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.run_standard_eval import _extract_gsm8k_pred, _last_num_str, _solve_gsm8k_opencortex


def test_last_num_str_handles_labeled_final_and_units():
    assert _last_num_str("Step 1: 200000\nFINAL: 4.0") == "4.0"
    assert _last_num_str("60 minutes = 1.0 hours") == "1.0"
    assert _last_num_str("Total = $1,250") == "1250"
    assert _last_num_str("Delta: -38000.0") == "-38000.0"


def test_gsm8k_v6_restores_labeled_cot_and_removes_stale_step1_anchor():
    captured_prompts: list[tuple[str, str]] = []
    replies = [
        "PYTHON:\n```python\nloan = 200000\nlost = 100000\nprint('Loans:', loan)\nprint('Target:', loan + lost)\n```",
        "PYTHON:\n```python\nyears = 300000 / 75000\nprint('Years:', years)\nprint('FINAL:', years)\n```",
        "ANSWER: #### 4.0",
    ]

    class _FakeServer:
        def __init__(self):
            self.idx = 0

        def chat(self, messages, *args, **kwargs):
            captured_prompts.append((messages[0]["content"], messages[1]["content"]))
            txt = replies[min(self.idx, len(replies) - 1)]
            self.idx += 1
            return {"content": txt, "completion_tokens": 20, "latency_s": 0.01, "finish_reason": "stop"}

    ans, tok, _, tools, trace = _solve_gsm8k_opencortex(_FakeServer(), "Dummy multi-step problem")
    assert _extract_gsm8k_pred(ans) == 4.0
    assert tools == 2 and tok == 60
    assert len(trace) == 3

    sys_p = captured_prompts[0][0]
    assert "labeled intermediate steps" in sys_p
    assert "print('FINAL:', ans)" in sys_p
    assert "ONLY the single exact final numeric answer" not in sys_p

    # Step 2 and Step 3 TOOL_RESULTS must tag steps cleanly without stale Emit ANSWER directives
    step2_user = captured_prompts[1][1]
    step3_user = captured_prompts[2][1]
    assert "[Step 1 PYTHON_OK]" in step2_user
    assert "Emit ANSWER: #### 300000" not in step2_user
    assert "Emit ANSWER: #### 300000" not in step3_user
    assert "[Step 2 PYTHON_OK]" in step3_user
    assert "FINAL: 4.0" in step3_user


def test_gsm8k_v6_keeps_self_consistency_early_stop():
    replies = [
        "PYTHON:\n```python\nprint('60 minutes = 1.0 hours')\n```",
        "PYTHON:\n```python\nprint('FINAL:', 60 / 60)\n```",
    ]

    class _FakeServer:
        def __init__(self):
            self.idx = 0

        def chat(self, *args, **kwargs):
            txt = replies[min(self.idx, len(replies) - 1)]
            self.idx += 1
            return {"content": txt, "completion_tokens": 10, "latency_s": 0.01, "finish_reason": "stop"}

    ans, _, _, tools, trace = _solve_gsm8k_opencortex(_FakeServer(), "How many hours in 60 minutes?")
    assert _extract_gsm8k_pred(ans) == 1.0
    assert tools == 2 and len(trace) == 2
