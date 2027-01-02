"""Deterministic unit tests for OpenCortex Mark-VII long-horizon checkpointable outer loop."""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mark7_horizon import Mark7HorizonRunner, MissionState, SubGoal, verify_subgoal


class _StubCortex:
    """Minimal UnifiedOpenCortex stub supporting deterministic failure/escalation/resume tests."""

    def __init__(self, handler, split_reply: str = ""):
        self.handler = handler
        self.split_reply = split_reply
        self.calls: list[str] = []
        self.memory = None
        self.skill_lib = None
        self.max_tokens = 512
        self.mark3_max_steps = 4
        self.enable_thinking = False
        self.seed = 42
        self.server = self

    def chat(self, *args, **kwargs):
        return {"content": self.split_reply, "completion_tokens": 25}

    def handle(self, prompt: str, **kwargs):
        self.calls.append(prompt)
        ans, route = self.handler(prompt, len(self.calls))
        return {"route": route, "answer": ans, "completion_tokens": 30, "latency_s": 0.01, "trace": []}


def test_mark7_dag_dependencies_and_artifact_passing():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "mission.json"

        def _h(prompt: str, n: int):
            if "CURRENT SUB-GOAL (sg_1):" in prompt:
                return "151200 items", "MARK6_DOCS"
            assert "151200" in prompt, f"Prior artifact missing from sg_2 prompt: {prompt}"
            return "2461.54 INR", "MARK3_MEMORY_EXACT"

        runner = Mark7HorizonRunner(_StubCortex(_h), ckpt)
        res = runner.run(
            "Pipeline sizing and cost",
            subgoals=[
                SubGoal(id="sg_1", title="Capacity", prompt="Find capacity", check={"type": "contains_all", "values": ["151200"]}),
                SubGoal(id="sg_2", title="Bill", prompt="Compute bill", depends_on=["sg_1"], check={"type": "contains_any", "values": ["2461.54"]}),
            ],
        )
        assert res["status"] == "completed"
        assert ckpt.exists()
        st = MissionState.load(ckpt)
        assert st.artifacts["sg_1"] == "151200 items"
        assert st.artifacts["sg_2"] == "2461.54 INR"


def test_mark7_strategy_escalation_child_split_and_python_asserts():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "split.json"
        split_json = (
            '[{"id": "a", "title": "Draft helper", "prompt": "Handle empty input", "depends_on": []},'
            ' {"id": "b", "title": "Finish fn", "prompt": "Implement add_one", "depends_on": ["a"]}]'
        )
        # First 3 attempts fail -> triggers strategy 3 subtask_split -> children pass python_asserts!
        def _h(prompt: str, n: int):
            if "CURRENT SUB-GOAL (sg_c_a):" in prompt:
                return "Handled empty case cleanly", "CHAT_GENERAL"
            if "CURRENT SUB-GOAL (sg_c_b):" in prompt:
                return "```python\ndef add_one(x):\n    return x + 1\n```", "MARK3_SYMBOLIC_CODE"
            return "I don't know yet", "MARK3_SYMBOLIC_CODE"

        stub = _StubCortex(_h, split_reply=split_json)
        runner = Mark7HorizonRunner(stub, ckpt)
        res = runner.run(
            "Solve coding task",
            subgoals=[
                SubGoal(
                    id="sg_c",
                    title="Write add_one",
                    prompt="Implement add_one(x)",
                    check={"type": "python_asserts", "tests": "assert add_one(2) == 3\nassert add_one(0) == 1"},
                    max_attempts=5,
                )
            ],
        )
        assert res["status"] == "completed", res["report"]
        st = MissionState.load(ckpt)
        assert st.get_sg("sg_c").status == "split"
        assert st.get_sg("sg_c_a").status == "done"
        assert st.get_sg("sg_c_b").status == "done"
        assert len(st.failure_ledger) == 3


def test_mark7_budget_exhaustion_checkpoint_and_resume():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "resume.json"
        # Session 1: max_total_attempts=1 finishes sg_1 then stops before sg_2
        def _h(prompt: str, n: int):
            if "CURRENT SUB-GOAL (sg_1):" in prompt:
                return "STEP1_OK", "MARK3_MEMORY_EXACT"
            return "STEP2_OK", "MARK3_MEMORY_EXACT"

        stub = _StubCortex(_h)
        r1 = Mark7HorizonRunner(stub, ckpt).run(
            "Two-step mission",
            subgoals=[
                SubGoal(id="sg_1", title="One", prompt="Do 1", check={"type": "contains_all", "values": ["STEP1_OK"]}),
                SubGoal(id="sg_2", title="Two", prompt="Do 2", depends_on=["sg_1"], check={"type": "contains_all", "values": ["STEP2_OK"]}),
            ],
            max_total_attempts=1,
        )
        assert r1["status"] == "budget_exhausted"
        st1 = MissionState.load(ckpt)
        assert st1.get_sg("sg_1").status == "done"
        assert st1.get_sg("sg_2").status == "pending"

        # Increase budget on disk & resume cleanly without re-running sg_1!
        st1.max_total_attempts = 5
        st1.save_atomic(ckpt)
        stub2 = _StubCortex(_h)
        r2 = Mark7HorizonRunner(stub2, ckpt).run(resume=True)
        assert r2["status"] == "completed"
        assert len(stub2.calls) == 1 and "CURRENT SUB-GOAL (sg_2):" in stub2.calls[0]


def test_mark7_stall_detection_blocks_downstream_honestly():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "stall.json"

        def _h(prompt: str, n: int):
            return "wrong output always", "CHAT_GENERAL"

        res = Mark7HorizonRunner(_StubCortex(_h, split_reply="not json"), ckpt).run(
            "Impossible mission",
            subgoals=[
                SubGoal(id="sg_1", title="Hard", prompt="Impossible", check={"type": "contains_all", "values": ["GOLD_99"]}, max_attempts=6),
                SubGoal(id="sg_2", title="Dependent", prompt="Needs sg_1", depends_on=["sg_1"]),
            ],
        )
        assert res["status"] == "blocked"
        st = MissionState.load(ckpt)
        assert st.get_sg("sg_1").status == "failed"
        assert st.get_sg("sg_2").status == "blocked"
        assert "BLOCKED" in res["report"]


def test_verify_subgoal_python_asserts():
    sg = SubGoal(id="c", title="fn", prompt="fn", check={"type": "python_asserts", "tests": "assert f(3) == 9"})
    assert verify_subgoal(sg, "```python\ndef f(x): return x*x\n```")[0] is True
    ok, msg = verify_subgoal(sg, "```python\ndef f(x): return x+x\n```")
    assert ok is False and "AssertionError" in msg
    assert verify_subgoal(SubGoal(id="a", title="a", prompt="a"), "I don't know")[0] is False
