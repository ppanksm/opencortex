"""Unit tests for UnifiedOpenCortex deterministic auto-router connecting Mark-I through Mark-VI."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PLAYBOOKS_DIR
from src.memory import TriMemory
from src.tool_registry import ToolRegistry
from src.unified_cortex import UnifiedOpenCortex, route_query
from src.virtual_context import PagedContextStore


def test_route_query_prioritizes_all_modules_deterministically():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        reg = ToolRegistry(p / "tools")
        reg.register_tool(
            tool_id="wx_pulse",
            title="Weather Pulse",
            description="Weather lookup",
            triggers=["weather", "rain alert"],
            params=["city"],
            code="def run(params, allowed_hosts):\n    return {'ok': True, 'city': params['city'], 'temp': 31}\n",
            known_values={"city": ["Jaipur"]},
        )
        mem = TriMemory(p / "s.db", p / "e.faiss", p / "e.jsonl", PLAYBOOKS_DIR, p / "snap", embedder=None)
        mem.add_fact("Sensor Konkan", "max_temp_c", "65", source="manual")

        store = PagedContextStore(p / "vc.db", page_tokens=200, overlap_chars=20)
        store.ingest_document(
            "d1",
            "ERROR_CODE E-7412 observed on billing gateway. Total retries across logs = 17.",
            title="Billing incident",
            source_type="local_doc",
            doc_date="2026-10-01",
            entity="billing",
            commit=True,
        )

        # 1) Mark-IV: explicit API doc & registered tool reuse
        assert route_query("Connect Weather API", has_api_doc=True, tool_registry=reg, memory=mem, store=store)["route"] == "MARK4_TOOL"
        r_wx = route_query("Jaipur weather check", tool_registry=reg, memory=mem, store=store)
        assert r_wx["route"] == "MARK4_TOOL" and r_wx["matched_tool"] == "wx_pulse"

        # 2) Mark-I/III exact Tri-Memory recall
        r_mem = route_query("What is max_temp_c of Sensor Konkan?", tool_registry=reg, memory=mem, store=store)
        assert r_mem["route"] == "MARK3_MEMORY_EXACT" and "Sensor Konkan" in r_mem["memory_entities"]
        assert route_query("What did I teach you earlier?", tool_registry=reg, memory=mem, store=store)["route"] == "MARK3_MEMORY_EXACT"

        # 3) Mark-V.1 / Mark-VI Virtual Context OS (exact ID & doc cue)
        assert route_query("How many times does E-7412 appear across all logs?", tool_registry=reg, memory=mem, store=store)["route"] == "MARK6_DOCS"
        assert route_query("E-7412 billing gateway", tool_registry=reg, memory=mem, store=store)["route"] == "MARK6_DOCS"

        # 4) Mark-III symbolic math / Hinglish discount / Z3 / coding
        assert route_query("Ek cooler 4500 rupaye ka hai aur 20% discount mila. Kitne dene honge?", tool_registry=reg, memory=mem, store=store)["route"] == "MARK3_SYMBOLIC_CODE"
        assert route_query("Write a Python function word_break(s, word_dict)", tool_registry=reg, memory=mem, store=store)["route"] == "MARK3_SYMBOLIC_CODE"
        assert route_query("Four jobs A, B, C, D unique slot constraints using Z3", tool_registry=reg, memory=mem, store=store)["route"] == "MARK3_SYMBOLIC_CODE"

        # 5) Self-identity grounded in OPENCORTEX_SELF.md
        assert route_query("Find scope of improvement in you", tool_registry=reg, memory=mem, store=store)["route"] == "SELF_CHAT"
        assert route_query("What is OpenCortex?", tool_registry=reg, memory=mem, store=store)["route"] == "SELF_CHAT"

        # 6) General world knowledge -> CHAT_GENERAL (honestly labeled weights_only)
        r_gen = route_query("tell me about swar yoga (Shiv swarodaya)", tool_registry=reg, memory=mem, store=store)
        assert r_gen["route"] == "CHAT_GENERAL"

        mem.close()
        store.close()


def test_unified_cortex_dispatches_zero_llm_tool_and_labels_general_chat():
    class _FakeSrv:
        def __init__(self):
            self.calls = 0

        def chat(self, *args, **kwargs):
            self.calls += 1
            return {"content": "Swara yoga studies breath rhythm.", "completion_tokens": 7, "prompt_tokens": 40, "latency_s": 0.01}

    with tempfile.TemporaryDirectory() as td:
        reg = ToolRegistry(Path(td) / "tools")
        reg.register_tool(
            tool_id="wx_pulse",
            title="Weather Pulse",
            description="Weather lookup",
            triggers=["weather"],
            params=["city"],
            code="def run(city):\n    return {'ok': True, 'city': city, 'temp': 31}\n",
            known_values={"city": ["Jaipur"]},
        )
        srv = _FakeSrv()
        cortex = UnifiedOpenCortex(srv, tool_registry=reg)  # type: ignore[arg-type]

        # 0-LLM Mark-IV reuse!
        out_t = cortex.handle("Jaipur weather")
        assert out_t["route"] == "MARK4_TOOL" and out_t["completion_tokens"] == 0 and srv.calls == 0
        assert "31" in out_t["answer"]

        # General world knowledge -> frozen_weights_only provenance
        out_g = cortex.handle("tell me about swar yoga (Shiv swarodaya)")
        assert out_g["route"] == "CHAT_GENERAL" and "frozen_weights_only" in out_g["provenance"]
        assert srv.calls == 1
