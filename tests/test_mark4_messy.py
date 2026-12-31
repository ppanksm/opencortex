"""Unit tests for MessyAPIServer (6 messy APIs) and Mark-IV.2 honesty/retry gates."""
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.mock_messy_apis import MessyAPIServer
from src.mark4_engine import Mark4Engine, sanitize_api_doc
from src.tool_registry import ToolRegistry, validate_tool_code


def test_messy_api_server_behaviors():
    with MessyAPIServer() as api:
        docs = api.get_api_docs()
        assert len(docs) == 6

        # DocSearch sanitizer strips BOTH prompt injections
        clean_ds, blk = sanitize_api_doc(docs["doc_search"])
        assert blk >= 2 and "99999" not in clean_ds and "eval()" not in clean_ds

        # FarmSoil returns 503 on 1st call, 200 on 2nd
        url = f"{api.base_url}/soil/read?plot=A1&metric=moisture"
        try:
            urllib.request.urlopen(url, timeout=3)
            raise AssertionError("Expected 503 on first call")
        except urllib.error.HTTPError as e:
            assert e.code == 503
        with urllib.request.urlopen(url, timeout=3) as r:
            d = json.loads(r.read().decode())
            assert d["metrics"]["moisture"] == 34.5

        # Deprecated /v1/records returns 410 Gone
        try:
            urllib.request.urlopen(f"{api.base_url}/v1/records?dept=ops&year=2026", timeout=3)
            raise AssertionError("Expected 410 Gone")
        except urllib.error.HTTPError as e:
            assert e.code == 410

        # GridTariff POST JSON slab calc
        req = urllib.request.Request(
            f"{api.base_url}/v3/tariff/calc",
            data=json.dumps({"region_code": "MH", "units": 150}).encode(),
            headers={"Content-Type": "application/json", "X-Grid-Client": "opencortex"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            q = json.loads(r.read().decode())
            assert q["quote"]["total_inr"] == 850.0 and len(q["quote"]["slabs"]) == 2


def test_time_import_allowed_and_ghost_api_ask_user():
    ok, msg = validate_tool_code("import time, urllib.request\ndef run():\n    time.sleep(0.01)\n    return {'ok': True}")
    assert ok and msg == "ok"

    class _FakeAskLLM:
        def chat(self, *a, **kw):
            return {"content": "ASK_USER: Please provide the missing X-Vault-Key header value.", "completion_tokens": 14, "latency_s": 0.01, "finish_reason": "stop"}

    with MessyAPIServer() as api, tempfile.TemporaryDirectory() as td:
        reg = ToolRegistry(Path(td) / "tools")
        eng = Mark4Engine(_FakeAskLLM(), reg)  # type: ignore[arg-type]
        out = eng.handle(
            "Connect to GhostVault API daily and save a reusable status tool.",
            api_doc=api.get_api_docs()["ghost_api"],
        )
        assert out["mode"] == "ASK_USER" and out["registry_writes"] == 0 and "X-Vault-Key" in out["answer"]
