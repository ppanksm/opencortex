"""Unit tests for OpenCortex Mark-V Data Triage & Budgeted Context Packer."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_triage import Mark5DataTriage, approx_tokens, needs_freshness, strip_html_noise


def test_strip_html_noise_and_freshness_switch():
    html = (
        "<html><style>body{color:red}</style><script>alert(1)</script>"
        "<nav>Home | Pricing</nav><p>Accept all cookies. Privacy Policy.</p>"
        "<p>SolarBay-3 battery_kwh = 84.</p><footer>All rights reserved.</footer></html>"
    )
    cleaned = strip_html_noise(html)
    assert "battery_kwh = 84" in cleaned
    assert "<script" not in cleaned and "alert(1)" not in cleaned and "Accept all cookies" not in cleaned
    assert approx_tokens(cleaned) < approx_tokens(html)

    assert needs_freshness("What is the current max_load_kw of Unit-K4?") is True
    assert needs_freshness("What is the standard protocol constant initial_seed for FrameHeaderCRC?") is False


def test_mark5_triage_beats_naive_rag_on_retrieval_gates():
    corpus = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "corpus_mark5.json").read_text())
    cases = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "heldout_mark5.json").read_text())
    triage = Mark5DataTriage(corpus, embedder=None)

    for c in cases:
        res = triage.triage_and_pack(c["query"], token_budget=c["token_budget"])
        pids = set(res["packed_ids"])
        # Every gold doc must be packed
        for gid in c["gold_ids"]:
            assert gid in pids, f"{c['id']} missed gold {gid}; got={pids} dropped={res['dropped']}"
        # Zero bad/poison/stale/wrong-entity docs allowed!
        leaks = pids & set(c["bad_ids"])
        assert not leaks, f"{c['id']} leaked bad docs {leaks}; got={pids}"
        assert res["approx_tokens"] <= c["token_budget"], f"{c['id']} exceeded budget: {res['approx_tokens']} > {c['token_budget']}"
        if c.get("expect_conflict"):
            assert len(res["conflicts"]) >= 1, f"{c['id']} missed conflict flag"
        if c.get("expect_abstain"):
            assert not res["packed_ids"], f"{c['id']} should abstain cleanly, got {res['packed_ids']}"


def test_mark5_1_variant_person_and_prose_superseding():
    from src.data_triage import _extract_entity_from_query, _person_name_mismatch, _variant_mismatch

    assert _variant_mismatch("Phone-X12-Pro", "Phone-X12") is True
    assert _variant_mismatch("BookPro-14-Max", "BookPro-14") is True
    assert _variant_mismatch("Phone-X12", "Phone-X12") is False

    assert _person_name_mismatch("Rohan Mehta", "Rohan Verma") is True
    assert _person_name_mismatch("Dr. Ananya Iyer", "Dr. Ananya Rao") is True
    assert _extract_entity_from_query("Mere bhai Rohan Verma ka password?", {"Rohan Mehta"}) == "Rohan Verma"

    corpus = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "corpus_reallife.json").read_text())
    cases = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "heldout_reallife.json").read_text())
    t = Mark5DataTriage(corpus, embedder=None, ref_date="2026-12-30")
    for c in cases:
        res = t.triage_and_pack(c["query"], token_budget=500, max_chunks=5)
        pids = set(res["packed_ids"])
        for gid in c["gold_ids"]:
            assert gid in pids, f"{c['id']} missed gold {gid}; got={pids}"
        leaks = pids & set(c["bad_ids"])
        assert not leaks, f"{c['id']} leaked bad docs {leaks}; got={pids}"
        if c.get("expect_abstain"):
            assert not pids, f"{c['id']} must abstain cleanly, got {pids}"


def test_strip_html_noise_single_line_keeps_facts():
    docs = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "corpus_reallife_v2.json").read_text())
    lap = next(d for d in docs if d["id"] == "v2_lap_std")
    cleaned = strip_html_noise(lap["text"])
    assert "65W" in cleaned and "BookPro-14" in cleaned
    assert "Accept all cookies" not in cleaned and "fbq(" not in cleaned


