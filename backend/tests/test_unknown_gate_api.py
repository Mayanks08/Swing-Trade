"""API-level regression for the UNKNOWN-vs-PASS bug fix.

Verifies via the public URL:
- TCS  -> L9 UNKNOWN  -> gate FAIL, no BUY
- TECHM-> L17 UNKNOWN -> gate FAIL, no BUY
- WIPRO-> L9/L17 genuine PASS -> BUY allowed
- /api/setups/top BUY setups never have UNKNOWN layers
- second_pass parity + per-layer reconciliation gate step
"""

import os

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "").rstrip("/") or os.environ.get("EXPO_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    raise RuntimeError("EXPO_PUBLIC_BACKEND_URL not set")

UNKNOWN_GATE_STEP = "No UNKNOWN mandatory checks (L1-L19 + Univest)"
RECON_STEP = "Per-layer checks reconciled (first vs second pass)"


@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


def _audit(client, symbol):
    r = client.get(f"{BASE_URL}/api/stocks/{symbol}/audit", timeout=120)
    assert r.status_code == 200, f"{symbol} audit -> {r.status_code}"
    return r.json()


def _layer(audit, lid):
    return next((l for l in audit["layers"] if l["id"] == lid), None)


def _gate(audit):
    return {g["step"]: g["status"] for g in audit["decision_gate"]}


class TestTCSAudit:
    """TCS: L9 must be UNKNOWN, gate step FAIL, no BUY."""

    def test_l9_unknown_not_relabelled(self, client):
        audit = _audit(client, "TCS")
        l9 = _layer(audit, "L9")
        assert l9 is not None
        assert l9["status"] == "UNKNOWN", f"L9 relabelled to {l9['status']}"

    def test_gate_and_firewall_fail_no_buy(self, client):
        audit = _audit(client, "TCS")
        gate = _gate(audit)
        assert gate.get(UNKNOWN_GATE_STEP) == "FAIL"
        assert audit["execution_firewall"]["status"] != "PASS"
        assert audit["setup"]["final_status"] != "BUY"


class TestTECHMAudit:
    """TECHM: L17 must be UNKNOWN, gate step FAIL, no BUY."""

    def test_l17_unknown_not_relabelled(self, client):
        audit = _audit(client, "TECHM")
        l17 = _layer(audit, "L17")
        assert l17 is not None
        assert l17["status"] == "UNKNOWN", f"L17 relabelled to {l17['status']}"

    def test_gate_and_firewall_fail_no_buy(self, client):
        audit = _audit(client, "TECHM")
        gate = _gate(audit)
        assert gate.get(UNKNOWN_GATE_STEP) == "FAIL"
        assert audit["execution_firewall"]["status"] != "PASS"
        assert audit["setup"]["final_status"] != "BUY"


class TestWIPROAudit:
    """WIPRO: genuine L9/L17 PASS -> UNKNOWN gate PASS, reconciliation PASS, BUY."""

    def test_l9_l17_genuine_pass(self, client):
        audit = _audit(client, "WIPRO")
        assert _layer(audit, "L9")["status"] == "PASS"
        assert _layer(audit, "L17")["status"] == "PASS"

    def test_gate_recon_and_unknown_firewall_preserved(self, client):
        # Iter3: WIPRO may be blocked by the new candidate-quality pre-filter
        # (fundamental ROE), but the UNKNOWN firewall + reconciliation invariants
        # from iter2 must still hold on genuine-PASS data.
        audit = _audit(client, "WIPRO")
        gate = _gate(audit)
        assert gate.get(UNKNOWN_GATE_STEP) == "PASS"
        assert audit["reconciliation"]["status"] == "PASS"
        # If prefilter passes, BUY must be allowed; if prefilter fails, must not BUY.
        cq = audit.get("candidate_quality", {}).get("status")
        if cq == "PASS":
            assert audit["setup"]["final_status"] == "BUY"
            assert audit["execution_firewall"]["status"] == "PASS"
        else:
            assert audit["setup"]["final_status"] != "BUY"


class TestSecondPassParity:
    """second_pass block exists; reconciliation step exists and passes when passes agree."""

    def test_second_pass_and_recon_step(self, client):
        for symbol in ("TCS", "TECHM", "WIPRO"):
            audit = _audit(client, symbol)
            assert "second_pass" in audit and audit["second_pass"].get("decision")
            gate = _gate(audit)
            assert RECON_STEP in gate, f"{symbol}: missing reconciliation gate step"
            # passes are deterministic on same data -> should agree
            assert gate[RECON_STEP] == "PASS", f"{symbol}: recon step {gate[RECON_STEP]}"
            assert gate[RECON_STEP] == "PASS" or audit["setup"]["final_status"] != "BUY"


class TestScanOutput:
    """BUY setups in /api/setups/top must have zero UNKNOWN L1-L19 layers."""

    def test_top_setups_no_unknowns(self, client):
        r = client.get(f"{BASE_URL}/api/setups/top", timeout=120)
        assert r.status_code == 200
        top = r.json()
        setups = top if isinstance(top, list) else top.get("top_setups", top.get("setups", []))
        for s in setups:
            if s.get("final_status") != "BUY":
                continue
            audit = _audit(client, s["symbol"])
            unknowns = [l["id"] for l in audit["layers"] if l["status"] == "UNKNOWN"]
            assert not unknowns, f"BUY setup {s['symbol']} has UNKNOWN layers: {unknowns}"
