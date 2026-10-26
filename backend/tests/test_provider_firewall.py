"""Provider firewall regression: simulated data must never be executable;
integrity/freshness firewalls must flag bad data.
"""

import provider as prov
from provider import SimulatedProvider, check_bar_integrity, check_quote_integrity


def test_simulated_mode_not_executable():
    assert prov.PROVIDER.kind == "SIMULATED"
    assert prov.current_mode() == "SIMULATED"
    assert prov.executable_allowed() is False
    sp = prov.status_payload()
    assert sp["simulated"] is True and sp["executable_allowed"] is False
    assert "LIVE DATA REQUIRED" in (sp["note"] or "")


def test_scan_simulated_blocks_executable():
    import engine

    scan = engine.run_scan()
    assert scan["data_feed"]["mode"] == "SIMULATED"
    assert scan["executable_allowed"] is False
    assert scan["summary"]["final"] == 0  # no executable setups surfaced
    for s in scan["top_setups"]:
        assert s["executable"] is False


def test_quote_integrity_firewall():
    base = {"ltp": 100, "prev_close": 99, "day_high": 101, "day_low": 98}
    assert check_quote_integrity(base) == []
    assert "missing LTP" in check_quote_integrity({**base, "ltp": None})
    assert any("high<low" in i for i in check_quote_integrity({**base, "day_high": 90, "day_low": 95}))
    assert any("outside" in i for i in check_quote_integrity({**base, "ltp": 500}))
    assert any("jump" in i for i in check_quote_integrity({"ltp": 200, "prev_close": 100, "day_high": 210, "day_low": 150}))
    assert any("previous close" in i for i in check_quote_integrity({**base, "prev_close": 0}))


def test_bar_integrity_firewall():
    good = [{"date": "2026-01-01", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100}]
    assert check_bar_integrity(good) == []
    bad = [{"date": "2026-01-01", "open": 10, "high": 8, "low": 9, "close": 11, "volume": 100}]
    assert check_bar_integrity(bad)


def test_status_labels():
    sp = prov.status_payload()
    assert sp["label"] in ("SIMULATED / DEMO", "LIVE — VERIFIED", "LIVE — DEGRADED", "DATA FEED FAILURE")
