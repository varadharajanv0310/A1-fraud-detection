"""Integration test: score -> prediction log. Skips if serving isn't up so the
unit suite still runs standalone; the gate driver (scripts/verify.py) covers the
full loop against a live server."""

import httpx
import pytest

from app.config import FEATURES
from app.data import generate

API = "http://localhost:8001"


def _up() -> bool:
    try:
        return httpx.get(f"{API}/api/health", timeout=2).json().get("ok", False)
    except Exception:
        return False


@pytest.mark.skipif(not _up(), reason="serving not running")
def test_score_logs_prediction_and_advances_metrics():
    c = httpx.Client(timeout=15)
    before = c.get(f"{API}/metrics").json()["total_predictions"]
    df = generate(n=30, seed=999)
    for i, row in df.iterrows():
        p = {f: float(row[f]) for f in FEATURES}
        p["txn_id"] = f"itest-{i}"
        p["card_id"] = row["card_id"]
        r = c.post(f"{API}/score", json=p).json()
        assert 0.0 <= r["fraud_score"] <= 1.0
        assert r["model_version"] >= 1
        assert r["latency_ms"] >= 0
    import time
    time.sleep(1.2)  # allow async flush
    after = c.get(f"{API}/metrics").json()["total_predictions"]
    assert after >= before + 30
