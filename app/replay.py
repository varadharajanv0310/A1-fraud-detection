"""Replay a transaction stream against the /score endpoint at a configurable
rate. Supports a --drift phase that shifts a key feature +Nσ to exercise the
monitor -> retrain loop.

Usage:
  python -m app.replay --n 2000 --rate 0            # baseline stream, max speed
  python -m app.replay --n 1000 --drift 3.0         # drifted stream (+3 sigma)
"""

from __future__ import annotations

import argparse
import os
import time

import httpx

from .config import FEATURES
from .data import generate

API = os.getenv("SCORE_API", "http://localhost:8001")


def replay(n: int, rate: float, drift: float, seed: int) -> dict:
    df = generate(n=n, seed=seed, drift_sigma=drift)
    sent = 0
    interval = 1.0 / rate if rate > 0 else 0.0
    with httpx.Client(timeout=30) as c:
        for i, row in df.iterrows():
            payload = {f: float(row[f]) for f in FEATURES}
            payload["txn_id"] = f"txn-{seed}-{i}"
            payload["card_id"] = row["card_id"]
            payload["label"] = int(row["is_fraud"])
            try:
                c.post(f"{API}/score", json=payload)
                sent += 1
            except httpx.HTTPError:
                pass
            if interval:
                time.sleep(interval)
    return {"sent": sent, "drift": drift}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--rate", type=float, default=0.0)
    ap.add_argument("--drift", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()
    res = replay(args.n, args.rate, args.drift, args.seed)
    print(f"[replay] sent={res['sent']} drift_sigma={res['drift']}")
