"""One-time bootstrap: create tables, train the baseline model (v1), export it,
and persist the training-distribution reference used by the drift monitor."""

from __future__ import annotations

import json
import os

from .config import FEATURES, MODEL_STORE
from .data import generate
from .db import ModelVersion, SessionLocal, init_db
from .model import train_and_export


def run() -> None:
    init_db()
    db = SessionLocal()
    try:
        existing = db.query(ModelVersion).count()
    finally:
        db.close()
    if existing:
        print("[bootstrap] model already present — skipping")
        return

    df = generate(n=20000, seed=0)
    info = train_and_export(df, version=1, reason="initial")
    print(f"[bootstrap] trained v1 AUC={info['auc']:.4f} n={info['n_train']}")

    os.makedirs(MODEL_STORE, exist_ok=True)
    ref = {f: df[f].tolist() for f in FEATURES}
    with open(os.path.join(MODEL_STORE, "reference.json"), "w") as f:
        json.dump(ref, f)
    print("[bootstrap] wrote drift reference distribution")


if __name__ == "__main__":
    run()
