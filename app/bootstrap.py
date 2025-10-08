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
        active = (
            db.query(ModelVersion)
            .filter(ModelVersion.is_active == True)  # noqa: E712
            .order_by(ModelVersion.version.desc())
            .first()
        )
        has_usable = active is not None and os.path.exists(active.artefact_path)
    finally:
        db.close()
    if has_usable:
        print(f"[bootstrap] usable active model v{active.version} present — skipping")
        return

    # No usable model (fresh DB, or DB rows point to missing artefacts, e.g. paths
    # from another host). Train a fresh version and activate it.
    from .model import next_version

    version = next_version()
    df = generate(n=20000, seed=0)
    info = train_and_export(df, version=version, reason="initial")
    print(f"[bootstrap] trained v{version} AUC={info['auc']:.4f} n={info['n_train']}")

    os.makedirs(MODEL_STORE, exist_ok=True)
    ref = {f: df[f].tolist() for f in FEATURES}
    with open(os.path.join(MODEL_STORE, "reference.json"), "w") as f:
        json.dump(ref, f)
    print("[bootstrap] wrote drift reference distribution")


if __name__ == "__main__":
    run()
