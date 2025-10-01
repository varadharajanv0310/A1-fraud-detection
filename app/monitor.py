"""The closed-loop monitor: evaluate drift over rolling windows, persist drift
reports, and trigger a retrain (with hysteresis/cooldown) when drift fires."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import DRIFT_WINDOW, FEATURES, RETRAIN_COOLDOWN_S
from .db import DriftReport, SessionLocal
from .model import next_version, train_and_export
from .state import state

_last_retrain_ts = 0.0


def check_drift_and_maybe_retrain() -> dict:
    """Run one drift check over the current window; retrain on drift. Returns a
    summary dict. Called by the background loop after each window fills."""
    global _last_retrain_ts
    if state.detector is None or len(state.window) < DRIFT_WINDOW:
        return {"checked": False}

    window = state.window_matrix()
    reports = state.detector.evaluate_window(window)
    n = len(state.window)

    db = SessionLocal()
    flagged_features = []
    try:
        for rep in reports:
            db.add(
                DriftReport(
                    window_start=max(0, n - DRIFT_WINDOW),
                    window_end=n,
                    feature=rep["feature"],
                    statistic=rep["statistic"],
                    flagged=rep["flagged"],
                )
            )
            if rep["flagged"]:
                flagged_features.append(rep["feature"])
        db.commit()
    finally:
        db.close()

    result = {"checked": True, "flagged": flagged_features, "retrained": False}

    if flagged_features and not state.retraining:
        now = time.time()
        if now - _last_retrain_ts >= RETRAIN_COOLDOWN_S:
            result["retrained"] = True
            result["new_version"] = _retrain(reason=f"drift:{','.join(flagged_features)}")
            _last_retrain_ts = now
    return result


def _retrain(reason: str) -> int:
    """Retrain on the recent (drifted) buffered data and hot-swap the model."""
    state.retraining = True
    try:
        rows = list(state.train_buffer)
        if len(rows) < 500:
            return state.model.version if state.model else 0
        X = np.vstack([r[0] for r in rows])
        y = np.array([r[1] for r in rows])
        df = pd.DataFrame(X, columns=FEATURES)
        df["is_fraud"] = y
        df["card_id"] = "retrain"
        version = next_version()
        info = train_and_export(df, version, reason=reason)
        state.reload_model()
        # refresh the drift reference to the new training distribution so we
        # don't immediately re-flag the shift we just adapted to
        ref = {f: df[f].to_numpy() for f in FEATURES}
        state.set_reference(ref)
        state.window.clear()
        state.scored_since_check = 0
        return info["version"]
    finally:
        state.retraining = False
