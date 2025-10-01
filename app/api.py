from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import desc, func, select

from .config import DRIFT_WINDOW, FEATURES
from .db import DriftReport, ModelVersion, Prediction, SessionLocal, init_db
from .monitor import check_drift_and_maybe_retrain
from .state import state

# in-memory prediction log buffer flushed by a background task (keeps /score fast)
_pred_buffer: list[dict] = []
_buffer_lock = asyncio.Lock()


class ScoreIn(BaseModel):
    txn_id: str
    card_id: str
    amount: float
    amount_zscore: float
    txn_count_1h: float
    avg_amount_24h: float
    hour: float
    is_foreign: float
    merchant_risk: float
    card_age_days: float
    label: int | None = None  # ground-truth (delayed) for the retrain buffer


async def _flush_loop():
    while True:
        await asyncio.sleep(0.5)
        async with _buffer_lock:
            batch = _pred_buffer[:]
            _pred_buffer.clear()
        if not batch:
            continue
        db = SessionLocal()
        try:
            db.bulk_insert_mappings(Prediction, batch)
            db.commit()
        finally:
            db.close()


async def _monitor_loop():
    while True:
        await asyncio.sleep(0.5)
        if state.scored_since_check >= DRIFT_WINDOW and len(state.window) >= DRIFT_WINDOW:
            state.scored_since_check = 0
            await asyncio.to_thread(check_drift_and_maybe_retrain)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    state.reload_model()
    _load_reference()
    t1 = asyncio.create_task(_flush_loop())
    t2 = asyncio.create_task(_monitor_loop())
    yield
    t1.cancel()
    t2.cancel()


def _load_reference():
    """Set the drift reference from the active model's training distribution
    (persisted alongside the artefact by bootstrap)."""
    import json
    import os

    from .config import MODEL_STORE

    ref_path = os.path.join(MODEL_STORE, "reference.json")
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            ref = {k: np.array(v) for k, v in json.load(f).items()}
        state.set_reference(ref)


app = FastAPI(title="A1 Fraud Detection", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": state.model is not None, "redis": state.store.ping()}


@app.post("/score")
async def score(body: ScoreIn):
    t0 = time.perf_counter()
    feats = np.array([getattr(body, f) for f in FEATURES], dtype=np.float32)
    if state.model is None:
        state.reload_model()
    model = state.model
    prob = model.score(feats)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # update online feature store + record for drift/retrain (non-blocking-ish)
    state.store.update(body.card_id, body.amount)
    state.record(feats, body.label)

    async with _buffer_lock:
        _pred_buffer.append(
            {
                "txn_id": body.txn_id,
                "score": prob,
                "model_version": model.version,
                "latency_ms": latency_ms,
            }
        )
    return {
        "txn_id": body.txn_id,
        "fraud_score": prob,
        "model_version": model.version,
        "latency_ms": round(latency_ms, 3),
        "flagged": prob > 0.5,
    }


@app.get("/metrics")
def metrics():
    db = SessionLocal()
    try:
        total = db.scalar(select(func.count(Prediction.id))) or 0
        recent = db.execute(
            select(Prediction.score, Prediction.latency_ms, Prediction.model_version)
            .order_by(desc(Prediction.id))
            .limit(1000)
        ).all()
        lat = sorted(r[1] for r in recent)
        scores = [r[0] for r in recent]

        def pct(a, q):
            if not a:
                return 0.0
            return float(a[min(len(a) - 1, int(q * len(a)))])

        by_ver: dict[int, int] = {}
        for r in recent:
            by_ver[r[2]] = by_ver.get(r[2], 0) + 1
        flagged = sum(1 for s in scores if s > 0.5)
        return {
            "total_predictions": total,
            "recent_n": len(recent),
            "p50_latency_ms": round(pct(lat, 0.50), 3),
            "p99_latency_ms": round(pct(lat, 0.99), 3),
            "throughput_recent": len(recent),
            "flagged_recent": flagged,
            "score_histogram": _histogram(scores),
            "predictions_by_version": by_ver,
            "active_version": state.model.version if state.model else None,
        }
    finally:
        db.close()


def _histogram(scores, bins=10):
    if not scores:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(scores, bins=bins, range=(0, 1))
    return {"edges": [round(e, 2) for e in edges.tolist()], "counts": counts.tolist()}


@app.get("/drift")
def drift():
    db = SessionLocal()
    try:
        rows = db.execute(
            select(DriftReport).order_by(desc(DriftReport.id)).limit(80)
        ).scalars().all()
        return [
            {
                "feature": r.feature,
                "statistic": round(r.statistic, 4),
                "flagged": r.flagged,
                "window_end": r.window_end,
                "ts": r.ts.isoformat() if r.ts else None,
            }
            for r in rows
        ]
    finally:
        db.close()


@app.get("/models")
def models():
    db = SessionLocal()
    try:
        rows = db.execute(select(ModelVersion).order_by(ModelVersion.version)).scalars().all()
        return [
            {
                "version": m.version,
                "auc": round(m.auc, 4),
                "n_train": m.n_train,
                "reason": m.reason,
                "is_active": m.is_active,
                "trained_at": m.trained_at.isoformat() if m.trained_at else None,
            }
            for m in rows
        ]
    finally:
        db.close()


@app.post("/retrain")
async def manual_retrain():
    from .monitor import _retrain
    v = await asyncio.to_thread(_retrain, "manual")
    return {"new_version": v}
