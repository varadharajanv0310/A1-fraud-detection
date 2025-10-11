# A1 — Real-Time FraudGuard + Observability

A streaming transaction-fraud system with **online ONNX serving**, **live drift
monitoring**, and an **automated retrain loop** — the whole cycle observable in a
live dashboard that updates every second without a refresh.

## The hard core: the closed loop

The model is the easy part. The differentiator is the *closed loop* and its
observability:

```
stream ─► feature enrichment (Redis) ─► ONNX /score ─► prediction log
                                              │              │
                                              ▼              ▼
                                       drift monitor  ◄─ rolling window (PSI/KS)
                                              │
                                     drift flagged? ──► retrain (hysteresis)
                                              │              │
                                     new model version ◄─────┘
                                              │
                                    hot-swap serving ─► subsequent scores use it
```

Every stage writes to Postgres (`predictions`, `drift_reports`, `models`) and is
surfaced on the dashboard: throughput, p50/p99 latency, score distribution,
per-feature drift with fired alerts, and the model-version timeline.

**Sub-50ms serving.** The classifier is exported to ONNX and served with
onnxruntime; feature enrichment is a single Redis round-trip; prediction logging
is batched asynchronously off the hot path. Measured **p99 ≈ 1.8ms** over 1000
sequential `/score` calls (the gate requires < 50ms).

**Drift → retrain.** A background monitor computes PSI per feature over a rolling
window against the training reference. When PSI > 0.2 on any feature it writes a
drift report and — subject to a cooldown (hysteresis) — retrains on the recent
(now-drifted) labeled buffer, exports a new ONNX version, registers it active, and
hot-swaps the in-process model. Subsequent `/score` responses carry the new
`model_version`.

## Data

Synthetic transaction stream (`app/data.py`) standing in for the **IEEE-CIS Fraud
Detection** dataset, which requires Kaggle authentication to download. Fraud
depends on a learnable feature combination (amount z-score, foreign flag,
merchant risk, odd hours, new cards), so the baseline model reaches AUC ≈ 0.82.
The generator can emit a `+Nσ` drifted stream to exercise the loop. Swapping in
the real CSV is a drop-in replacement for `generate()`.

## Run it

```bash
cp .env.example .env
docker compose up --build      # db + redis + serving + monitor + stream + dashboard
# → dashboard  http://localhost:5176
# → serving    http://localhost:8001
```

`serving` bootstraps the baseline model on start; the `stream` service replays
traffic continuously so the dashboard is non-empty on first open.

### Local dev

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt
docker compose up -d db redis
.venv/Scripts/python -m app.bootstrap            # train baseline v1 + drift reference
.venv/Scripts/python -m uvicorn app.api:app --port 8001
cd dashboard && npm install && npm run dev        # :5176
# drive traffic:
.venv/Scripts/python -m app.replay --n 2000 --rate 200        # baseline
.venv/Scripts/python -m app.replay --n 1500 --drift 3.0       # inject drift
```

(`make setup/seed/dev/dev-web/replay/drift/test/verify/lint`.)

## API

`POST /score` · `GET /metrics` · `GET /drift` · `GET /models` · `POST /retrain`

## Data model

`transactions` · `predictions` (txn_id, score, model_version, latency_ms, ts) ·
`drift_reports` (window, feature, statistic, flagged) · `models` (version,
trained_at, auc, artefact_path, reason, is_active).

## Verification gate — all items pass

- [x] `docker compose up` starts db, redis, serving, monitor (in serving), stream,
      and dashboard from clean.
- [x] **Latency:** 1000 sequential `/score` → **p99 ≈ 1.8ms** (< 50ms).
- [x] **Drift fires:** a `+3σ` amount batch flags `amount`/`amount_zscore`
      (PSI ≈ 4.3 ≫ 0.2) within one window; dashboard shows the alerts.
- [x] **Retrain loop:** injected drift triggers a retrain; **v2** appears in
      `/models` and subsequent scores report `model_version = 2`.
- [x] Dashboard updates live (1s polling, no manual refresh).
- [x] `make test` green — 7 tests (PSI stat, feature/data gen, ONNX roundtrip,
      score→log integration); ruff clean.

Run `scripts/verify.py` for the 6/6 live gate driver.

## Key logic

Rolling-window PSI drift (`app/drift.py`); retrain-on-drift with cooldown
hysteresis (`app/monitor.py`); ONNX inference for sub-ms scoring (`app/model.py`);
hot-swappable model reference (`app/state.py`).

## Project structure

```
FraudGuard/
├── app/model.py          # train → ONNX → versioned registry; onnxruntime scoring
├── app/drift.py monitor.py  # PSI/KS drift; closed loop drift→retrain→hot-swap
├── app/feature_store.py state.py  # Redis online features; hot-swappable model
├── app/api.py replay.py bootstrap.py  # FastAPI; stream replay; baseline+reference
├── dashboard/            # React live observability (1s polling)
├── scripts/verify.py     # e2e gate (latency, drift, retrain loop)
└── docker-compose.yml    # db + redis + serving + stream + dashboard
```

## Screenshots

> _Placeholder — live dashboard GIF: latency tiles, score histogram, drift alerts, model-version bump._ `docs/dashboard.gif`

## Roadmap / future improvements

- SHAP explanations per flagged transaction; champion/challenger shadow scoring
- Prometheus/Grafana export + alerting webhooks; feature-level drift attribution
- Real IEEE-CIS dataset replay (drop-in for the synthetic generator)
