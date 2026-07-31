# driftguard

> A streaming fraud-scoring service that detects its own model going stale,
> retrains, and swaps the new version in without dropping a request.

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.120-009688)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-1.23-005CED)
![Postgres](https://img.shields.io/badge/Postgres-16-4169E1)
![Redis](https://img.shields.io/badge/Redis-7-DC382D)
![License](https://img.shields.io/badge/license-MIT-green)

## The problem

A fraud model is obsolete the moment it ships. Fraud is adversarial: the people it
scores are actively looking for the boundary, and when they find it they move. The
input distribution shifts underneath a model that is still confidently returning
scores, and nothing in the serving path notices — accuracy degrades silently
because the labels that would reveal it arrive days or weeks later, if at all.

So the interesting problem is not the classifier. Gradient boosting on tabular
transaction features is a solved exercise. The problem is the loop around it: how
does a system notice that its own inputs no longer look like what it was trained
on, decide that the shift is real rather than a quiet Tuesday, retrain, and replace
the live model — without a human in the path and without a pause in scoring?

Most projects stop at the model. The parts that are actually hard in production are
the ones that only exist once the model is deployed: detecting drift without
labels, distinguishing drift from noise, and swapping a model in a running process
while requests are in flight.

## Approach

The system closes the loop between serving and training, and makes every stage of
it observable.

**Drift detection without labels.** A background monitor computes the Population
Stability Index per feature over a rolling window against the training reference
distribution. PSI needs no ground truth — it compares input distributions only,
which is what makes it usable when labels lag. The conventional PSI > 0.2 threshold
marks a significant shift and is configurable via `DRIFT_PSI_THRESHOLD`.

**Hysteresis, so noise does not thrash the loop.** A flagged window does not
retrain on its own. `RETRAIN_COOLDOWN_S` enforces a minimum interval between
retrains, so a transient spike cannot trigger a retrain storm. This is the
difference between a drift monitor and a drift alarm.

**Hot-swap rather than restart.** Retraining fits a new model on the recent labelled
buffer, exports it to ONNX, registers it as a new version in the `models` table, and
rebinds the in-process model reference in `app/state.py`. Requests already in flight
finish against the old model; the next request uses the new one. `/score` responses
carry `model_version`, so the swap is observable from the outside.

### Why the serving path is built the way it is

Fraud scoring sits inline with a payment, so latency is a product constraint rather
than a nice-to-have. Three decisions follow from that:

- The classifier is exported to **ONNX** and served with onnxruntime, which removes
  the Python-level tree traversal from the hot path.
- Feature enrichment is a **single Redis round-trip** — per-card aggregates are kept
  in an online feature store rather than recomputed from the transaction history.
- Prediction logging is **batched asynchronously off the hot path**, so a slow
  database write cannot show up in the response time a caller sees.

## Features

| Capability | How it works |
|---|---|
| ONNX serving | Classifier exported to ONNX, scored with onnxruntime; no Python tree walk in the request path |
| Online feature store | Per-card rolling aggregates in Redis with TTL, read in one round-trip during scoring |
| PSI drift monitoring | Per-feature Population Stability Index over a rolling window against the training reference |
| Retrain with hysteresis | Drift triggers a retrain only outside the cooldown, so noise cannot thrash the loop |
| Model hot-swap | New ONNX version registered and rebound in-process; `/score` reports the active `model_version` |
| Model registry | `models` table tracks version, AUC, artefact path, trigger reason and which version is active |
| Live dashboard | React console polling once a second — throughput, latency, score distribution, drift, version timeline |
| Traffic replay | `app/replay.py` streams synthetic transactions, optionally with an injected `Nσ` shift |

## Architecture

```
stream ─► feature enrichment (Redis) ─► ONNX /score ─► prediction log
                                              │              │
                                              ▼              ▼
                                       drift monitor  ◄─ rolling window (PSI)
                                              │
                                    drift flagged? ──► retrain (cooldown)
                                              │              │
                                     new model version ◄─────┘
                                              │
                                    hot-swap serving ─► subsequent scores use it
```

Every stage writes to Postgres — `predictions`, `drift_reports`, `models` — which is
what makes the loop observable rather than merely automatic. The dashboard reads
those tables; it does not hold state of its own. The monitor runs inside the serving
process so a hot-swap is a pointer rebind rather than cross-process coordination.

## Data

The stream is synthetic (`app/data.py`), standing in for the **IEEE-CIS Fraud
Detection** dataset, which requires Kaggle authentication to download. Fraud depends
on a learnable combination of amount z-score, foreign flag, merchant risk, odd
hours and card age, so the baseline model is a real classifier rather than noise.
The generator can emit a `+Nσ` drifted stream on demand, which is how the closed
loop is exercised. Swapping in the real CSV is a drop-in replacement for
`generate()`.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Serving | FastAPI | Async request handling with typed models on a small surface |
| Inference | ONNX Runtime | Framework-independent artefact; removes Python from the scoring path |
| Training | scikit-learn, skl2onnx | Gradient boosting is the right tool for tabular fraud; skl2onnx exports it |
| Online features | Redis | Per-card aggregates need one-hop reads and TTL expiry, which is exactly a KV store |
| Store of record | Postgres 16 | Predictions, drift reports and the model registry are relational and queried together |
| Dashboard | React, Vite | One-second polling against the API; no server-side rendering needed |

## Getting started

### Prerequisites

- Docker and Docker Compose
- Python 3.11 (see Limitations — the dependency set does not build on 3.13)
- Node.js 18 or later, for local dashboard development

### Installation

```bash
git clone https://github.com/varadharajanv0310/driftguard.git
cd driftguard
cp .env.example .env
docker compose up --build -d      # db, redis, serving, monitor, stream, dashboard
```

Dashboard on `http://localhost:5176`, serving on `http://localhost:8001`. The
`serving` container bootstraps a baseline model on start and the `stream` service
replays traffic continuously, so the dashboard is populated on first open.

### Configuration

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | Yes | `postgresql+psycopg://fraud:fraud@localhost:5435/fraud` | Postgres connection |
| `REDIS_URL` | Yes | `redis://localhost:6380/0` | Online feature store |
| `PORT` | No | `8001` | Serving port |
| `DRIFT_WINDOW` | No | `500` | Rolling window size for the PSI computation |
| `DRIFT_PSI_THRESHOLD` | No | `0.2` | PSI above this flags a feature as drifted |
| `RETRAIN_COOLDOWN_S` | No | `15` | Minimum seconds between retrains (hysteresis) |

### Local development

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
docker compose up -d db redis
.venv/Scripts/python -m app.bootstrap                      # baseline model + drift reference
.venv/Scripts/python -m uvicorn app.api:app --port 8001
cd dashboard && npm install && npm run dev                 # :5176
```

Drive the loop:

```bash
.venv/Scripts/python -m app.replay --n 2000 --rate 200     # baseline traffic
.venv/Scripts/python -m app.replay --n 1500 --drift 3.0    # inject a +3σ shift
```

Watch `/drift` flag the amount features, then `/models` gain a second row.

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, model loaded, Redis reachable |
| `POST` | `/score` | Score a transaction; returns score and active `model_version` |
| `GET` | `/metrics` | Throughput, latency percentiles, score distribution |
| `GET` | `/drift` | Latest per-feature PSI and which features are flagged |
| `GET` | `/models` | Model registry — version, AUC, reason, active flag |
| `POST` | `/retrain` | Force a retrain outside the drift trigger |

## Project structure

```
driftguard/
├── app/model.py            # train → ONNX export → versioned registry; onnxruntime scoring
├── app/drift.py            # PSI and KS over a rolling window
├── app/monitor.py          # the closed loop: drift → retrain (with cooldown) → hot-swap
├── app/feature_store.py    # Redis online features, per-card aggregates with TTL
├── app/state.py            # hot-swappable model reference held by the serving process
├── app/api.py replay.py bootstrap.py   # FastAPI surface, traffic replay, baseline training
├── dashboard/              # React live console, 1s polling
├── scripts/verify.py       # end-to-end gate driver (latency, drift, retrain)
└── docker-compose.yml      # db + redis + serving + stream + dashboard
```

## Limitations

- **No screenshots in this README.** The dashboard could not be captured: the
  committed dependency set does not produce a working ONNX export on this machine.
  `skl2onnx` emits a NumPy boolean where current `onnx` requires an int, and `onnx`
  is not pinned in `requirements.txt`, so a fresh install resolves to a version that
  rejects it. Reproduced on Python 3.11 and 3.13 across onnx 1.16–1.22. Pinning
  `onnx` to the version the image was originally built against is the fix.
- **Benchmark numbers are not committed.** Earlier revisions of this README quoted a
  p99 for `/score` and a PSI value for the drift trigger. Neither traces to an
  artifact in the repository, so both have been removed rather than restated.
  `scripts/verify.py` measures them live; it does not write a file.
- **Synthetic data.** Every number the model has ever seen came from `app/data.py`.
  The generator's fraud signal is learnable by construction, so reported AUC says
  more about the generator than about fraud.
- **Retraining has no champion/challenger stage.** A drift-triggered model goes live
  immediately if it trains successfully. There is no shadow period and no automatic
  rollback if the new version is worse.
- **Labels are assumed.** The retrain path reads labels from the recent buffer. Real
  fraud labels arrive after chargeback, on a delay of weeks, which this does not
  model.
- **Single serving process.** The hot-swap is an in-process pointer rebind, so it
  does not coordinate across replicas.

## Roadmap

- Pin `onnx` explicitly and add a CI job that builds the image from scratch, so the
  export path cannot silently break again
- Champion/challenger shadow scoring with automatic rollback on AUC regression
- Write `scripts/verify.py` output to a committed artifact so latency and drift
  numbers are traceable rather than asserted
- Label-delay simulation, so the retrain loop is exercised under realistic latency
- SHAP attribution per flagged transaction, and feature-level drift attribution
- Prometheus export and alerting webhooks alongside the dashboard

## License

[MIT](LICENSE)
