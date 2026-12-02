# Predictive Maintenance System

Predicts **when an industrial machine will fail** from its sensor readings, so maintenance can be scheduled
before breakdown instead of after. Two models run side by side:

- **RUL regression** - Remaining Useful Life in cycles
- **Failure classifier** - probability the machine fails within the next 30 cycles

Alerts (`HEALTHY / WARNING / CRITICAL`) combine both, and a live fleet dashboard replays machines running toward failure.

> Data is **simulated** (motors/pumps: temperature, vibration, pressure, rpm, current, load) with per-machine
> baselines, random degradation strength and a cyclic load confounder. Real data will give lower scores - the
> pipeline is built to accept it (see below).

## Architecture

```
sensor readings (per machine, per cycle)
  -> causal features: deviation from machine's own healthy baseline, rolling mean/std, 10-cycle slope
  -> HistGradientBoosting regressor (RUL, capped at 125)  +  classifier (fails within 30 cycles)
  -> causal smoothing -> alert level + maintenance recommendation
  -> FastAPI + live dashboard (advance time, auto-play, perform maintenance)
```

Evaluation uses **held-out machines** (split by machine, never by row) and compares against an
age-only baseline (a model that sees only the cycle count, no sensors).

## Run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# http://localhost:8000      API docs: /docs
```

Docker: `docker compose up --build`  |  Tests: `pytest -q`

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/fleet` | Status, predicted RUL, failure risk, recommendation for every machine |
| GET | `/api/machines/{id}` | Sensor history + predicted vs actual RUL |
| POST | `/api/simulate/tick?steps=10` | Advance the simulated clock |
| POST | `/api/simulate/reset` | Restart the simulation |
| POST | `/api/machines/{id}/maintenance` | Perform maintenance (machine gets a fresh life) |
| POST | `/api/predict` | Send >= 30 raw readings (oldest first) -> RUL, risk, alert |
| GET | `/api/model/metrics` | Held-out evaluation metrics |

## Use real data

Provide a DataFrame with `machine_id, cycle, temperature, vibration, pressure, rpm, current, load, rul`
(run-to-failure histories, e.g. NASA C-MAPSS mapped to these columns - edit `SENSORS` in `app/data.py`
to match your sensors) and swap `generate_fleet()` in `app/service.py`.

## Results on simulated held-out machines (38 machines)

Fill in your own numbers after running (`/api/model/metrics`). Reference run:

| Metric | Value |
|---|---|
| RUL RMSE (all cycles) | 11.9 cycles (age-only baseline: 25.4) |
| RUL RMSE (last 50 cycles) | 9.4 |
| Failure-within-30 F1 / ROC-AUC | 0.87 / 0.99 |
| Avg warning lead time (first CRITICAL alert) | ~29 cycles before failure |
| Machines missed / false-alarm rate | 0 / 0% |

## Ideas to extend

NASA C-MAPSS dataset, LSTM/1D-CNN RUL model, anomaly detection (Isolation Forest) for unlabeled data,
cost model (downtime vs maintenance cost) to optimise alert thresholds, PostgreSQL storage, MQTT/Kafka ingestion.
