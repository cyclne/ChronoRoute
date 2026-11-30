# ChronoRoute — Risk-Aware Predictive Dispatch & Dynamic Re-Optimization Engine

An end-to-end **Predict-then-Optimize & Dynamic Re-Optimization** system for time-sensitive urban dispatch, combining **LightGBM** travel-time forecasting (point and upper-tail quantiles), **OR-Tools** routing, a **C++20 (`nanobind`)** local-search dispatcher, and a **FastAPI** service.

## System Architecture

1. **Temporal Data Pipeline (`scripts/prepare_data.py`):** Processes NYC TLC trip records (>1.02M training rows, >533k test rows) with strict chronological train/validation/test splits to prevent temporal leakage.
2. **Probabilistic Travel-Time Forecasting (`src/chronoroute/ml/forecaster.py`):** Trains `LightGBM` models for expected trip duration (`point`, Test MAE **2.31 min**) and upper-tail delay risk (`q80` and `q90` quantile regressors).
3. **Static & Dynamic Optimization (`src/chronoroute/solver/vrp_solver.py`, `cpp/fast_router.cpp`):** Pairs `OR-Tools` VRPTW batch planning with a C++20 local-search re-optimizer (`nanobind`) using `O(1)` travel-time matrix lookups, relocate/swap neighborhoods, and schedule-stability penalties.
4. **Simulation & Decision API (`src/chronoroute/sim/`, `src/chronoroute/api/app.py`):** Benchmarks policies across unseen test days on operational KPIs (drive minutes, late minutes, SLA violation rate, total cost, solve latency) and serves `/health` and `/dispatch` via FastAPI.

## Benchmark Results (Mean Across Unseen Test Days)

| Policy | Total Drive (min) | Total Late (min) | SLA Violation Rate | Total Cost | Solve p50 (ms) | Solve p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `cpp_dyn_q80` | 2510.32 | 412.33 | 47.62% | 3334.98 | 0.1407 | 0.2290 |
| `naive_greedy_baseline` | 2653.57 | 357.32 | 48.33% | 3368.21 | 0.0026 | 0.0036 |
| `cpp_dyn_q90` | 2522.26 | 426.31 | 45.60% | 3374.88 | 0.1290 | 0.2668 |
| `cpp_dyn_point` | 2490.76 | 472.74 | 48.57% | 3436.24 | 0.1544 | 0.2391 |

## Setup & Verification

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e . httpx nanobind scikit-build-core
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cp build/_fast_router*.so src/chronoroute/
python scripts/prepare_data.py
python -m chronoroute.ml.forecaster
python -m chronoroute.sim.dynamic_sim
pytest