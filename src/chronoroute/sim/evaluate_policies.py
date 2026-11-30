from pathlib import Path
from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from chronoroute.ml.forecaster import FEATURE_COLS, add_features
from chronoroute.sim.baseline import (
    build_historical_od_table,
    lookup_travel_min,
    run_naive_day,
    sample_day_orders,
)
from chronoroute.sim.metrics import SimulationKPIs, compute_kpis
from chronoroute.sim.models import DeliveryOrder, VehicleState
from chronoroute.solver.vrp_solver import TravelTimeFn, solve_vrptw_batch

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")

def precompute_lgb_od_hour_table(
    booster: lgb.Booster,
    tr_raw: pd.DataFrame,
    day_of_week: int,
    fallback_fn: TravelTimeFn,
) -> Dict[Tuple[int, int, int], float]:
    """Vectorized prediction across all (orig, dest, hour) combinations for a given day_of_week."""
    zones = sorted(tr_raw["PULocationID"].unique())
    hours = list(range(8, 22))  # Daytime operational hours

    od_dist = (
        tr_raw.groupby(["PULocationID", "DOLocationID"])["trip_distance"]
        .median()
        .to_dict()
    )
    default_dist = float(tr_raw["trip_distance"].median())

    rows = []
    for o in zones:
        for d in zones:
            dist = float(od_dist.get((o, d), default_dist))
            for h in hours:
                rows.append(
                    {
                        "PULocationID": o,
                        "DOLocationID": d,
                        "trip_distance": dist,
                        "pickup_hour": h,
                        "day_of_week": day_of_week,
                        "duration_min": np.nan,
                    }
                )

    grid_df = pd.DataFrame(rows)
    feat_df = add_features(grid_df, stats_source=tr_raw)
    preds = booster.predict(feat_df[FEATURE_COLS])

    lookup: Dict[Tuple[int, int, int], float] = {}
    for (o, d, h, p) in zip(
        grid_df["PULocationID"], grid_df["DOLocationID"], grid_df["pickup_hour"], preds
    ):
        lookup[(int(o), int(d), int(h))] = max(1.0, float(p))

    def fast_fn(orig: int, dest: int, dep_min: float) -> float:
        if orig == dest:
            return 3.0
        hour = max(8, min(21, int(dep_min // 60)))
        val = lookup.get((orig, dest, hour))
        return val if val is not None else fallback_fn(orig, dest, dep_min)

    return fast_fn


def make_lgb_travel_fn(
    booster: lgb.Booster,
    stats_source: pd.DataFrame,
    day_of_week: int,
    fallback_fn: TravelTimeFn,
) -> TravelTimeFn:
    cache: Dict[Tuple[int, int, int], float] = {}

    def predict_od(orig: int, dest: int, dep_min: float) -> float:
        if orig == dest:
            return 3.0
        hour = max(0, min(23, int(dep_min // 60) % 24))
        key = (orig, dest, hour)
        if key in cache:
            return cache[key]

        # Build a single-row feature frame for (orig, dest, hour, day_of_week)
        sub = stats_source[
            (stats_source["PULocationID"] == orig) & (stats_source["DOLocationID"] == dest)
        ]
        dist = float(sub["trip_distance"].median()) if len(sub) > 0 else 3.0
        row_df = pd.DataFrame(
            [
                {
                    "PULocationID": orig,
                    "DOLocationID": dest,
                    "trip_distance": dist,
                    "pickup_hour": hour,
                    "day_of_week": day_of_week,
                    "duration_min": np.nan,
                }
            ]
        )
        feat = add_features(row_df, stats_source=stats_source)
        val = float(booster.predict(feat[FEATURE_COLS])[0])
        val = max(1.0, val)
        cache[key] = val
        return val

    # Wrap with fallback safety
    def safe_fn(orig: int, dest: int, dep_min: float) -> float:
        try:
            return predict_od(orig, dest, dep_min)
        except Exception:
            return fallback_fn(orig, dest, dep_min)

    return safe_fn


def run_vrptw_day(
    policy_name: str,
    day: str,
    orders: List[DeliveryOrder],
    travel_fn: TravelTimeFn,
    num_vehicles: int = 12,
    batch_size: int = 20,
) -> SimulationKPIs:
    vehicles = [
        VehicleState(vehicle_id=v, current_zone=orders[0].origin_zone)
        for v in range(num_vehicles)
    ]
    veh_by_id = {v.vehicle_id: v for v in vehicles}
    latencies_ms: List[float] = []

    for start_i in range(0, len(orders), batch_size):
        batch = orders[start_i : start_i + batch_size]
        assignments, solve_ms = solve_vrptw_batch(
            orders=batch,
            vehicles=vehicles,
            travel_fn=travel_fn,
            late_penalty_per_min=2.0,
            time_limit_ms=150,
        )
        latencies_ms.append(solve_ms)

        assigned_order_ids = set()
        for plan in assignments:
            v = veh_by_id[plan.vehicle_id]
            for local_idx in plan.ordered_indices:
                order = batch[local_idx]
                assigned_order_ids.add(order.order_id)

                deadhead = travel_fn(v.current_zone, order.origin_zone, v.available_at_min)
                actual_start = max(v.available_at_min, order.release_min)
                actual_finish = actual_start + deadhead + order.actual_transit_min

                v.total_drive_min += deadhead + order.actual_transit_min
                v.available_at_min = actual_finish
                v.current_zone = order.dest_zone
                v.completed_orders.append(order.order_id)

                if actual_finish > order.deadline_min:
                    v.sla_violations += 1
                    v.total_late_min += actual_finish - order.deadline_min

        # Fallback greedy dispatch if any order was left unassigned
        for order in batch:
            if order.order_id not in assigned_order_ids:
                best_v = min(
                    vehicles,
                    key=lambda vv: max(vv.available_at_min, order.release_min)
                    + travel_fn(vv.current_zone, order.origin_zone, vv.available_at_min),
                )
                deadhead = travel_fn(best_v.current_zone, order.origin_zone, best_v.available_at_min)
                actual_start = max(best_v.available_at_min, order.release_min)
                actual_finish = actual_start + deadhead + order.actual_transit_min
                best_v.total_drive_min += deadhead + order.actual_transit_min
                best_v.available_at_min = actual_finish
                best_v.current_zone = order.dest_zone
                best_v.completed_orders.append(order.order_id)
                if actual_finish > order.deadline_min:
                    best_v.sla_violations += 1
                    best_v.total_late_min += actual_finish - order.deadline_min

    return compute_kpis(
        policy_name=policy_name,
        day=day,
        num_orders=len(orders),
        vehicles=vehicles,
        solve_latencies_ms=latencies_ms,
    )


def main() -> None:
    train_df = pd.read_parquet(PROC_DIR / "train_trips.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_trips.parquet")
    tr_raw = train_df[train_df["tpep_pickup_datetime"] < pd.Timestamp("2025-01-16")].copy()

    od_map, fallback_val = build_historical_od_table(tr_raw)
    hist_fn: TravelTimeFn = lambda o, d, t: lookup_travel_min(od_map, fallback_val, o, d)

    models = {
        name: lgb.Booster(model_file=str(MODEL_DIR / f"lgb_{name}.txt"))
        for name in ["point", "q80", "q90"]
    }

    unique_days = sorted(test_df["date"].astype(str).unique())
    all_kpis: List[SimulationKPIs] = []

    for day_str in unique_days:
        day_slice = test_df[test_df["date"].astype(str) == day_str]
        dow = int(day_slice["day_of_week"].iloc[0])
        orders = sample_day_orders(day_slice, num_orders=120, seed=42)

        all_kpis.append(run_naive_day(day_str, orders, od_map, fallback_val, num_vehicles=12))

        for m_name, booster in models.items():
            fn = precompute_lgb_od_hour_table(booster, tr_raw, dow, hist_fn)
            all_kpis.append(
                run_vrptw_day(
                    policy_name=f"lgb_{m_name}_vrptw",
                    day=day_str,
                    orders=orders,
                    travel_fn=fn,
                    num_vehicles=12,
                    batch_size=20,
                )
            )

    df_res = pd.DataFrame([k.__dict__ for k in all_kpis])
    summary = (
        df_res.groupby("policy_name", as_index=False)[
            ["total_drive_min", "total_late_min", "sla_violation_rate", "total_cost", "solve_p50_ms", "solve_p95_ms"]
        ]
        .mean()
        .sort_values("total_cost")
    )

    print("\n=== Milestone 2: Mean KPIs Across All Test Days ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()