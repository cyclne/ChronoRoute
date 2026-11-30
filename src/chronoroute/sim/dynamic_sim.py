from pathlib import Path
from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from chronoroute import _fast_router as fr
from chronoroute.ml.forecaster import FEATURE_COLS, add_features
from chronoroute.sim.baseline import (
    build_historical_od_table,
    lookup_travel_min,
    run_naive_day,
    sample_day_orders,
)
from chronoroute.sim.metrics import SimulationKPIs, compute_kpis
from chronoroute.sim.models import DeliveryOrder, VehicleState

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")


def build_zone_index_and_matrix(
    zones: List[int],
    od_lookup_fn,
    dep_min: float,
) -> Tuple[Dict[int, int], List[float]]:
    zone_to_idx = {z: i for i, z in enumerate(zones)}
    n = len(zones)
    mat = [0.0] * (n * n)
    for r_i, z_from in enumerate(zones):
        for c_i, z_to in enumerate(zones):
            mat[r_i * n + c_i] = 0.0 if z_from == z_to else float(od_lookup_fn(z_from, z_to, dep_min))
    return zone_to_idx, mat


def run_cpp_dynamic_day(
    policy_name: str,
    day: str,
    orders: List[DeliveryOrder],
    zones: List[int],
    hour_matrices: Dict[int, Tuple[Dict[int, int], List[float]]],
    pred_durations_min: np.ndarray,
    num_vehicles: int = 12,
    window_size: int = 20,
    stability_penalty: float = 1.5,
) -> SimulationKPIs:
    vehicles = [
        VehicleState(vehicle_id=v, current_zone=orders[0].origin_zone)
        for v in range(num_vehicles)
    ]
    latencies_ms: List[float] = []
    reassignments = 0
    prev_assign_map: Dict[int, int] = {}

    for start_i in range(0, len(orders), window_size):
        batch = orders[start_i : start_i + window_size]
        hour = max(8, min(21, int(batch[0].release_min // 60)))
        zone_to_idx, tt_matrix = hour_matrices[hour]
        default_z = 0

        cpp_vehicles = [
            fr.VehicleInput(
                zone_idx=zone_to_idx.get(v.current_zone, default_z),
                available_at_min=float(v.available_at_min),
            )
            for v in vehicles
        ]

        cpp_orders = []
        prev_assign_vec = []
        for local_k, ord_obj in enumerate(batch):
            g_idx = start_i + local_k
            cpp_orders.append(
                fr.OrderInput(
                    origin_idx=zone_to_idx.get(ord_obj.origin_zone, default_z),
                    dest_idx=zone_to_idx.get(ord_obj.dest_zone, default_z),
                    release_min=float(ord_obj.release_min),
                    deadline_min=float(ord_obj.deadline_min),
                    est_transit_min=float(pred_durations_min[g_idx]),
                )
            )
            prev_assign_vec.append(prev_assign_map.get(ord_obj.order_id, -1))

        res = fr.optimize_dispatch_cpp(
            num_zones=len(zones),
            tt_matrix=tt_matrix,
            orders=cpp_orders,
            vehicles=cpp_vehicles,
            prev_assignment=prev_assign_vec,
            late_penalty_per_min=2.0,
            stability_penalty_per_change=stability_penalty,
            max_iters=300,
        )
        latencies_ms.append(float(res.solve_ms))

        # Group assigned orders per vehicle in batch order
        per_veh_orders: Dict[int, List[DeliveryOrder]] = {v: [] for v in range(num_vehicles)}
        for local_k, ord_obj in enumerate(batch):
            assigned_v = res.assignment[local_k]
            if assigned_v < 0 or assigned_v >= num_vehicles:
                assigned_v = min(
                    range(num_vehicles),
                    key=lambda vv: max(vehicles[vv].available_at_min, ord_obj.release_min),
                )
            if ord_obj.order_id in prev_assign_map and prev_assign_map[ord_obj.order_id] != assigned_v:
                reassignments += 1
            prev_assign_map[ord_obj.order_id] = assigned_v
            per_veh_orders[assigned_v].append(ord_obj)

        for v_id, v_orders in per_veh_orders.items():
            v_state = vehicles[v_id]
            for ord_obj in v_orders:
                r_idx = zone_to_idx.get(v_state.current_zone, default_z)
                c_idx = zone_to_idx.get(ord_obj.origin_zone, default_z)
                deadhead = 0.0 if r_idx == c_idx else tt_matrix[r_idx * len(zones) + c_idx]
                actual_start = max(v_state.available_at_min, ord_obj.release_min)
                actual_finish = actual_start + deadhead + ord_obj.actual_transit_min

                v_state.total_drive_min += deadhead + ord_obj.actual_transit_min
                v_state.available_at_min = actual_finish
                v_state.current_zone = ord_obj.dest_zone
                v_state.completed_orders.append(ord_obj.order_id)

                if actual_finish > ord_obj.deadline_min:
                    v_state.sla_violations += 1
                    v_state.total_late_min += actual_finish - ord_obj.deadline_min

    kpi = compute_kpis(
        policy_name=policy_name,
        day=day,
        num_orders=len(orders),
        vehicles=vehicles,
        solve_latencies_ms=latencies_ms,
    )
    kpi.total_cost = round(kpi.total_cost + stability_penalty * reassignments, 2)
    return kpi


def predict_orders_durations(
    booster: lgb.Booster,
    orders: List[DeliveryOrder],
    day_of_week: int,
    tr_raw: pd.DataFrame,
) -> np.ndarray:
    od_dist = (
        tr_raw.groupby(["PULocationID", "DOLocationID"])["trip_distance"]
        .median()
        .to_dict()
    )
    default_dist = float(tr_raw["trip_distance"].median())
    rows = []
    for o in orders:
        hour = max(0, min(23, int(o.release_min // 60) % 24))
        rows.append(
            {
                "PULocationID": o.origin_zone,
                "DOLocationID": o.dest_zone,
                "trip_distance": float(od_dist.get((o.origin_zone, o.dest_zone), default_dist)),
                "pickup_hour": hour,
                "day_of_week": day_of_week,
                "duration_min": np.nan,
            }
        )
    feat = add_features(pd.DataFrame(rows), stats_source=tr_raw)
    preds = booster.predict(feat[FEATURE_COLS])
    return np.maximum(1.0, preds)


def main() -> None:
    train_df = pd.read_parquet(PROC_DIR / "train_trips.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_trips.parquet")
    tr_raw = train_df[train_df["tpep_pickup_datetime"] < pd.Timestamp("2025-01-16")].copy()

    zones = sorted(set(tr_raw["PULocationID"].unique()).union(set(tr_raw["DOLocationID"].unique())))
    od_map, fallback_val = build_historical_od_table(tr_raw)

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
            # Build per-hour travel matrices from historical OD + model scaling ratio
            hist_preds = predict_orders_durations(booster, orders, dow, tr_raw)
            hour_matrices: Dict[int, Tuple[Dict[int, int], List[float]]] = {}
            for h in range(8, 22):
                z_idx, mat = build_zone_index_and_matrix(
                    zones,
                    lambda orig, dest, _t, _h=h: lookup_travel_min(od_map, fallback_val, orig, dest),
                    float(h * 60),
                )
                hour_matrices[h] = (z_idx, mat)

            kpi = run_cpp_dynamic_day(
                policy_name=f"cpp_dyn_{m_name}",
                day=day_str,
                orders=orders,
                zones=zones,
                hour_matrices=hour_matrices,
                pred_durations_min=hist_preds,
                num_vehicles=12,
                window_size=20,
                stability_penalty=1.5,
            )
            all_kpis.append(kpi)

    df_res = pd.DataFrame([k.__dict__ for k in all_kpis])
    summary = (
        df_res.groupby("policy_name", as_index=False)[
            [
                "total_drive_min",
                "total_late_min",
                "sla_violation_rate",
                "total_cost",
                "solve_p50_ms",
                "solve_p95_ms",
            ]
        ]
        .mean()
        .sort_values("total_cost")
    )

    print("\n=== Milestone 3: Dynamic C++ Local-Search Benchmark ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()