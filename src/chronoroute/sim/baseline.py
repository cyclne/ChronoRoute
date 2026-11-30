from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from chronoroute.sim.models import DeliveryOrder, VehicleState
from chronoroute.sim.metrics import SimulationKPIs, compute_kpis

PROC_DIR = Path("data/processed")


def build_historical_od_table(train_df: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    """Mean duration (minutes) per (PULocationID, DOLocationID) from training data only."""
    grouped = (
        train_df.groupby(["PULocationID", "DOLocationID"])["duration_min"]
        .mean()
        .to_dict()
    )
    fallback = float(train_df["duration_min"].median())
    return grouped, fallback  # type: ignore[return-value]


def lookup_travel_min(
    od_map: Dict[Tuple[int, int], float],
    fallback: float,
    orig: int,
    dest: int,
) -> float:
    if orig == dest:
        return 3.0
    return float(od_map.get((orig, dest), fallback))


def sample_day_orders(
    day_df: pd.DataFrame,
    num_orders: int = 120,
    seed: int = 42,
    sla_slack_min: float = 8.0,
) -> List[DeliveryOrder]:
    """Sample orders during daytime operations (08:00..21:00 -> 480..1260 min)."""
    rng = np.random.default_rng(seed)
    daytime = day_df[
        (day_df["tpep_pickup_datetime"].dt.hour >= 8)
        & (day_df["tpep_pickup_datetime"].dt.hour < 21)
    ].copy()

    n = min(num_orders, len(daytime))
    idx = rng.choice(daytime.index.to_numpy(), size=n, replace=False)
    sampled = daytime.loc[idx].copy()

    minutes_from_midnight = (
        sampled["tpep_pickup_datetime"].dt.hour * 60.0
        + sampled["tpep_pickup_datetime"].dt.minute
        + sampled["tpep_pickup_datetime"].dt.second / 60.0
    ).to_numpy()

    order = np.argsort(minutes_from_midnight)
    sampled = sampled.iloc[order].reset_index(drop=True)
    release_mins = np.sort(minutes_from_midnight)

    orders: List[DeliveryOrder] = []
    for i, row in sampled.iterrows():
        rel = float(release_mins[i])
        actual = float(row["duration_min"])
        # Deadline set relative to release + nominal trip + slack
        deadline = rel + actual + sla_slack_min
        orders.append(
            DeliveryOrder(
                order_id=int(i),
                origin_zone=int(row["PULocationID"]),
                dest_zone=int(row["DOLocationID"]),
                release_min=round(rel, 2),
                deadline_min=round(deadline, 2),
                actual_transit_min=round(actual, 2),
            )
        )
    return orders


def run_naive_day(
    day: str,
    orders: List[DeliveryOrder],
    od_map: Dict[Tuple[int, int], float],
    fallback: float,
    num_vehicles: int = 12,
) -> SimulationKPIs:
    vehicles = [
        VehicleState(vehicle_id=v, current_zone=orders[0].origin_zone)
        for v in range(num_vehicles)
    ]
    latencies_ms: List[float] = []

    for order in orders:
        t0 = time.perf_counter()
        # Pick vehicle that can finish earliest
        best_v = None
        best_finish = float("inf")
        best_deadhead = 0.0

        for v in vehicles:
            start_t = max(v.available_at_min, order.release_min)
            deadhead = lookup_travel_min(od_map, fallback, v.current_zone, order.origin_zone)
            est_transit = lookup_travel_min(od_map, fallback, order.origin_zone, order.dest_zone)
            est_finish = start_t + deadhead + est_transit
            if est_finish < best_finish:
                best_finish = est_finish
                best_v = v
                best_deadhead = deadhead

        assert best_v is not None
        actual_start = max(best_v.available_at_min, order.release_min)
        actual_finish = actual_start + best_deadhead + order.actual_transit_min

        best_v.total_drive_min += best_deadhead + order.actual_transit_min
        best_v.available_at_min = actual_finish
        best_v.current_zone = order.dest_zone
        best_v.completed_orders.append(order.order_id)

        if actual_finish > order.deadline_min:
            best_v.sla_violations += 1
            best_v.total_late_min += actual_finish - order.deadline_min

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return compute_kpis(
        policy_name="naive_greedy_baseline",
        day=day,
        num_orders=len(orders),
        vehicles=vehicles,
        solve_latencies_ms=latencies_ms,
    )


def main() -> None:
    train_df = pd.read_parquet(PROC_DIR / "train_trips.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_trips.parquet")

    od_map, fallback = build_historical_od_table(train_df)
    unique_days = sorted(test_df["date"].astype(str).unique())

    rows = []
    for day_str in unique_days:
        day_slice = test_df[test_df["date"].astype(str) == day_str]
        orders = sample_day_orders(day_slice, num_orders=120, seed=42)
        kpi = run_naive_day(day_str, orders, od_map, fallback, num_vehicles=12)
        rows.append(kpi.__dict__)

    summary = pd.DataFrame(rows)
    print("\n=== Milestone 1: Naive Baseline Benchmark Across Test Days ===")
    print(summary.to_string(index=False))
    print(
        f"\nMean SLA Violation Rate: {summary['sla_violation_rate'].mean():.2%} | "
        f"Mean Total Cost: {summary['total_cost'].mean():.2f}"
    )


if __name__ == "__main__":
    main()