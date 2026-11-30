from pathlib import Path
import pandas as pd
from chronoroute.sim.baseline import (
    build_historical_od_table,
    run_naive_day,
    sample_day_orders,
)

PROC_DIR = Path("data/processed")


def test_temporal_split_and_baseline_runs() -> None:
    train_df = pd.read_parquet(PROC_DIR / "train_trips.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_trips.parquet")

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert train_df["tpep_pickup_datetime"].max() < test_df["tpep_pickup_datetime"].min()

    od_map, fallback = build_historical_od_table(train_df)
    first_day = sorted(test_df["date"].astype(str).unique())[0]
    day_slice = test_df[test_df["date"].astype(str) == first_day]
    orders = sample_day_orders(day_slice, num_orders=50, seed=42)

    kpi = run_naive_day(first_day, orders, od_map, fallback, num_vehicles=8)
    assert kpi.num_orders == 50
    assert 0.0 <= kpi.sla_violation_rate <= 1.0
    assert kpi.total_cost > 0.0