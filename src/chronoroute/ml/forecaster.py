from pathlib import Path
from typing import Dict, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")

FEATURE_COLS = [
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "pickup_hour",
    "day_of_week",
    "is_weekend",
    "od_hist_mean",
    "od_hist_std",
    "od_hour_hist_mean",
]
CATEGORICAL_COLS = ["PULocationID", "DOLocationID", "pickup_hour", "day_of_week", "is_weekend"]


def add_features(df: pd.DataFrame, stats_source: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    ref = stats_source if stats_source is not None else out
    od_stats = (
        ref.groupby(["PULocationID", "DOLocationID"])["duration_min"]
        .agg(od_hist_mean="mean", od_hist_std="std")
        .reset_index()
    )
    od_hour_stats = (
        ref.groupby(["PULocationID", "DOLocationID", "pickup_hour"])["duration_min"]
        .mean()
        .rename("od_hour_hist_mean")
        .reset_index()
    )

    global_mean = float(ref["duration_min"].mean())
    global_std = float(ref["duration_min"].std())

    out = out.merge(od_stats, on=["PULocationID", "DOLocationID"], how="left")
    out = out.merge(od_hour_stats, on=["PULocationID", "DOLocationID", "pickup_hour"], how="left")

    out["od_hour_hist_mean"] = out["od_hour_hist_mean"].fillna(out["od_hist_mean"]).fillna(global_mean)
    out["od_hist_mean"] = out["od_hist_mean"].fillna(global_mean)
    out["od_hist_std"] = out["od_hist_std"].fillna(global_std).fillna(1.0)

    for col in CATEGORICAL_COLS:
        out[col] = out[col].astype("category")
    return out


def train_forecasters(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, lgb.Booster]:
    # Temporal split inside train_df: first 10 days train, last 4 days validation
    split_date = pd.Timestamp("2025-01-16")
    tr_raw = train_df[train_df["tpep_pickup_datetime"] < split_date]
    va_raw = train_df[train_df["tpep_pickup_datetime"] >= split_date]

    # Compute historical aggregations strictly from tr_raw to avoid any leakage
    tr_feat = add_features(tr_raw, stats_source=tr_raw)
    va_feat = add_features(va_raw, stats_source=tr_raw)
    te_feat = add_features(test_df, stats_source=tr_raw)

    y_tr = tr_feat["duration_min"].to_numpy()
    y_va = va_feat["duration_min"].to_numpy()
    y_te = te_feat["duration_min"].to_numpy()

    configs: Dict[str, dict] = {
        "point": {"objective": "regression", "metric": "mae"},
        "q80": {"objective": "quantile", "alpha": 0.80, "metric": "quantile"},
        "q90": {"objective": "quantile", "alpha": 0.90, "metric": "quantile"},
    }

    models: Dict[str, lgb.Booster] = {}
    dtrain = lgb.Dataset(tr_feat[FEATURE_COLS], label=y_tr, categorical_feature=CATEGORICAL_COLS)
    dval = lgb.Dataset(
        va_feat[FEATURE_COLS], label=y_va, categorical_feature=CATEGORICAL_COLS, reference=dtrain
    )

    print("\n=== Milestone 2: Training LightGBM Travel-Time Models ===")
    for name, cfg in configs.items():
        params = {
            "learning_rate": 0.06,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample_for_bin": 100_000,
            "n_estimators": 600,
            "random_state": 42,
            "verbose": -1,
            **cfg,
        }
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        models[name] = model

        val_pred = model.predict(va_feat[FEATURE_COLS])
        test_pred = model.predict(te_feat[FEATURE_COLS])
        val_mae = float(np.mean(np.abs(y_va - val_pred)))
        test_mae = float(np.mean(np.abs(y_te - test_pred)))

        extra = ""
        if name.startswith("q"):
            alpha = float(name[1:]) / 100.0
            emp_cov = float(np.mean(y_te <= test_pred))
            extra = f" | Test Coverage (target {alpha:.0%}): {emp_cov:.1%}"

        print(
            f"[{name:5s}] best_iter={model.best_iteration:3d} | "
            f"Val MAE={val_mae:.2f}m | Test MAE={test_mae:.2f}m{extra}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, booster in models.items():
        booster.save_model(str(MODEL_DIR / f"lgb_{name}.txt"))
    return models


def main() -> None:
    train_df = pd.read_parquet(PROC_DIR / "train_trips.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_trips.parquet")
    train_forecasters(train_df, test_df)


if __name__ == "__main__":
    main()