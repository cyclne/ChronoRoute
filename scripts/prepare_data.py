from pathlib import Path
import requests
import pandas as pd
import numpy as np

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet"


def download_parquet(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    print(f"[ok] Saved to {dest}")


def build_clean_dataset(raw_path: Path) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
    ]
    df = pd.read_parquet(raw_path, columns=cols)

    # Filter to valid January 2025 trips inside core Manhattan zones (IDs 1..263, dense core 40..240)
    df = df[
        (df["tpep_pickup_datetime"] >= "2025-01-06")
        & (df["tpep_pickup_datetime"] < "2025-01-27")
        & (df["PULocationID"].between(40, 240))
        & (df["DOLocationID"].between(40, 240))
        & (df["trip_distance"].between(0.3, 25.0))
    ].copy()

    df["duration_min"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0

    # Remove corrupted timestamps / extreme GPS glitches
    df = df[df["duration_min"].between(2.0, 90.0)].copy()

    # Keep top 40 most active zones so zone-to-zone travel matrices stay dense
    top_zones = df["PULocationID"].value_counts().head(40).index
    df = df[
        df["PULocationID"].isin(top_zones) & df["DOLocationID"].isin(top_zones)
    ].copy()

    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["day_of_week"] = df["tpep_pickup_datetime"].dt.day_of_week
    df["date"] = df["tpep_pickup_datetime"].dt.date

    # Strict temporal split:
    # Weeks 1-2 (Jan 6 - Jan 19): ML training & historical baseline
    # Week 3    (Jan 20 - Jan 26): Unseen operational simulation days
    train_df = df[df["tpep_pickup_datetime"] < "2025-01-20"]
    test_df = df[df["tpep_pickup_datetime"] >= "2025-01-20"]

    train_df.to_parquet(PROC_DIR / "train_trips.parquet", index=False)
    test_df.to_parquet(PROC_DIR / "test_trips.parquet", index=False)
    print(f"[ok] Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")


if __name__ == "__main__":
    raw_file = RAW_DIR / "yellow_tripdata_2025-01.parquet"
    download_parquet(URL, raw_file)
    build_clean_dataset(raw_file)