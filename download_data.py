from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


DATA_DIR = Path("data/raw")
OUTPUT_FILE = DATA_DIR / "energydata_complete.csv"


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading dataset from UCI Machine Learning Repository...")

    dataset = fetch_ucirepo(id=374)

    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()

    if "Appliances" not in target.columns:
        target.columns = ["Appliances"]

    df = pd.concat([features, target], axis=1)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print()
    print("Dataset downloaded successfully.")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    download_dataset()
