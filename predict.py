from pathlib import Path

import joblib
import pandas as pd


RAW_FILE = Path(
    "data/raw/energydata_complete.csv"
)

MODEL_FILE = Path(
    "models/electricity_forecaster.joblib"
)


FEATURES = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",

    "lag_1",
    "lag_24",

    "rolling_3",
    "rolling_24",

    "lights",

    "T1",
    "RH_1",

    "T2",
    "RH_2",

    "T3",
    "RH_3",

    "T4",
    "RH_4",

    "T5",
    "RH_5",

    "T6",
    "RH_6",

    "T7",
    "RH_7",

    "T8",
    "RH_8",

    "T9",
    "RH_9",

    "To",

    "Pressure",

    "RH_out",

    "Wind speed",

    "Visibility",

    "Tdewpoint",
]


def prepare_latest_row(df):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"]
    )

    df = (
        df
        .sort_values("date")
        .set_index("date")
    )

    numeric_columns = (
        df
        .select_dtypes(include="number")
        .columns
    )

    # Convert to hourly observations
    hourly = (
        df[numeric_columns]
        .resample("1h")
        .mean()
    )

    # Calendar features
    hourly["hour"] = (
        hourly.index.hour
    )

    hourly["dayofweek"] = (
        hourly.index.dayofweek
    )

    hourly["month"] = (
        hourly.index.month
    )

    hourly["is_weekend"] = (
        hourly["dayofweek"] >= 5
    ).astype(int)

    # Time-series features
    hourly["lag_1"] = (
        hourly["Appliances"]
        .shift(1)
    )

    hourly["lag_24"] = (
        hourly["Appliances"]
        .shift(24)
    )

    hourly["rolling_3"] = (
        hourly["Appliances"]
        .shift(1)
        .rolling(3)
        .mean()
    )

    hourly["rolling_24"] = (
        hourly["Appliances"]
        .shift(1)
        .rolling(24)
        .mean()
    )

    hourly = hourly.dropna(
        subset=FEATURES
    )

    return hourly.iloc[[-1]]


def main():

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            "\nModel not found.\n"
            "Run `python train.py` first.\n"
        )

    if not RAW_FILE.exists():

        raise FileNotFoundError(
            "\nDataset not found.\n"
            "Run `python download_data.py` first.\n"
        )

    # Load trained model
    bundle = joblib.load(
        MODEL_FILE
    )

    model = bundle["model"]

    # Load dataset
    df = pd.read_csv(
        RAW_FILE
    )

    # Prepare latest observation
    latest_row = (
        prepare_latest_row(df)
    )

    # Make prediction
    prediction = model.predict(
        latest_row[FEATURES]
    )[0]

    # -----------------------------------------------------
    # Display result
    # -----------------------------------------------------

    print()
    print("=" * 50)

    print(
        "ELECTRICITY CONSUMPTION FORECAST"
    )

    print("=" * 50)

    print(
        f"Latest observation: "
        f"{latest_row.index[0]}"
    )

    print()

    print(
        "Predicted consumption "
        "for the next hour:"
    )

    print(
        f"{prediction:.2f} Wh"
    )

    print("=" * 50)


if __name__ == "__main__":
    main()
