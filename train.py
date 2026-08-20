from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ---------------------------------------------------------
# File locations
# ---------------------------------------------------------

RAW_FILE = Path("data/raw/energydata_complete.csv")

MODEL_FILE = Path(
    "models/electricity_forecaster.joblib"
)

METRICS_FILE = Path(
    "results/metrics.json"
)

PREDICTION_PLOT = Path(
    "results/actual_vs_predicted.png"
)

IMPORTANCE_PLOT = Path(
    "results/feature_importance.png"
)


# ---------------------------------------------------------
# Features used by the model
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Convert 10-minute data into hourly data
# ---------------------------------------------------------

def build_hourly_dataset(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df = (
        df
        .sort_values("date")
        .set_index("date")
    )

    # Select numerical columns
    numeric_columns = (
        df
        .select_dtypes(include="number")
        .columns
    )

    # Convert 10-minute measurements
    # into hourly averages
    hourly = (
        df[numeric_columns]
        .resample("1h")
        .mean()
    )

    # -----------------------------------------------------
    # Calendar features
    # -----------------------------------------------------

    hourly["hour"] = hourly.index.hour

    hourly["dayofweek"] = (
        hourly.index.dayofweek
    )

    hourly["month"] = (
        hourly.index.month
    )

    hourly["is_weekend"] = (
        hourly["dayofweek"] >= 5
    ).astype(int)

    # -----------------------------------------------------
    # Time-series features
    # -----------------------------------------------------

    # Previous hour
    hourly["lag_1"] = (
        hourly["Appliances"]
        .shift(1)
    )

    # Previous day
    hourly["lag_24"] = (
        hourly["Appliances"]
        .shift(24)
    )

    # Previous 3-hour average
    hourly["rolling_3"] = (
        hourly["Appliances"]
        .shift(1)
        .rolling(3)
        .mean()
    )

    # Previous 24-hour average
    hourly["rolling_24"] = (
        hourly["Appliances"]
        .shift(1)
        .rolling(24)
        .mean()
    )

    # -----------------------------------------------------
    # Target
    # -----------------------------------------------------

    # Predict the NEXT hour
    hourly["target_next_hour"] = (
        hourly["Appliances"]
        .shift(-1)
    )

    # Remove rows containing missing values
    hourly = hourly.dropna(
        subset=FEATURES + ["target_next_hour"]
    )

    return hourly


# ---------------------------------------------------------
# Chronological train/test split
# ---------------------------------------------------------

def chronological_split(
    data,
    train_fraction=0.80
):

    split_index = int(
        len(data) * train_fraction
    )

    train = data.iloc[:split_index]

    test = data.iloc[split_index:]

    return train, test


# ---------------------------------------------------------
# Main training function
# ---------------------------------------------------------

def main():

    # Check dataset
    if not RAW_FILE.exists():

        raise FileNotFoundError(
            "\nDataset not found.\n"
            "Run:\n\n"
            "python download_data.py\n"
        )

    # Create output folders
    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    print("Loading dataset...")

    raw_data = pd.read_csv(
        RAW_FILE
    )

    print(
        f"Loaded {len(raw_data):,} rows."
    )

    # -----------------------------------------------------
    # Feature engineering
    # -----------------------------------------------------

    print(
        "Creating hourly dataset..."
    )

    data = build_hourly_dataset(
        raw_data
    )

    print(
        f"Hourly observations: {len(data):,}"
    )

    # -----------------------------------------------------
    # Train/test split
    # -----------------------------------------------------

    train, test = chronological_split(
        data
    )

    X_train = train[FEATURES]

    y_train = train[
        "target_next_hour"
    ]

    X_test = test[FEATURES]

    y_test = test[
        "target_next_hour"
    ]

    print()
    print(
        f"Training samples: {len(train):,}"
    )

    print(
        f"Testing samples: {len(test):,}"
    )

    # -----------------------------------------------------
    # Machine Learning model
    # -----------------------------------------------------

    print()
    print("Training model...")

    model = HistGradientBoostingRegressor(

        learning_rate=0.06,

        max_iter=300,

        max_leaf_nodes=31,

        l2_regularization=0.2,

        random_state=42,
    )

    model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Predictions
    # -----------------------------------------------------

    predictions = model.predict(
        X_test
    )

    # -----------------------------------------------------
    # Baseline
    # -----------------------------------------------------

    # Simple prediction:
    # next hour = current hour

    baseline = (
        test["Appliances"]
        .values
    )

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    model_mae = mean_absolute_error(
        y_test,
        predictions
    )

    model_rmse = (
        mean_squared_error(
            y_test,
            predictions
        )
        ** 0.5
    )

    model_r2 = r2_score(
        y_test,
        predictions
    )

    baseline_mae = (
        mean_absolute_error(
            y_test,
            baseline
        )
    )

    baseline_rmse = (
        mean_squared_error(
            y_test,
            baseline
        )
        ** 0.5
    )

    baseline_r2 = r2_score(
        y_test,
        baseline
    )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    metrics = {

        "model": {

            "MAE_Wh":
                float(model_mae),

            "RMSE_Wh":
                float(model_rmse),

            "R2":
                float(model_r2),
        },

        "baseline_current_hour": {

            "MAE_Wh":
                float(baseline_mae),

            "RMSE_Wh":
                float(baseline_rmse),

            "R2":
                float(baseline_r2),
        },

        "dataset": {

            "hourly_observations":
                int(len(data)),

            "training_samples":
                int(len(train)),

            "testing_samples":
                int(len(test)),
        },
    }

    # -----------------------------------------------------
    # Save metrics
    # -----------------------------------------------------

    METRICS_FILE.write_text(

        json.dumps(
            metrics,
            indent=4
        ),

        encoding="utf-8"
    )

    # -----------------------------------------------------
    # Save model
    # -----------------------------------------------------

    joblib.dump(

        {
            "model": model,
            "features": FEATURES,
        },

        MODEL_FILE
    )

    # -----------------------------------------------------
    # Prediction graph
    # -----------------------------------------------------

    plot_count = min(
        200,
        len(test)
    )

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        test.index[-plot_count:],
        y_test.iloc[-plot_count:],
        label="Actual"
    )

    plt.plot(
        test.index[-plot_count:],
        predictions[-plot_count:],
        label="Predicted"
    )

    plt.title(
        "Next-Hour Appliance Energy Forecast"
    )

    plt.xlabel(
        "Time"
    )

    plt.ylabel(
        "Energy Consumption (Wh)"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        PREDICTION_PLOT,
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # Feature importance
    # -----------------------------------------------------

    print(
        "Calculating feature importance..."
    )

    sample_size = min(
        1000,
        len(X_test)
    )

    X_sample = X_test.iloc[
        -sample_size:
    ]

    y_sample = y_test.iloc[
        -sample_size:
    ]

    importance = permutation_importance(

        model,

        X_sample,

        y_sample,

        n_repeats=5,

        random_state=42,

        scoring="neg_mean_absolute_error",
    )

    importance_df = pd.DataFrame({

        "feature":
            FEATURES,

        "importance":
            importance.importances_mean,
    })

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .head(12)
    )

    # Plot
    plt.figure(
        figsize=(10, 6)
    )

    plt.barh(

        importance_df["feature"][::-1],

        importance_df[
            "importance"
        ][::-1]
    )

    plt.title(
        "Top Feature Importance"
    )

    plt.xlabel(
        "Permutation Importance"
    )

    plt.tight_layout()

    plt.savefig(
        IMPORTANCE_PLOT,
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # Print final results
    # -----------------------------------------------------

    print()
    print("=" * 50)

    print("MODEL PERFORMANCE")

    print("=" * 50)

    print(
        f"MAE  : {model_mae:.2f} Wh"
    )

    print(
        f"RMSE : {model_rmse:.2f} Wh"
    )

    print(
        f"R²   : {model_r2:.4f}"
    )

    print()
    print("BASELINE PERFORMANCE")

    print("=" * 50)

    print(
        f"MAE  : {baseline_mae:.2f} Wh"
    )

    print(
        f"RMSE : {baseline_rmse:.2f} Wh"
    )

    print(
        f"R²   : {baseline_r2:.4f}"
    )

    print()
    print(
        f"Model saved to: {MODEL_FILE}"
    )

    print(
        f"Metrics saved to: {METRICS_FILE}"
    )

    print()
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
