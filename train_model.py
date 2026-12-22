"""
train_model.py
--------------
Step 2 of the Tamil Nadu Weather Prediction System (MVP).

What this script does:
1. Loads the cleaned Tamil Nadu dataset sample (data/tamil_nadu_weather_sample.csv).
2. Builds Scikit-learn preprocessing pipelines (OneHotEncoder for 'city' and
   'wind_direction' + StandardScaler for numerical columns) — fitted ONLY on
   training data to avoid data leakage.
3. Splits the data into training (80%) and testing (20%) sets.
4. Trains and compares two models for TEMPERATURE PREDICTION (Regression):
     - Baseline: Scikit-learn Linear Regression
     - Main model: TensorFlow / Keras Neural Network (Dense layers)
   Evaluates both with MAE, MSE, RMSE, and R² on the held-out test set.
5. Trains a TensorFlow / Keras binary classifier for RAIN TOMORROW likelihood
   ('rain_tomorrow': 0 = No Rain, 1 = Rain). Because the target is NEXT-DAY
   rain, using today's rainfall ('rain') as an input causes NO data leakage.
6. Saves all trained models, preprocessors, area metadata, and exact computed
   metrics inside models/ so the Streamlit app can load them without retraining.
"""

import json
from pathlib import Path
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Reproducibility and paths
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = BASE_DIR / "data" / "tamil_nadu_weather_sample.csv"
EDA_SUMMARY_PATH = BASE_DIR / "data" / "eda_summary.json"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"

# Features shared across both models (simple, intuitive user inputs in Streamlit)
# Note: 'dew_point_2m' is intentionally omitted so temperature is predicted from
# standard weather readings (humidity, pressure, wind, clouds, rain, time, district).
CAT_FEATURES = ["city", "wind_direction"]
NUM_FEATURES = [
    "month",
    "hour",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
    "rain",
]

TEMP_TARGET = "temperature_2m"
RAIN_TARGET = "rain_tomorrow"


def build_preprocessor(cat_features: list[str], num_features: list[str]) -> ColumnTransformer:
    """Create a ColumnTransformer that scales numbers and one-hot encodes categories."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )


def build_temp_nn(input_dim: int) -> keras.Model:
    """Build a beginner-friendly Keras neural network for temperature regression."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.1),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),  # Continuous output: predicted temperature in °C
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_rain_nn(input_dim: int) -> keras.Model:
    """Build a simple Keras neural network for binary rain-tomorrow classification."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="sigmoid"),  # Output: probability of rain tomorrow (0 to 1)
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics exactly on the held-out test set."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def save_training_plots(
    y_test: np.ndarray,
    nn_preds: np.ndarray,
    lr_preds: np.ndarray,
    history: keras.callbacks.History,
    plots_dir: Path,
) -> None:
    """Save simple diagnostic plots comparing predictions and training loss."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Keras training vs. validation loss curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history.history["loss"], label="Training Loss (MSE)")
    ax.plot(history.history["val_loss"], label="Validation Loss (MSE)")
    ax.set_title("Keras Neural Network Training Curve (Temperature)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "nn_training_curve.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs. Predicted temperature scatter plot (sampled for clarity)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_test), size=min(2500, len(y_test)), replace=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test[idx], lr_preds[idx], alpha=0.35, s=14, label="Linear Regression", color="#457b9d")
    ax.scatter(y_test[idx], nn_preds[idx], alpha=0.35, s=14, label="Keras Neural Network", color="#e76f51")

    min_val = min(float(np.min(y_test[idx])), float(np.min(nn_preds[idx])), float(np.min(lr_preds[idx])))
    max_val = max(float(np.max(y_test[idx])), float(np.max(nn_preds[idx])), float(np.max(lr_preds[idx])))
    ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.5, label="Ideal Fit (y = x)")

    ax.set_title("Actual vs Predicted Temperature (Test Set Sample)", fontweight="bold")
    ax.set_xlabel("Actual Temperature (°C)")
    ax.set_ylabel("Predicted Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print("=== Tamil Nadu Weather Prediction: Model Training & Comparison ===\n")

    if not SAMPLE_DATA_PATH.exists():
        print(f"[ERROR] Cleaned dataset not found: {SAMPLE_DATA_PATH}")
        print("Please run 'python preprocess_eda.py' first.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_DATA_PATH)
    print(f"Loaded cleaned Tamil Nadu sample: {df.shape[0]:,} rows.")

    eda_summary = {}
    if EDA_SUMMARY_PATH.exists():
        with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
            eda_summary = json.load(f)

    # -----------------------------------------------------------------------
    # 1. Shared Train/Test Split & Preprocessor (fit ONLY on training data)
    # -----------------------------------------------------------------------
    X = df[CAT_FEATURES + NUM_FEATURES].copy()
    y_temp = df[TEMP_TARGET].values.astype(np.float32)
    y_rain = df[RAIN_TARGET].values.astype(int)

    X_train, X_test, y_train_t, y_test_t, y_train_r, y_test_r = train_test_split(
        X, y_temp, y_rain, test_size=0.2, random_state=SEED, stratify=y_rain
    )

    preprocessor = build_preprocessor(CAT_FEATURES, NUM_FEATURES)
    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    print(f"Training samples     : {X_train_proc.shape[0]:,}")
    print(f"Testing samples      : {X_test_proc.shape[0]:,}")
    print(f"Encoded feature count: {X_train_proc.shape[1]}\n")

    # -----------------------------------------------------------------------
    # 2. Temperature Regression: Linear Regression Baseline vs Keras NN
    # -----------------------------------------------------------------------
    print("Training Linear Regression baseline...")
    lr_model = LinearRegression()
    lr_model.fit(X_train_proc, y_train_t)
    lr_preds = lr_model.predict(X_test_proc)
    lr_metrics = compute_regression_metrics(y_test_t, lr_preds)

    print("Training TensorFlow/Keras Neural Network for temperature...")
    temp_nn_model = build_temp_nn(X_train_proc.shape[1])
    early_stop_temp = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    history_temp = temp_nn_model.fit(
        X_train_proc,
        y_train_t,
        validation_split=0.15,
        epochs=30,
        batch_size=256,
        callbacks=[early_stop_temp],
        verbose=2,
    )
    nn_preds = temp_nn_model.predict(X_test_proc, batch_size=512, verbose=0).flatten()
    nn_metrics = compute_regression_metrics(y_test_t, nn_preds)

    print("\n--- Temperature Model Comparison (Held-Out Test Set) ---")
    print(f"{'Model':<25} {'MAE':>10} {'MSE':>10} {'RMSE':>10} {'R2':>10}")
    print("-" * 67)
    print(
        f"{'Linear Regression':<25} "
        f"{lr_metrics['MAE']:>10.4f} {lr_metrics['MSE']:>10.4f} "
        f"{lr_metrics['RMSE']:>10.4f} {lr_metrics['R2']:>10.4f}"
    )
    print(
        f"{'Keras Neural Network':<25} "
        f"{nn_metrics['MAE']:>10.4f} {nn_metrics['MSE']:>10.4f} "
        f"{nn_metrics['RMSE']:>10.4f} {nn_metrics['R2']:>10.4f}"
    )

    temp_nn_model.save(MODELS_DIR / "temp_nn_model.keras")
    with open(MODELS_DIR / "temp_lr_model.pkl", "wb") as f:
        pickle.dump(lr_model, f)
    with open(MODELS_DIR / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)

    save_training_plots(y_test_t, nn_preds, lr_preds, history_temp, PLOTS_DIR)

    # -----------------------------------------------------------------------
    # 3. Rain Tomorrow Classification (Keras Binary NN)
    # -----------------------------------------------------------------------
    rain_available = False
    rain_metrics = None
    rain_note = ""

    unique_classes, class_counts = np.unique(y_rain, return_counts=True)
    if len(unique_classes) < 2 or int(np.min(class_counts)) < 5:
        rain_note = (
            "Rain classifier was skipped because the dataset does not contain "
            "enough examples of both 'Rain' and 'No Rain' classes."
        )
        print(f"\n[INFO] {rain_note}")
    else:
        print("\nTraining TensorFlow/Keras Neural Network for next-day rain likelihood...")
        # Balance class weights so minority class is given equal importance
        n_total = len(y_train_r)
        n_zero = int(np.sum(y_train_r == 0))
        n_one = int(np.sum(y_train_r == 1))
        class_weight = {
            0: n_total / (2.0 * n_zero),
            1: n_total / (2.0 * n_one),
        }

        rain_nn_model = build_rain_nn(X_train_proc.shape[1])
        early_stop_rain = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
        rain_nn_model.fit(
            X_train_proc,
            y_train_r,
            validation_split=0.15,
            epochs=25,
            batch_size=256,
            class_weight=class_weight,
            callbacks=[early_stop_rain],
            verbose=2,
        )

        rain_probs = rain_nn_model.predict(X_test_proc, batch_size=512, verbose=0).flatten()
        rain_preds = (rain_probs >= 0.5).astype(int)

        rain_metrics = {
            "Accuracy": float(accuracy_score(y_test_r, rain_preds)),
            "Precision": float(precision_score(y_test_r, rain_preds, zero_division=0)),
            "Recall": float(recall_score(y_test_r, rain_preds, zero_division=0)),
            "F1": float(f1_score(y_test_r, rain_preds, zero_division=0)),
        }

        print("\n--- Rain Tomorrow Classifier Metrics (Held-Out Test Set) ---")
        for k, v in rain_metrics.items():
            print(f"  {k:<12}: {v:.4f}")

        rain_nn_model.save(MODELS_DIR / "rain_nn_model.keras")
        rain_available = True
        rain_note = (
            "Binary Keras classifier predicting 'rain_tomorrow' (whether rain occurs the next day) "
            "from district, month, hour, wind direction, humidity, pressure, wind speed, cloud cover, "
            "and current hourly rainfall."
        )

    # -----------------------------------------------------------------------
    # 4. Save metadata and exact computed metrics JSON
    # -----------------------------------------------------------------------
    defaults = {}
    for col in NUM_FEATURES:
        defaults[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }

    metadata = {
        "dataset_name": eda_summary.get("dataset_file", "TNweather_1.8M.csv"),
        "full_dataset_rows": eda_summary.get("cleaned_rows", int(len(df))),
        "time_min": eda_summary.get("time_min", ""),
        "time_max": eda_summary.get("time_max", ""),
        "areas": sorted(df["city"].unique().tolist()),
        "wind_directions": ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
        "numeric_defaults": defaults,
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "rain_model_available": rain_available,
        "rain_note": rain_note,
        "num_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    metrics_payload = {
        "temperature_regression": {
            "linear_regression": lr_metrics,
            "keras_neural_network": nn_metrics,
        },
        "rain_classification": rain_metrics,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nAll models, preprocessor, and metrics saved to: {MODELS_DIR}")
    print("Done! Next step: run 'streamlit run app.py'")


if __name__ == "__main__":
    main()
