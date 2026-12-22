"""
preprocess_eda.py
-----------------
Step 1 of the Tamil Nadu Weather Prediction System (MVP).

What this script does:
1. Loads the local Kaggle dataset: data/TNweather_1.8M.csv
   (all 38 districts of Tamil Nadu, India; hourly records from 2020 to 2025).
2. Removes duplicate rows and checks/handles missing values and data types.
3. Extracts calendar 'month' (1-12) and 'hour' (0-23) from 'time'.
4. Converts 'wind_direction_10m' (degrees 0-360) into readable compass
   directions ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW') so beginners
   can pick a direction from a dropdown and see categorical encoding alongside 'city'.
5. Saves a reproducible 100,000-row cleaned sample (data/tamil_nadu_weather_sample.csv)
   for fast CPU model training and quick Streamlit chart loading, while also
   saving summary metadata (data/eda_summary.json) from the FULL dataset.
6. Generates simple EDA plots using Matplotlib and Seaborn inside plots/.
"""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
SAMPLE_SIZE = 100_000  # Set to None if you want to train on all ~1.88M rows

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "TNweather_1.8M.csv"
SAMPLE_DATA_PATH = BASE_DIR / "data" / "tamil_nadu_weather_sample.csv"
EDA_SUMMARY_PATH = BASE_DIR / "data" / "eda_summary.json"
PLOTS_DIR = BASE_DIR / "plots"

REQUIRED_COLUMNS = [
    "city",
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "wind_speed_10m",
    "wind_direction_10m",
    "rain_tomorrow",
]

COMPASS_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def degrees_to_compass(degrees: pd.Series) -> pd.Series:
    """Convert wind direction in degrees (0-360) into 8 compass sectors."""
    idx = (((degrees % 360) + 22.5) // 45).astype(int) % 8
    return idx.map(dict(enumerate(COMPASS_LABELS)))


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Load TNweather_1.8M.csv and verify required columns exist."""
    if not csv_path.exists():
        print("=" * 70)
        print(f"[ERROR] Dataset file not found at: {csv_path}")
        print("Place 'TNweather_1.8M.csv' inside the 'data/' folder.")
        print("=" * 70)
        sys.exit(1)

    df = pd.read_csv(csv_path)

    # Drop the unnamed CSV index column if present
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:") or c == ""]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    print(f"Loaded raw dataset: {df.shape[0]:,} rows, {df.shape[1]} columns.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        print(f"[ERROR] Missing required columns in CSV: {missing_cols}")
        print(f"Available columns are: {list(df.columns)}")
        sys.exit(1)

    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean duplicates, missing values, types, and extract helpful time/wind features."""
    raw_rows = len(df)
    df = df[REQUIRED_COLUMNS].copy()

    # Trim whitespace in city names
    df["city"] = df["city"].astype(str).str.strip()
    df.loc[df["city"].isin(["", "nan", "None"]), "city"] = np.nan

    # Remove exact duplicate rows
    before_dups = len(df)
    df = df.drop_duplicates()
    exact_dups_removed = before_dups - len(df)
    print(f"Removed {exact_dups_removed:,} exact duplicate rows.")

    # Parse timestamp and extract month (1-12) and hour (0-23)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    before_key_dups = len(df)
    df = df.drop_duplicates(subset=["city", "time"])
    key_dups_removed = before_key_dups - len(df)
    print(f"Removed {key_dups_removed:,} duplicate (city, time) rows.")

    df["month"] = df["time"].dt.month
    df["hour"] = df["time"].dt.hour

    # Ensure all numeric columns are numeric
    numeric_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "rain",
        "surface_pressure",
        "cloud_cover",
        "cloud_cover_low",
        "wind_speed_10m",
        "wind_direction_10m",
        "rain_tomorrow",
        "month",
        "hour",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = df.isna().sum().to_dict()
    print("\nMissing values BEFORE cleaning:")
    for k, v in missing_before.items():
        if v > 0:
            print(f"  {k}: {v}")
    if sum(missing_before.values()) == 0:
        print("  None (dataset has 0 missing values).")

    # Drop rows missing targets or city
    df = df.dropna(subset=["temperature_2m", "rain_tomorrow", "city", "time"])

    # Fill any missing numeric feature with its median (robust to outliers)
    fill_cols = [
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "rain",
        "surface_pressure",
        "cloud_cover",
        "cloud_cover_low",
        "wind_speed_10m",
        "wind_direction_10m",
        "month",
        "hour",
    ]
    for col in fill_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(0.0 if pd.isna(median_val) else median_val)

    df["month"] = df["month"].round().astype(int).clip(1, 12)
    df["hour"] = df["hour"].round().astype(int).clip(0, 23)
    df["rain_tomorrow"] = df["rain_tomorrow"].round().astype(int).clip(0, 1)

    # Convert wind direction degrees (0-360) into readable compass direction
    df["wind_direction"] = degrees_to_compass(df["wind_direction_10m"])

    cleaned_rows = len(df)
    cities = sorted(df["city"].unique().tolist())
    rain_counts = {int(k): int(v) for k, v in df["rain_tomorrow"].value_counts().sort_index().items()}

    print(f"\nCleaned FULL Tamil Nadu dataset: {cleaned_rows:,} rows across {len(cities)} districts.")
    print(f"Time span: {df['time'].min()} to {df['time'].max()}")
    print(f"rain_tomorrow counts (0=No Rain, 1=Rain): {rain_counts}")

    summary = {
        "dataset_file": RAW_DATA_PATH.name,
        "raw_rows": int(raw_rows),
        "cleaned_rows": int(cleaned_rows),
        "exact_duplicates_removed": int(exact_dups_removed),
        "city_time_duplicates_removed": int(key_dups_removed),
        "num_cities": len(cities),
        "cities": cities,
        "time_min": str(df["time"].min()),
        "time_max": str(df["time"].max()),
        "rain_tomorrow_counts": rain_counts,
        "total_missing_before": int(sum(missing_before.values())),
    }
    return df, summary


def generate_eda_plots(df: pd.DataFrame, plots_dir: Path) -> None:
    """Create and save simple EDA charts using Matplotlib and Seaborn."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Distributions of the six core weather parameters
    weather_params = [
        ("temperature_2m", "Temperature (°C)", "#e76f51"),
        ("relative_humidity_2m", "Relative Humidity (%)", "#2a9d8f"),
        ("surface_pressure", "Surface Pressure (hPa)", "#264653"),
        ("wind_speed_10m", "Wind Speed (km/h)", "#457b9d"),
        ("rain", "Hourly Rainfall (mm)", "#1d3557"),
        ("cloud_cover", "Cloud Cover (%)", "#6c757d"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, (col, label, color) in enumerate(weather_params):
        sns.histplot(df[col], kde=(df[col].nunique() > 1), color=color, ax=axes[idx], bins=30)
        axes[idx].set_title(f"Distribution of {label}", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel(label)
        axes[idx].set_ylabel("Count")

    fig.suptitle("Tamil Nadu Weather Parameters Distribution (Sample)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plots_dir / "weather_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap
    corr_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "rain",
        "cloud_cover",
        "month",
        "hour",
        "rain_tomorrow",
    ]
    corr_matrix = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Between Tamil Nadu Weather Variables", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Per-district average temperature comparison (all 38 Tamil Nadu districts)
    avg_temp = df.groupby("city")["temperature_2m"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 10))
    avg_temp.plot(kind="barh", color="#e76f51", ax=ax)
    ax.set_title("Average Temperature Across All 38 Tamil Nadu Districts", fontsize=12, fontweight="bold")
    ax.set_xlabel("Average Temperature (°C)")
    ax.set_ylabel("District / Area")
    fig.tight_layout()
    fig.savefig(plots_dir / "avg_temp_by_area.png", dpi=150)
    plt.close(fig)

    # 4. Humidity vs. Temperature scatter plot colored by next-day rain
    scatter_df = df.sample(n=min(5000, len(df)), random_state=SEED).copy()
    scatter_df["Rain Tomorrow"] = scatter_df["rain_tomorrow"].map({0: "No Rain", 1: "Rain"})
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=scatter_df,
        x="relative_humidity_2m",
        y="temperature_2m",
        hue="Rain Tomorrow",
        alpha=0.45,
        palette={"No Rain": "#f4a261", "Rain": "#2b6cb0"},
        s=18,
        ax=ax,
    )
    ax.set_title("Humidity vs Temperature (Colored by Rain Tomorrow)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Relative Humidity (%)")
    ax.set_ylabel("Temperature (°C)")
    fig.tight_layout()
    fig.savefig(plots_dir / "humidity_vs_temperature.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved EDA charts inside: {plots_dir}")


def main() -> None:
    print("=== Tamil Nadu Weather Prediction: Preprocessing & EDA ===\n")
    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df, summary = clean_data(raw_df)

    # Build a reproducible sample for fast MVP training & Streamlit charts
    if SAMPLE_SIZE is not None and len(cleaned_df) > SAMPLE_SIZE:
        sample_df = cleaned_df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
        print(f"\nSampled {len(sample_df):,} rows (random_state={SEED}) for MVP training & dashboard.")
    else:
        sample_df = cleaned_df.reset_index(drop=True)

    summary["sample_rows"] = int(len(sample_df))

    # Save cleaned sample and full-dataset summary metadata
    SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(SAMPLE_DATA_PATH, index=False)
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved cleaned sample to: {SAMPLE_DATA_PATH}")
    print(f"Saved EDA summary to  : {EDA_SUMMARY_PATH}")

    print("\nSummary statistics (on saved sample):")
    print(
        sample_df[
            [
                "temperature_2m",
                "relative_humidity_2m",
                "surface_pressure",
                "wind_speed_10m",
                "rain",
                "cloud_cover",
                "month",
                "hour",
                "rain_tomorrow",
            ]
        ]
        .describe()
        .round(2)
    )

    generate_eda_plots(sample_df, PLOTS_DIR)
    print("\nDone! Next step: run 'python train_model.py'")


if __name__ == "__main__":
    main()
