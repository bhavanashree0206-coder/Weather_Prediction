"""
app.py
------
Step 3 of the Tamil Nadu Weather Prediction System (MVP).

Streamlit web application that:
- Loads the pre-trained TensorFlow/Keras models, Linear Regression baseline,
  and saved Scikit-learn preprocessor (no retraining on every run!).
- Lets the user pick any of the 38 Tamil Nadu districts and enter weather values.
- Predicts temperature (°C) and next-day rain likelihood (Likely / Unlikely)
  when the user clicks "Predict Weather".
- Shows a plain-language weather summary, exact test-set metrics, and simple charts.
"""

import json
from pathlib import Path
import pickle
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from tensorflow import keras

# ---------------------------------------------------------------------------
# Paths and page setup
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLE_DATA_PATH = BASE_DIR / "data" / "tamil_nadu_weather_sample.csv"

MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

st.set_page_config(
    page_title="Weather Prediction Using Machine Learning",
    page_icon="🌦️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Load saved artifacts once (cached so Streamlit stays fast)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load saved models, preprocessor, metadata, and evaluation metrics."""
    required_files = [
        MODELS_DIR / "temp_nn_model.keras",
        MODELS_DIR / "temp_lr_model.pkl",
        MODELS_DIR / "preprocessor.pkl",
        MODELS_DIR / "metadata.json",
        MODELS_DIR / "metrics.json",
    ]
    missing = [str(p.name) for p in required_files if not p.exists()]
    if missing:
        return None, missing

    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    temp_nn = keras.models.load_model(MODELS_DIR / "temp_nn_model.keras")
    with open(MODELS_DIR / "temp_lr_model.pkl", "rb") as f:
        temp_lr = pickle.load(f)
    with open(MODELS_DIR / "preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)

    rain_nn = None
    rain_model_path = MODELS_DIR / "rain_nn_model.keras"
    if metadata.get("rain_model_available") and rain_model_path.exists():
        rain_nn = keras.models.load_model(rain_model_path)

    return {
        "metadata": metadata,
        "metrics": metrics,
        "temp_nn": temp_nn,
        "temp_lr": temp_lr,
        "preprocessor": preprocessor,
        "rain_nn": rain_nn,
    }, []


@st.cache_data
def load_sample_data():
    """Load the cleaned Tamil Nadu sample CSV for dashboard charts."""
    if SAMPLE_DATA_PATH.exists():
        return pd.read_csv(SAMPLE_DATA_PATH)
    return None


def clamp(value: float, low: float, high: float) -> float:
    """Keep default widget values safely inside Streamlit's min/max bounds."""
    return max(low, min(high, value))


def build_weather_summary(
    area: str,
    temp_c: float,
    rain_likely: Optional[bool],
    humidity: float,
    wind_kph: float,
    cloud: float,
) -> str:
    """Create a plain-language weather summary from the prediction and inputs."""
    if temp_c >= 36:
        temp_desc = "very hot"
    elif temp_c >= 30:
        temp_desc = "warm to hot"
    elif temp_c >= 24:
        temp_desc = "warm and pleasant"
    elif temp_c >= 18:
        temp_desc = "mild and comfortable"
    else:
        temp_desc = "cool"

    if cloud >= 75:
        sky_desc = "mostly cloudy skies"
    elif cloud >= 40:
        sky_desc = "partly cloudy skies"
    else:
        sky_desc = "mostly clear skies"

    if humidity >= 75:
        hum_desc = "high humidity"
    elif humidity >= 45:
        hum_desc = "moderate humidity"
    else:
        hum_desc = "low humidity"

    if wind_kph >= 25:
        wind_desc = "breezy to windy conditions"
    elif wind_kph >= 12:
        wind_desc = "a gentle breeze"
    else:
        wind_desc = "calm winds"

    if rain_likely is True:
        rain_sentence = (
            "Rain tomorrow is **likely** based on these historical weather patterns — "
            "carrying an umbrella would be a good idea."
        )
    elif rain_likely is False:
        rain_sentence = "Rain tomorrow is **unlikely** based on these historical weather patterns."
    else:
        rain_sentence = "A rain likelihood estimate is not available for this trained dataset."

    return (
        f"For **{area}**, the model estimates **{temp_c:.1f} °C** ({temp_desc}), "
        f"with {sky_desc}, {hum_desc}, and {wind_desc}. {rain_sentence}"
    )


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main():
    st.title("Weather Prediction Using Machine Learning")
    st.caption("Tamil Nadu, India (All 38 Districts) — Historical Data MVP")

    artifacts, missing_files = load_artifacts()
    if artifacts is None:
        st.error(
            f"Saved model files are missing: `{', '.join(missing_files)}`. "
            "Please run `python preprocess_eda.py` and then `python train_model.py` first."
        )
        st.stop()

    metadata = artifacts["metadata"]
    metrics = artifacts["metrics"]
    defaults = metadata["numeric_defaults"]
    areas = metadata["areas"]
    wind_dirs = metadata["wind_directions"]

    st.info(
        f"**Note:** This is a **learning project** trained on historical hourly weather data "
        f"for all **{len(areas)} Tamil Nadu districts** (`{metadata['dataset_name']}`, "
        f"{metadata['full_dataset_rows']:,} total rows spanning `{metadata['time_min'][:10]}` to `{metadata['time_max'][:10]}`). "
        f"Its predictions are model estimates based on historical patterns and are **not real-time weather forecasts**."
    )

    # -----------------------------------------------------------------------
    # User Input Form
    # -----------------------------------------------------------------------
    st.subheader("Enter Weather Parameters")

    with st.form("weather_input_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            selected_area = st.selectbox(
                "Tamil Nadu District / Area",
                options=areas,
                index=areas.index("Chennai") if "Chennai" in areas else 0,
            )
            selected_month = st.selectbox(
                "Month",
                options=list(MONTH_NAMES.keys()),
                format_func=lambda m: f"{m} - {MONTH_NAMES[m]}",
                index=max(0, min(11, int(round(defaults["month"]["median"])) - 1)),
            )
            selected_hour = st.slider(
                "Hour of Day (0–23)",
                min_value=0,
                max_value=23,
                value=int(round(defaults["hour"]["median"])),
            )

        with col2:
            relative_humidity = st.number_input(
                "Relative Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=clamp(round(float(defaults["relative_humidity_2m"]["median"]), 1), 0.0, 100.0),
                step=1.0,
            )
            surface_pressure = st.number_input(
                "Surface Pressure (hPa)",
                min_value=850.0,
                max_value=1050.0,
                value=clamp(round(float(defaults["surface_pressure"]["median"]), 1), 850.0, 1050.0),
                step=1.0,
            )
            wind_speed = st.number_input(
                "Wind Speed (km/h)",
                min_value=0.0,
                max_value=150.0,
                value=clamp(round(float(defaults["wind_speed_10m"]["median"]), 1), 0.0, 150.0),
                step=1.0,
            )

        with col3:
            wind_direction = st.selectbox("Wind Direction", options=wind_dirs)
            cloud_cover = st.number_input(
                "Cloud Cover (%)",
                min_value=0.0,
                max_value=100.0,
                value=clamp(round(float(defaults["cloud_cover"]["median"]), 1), 0.0, 100.0),
                step=1.0,
            )
            current_rain = st.number_input(
                "Current Hourly Rainfall (mm)",
                min_value=0.0,
                max_value=200.0,
                value=clamp(round(float(defaults["rain"]["median"]), 2), 0.0, 200.0),
                step=0.1,
            )

        submitted = st.form_submit_button("Predict Weather", type="primary")

    # -----------------------------------------------------------------------
    # Prediction Output
    # -----------------------------------------------------------------------
    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "city": selected_area,
                    "wind_direction": wind_direction,
                    "month": selected_month,
                    "hour": selected_hour,
                    "relative_humidity_2m": relative_humidity,
                    "surface_pressure": surface_pressure,
                    "wind_speed_10m": wind_speed,
                    "cloud_cover": cloud_cover,
                    "rain": current_rain,
                }
            ]
        )

        X_proc = artifacts["preprocessor"].transform(input_df).astype(np.float32)
        pred_temp_nn = float(artifacts["temp_nn"].predict(X_proc, verbose=0)[0][0])
        pred_temp_lr = float(artifacts["temp_lr"].predict(X_proc)[0])

        rain_likely = None
        rain_prob = None
        if artifacts["rain_nn"] is not None:
            rain_prob = float(artifacts["rain_nn"].predict(X_proc, verbose=0)[0][0])
            rain_likely = rain_prob >= 0.5

        st.subheader("Prediction Results")
        m_col1, m_col2, m_col3 = st.columns(3)

        m_col1.metric("Predicted Temperature (Keras NN)", f"{pred_temp_nn:.1f} °C")
        m_col2.metric("Baseline Estimate (Linear Reg.)", f"{pred_temp_lr:.1f} °C")

        if rain_likely is not None and rain_prob is not None:
            rain_label = "Rain Likely" if rain_likely else "Rain Unlikely"
            m_col3.metric(
                "Rain Tomorrow Prediction",
                rain_label,
                f"{rain_prob * 100:.1f}% probability",
            )
        else:
            m_col3.metric("Rain Tomorrow Prediction", "Unavailable")
            st.warning(metadata.get("rain_note", "Rain classifier is not available."))

        summary_text = build_weather_summary(
            area=selected_area,
            temp_c=pred_temp_nn,
            rain_likely=rain_likely,
            humidity=relative_humidity,
            wind_kph=wind_speed,
            cloud=cloud_cover,
        )
        st.success(f"**Weather Summary:** {summary_text}")

    # -----------------------------------------------------------------------
    # Model Evaluation Metrics (computed by train_model.py, never hard-coded)
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("Model Performance on Held-Out Test Set")
    st.write(
        f"Trained on **{metadata['train_rows']:,}** sampled records and evaluated on "
        f"**{metadata['test_rows']:,}** unseen test records across **{len(areas)}** Tamil Nadu districts "
        f"(drawn reproducibly from **{metadata['full_dataset_rows']:,}** cleaned hourly rows)."
    )

    temp_metrics = metrics["temperature_regression"]
    metrics_table = pd.DataFrame(
        [
            {"Model": "Linear Regression (Baseline)", **temp_metrics["linear_regression"]},
            {"Model": "TensorFlow/Keras Neural Network", **temp_metrics["keras_neural_network"]},
        ]
    )
    st.dataframe(metrics_table.round(4), use_container_width=True, hide_index=True)

    rain_metrics = metrics.get("rain_classification")
    if rain_metrics:
        st.write("**Rain Tomorrow Classifier (Keras Binary NN):**")
        st.dataframe(pd.DataFrame([rain_metrics]).round(4), use_container_width=True, hide_index=True)
    else:
        st.caption(metadata.get("rain_note", ""))

    # -----------------------------------------------------------------------
    # Simple Historical Visualizations
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("Tamil Nadu Historical Data Insights")

    df = load_sample_data()
    if df is not None and not df.empty:
        sns.set_theme(style="whitegrid")
        g_col1, g_col2 = st.columns(2)

        with g_col1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.histplot(df["temperature_2m"], bins=30, kde=True, color="#e76f51", ax=ax1)
            ax1.set_title("Historical Temperature Distribution")
            ax1.set_xlabel("Temperature (°C)")
            ax1.set_ylabel("Count")
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with g_col2:
            scatter_sample = df.sample(n=min(3000, len(df)), random_state=42)
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.scatterplot(
                data=scatter_sample,
                x="relative_humidity_2m",
                y="temperature_2m",
                alpha=0.35,
                s=16,
                color="#2a9d8f",
                ax=ax2,
            )
            ax2.set_title("Humidity vs Temperature")
            ax2.set_xlabel("Relative Humidity (%)")
            ax2.set_ylabel("Temperature (°C)")
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        area_avg = df.groupby("city")["temperature_2m"].mean().sort_values(ascending=True)
        fig3, ax3 = plt.subplots(figsize=(10, 9))
        area_avg.plot(kind="barh", color="#457b9d", ax=ax3)
        ax3.set_title("Average Temperature Across All 38 Tamil Nadu Districts")
        ax3.set_xlabel("Average Temperature (°C)")
        ax3.set_ylabel("District / Area")
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
    else:
        st.warning("Cleaned sample dataset not found (`data/tamil_nadu_weather_sample.csv`). Charts are hidden.")


if __name__ == "__main__":
    main()
