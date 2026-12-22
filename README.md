# Weather Prediction Using Machine Learning (Tamil Nadu MVP)

A beginner-friendly **quick-prototype (MVP)** Weather Prediction System built with **Python 3.12, TensorFlow/Keras, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, and Streamlit**, covering **all 38 districts of Tamil Nadu, India**.

> **Disclaimer:** This is a **learning project** trained on historical weather data for Tamil Nadu districts. Its predictions are **not real-time weather forecasts**.

## Dataset

- **Local File Path:** `data/TNweather_1.8M.csv`
- **Coverage:** All 38 Tamil Nadu districts, hourly weather records from `2020-01-01` to `2025-09-03` (`1,888,422` rows).
- **Targets:** `temperature_2m` (regression, °C) and `rain_tomorrow` (binary classification: `0` = No Rain, `1` = Rain).

## Quick Start (VS Code — Windows PowerShell)

```powershell
# 1. Create a Python 3.12 virtual environment (avoid Python 3.15 — TensorFlow requires <= 3.12)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Clean data, save sample, and generate EDA charts
python preprocess_eda.py

# 4. Train models, print real test metrics, and save artifacts
python train_model.py

# 5. Launch the Streamlit web dashboard
streamlit run app.py
```

## Project Structure

```text
Weather Prediction/
├── data/
│   ├── TNweather_1.8M.csv              # Full Tamil Nadu dataset (1.88M rows)
│   ├── tamil_nadu_weather_sample.csv   # Auto-generated 100k cleaned sample
│   └── eda_summary.json                # Full-dataset stats
├── plots/                              # Auto-generated EDA & training charts
├── models/                             # Auto-generated Keras/Scikit-learn artifacts
│   ├── temp_nn_model.keras
│   ├── temp_lr_model.pkl
│   ├── rain_nn_model.keras
│   ├── preprocessor.pkl
│   ├── metadata.json
│   └── metrics.json
├── preprocess_eda.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```
