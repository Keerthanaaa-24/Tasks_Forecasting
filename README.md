# Smart City Prediction & Forecasting System

A unified, full-stack Python web application combining **10 independent urban machine learning forecasting modules** inside one modern dark-glassmorphism analytics platform.

> **Important Notices**
> - The bundled CSV files in `datasets/` are **synthetic demonstration datasets** generated to demonstrate real ML training, chronological validation, and prediction workflows — they are **not** real city telemetry.
> - **Urban Flood Forecasting (Module #7)** is an **experimental classification model** for demonstration only — **not** an operational flood-warning or emergency service.

## Features

- **10 Integrated Forecasting Modules** (each with its own dataset, feature engineering, Random Forest model, input form, validation, result display, chart, and CSV download):
  1. **Traffic Volume Forecasting** *(Low)* — Regression (`vehicles/hr`)
  2. **Water Consumption Forecasting** *(Low)* — Regression (`MLD` & litres/day)
  3. **Electricity Demand Forecasting** *(Medium)* — Regression (`MW`)
  4. **Air Quality Forecasting** *(Medium)* — Regression (`AQI` + health category)
  5. **Rainfall Forecasting** *(Medium)* — Regression (`mm` + intensity)
  6. **Waste Generation Forecasting** *(Medium)* — Regression (`tonnes` + kg/person/day)
  7. **Urban Flood Forecasting** *(Hard, Experimental)* — Classification (`Low` / `Medium` / `High` risk + probabilities)
  8. **Smart City Traffic Forecasting** *(Hard)* — Regression (`Congestion Index 0–100` + severity band)
  9. **Multi-zone Electricity Forecasting** *(Hard)* — Simultaneous zone-wise regression (`North`, `South`, `East`, `West`, `Central`)
  10. **Urban Air Pollution Forecasting** *(Hard)* — Regression (`Pollution Index` + 5-day trend projection)
- **Executive Dashboard** with KPI cards, 6 interactive sparkline overviews, and recent predictions.
- **Dataset Management** with CSV preview, missing-value check, required-column validation, upload/replacement, sample CSV downloads, and one-click retraining.
- **Prediction History** stored in SQLite with module filter, single-record CSV download, full CSV export, and delete action.
- **Analytics & Reports** showing real test-set MAE, RMSE, R², Accuracy, Precision, Recall, and F1 computed on chronological 80/20 splits.

## Technology Stack

- **Backend:** Python, Flask, REST API
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `RandomForestClassifier`), Pandas, NumPy, Joblib
- **Database:** SQLite (`database/smart_city.db`)
- **Frontend:** HTML5, CSS3 (Dark Navy/Cyan/Purple Glassmorphism), Bootstrap 5, Chart.js, Font Awesome

## Project Structure

```
smart_city_forecasting/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── database/
│   ├── __init__.py
│   ├── db.py
│   └── smart_city.db         (auto-created at startup)
├── services/
│   ├── __init__.py
│   ├── dataset_generator.py
│   ├── data_service.py
│   ├── model_training.py
│   └── prediction_service.py
├── datasets/                 (10 synthetic demo CSV files)
├── models/                   (10 Joblib trained model bundles)
├── static/
│   ├── css/style.css
│   └── js/dashboard.js
└── templates/                (base, landing, dashboard, 10 modules, datasets, history, reports, about)
```

## Installation & Execution

```bash
cd smart_city_forecasting
pip install -r requirements.txt
python app.py
```

Open your browser to: **http://127.0.0.1:5000**

On first startup, the app automatically:
1. Initializes the SQLite database (`database/smart_city.db`).
2. Generates all 10 synthetic demonstration CSV datasets if missing.
3. Trains all 10 Random Forest models with chronological 80/20 splits and saves them via Joblib in `models/`.
4. Loads the saved Joblib models on subsequent restarts without retraining unless you upload a new CSV or click **Retrain**.

## Key REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/predict/<module_id>` | Run ML prediction and save to SQLite |
| `GET` | `/api/history` | List saved predictions (optional `?module=`) |
| `DELETE` | `/api/history/<id>` | Delete a prediction record |
| `GET` | `/api/history/<id>/download` | Download a prediction as CSV |
| `GET` | `/api/history/export` | Export filtered/all prediction history as CSV |
| `GET` | `/api/datasets/<module_id>/preview` | Preview CSV rows, missing values, validation |
| `GET` | `/api/datasets/<module_id>/download` | Download module CSV |
| `POST` | `/api/datasets/<module_id>/upload` | Validate, replace CSV, and retrain model |
| `POST` | `/api/models/<module_id>/train` | Retrain a single model |
| `POST` | `/api/models/train-all` | Retrain all 10 models |
| `GET` | `/api/models/performance` | Fetch all test-set model metrics |

## Dataset Required Columns

| Module | CSV File | Required Columns |
|--------|----------|------------------|
| `traffic` | `traffic_volume.csv` | `date, day, weather, temperature, previous_volume, traffic_volume` |
| `water` | `water_consumption.csv` | `date, temperature, population, previous_consumption, water_consumption` |
| `electricity` | `electricity_demand.csv` | `date, temperature, previous_demand, day_type, electricity_demand` |
| `air_quality` | `air_quality.csv` | `date, pm25, pm10, temperature, humidity, previous_aqi, aqi` |
| `rainfall` | `rainfall.csv` | `date, humidity, temperature, previous_rainfall, rainfall` |
| `waste` | `waste_generation.csv` | `date, population, day_type, previous_waste, waste_generation` |
| `flood` | `urban_flood.csv` | `date, rainfall, humidity, drainage_capacity, water_level, previous_rainfall, flood_risk` |
| `congestion` | `traffic_congestion.csv` | `date, vehicle_count, road_capacity, time_period, weather, congestion_index` |
| `multi_zone` | `multi_zone_electricity.csv` | `date, zone, temperature, day_type, previous_demand, zone_demand` |
| `pollution` | `urban_air_pollution.csv` | `date, pm25, pm10, vehicle_density, industrial_activity, weather, pollution_index` |

