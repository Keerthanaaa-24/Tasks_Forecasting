"""Prediction service with per-module input validation, inference, and chart data."""
from datetime import datetime, timedelta
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from config import DAY_NAMES, DAY_TYPES, MODULES, TIME_PERIODS, WEATHER_OPTIONS, ZONES
from database.db import get_model_performance, save_prediction
from services.data_service import get_historical_series, load_dataset
from services.model_training import build_features, load_model


def _require_float(payload: Dict[str, Any], key: str, label: str, min_val: float, max_val: float) -> float:
    if key not in payload or str(payload[key]).strip() == "":
        raise ValueError(f"'{label}' is required.")
    try:
        val = float(payload[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{label}' must be a valid number.") from exc
    if val < min_val or val > max_val:
        raise ValueError(f"'{label}' must be between {min_val} and {max_val}.")
    return val


def _require_date(payload: Dict[str, Any], key: str = "date") -> str:
    raw = str(payload.get(key, "")).strip()
    if not raw:
        return datetime.now().strftime("%Y-%m-%d")
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d")
        return dt.strftime("%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Date must be in YYYY-MM-DD format.") from exc


def _require_choice(payload: Dict[str, Any], key: str, label: str, allowed: List[str]) -> str:
    val = str(payload.get(key, "")).strip()
    if val not in allowed:
        raise ValueError(f"'{label}' must be one of: {', '.join(allowed)}.")
    return val


def _aqi_category(aqi: float) -> Dict[str, str]:
    if aqi <= 50:
        return {"category": "Good", "badge": "success", "advice": "Air quality is satisfactory with minimal health risk."}
    if aqi <= 100:
        return {"category": "Moderate", "badge": "info", "advice": "Acceptable air quality; unusually sensitive individuals should limit prolonged exertion."}
    if aqi <= 150:
        return {"category": "Unhealthy for Sensitive Groups", "badge": "warning", "advice": "Sensitive groups may experience health effects."}
    if aqi <= 200:
        return {"category": "Unhealthy", "badge": "danger", "advice": "Everyone may begin to experience health effects; reduce outdoor activity."}
    if aqi <= 300:
        return {"category": "Very Unhealthy", "badge": "danger", "advice": "Health alert: avoid prolonged outdoor exertion."}
    return {"category": "Hazardous", "badge": "danger", "advice": "Emergency conditions: remain indoors with filtered air where possible."}


def _congestion_band(idx: float) -> Dict[str, str]:
    if idx < 40:
        return {"level": "Low", "badge": "success"}
    if idx < 70:
        return {"level": "Medium", "badge": "warning"}
    return {"level": "High", "badge": "danger"}


def predict_module(module_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate inputs, run trained Random Forest model, persist record, return rich response."""
    if module_id not in MODULES:
        raise ValueError(f"Unknown forecasting module '{module_id}'.")

    cfg = MODULES[module_id]
    bundle = load_model(module_id)
    pipeline = bundle["pipeline"]

    if module_id == "traffic":
        inputs = {
            "date": _require_date(payload),
            "day": _require_choice(payload, "day", "Day", DAY_NAMES),
            "weather": _require_choice(payload, "weather", "Weather", WEATHER_OPTIONS),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -20, 55),
            "previous_volume": _require_float(payload, "previous_volume", "Previous Traffic Volume", 0, 50000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = max(0.0, float(pipeline.predict(X)[0]))
        pred_round = int(round(pred))
        result = {"predicted_value": pred_round, "unit": cfg["unit"]}
        summary = f"{pred_round:,} {cfg['unit']}"
        chart = _build_regression_chart(module_id, inputs["date"], pred_round)

    elif module_id == "water":
        inputs = {
            "date": _require_date(payload),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -10, 55),
            "population": _require_float(payload, "population", "Population", 1000, 50_000_000),
            "previous_consumption": _require_float(payload, "previous_consumption", "Previous Water Consumption (MLD)", 0, 10000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        litres = int(round(pred * 1_000_000))
        result = {"predicted_value": pred, "predicted_litres": litres, "unit": cfg["unit"]}
        summary = f"{pred:.2f} MLD ({litres:,} L)"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "electricity":
        inputs = {
            "date": _require_date(payload),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -20, 55),
            "previous_demand": _require_float(payload, "previous_demand", "Previous Demand (MW)", 1, 50000),
            "day_type": _require_choice(payload, "day_type", "Day Type", DAY_TYPES),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        result = {"predicted_value": pred, "unit": cfg["unit"]}
        summary = f"{pred:.2f} {cfg['unit']}"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "air_quality":
        inputs = {
            "date": _require_date(payload),
            "pm25": _require_float(payload, "pm25", "PM2.5 (µg/m³)", 0, 1000),
            "pm10": _require_float(payload, "pm10", "PM10 (µg/m³)", 0, 1500),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -20, 55),
            "humidity": _require_float(payload, "humidity", "Humidity (%)", 0, 100),
            "previous_aqi": _require_float(payload, "previous_aqi", "Previous AQI", 0, 500),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(float(np.clip(pipeline.predict(X)[0], 0, 500)), 1)
        cat = _aqi_category(pred)
        result = {
            "predicted_value": pred,
            "category": cat["category"],
            "badge": cat["badge"],
            "advice": cat["advice"],
            "unit": cfg["unit"],
        }
        summary = f"{pred:.1f} AQI ({cat['category']})"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "rainfall":
        inputs = {
            "date": _require_date(payload),
            "humidity": _require_float(payload, "humidity", "Humidity (%)", 0, 100),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -20, 55),
            "previous_rainfall": _require_float(payload, "previous_rainfall", "Previous Rainfall (mm)", 0, 500),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        intensity = "No / Trace Rain" if pred < 1 else ("Light Rain" if pred < 10 else ("Moderate Rain" if pred < 35 else "Heavy Rain"))
        result = {"predicted_value": pred, "intensity": intensity, "unit": cfg["unit"]}
        summary = f"{pred:.2f} mm ({intensity})"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "waste":
        inputs = {
            "date": _require_date(payload),
            "population": _require_float(payload, "population", "Population", 1000, 50_000_000),
            "day_type": _require_choice(payload, "day_type", "Day Type", DAY_TYPES),
            "previous_waste": _require_float(payload, "previous_waste", "Previous Waste (tonnes)", 0, 100000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        kg_per_capita = round((pred * 1000) / inputs["population"], 3)
        result = {"predicted_value": pred, "kg_per_capita": kg_per_capita, "unit": cfg["unit"]}
        summary = f"{pred:.2f} tonnes ({kg_per_capita} kg/person)"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "flood":
        inputs = {
            "date": _require_date(payload),
            "rainfall": _require_float(payload, "rainfall", "Rainfall (mm)", 0, 500),
            "humidity": _require_float(payload, "humidity", "Humidity (%)", 0, 100),
            "drainage_capacity": _require_float(payload, "drainage_capacity", "Drainage Capacity (%)", 1, 100),
            "water_level": _require_float(payload, "water_level", "Water Level (m)", 0, 20),
            "previous_rainfall": _require_float(payload, "previous_rainfall", "Previous Rainfall (mm)", 0, 500),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred_label = str(pipeline.predict(X)[0])
        proba = pipeline.predict_proba(X)[0]
        classes = list(pipeline.classes_)
        probabilities = {str(cls): round(float(p) * 100, 1) for cls, p in zip(classes, proba)}
        badge_map = {"Low": "success", "Medium": "warning", "High": "danger"}
        result = {
            "predicted_value": pred_label,
            "risk_level": pred_label,
            "badge": badge_map.get(pred_label, "info"),
            "probabilities": probabilities,
            "unit": cfg["unit"],
            "disclaimer": cfg["disclaimer"],
        }
        summary = f"{pred_label} Flood Risk (experimental)"
        chart = {
            "type": "probabilities",
            "labels": list(probabilities.keys()),
            "values": list(probabilities.values()),
        }

    elif module_id == "congestion":
        inputs = {
            "date": _require_date(payload),
            "vehicle_count": _require_float(payload, "vehicle_count", "Vehicle Count", 0, 50000),
            "road_capacity": _require_float(payload, "road_capacity", "Road Capacity", 100, 50000),
            "time_period": _require_choice(payload, "time_period", "Time Period", TIME_PERIODS),
            "weather": _require_choice(payload, "weather", "Weather", WEATHER_OPTIONS),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(float(np.clip(pipeline.predict(X)[0], 0, 100)), 1)
        band = _congestion_band(pred)
        vc_ratio = round(inputs["vehicle_count"] / inputs["road_capacity"], 2)
        result = {
            "predicted_value": pred,
            "level": band["level"],
            "badge": band["badge"],
            "vc_ratio": vc_ratio,
            "unit": cfg["unit"],
        }
        summary = f"{pred:.1f}/100 ({band['level']} Congestion)"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "multi_zone":
        date_val = _require_date(payload)
        temperature = _require_float(payload, "temperature", "Temperature (°C)", -20, 55)
        day_type = _require_choice(payload, "day_type", "Day Type", DAY_TYPES)

        df_hist = load_dataset("multi_zone")
        zone_inputs = {}
        zone_predictions = {}
        for z in ZONES:
            prev_key = f"previous_demand_{z.lower()}"
            if prev_key in payload and str(payload[prev_key]).strip() != "":
                prev_val = _require_float(payload, prev_key, f"{z} Previous Demand (MW)", 1, 20000)
            else:
                z_df = df_hist[df_hist["zone"] == z]
                prev_val = float(z_df["zone_demand"].iloc[-1]) if len(z_df) > 0 else 180.0
            row = {
                "date": date_val,
                "zone": z,
                "temperature": temperature,
                "day_type": day_type,
                "previous_demand": round(prev_val, 2),
            }
            X_z, _, _ = build_features("multi_zone", pd.DataFrame([row]))
            pred_z = round(max(0.0, float(pipeline.predict(X_z)[0])), 2)
            zone_inputs[prev_key] = round(prev_val, 2)
            zone_predictions[z] = pred_z

        total_mw = round(sum(zone_predictions.values()), 2)
        inputs = {
            "date": date_val,
            "temperature": temperature,
            "day_type": day_type,
            **zone_inputs,
        }
        hist_avg = {}
        for z in ZONES:
            z_tail = df_hist[df_hist["zone"] == z].tail(30)
            hist_avg[z] = round(float(z_tail["zone_demand"].mean()), 2) if len(z_tail) > 0 else 0.0

        result = {
            "predicted_value": total_mw,
            "zones": zone_predictions,
            "historical_avg": hist_avg,
            "unit": cfg["unit"],
        }
        summary = f"Total {total_mw:.2f} MW (5 zones)"
        chart = {
            "type": "zones",
            "labels": ZONES,
            "predicted": [zone_predictions[z] for z in ZONES],
            "historical": [hist_avg[z] for z in ZONES],
        }

    elif module_id == "pollution":
        inputs = {
            "date": _require_date(payload),
            "pm25": _require_float(payload, "pm25", "PM2.5 (µg/m³)", 0, 1000),
            "pm10": _require_float(payload, "pm10", "PM10 (µg/m³)", 0, 1500),
            "vehicle_density": _require_float(payload, "vehicle_density", "Vehicle Density (0–100)", 0, 100),
            "industrial_activity": _require_float(payload, "industrial_activity", "Industrial Activity (0–100)", 0, 100),
            "weather": _require_choice(payload, "weather", "Weather", WEATHER_OPTIONS),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(float(np.clip(pipeline.predict(X)[0], 0, 200)), 1)
        level = "Low" if pred < 50 else ("Moderate" if pred < 85 else ("High" if pred < 120 else "Severe"))
        badge = "success" if level == "Low" else ("info" if level == "Moderate" else ("warning" if level == "High" else "danger"))

        # Generate a 5-day experimental projection based on decaying/drifting PM & weather sensitivity
        base_dt = datetime.strptime(inputs["date"], "%Y-%m-%d")
        trend_labels = []
        trend_values = []
        for offset in range(1, 6):
            f_dt = base_dt + timedelta(days=offset)
            adj = {
                **inputs,
                "date": f_dt.strftime("%Y-%m-%d"),
                "pm25": max(5.0, inputs["pm25"] * (1 + 0.03 * np.sin(offset))),
                "pm10": max(10.0, inputs["pm10"] * (1 + 0.025 * np.sin(offset))),
            }
            X_f, _, _ = build_features("pollution", pd.DataFrame([adj]))
            val_f = round(float(np.clip(pipeline.predict(X_f)[0], 0, 200)), 1)
            trend_labels.append(f_dt.strftime("%Y-%m-%d"))
            trend_values.append(val_f)

        result = {
            "predicted_value": pred,
            "level": level,
            "badge": badge,
            "trend_labels": trend_labels,
            "trend_values": trend_values,
            "unit": cfg["unit"],
        }
        summary = f"{pred:.1f} Index ({level})"
        hist = get_historical_series("pollution", points=20)
        chart = {
            "type": "trend",
            "hist_labels": hist["labels"],
            "hist_values": hist["values"],
            "pred_labels": [inputs["date"]] + trend_labels,
            "pred_values": [pred] + trend_values,
        }
    else:
        raise ValueError(f"Module '{module_id}' prediction logic is not implemented.")

    saved = save_prediction(
        module_id=module_id,
        module_name=cfg["name"],
        inputs=inputs,
        result=result,
        result_summary=summary,
        unit=cfg["unit"],
    )
    perf = get_model_performance(module_id)
    return {
        "prediction": saved,
        "chart": chart,
        "model_performance": perf,
    }


def _build_regression_chart(module_id: str, pred_date: str, pred_value: float, points: int = 24) -> Dict[str, Any]:
    hist = get_historical_series(module_id, points=points)
    return {
        "type": "line",
        "hist_labels": hist["labels"],
        "hist_values": hist["values"],
        "pred_label": pred_date,
        "pred_value": pred_value,
    }

