"""Prediction service with per-module input validation, inference, and chart data."""
from datetime import datetime, timedelta
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from config import BOROUGHS, DAY_NAMES, DAY_TYPES, MODULES, TIME_PERIODS, WEATHER_OPTIONS, ZONES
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


def _optional_float(payload: Dict[str, Any], key: str, default: float, min_val: float, max_val: float, label: str) -> float:
    if key not in payload or str(payload[key]).strip() == "":
        return float(default)
    return _require_float(payload, key, label, min_val, max_val)


def _require_date(payload: Dict[str, Any], key: str = "date") -> str:
    raw = str(payload.get(key, "")).strip()
    if not raw:
        return datetime.now().strftime("%Y-%m-%d")
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d")
        return dt.strftime("%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Date must be in YYYY-MM-DD format.") from exc


def _require_time(payload: Dict[str, Any], key: str = "time", default: str = "09:00") -> str:
    raw = str(payload.get(key, default)).strip()
    if not raw:
        return default
    try:
        dt = datetime.strptime(raw, "%H:%M")
        return dt.strftime("%H:%M")
    except ValueError as exc:
        raise ValueError("Time must be in HH:MM format.") from exc


def _require_choice(payload: Dict[str, Any], key: str, label: str, allowed: List[str]) -> str:
    val = str(payload.get(key, "")).strip()
    if val not in allowed:
        raise ValueError(f"'{label}' must be one of: {', '.join(allowed)}.")
    return val


def _aqi_category(aqi: float) -> Dict[str, str]:
    if aqi <= 50:
        return {"category": "Good", "badge": "success", "advice": "Air quality is satisfactory with minimal health risk."}
    if aqi <= 100:
        return {"category": "Moderate", "badge": "info", "advice": "Acceptable air quality; sensitive individuals should limit prolonged exertion."}
    if aqi <= 150:
        return {"category": "Unhealthy for Sensitive Groups", "badge": "warning", "advice": "Sensitive groups may experience health effects."}
    if aqi <= 200:
        return {"category": "Unhealthy", "badge": "danger", "advice": "Everyone may begin to experience health effects."}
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
    if module_id not in MODULES:
        raise ValueError(f"Unknown forecasting module '{module_id}'.")

    cfg = MODULES[module_id]
    bundle = load_model(module_id)
    pipeline = bundle["pipeline"]

    if module_id == "traffic":
        inputs = {
            "date": _require_date(payload),
            "time": _require_time(payload, "time", "09:00"),
            "day": _require_choice(payload, "day", "Day", DAY_NAMES),
            "weather": _require_choice(payload, "weather", "Weather", WEATHER_OPTIONS),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -35, 55),
            "previous_volume": _require_float(payload, "previous_volume", "Previous Traffic Volume", 0, 20000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred_round = int(round(max(0.0, float(pipeline.predict(X)[0]))))
        result = {"predicted_value": pred_round, "unit": cfg["unit"]}
        summary = f"{pred_round:,} {cfg['unit']}"
        chart = _build_regression_chart(module_id, f"{inputs['date']} {inputs['time']}", pred_round)

    elif module_id == "water":
        yr = _optional_float(payload, "year", 2025, 1960, 2060, "Year")
        inputs = {
            "date": f"{int(yr)}-01-01",
            "year": int(yr),
            "population": _require_float(payload, "population", "Population", 100_000, 50_000_000),
            "previous_consumption": _require_float(payload, "previous_consumption", "Previous Consumption (MLD)", 100, 20000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        mgd = round(pred / 3.78541, 2)
        result = {"predicted_value": pred, "predicted_mgd": mgd, "unit": cfg["unit"]}
        summary = f"{pred:,.2f} MLD ({mgd:,.2f} MGD)"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "electricity":
        inputs = {
            "date": _require_date(payload),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -10, 55),
            "previous_demand": _require_float(payload, "previous_demand", "Previous Demand (MU)", 1, 2000),
            "day_type": _require_choice(payload, "day_type", "Day Type", DAY_TYPES),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        result = {"predicted_value": pred, "unit": cfg["unit"]}
        summary = f"{pred:.2f} {cfg['unit']}"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "air_quality":
        df_aq = load_dataset("air_quality")
        inputs = {
            "date": _require_date(payload),
            "pm25": _require_float(payload, "pm25", "PM2.5 (µg/m³)", 0, 1000),
            "pm10": _require_float(payload, "pm10", "PM10 (µg/m³)", 0, 1500),
            "no2": _optional_float(payload, "no2", float(df_aq["no2"].median()), 0, 500, "NO2 (µg/m³)"),
            "so2": _optional_float(payload, "so2", float(df_aq["so2"].median()), 0, 500, "SO2 (µg/m³)"),
            "co": _optional_float(payload, "co", float(df_aq["co"].median()), 0, 20000, "CO (µg/m³)"),
            "o3": _optional_float(payload, "o3", float(df_aq["o3"].median()), 0, 500, "O3 (µg/m³)"),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -10, 55),
            "humidity": _require_float(payload, "humidity", "Humidity (%)", 0, 100),
            "previous_aqi": _require_float(payload, "previous_aqi", "Previous US AQI", 0, 600),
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
        summary = f"{pred:.1f} US AQI ({cat['category']})"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "rainfall":
        inputs = {
            "date": _require_date(payload),
            "humidity": _require_float(payload, "humidity", "Humidity (%)", 0, 100),
            "temperature": _require_float(payload, "temperature", "Temperature (°C)", -10, 55),
            "previous_rainfall": _require_float(payload, "previous_rainfall", "Previous Rainfall (mm)", 0, 500),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        intensity = "No / Trace Rain" if pred < 0.5 else ("Light Rain" if pred < 7.5 else ("Moderate Rain" if pred < 35 else "Heavy Rain"))
        result = {"predicted_value": pred, "intensity": intensity, "unit": cfg["unit"]}
        summary = f"{pred:.2f} mm/day ({intensity})"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "waste":
        inputs = {
            "date": _require_date(payload),
            "location": _require_choice(payload, "location", "Borough", BOROUGHS),
            "refuse_tons": _require_float(payload, "refuse_tons", "Refuse (tons)", 0, 200000),
            "paper_tons": _require_float(payload, "paper_tons", "Paper Recycling (tons)", 0, 50000),
            "mgp_tons": _require_float(payload, "mgp_tons", "MGP Recycling (tons)", 0, 50000),
            "previous_waste": _require_float(payload, "previous_waste", "Previous Month Total (tons)", 0, 250000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        result = {"predicted_value": pred, "location": inputs["location"], "unit": cfg["unit"]}
        summary = f"{pred:,.2f} tons ({inputs['location']})"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "flood":
        # Genuine CMWSSB reservoir storage regression — NO fabricated flood labels!
        inputs = {
            "date": _require_date(payload),
            "rainfall": _require_float(payload, "rainfall", "Daily Rainfall (mm)", 0, 500),
            "previous_rainfall": _require_float(payload, "previous_rainfall", "Previous Rainfall (mm)", 0, 500),
            "rolling_7d_rainfall": _require_float(payload, "rolling_7d_rainfall", "7-Day Cumulative Rainfall (mm)", 0, 1500),
            "previous_storage": _require_float(payload, "previous_storage", "Previous Reservoir Storage (mcft)", 0, 15000),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(max(0.0, float(pipeline.predict(X)[0])), 2)
        result = {
            "predicted_value": pred,
            "unit": cfg["unit"],
            "disclaimer": cfg["disclaimer"],
        }
        summary = f"{pred:,.2f} mcft (storage forecast)"
        chart = _build_regression_chart(module_id, inputs["date"], pred)

    elif module_id == "congestion":
        inputs = {
            "date": _require_date(payload),
            "time": _require_time(payload, "time", "17:00"),
            "vehicle_count": _require_float(payload, "vehicle_count", "Vehicle Count", 0, 20000),
            "road_capacity": _optional_float(payload, "road_capacity", 7200, 100, 30000, "Road Capacity"),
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
        chart = _build_regression_chart(module_id, f"{inputs['date']} {inputs['time']}", pred)

    elif module_id == "multi_zone":
        date_val = _require_date(payload)
        temperature = _require_float(payload, "temperature", "Temperature (°C)", -10, 55)
        day_type = _require_choice(payload, "day_type", "Day Type", DAY_TYPES)

        df_hist = load_dataset("multi_zone")
        zone_inputs = {}
        zone_predictions = {}
        for z in ZONES:
            prev_key = f"previous_demand_{z.lower().replace('-', '_')}"
            if prev_key in payload and str(payload[prev_key]).strip() != "":
                prev_val = _require_float(payload, prev_key, f"{z} Previous Demand (MU)", 1, 5000)
            else:
                z_df = df_hist[df_hist["zone"] == z]
                prev_val = float(z_df["zone_demand"].iloc[-1]) if len(z_df) > 0 else 500.0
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

        total_mu = round(sum(zone_predictions.values()), 2)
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
            "predicted_value": total_mu,
            "zones": zone_predictions,
            "historical_avg": hist_avg,
            "unit": cfg["unit"],
        }
        summary = f"Total {total_mu:,.2f} MU (5 regions)"
        chart = {
            "type": "zones",
            "labels": ZONES,
            "predicted": [zone_predictions[z] for z in ZONES],
            "historical": [hist_avg[z] for z in ZONES],
        }

    elif module_id == "pollution":
        df_p = load_dataset("pollution")
        inputs = {
            "date": _require_date(payload),
            "time": _require_time(payload, "time", "12:00"),
            "pm25": _require_float(payload, "pm25", "PM2.5 (µg/m³)", 0, 1000),
            "pm10": _require_float(payload, "pm10", "PM10 (µg/m³)", 0, 1500),
            "no2": _optional_float(payload, "no2", float(df_p["no2"].median()), 0, 500, "NO2 (µg/m³)"),
            "so2": _optional_float(payload, "so2", float(df_p["so2"].median()), 0, 500, "SO2 (µg/m³)"),
            "co": _optional_float(payload, "co", float(df_p["co"].median()), 0, 20000, "CO (µg/m³)"),
            "o3": _optional_float(payload, "o3", float(df_p["o3"].median()), 0, 500, "O3 (µg/m³)"),
            "previous_aqi": _optional_float(payload, "previous_aqi", float(df_p["previous_aqi"].iloc[-1]), 0, 600, "Previous US AQI"),
        }
        X, _, _ = build_features(module_id, pd.DataFrame([inputs]))
        pred = round(float(np.clip(pipeline.predict(X)[0], 0, 500)), 1)
        cat = _aqi_category(pred)

        # Iterative 4-step short-term projection using predicted AQI as next previous_aqi
        base_dt = datetime.strptime(f"{inputs['date']} {inputs['time']}", "%Y-%m-%d %H:%M")
        trend_labels = []
        trend_values = []
        curr_aqi = pred
        for step in range(1, 5):
            f_dt = base_dt + timedelta(hours=3 * step)
            row_f = {
                **inputs,
                "date": f_dt.strftime("%Y-%m-%d"),
                "time": f_dt.strftime("%H:%M"),
                "previous_aqi": curr_aqi,
            }
            X_f, _, _ = build_features("pollution", pd.DataFrame([row_f]))
            val_f = round(float(np.clip(pipeline.predict(X_f)[0], 0, 500)), 1)
            trend_labels.append(f_dt.strftime("%m-%d %H:%M"))
            trend_values.append(val_f)
            curr_aqi = val_f

        result = {
            "predicted_value": pred,
            "level": cat["category"],
            "badge": cat["badge"],
            "trend_labels": trend_labels,
            "trend_values": trend_values,
            "unit": cfg["unit"],
        }
        summary = f"{pred:.1f} US AQI ({cat['category']})"
        hist = get_historical_series("pollution", points=20)
        chart = {
            "type": "trend",
            "hist_labels": hist["labels"],
            "hist_values": hist["values"],
            "pred_labels": [f"{inputs['date'][5:]} {inputs['time']}"] + trend_labels,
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


def _build_regression_chart(module_id: str, pred_label: str, pred_value: float, points: int = 24) -> Dict[str, Any]:
    hist = get_historical_series(module_id, points=points)
    return {
        "type": "line",
        "hist_labels": hist["labels"],
        "hist_values": hist["values"],
        "pred_label": pred_label,
        "pred_value": pred_value,
    }
