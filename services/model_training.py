"""Machine learning training, evaluation, and Joblib persistence service."""
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import MODELS_DIR, MODULES
from database.db import upsert_model_performance
from services.data_service import load_dataset, sync_dataset_metadata

# In-memory cache of loaded Joblib model bundles
_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def get_model_path(module_id: str) -> Path:
    return Path(MODELS_DIR) / MODULES[module_id]["model_file"]


def _add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        df["month"] = dt.dt.month
        df["day_of_week"] = dt.dt.dayofweek
        df["day_of_year"] = dt.dt.dayofyear
        df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    else:
        df["month"] = 6
        df["day_of_week"] = 2
        df["day_of_year"] = 180
        df["is_weekend"] = 0
    return df


def build_features(module_id: str, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Engineer features per module. Returns (X_df, numeric_cols, categorical_cols)."""
    d = _add_date_features(df)

    if module_id == "traffic":
        num = ["temperature", "previous_volume", "month", "day_of_week", "day_of_year", "is_weekend"]
        cat = ["day", "weather"]
    elif module_id == "water":
        num = ["temperature", "population", "previous_consumption", "month", "day_of_week", "day_of_year"]
        cat = []
    elif module_id == "electricity":
        num = ["temperature", "previous_demand", "month", "day_of_week", "day_of_year", "is_weekend"]
        cat = ["day_type"]
    elif module_id == "air_quality":
        d["pm_ratio"] = d["pm25"] / np.maximum(d["pm10"], 1.0)
        num = ["pm25", "pm10", "temperature", "humidity", "previous_aqi", "pm_ratio", "month", "day_of_year"]
        cat = []
    elif module_id == "rainfall":
        num = ["humidity", "temperature", "previous_rainfall", "month", "day_of_year"]
        cat = []
    elif module_id == "waste":
        num = ["population", "previous_waste", "month", "day_of_week", "is_weekend"]
        cat = ["day_type"]
    elif module_id == "flood":
        d["rain_total"] = d["rainfall"] + d["previous_rainfall"]
        d["drainage_deficit"] = np.maximum(0, d["rainfall"] - d["drainage_capacity"])
        num = ["rainfall", "humidity", "drainage_capacity", "water_level", "previous_rainfall", "rain_total", "drainage_deficit", "month"]
        cat = []
    elif module_id == "congestion":
        d["volume_capacity_ratio"] = d["vehicle_count"] / np.maximum(d["road_capacity"], 1.0)
        num = ["vehicle_count", "road_capacity", "volume_capacity_ratio", "month", "day_of_week"]
        cat = ["time_period", "weather"]
    elif module_id == "multi_zone":
        num = ["temperature", "previous_demand", "month", "day_of_week", "day_of_year", "is_weekend"]
        cat = ["zone", "day_type"]
    elif module_id == "pollution":
        d["emission_load"] = d["vehicle_density"] + d["industrial_activity"]
        d["pm_ratio"] = d["pm25"] / np.maximum(d["pm10"], 1.0)
        num = ["pm25", "pm10", "vehicle_density", "industrial_activity", "emission_load", "pm_ratio", "month", "day_of_year"]
        cat = ["weather"]
    else:
        raise ValueError(f"Unsupported module '{module_id}'.")

    return d[num + cat].copy(), num, cat


def _clean_dataframe(module_id: str, df: pd.DataFrame) -> pd.DataFrame:
    cfg = MODULES[module_id]
    target = cfg["target_col"]
    required = cfg["required_columns"]
    d = df.copy()

    # Keep only rows with valid dates if date column exists
    if "date" in d.columns:
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Drop rows missing the target
    d = d.dropna(subset=[target]).reset_index(drop=True)

    # Impute missing numeric/categorical feature values cleanly
    for col in required:
        if col in ("date", target):
            continue
        if col in ("day", "weather", "day_type", "time_period", "zone"):
            mode_val = d[col].mode()
            fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "Unknown"
            d[col] = d[col].fillna(fill_val).astype(str).str.strip()
        else:
            d[col] = pd.to_numeric(d[col], errors="coerce")
            median_val = d[col].median()
            d[col] = d[col].fillna(0.0 if pd.isna(median_val) else median_val)

    if cfg["task_type"] == "regression":
        d[target] = pd.to_numeric(d[target], errors="coerce")
        d = d.dropna(subset=[target]).reset_index(drop=True)
    else:
        d[target] = d[target].astype(str).str.strip()

    return d


def train_module(module_id: str) -> Dict[str, Any]:
    """Train a Random Forest model with chronological 80/20 split and save via Joblib."""
    cfg = MODULES[module_id]
    raw_df = load_dataset(module_id)
    df = _clean_dataframe(module_id, raw_df)
    target = cfg["target_col"]

    if len(df) < 25:
        raise ValueError(f"Not enough clean rows to train '{cfg['name']}' (found {len(df)}, need >= 25).")

    X, num_cols, cat_cols = build_features(module_id, df)
    y = df[target].values

    # Chronological split (no shuffling)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    transformers = [("num", "passthrough", num_cols)]
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    if cfg["task_type"] == "classification":
        estimator = RandomForestClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model_type = "RandomForestClassifier"
    else:
        estimator = RandomForestRegressor(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        model_type = "RandomForestRegressor"

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    if cfg["task_type"] == "classification":
        classes = sorted(list(set(y_train) | set(y_test)))
        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "classes": classes,
            "confusion_matrix": cm,
        }
    else:
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)
        metrics = {
            "mae": round(float(mae), 3),
            "rmse": round(float(rmse), 3),
            "r2": round(float(r2), 4),
        }

    bundle = {
        "module_id": module_id,
        "model_type": model_type,
        "task_type": cfg["task_type"],
        "pipeline": pipeline,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "feature_names": num_cols + cat_cols,
        "metrics": metrics,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }

    joblib.dump(bundle, get_model_path(module_id))
    _MODEL_CACHE[module_id] = bundle

    upsert_model_performance(
        module_id=module_id,
        model_type=model_type,
        task_type=cfg["task_type"],
        metrics=metrics,
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        feature_names=num_cols + cat_cols,
    )
    sync_dataset_metadata(module_id, is_synthetic=True if module_id in MODULES else False)

    return {
        "module_id": module_id,
        "module_name": cfg["name"],
        "model_type": model_type,
        "task_type": cfg["task_type"],
        "metrics": metrics,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def load_model(module_id: str) -> Dict[str, Any]:
    """Load model bundle from cache or Joblib file on disk."""
    if module_id in _MODEL_CACHE:
        return _MODEL_CACHE[module_id]
    path = get_model_path(module_id)
    if not path.exists():
        train_module(module_id)
        return _MODEL_CACHE[module_id]
    bundle = joblib.load(path)
    _MODEL_CACHE[module_id] = bundle
    return bundle


def ensure_all_models_loaded() -> Dict[str, str]:
    """Load existing models on startup, training any that are missing."""
    statuses = {}
    for module_id in MODULES:
        path = get_model_path(module_id)
        if path.exists():
            _MODEL_CACHE[module_id] = joblib.load(path)
            statuses[module_id] = "loaded"
        else:
            train_module(module_id)
            statuses[module_id] = "trained"
    return statuses


def train_all_models() -> List[Dict[str, Any]]:
    """Retrain all 10 models from their current datasets."""
    return [train_module(mid) for mid in MODULES]

