"""Dataset loading, validation, inspection, replacement, and preview service."""
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd

from config import DATASETS_DIR, MODULES
from database.db import get_all_dataset_info, upsert_dataset_info


def get_dataset_path(module_id: str) -> Path:
    if module_id not in MODULES:
        raise ValueError(f"Unknown module '{module_id}'.")
    return Path(DATASETS_DIR) / MODULES[module_id]["dataset_file"]


def load_dataset(module_id: str) -> pd.DataFrame:
    path = get_dataset_path(module_id)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file '{path.name}' is missing for module '{MODULES[module_id]['name']}'. "
            "Please upload a valid CSV dataset from Dataset Management."
        )
    return pd.read_csv(path)


def validate_dataframe(module_id: str, df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """Validate that a DataFrame has required columns and sufficient rows."""
    errors: List[str] = []
    warnings: List[str] = []
    required = MODULES[module_id]["required_columns"]

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required column(s): {', '.join(missing_cols)}")

    if len(df) < 25:
        errors.append(f"Dataset must have at least 25 rows for chronological train/test splitting (found {len(df)}).")

    if "date" in df.columns:
        parsed = pd.to_datetime(df["date"], errors="coerce")
        bad_dates = int(parsed.isna().sum())
        if bad_dates == len(df):
            errors.append("Column 'date' contains no valid dates.")
        elif bad_dates > 0:
            warnings.append(f"{bad_dates} row(s) have invalid dates and will be dropped during training.")

    missing_vals = int(df.isna().sum().sum())
    if missing_vals > 0:
        warnings.append(f"{missing_vals} missing value(s) detected; they will be cleaned during training.")

    return len(errors) == 0, errors, warnings


def sync_dataset_metadata(module_id: str, is_synthetic: bool = True) -> Dict[str, Any]:
    """Read dataset from disk and store summary metadata in SQLite."""
    df = load_dataset(module_id)
    filename = MODULES[module_id]["dataset_file"]
    row_count = int(len(df))
    col_count = int(len(df.columns))
    missing_count = int(df.isna().sum().sum())
    columns = list(df.columns)
    upsert_dataset_info(
        module_id=module_id,
        filename=filename,
        row_count=row_count,
        col_count=col_count,
        missing_count=missing_count,
        columns=columns,
        is_synthetic=is_synthetic,
    )
    return {
        "module_id": module_id,
        "filename": filename,
        "row_count": row_count,
        "col_count": col_count,
        "missing_count": missing_count,
        "columns": columns,
        "is_synthetic": is_synthetic,
    }


def sync_all_datasets_metadata() -> None:
    """Ensure SQLite dataset_info table is populated for existing CSV files."""
    existing = get_all_dataset_info()
    for module_id in MODULES:
        path = get_dataset_path(module_id)
        if path.exists() and module_id not in existing:
            sync_dataset_metadata(module_id, is_synthetic=True)


def preview_dataset(module_id: str, limit: int = 12) -> Dict[str, Any]:
    """Return preview rows, missing counts, and column details for a module's CSV."""
    cfg = MODULES[module_id]
    df = load_dataset(module_id)
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_by_col.values()))
    valid, errors, warnings = validate_dataframe(module_id, df)
    preview_df = df.tail(limit).copy()
    rows = preview_df.fillna("NaN").to_dict(orient="records")
    return {
        "module_id": module_id,
        "module_name": cfg["name"],
        "filename": cfg["dataset_file"],
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "columns": list(df.columns),
        "required_columns": cfg["required_columns"],
        "missing_by_col": missing_by_col,
        "total_missing": total_missing,
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "rows": rows,
    }


def save_uploaded_dataset(module_id: str, file_storage) -> Dict[str, Any]:
    """Validate and replace a module's dataset CSV file."""
    if module_id not in MODULES:
        raise ValueError(f"Unknown module '{module_id}'.")
    if not file_storage or not file_storage.filename:
        raise ValueError("No CSV file selected.")
    if not file_storage.filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are supported.")

    try:
        df = pd.read_csv(file_storage.stream)
    except Exception as exc:
        raise ValueError(f"Unable to parse CSV file: {exc}") from exc

    valid, errors, warnings = validate_dataframe(module_id, df)
    if not valid:
        raise ValueError(" | ".join(errors))

    dest = get_dataset_path(module_id)
    df.to_csv(dest, index=False)
    meta = sync_dataset_metadata(module_id, is_synthetic=False)
    return {
        **meta,
        "warnings": warnings,
        "valid": True,
    }


def get_historical_series(module_id: str, points: int = 30) -> Dict[str, Any]:
    """Extract recent historical date labels and target values for charting."""
    cfg = MODULES[module_id]
    df = load_dataset(module_id)
    target = cfg["target_col"]
    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")

    if module_id == "multi_zone":
        recent_dates = sorted(df["date"].dt.strftime("%Y-%m-%d").unique())[-points:]
        sub = df[df["date"].dt.strftime("%Y-%m-%d").isin(recent_dates)]
        zones_data = {}
        for z in ["North", "South", "East", "West", "Central"]:
            zdf = sub[sub["zone"] == z].sort_values("date")
            zones_data[z] = [round(float(v), 2) for v in zdf[target].tolist()]
        return {
            "labels": recent_dates,
            "zones": zones_data,
        }

    tail = df.tail(points)
    labels = tail["date"].dt.strftime("%Y-%m-%d").tolist() if "date" in tail.columns else [str(i) for i in range(len(tail))]
    if cfg["task_type"] == "classification":
        values = tail[target].astype(str).tolist()
    else:
        values = [round(float(v), 2) for v in pd.to_numeric(tail[target], errors="coerce").fillna(0).tolist()]
    return {
        "labels": labels,
        "values": values,
    }

