"""SQLite database helper functions for persistence."""
import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DATABASE_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create database tables if they do not exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                password_hash TEXT,
                role TEXT DEFAULT 'analyst',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                module_id TEXT NOT NULL,
                module_name TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                result_summary TEXT NOT NULL,
                unit TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dataset_info (
                module_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                missing_count INTEGER NOT NULL,
                columns_json TEXT NOT NULL,
                is_synthetic INTEGER DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_performance (
                module_id TEXT PRIMARY KEY,
                model_type TEXT NOT NULL,
                task_type TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                train_size INTEGER NOT NULL,
                test_size INTEGER NOT NULL,
                feature_names_json TEXT NOT NULL,
                trained_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def save_prediction(
    module_id: str,
    module_name: str,
    inputs: Dict[str, Any],
    result: Dict[str, Any],
    result_summary: str,
    unit: str,
) -> Dict[str, Any]:
    """Persist a prediction record and return it."""
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history
            (module_id, module_name, inputs_json, result_json, result_summary, unit, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                module_id,
                module_name,
                json.dumps(inputs),
                json.dumps(result),
                result_summary,
                unit,
                created_at,
            ),
        )
        conn.commit()
        record_id = cursor.lastrowid
    return {
        "id": record_id,
        "module_id": module_id,
        "module_name": module_name,
        "inputs": inputs,
        "result": result,
        "result_summary": result_summary,
        "unit": unit,
        "created_at": created_at,
    }


def get_predictions(module_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Fetch prediction history, optionally filtered by module."""
    with get_connection() as conn:
        if module_id:
            rows = conn.execute(
                """
                SELECT * FROM prediction_history
                WHERE module_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (module_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [_row_to_prediction(r) for r in rows]


def get_prediction_by_id(prediction_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE id = ?",
            (prediction_id,),
        ).fetchone()
    return _row_to_prediction(row) if row else None


def delete_prediction(prediction_id: int) -> bool:
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE id = ?",
            (prediction_id,),
        )
        conn.commit()
        return cursor.rowcount > 0


def get_prediction_counts() -> Dict[str, Any]:
    """Return total prediction count and per-module counts."""
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        rows = conn.execute(
            """
            SELECT module_id, COUNT(*) AS cnt
            FROM prediction_history
            GROUP BY module_id
            """
        ).fetchall()
        latest_row = conn.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return {
        "total": total,
        "by_module": {r["module_id"]: r["cnt"] for r in rows},
        "latest": _row_to_prediction(latest_row) if latest_row else None,
    }


def upsert_dataset_info(
    module_id: str,
    filename: str,
    row_count: int,
    col_count: int,
    missing_count: int,
    columns: List[str],
    is_synthetic: bool = True,
) -> None:
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO dataset_info
            (module_id, filename, row_count, col_count, missing_count, columns_json, is_synthetic, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(module_id) DO UPDATE SET
                filename = excluded.filename,
                row_count = excluded.row_count,
                col_count = excluded.col_count,
                missing_count = excluded.missing_count,
                columns_json = excluded.columns_json,
                is_synthetic = excluded.is_synthetic,
                updated_at = excluded.updated_at
            """,
            (
                module_id,
                filename,
                row_count,
                col_count,
                missing_count,
                json.dumps(columns),
                1 if is_synthetic else 0,
                updated_at,
            ),
        )
        conn.commit()


def get_all_dataset_info() -> Dict[str, Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM dataset_info").fetchall()
    result = {}
    for r in rows:
        result[r["module_id"]] = {
            "module_id": r["module_id"],
            "filename": r["filename"],
            "row_count": r["row_count"],
            "col_count": r["col_count"],
            "missing_count": r["missing_count"],
            "columns": json.loads(r["columns_json"]),
            "is_synthetic": bool(r["is_synthetic"]),
            "updated_at": r["updated_at"],
        }
    return result


def upsert_model_performance(
    module_id: str,
    model_type: str,
    task_type: str,
    metrics: Dict[str, Any],
    train_size: int,
    test_size: int,
    feature_names: List[str],
) -> None:
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_performance
            (module_id, model_type, task_type, metrics_json, train_size, test_size, feature_names_json, trained_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(module_id) DO UPDATE SET
                model_type = excluded.model_type,
                task_type = excluded.task_type,
                metrics_json = excluded.metrics_json,
                train_size = excluded.train_size,
                test_size = excluded.test_size,
                feature_names_json = excluded.feature_names_json,
                trained_at = excluded.trained_at
            """,
            (
                module_id,
                model_type,
                task_type,
                json.dumps(metrics),
                train_size,
                test_size,
                json.dumps(feature_names),
                trained_at,
            ),
        )
        conn.commit()


def get_all_model_performance() -> Dict[str, Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM model_performance").fetchall()
    result = {}
    for r in rows:
        result[r["module_id"]] = {
            "module_id": r["module_id"],
            "model_type": r["model_type"],
            "task_type": r["task_type"],
            "metrics": json.loads(r["metrics_json"]),
            "train_size": r["train_size"],
            "test_size": r["test_size"],
            "feature_names": json.loads(r["feature_names_json"]),
            "trained_at": r["trained_at"],
        }
    return result


def get_model_performance(module_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM model_performance WHERE module_id = ?",
            (module_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "module_id": row["module_id"],
        "model_type": row["model_type"],
        "task_type": row["task_type"],
        "metrics": json.loads(row["metrics_json"]),
        "train_size": row["train_size"],
        "test_size": row["test_size"],
        "feature_names": json.loads(row["feature_names_json"]),
        "trained_at": row["trained_at"],
    }


def _row_to_prediction(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "module_id": row["module_id"],
        "module_name": row["module_name"],
        "inputs": json.loads(row["inputs_json"]),
        "result": json.loads(row["result_json"]),
        "result_summary": row["result_summary"],
        "unit": row["unit"],
        "created_at": row["created_at"],
    }

