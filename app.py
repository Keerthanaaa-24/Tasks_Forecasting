"""Flask web application for the Smart City Prediction & Forecasting System."""
import csv
import io
import json
from datetime import datetime
from typing import Any, Dict

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
)

from config import (
    BOROUGHS,
    Config,
    DAY_NAMES,
    DAY_TYPES,
    MODULES,
    MODULE_ORDER,
    TIME_PERIODS,
    WEATHER_OPTIONS,
    ZONES,
)
from database.db import (
    delete_prediction,
    get_all_dataset_info,
    get_all_model_performance,
    get_model_performance,
    get_prediction_by_id,
    get_prediction_counts,
    get_predictions,
    init_db,
)
from services.data_service import (
    get_dataset_path,
    get_dataset_sources,
    get_historical_series,
    preview_dataset,
    save_uploaded_dataset,
    sync_all_datasets_metadata,
)
from services.model_training import (
    ensure_all_models_loaded,
    train_all_models,
    train_module,
)
from services.prediction_service import predict_module


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)

    # Bootstrap database, authentic dataset metadata, and saved Joblib models
    with app.app_context():
        init_db()
        sync_all_datasets_metadata(force=True)
        ensure_all_models_loaded()

    @app.context_processor
    def inject_globals() -> Dict[str, Any]:
        return {
            "modules_map": MODULES,
            "module_list": [MODULES[m] for m in MODULE_ORDER],
            "zones": ZONES,
            "boroughs": BOROUGHS,
            "weather_options": WEATHER_OPTIONS,
            "day_names": DAY_NAMES,
            "day_types": DAY_TYPES,
            "time_periods": TIME_PERIODS,
            "dataset_sources": get_dataset_sources(),
            "today_str": datetime.now().strftime("%Y-%m-%d"),
            "current_year": datetime.now().year,
        }

    # ------------------------------------------------------------------
    # PAGE ROUTES
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        counts = get_prediction_counts()
        perfs = get_all_model_performance()
        datasets = get_all_dataset_info()
        total_rows = sum(d["row_count"] for d in datasets.values())
        return render_template(
            "index.html",
            active_page="home",
            total_predictions=counts["total"],
            total_rows=total_rows,
            model_count=len(perfs),
            perfs=perfs,
        )

    @app.route("/dashboard")
    def dashboard():
        counts = get_prediction_counts()
        perfs = get_all_model_performance()
        datasets = get_all_dataset_info()
        recent_history = get_predictions(limit=8)

        overviews = {}
        for mid in ["traffic", "water", "electricity", "air_quality", "rainfall", "waste"]:
            try:
                series = get_historical_series(mid, points=18)
                vals = series.get("values", [])
                overviews[mid] = {
                    "labels": series.get("labels", []),
                    "values": vals,
                    "latest": vals[-1] if vals else 0,
                    "avg": round(sum(vals) / len(vals), 2) if vals else 0,
                    "unit": MODULES[mid]["unit"],
                }
            except Exception:
                overviews[mid] = {"labels": [], "values": [], "latest": 0, "avg": 0, "unit": MODULES[mid]["unit"]}

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            counts=counts,
            perfs=perfs,
            datasets=datasets,
            recent_history=recent_history,
            overviews=overviews,
            overviews_json=json.dumps(overviews),
        )

    @app.route("/modules/<module_id>")
    def module_page(module_id: str):
        if module_id not in MODULES:
            abort(404)
        cfg = MODULES[module_id]
        perf = get_model_performance(module_id)
        ds_info = get_all_dataset_info().get(module_id)
        hist = get_historical_series(module_id, points=24)
        recent = get_predictions(module_id=module_id, limit=6)
        return render_template(
            cfg["template"],
            active_page=f"module_{module_id}",
            module=cfg,
            perf=perf,
            ds_info=ds_info,
            source=get_dataset_sources().get(module_id, {}),
            hist=hist,
            hist_json=json.dumps(hist),
            recent_predictions=recent,
        )

    @app.route("/datasets")
    def datasets_page():
        ds_info = get_all_dataset_info()
        perfs = get_all_model_performance()
        sources = get_dataset_sources()
        return render_template(
            "datasets.html",
            active_page="datasets",
            ds_info=ds_info,
            perfs=perfs,
            sources=sources,
        )

    @app.route("/history")
    def history_page():
        selected_module = request.args.get("module", "").strip()
        if selected_module and selected_module not in MODULES:
            selected_module = ""
        records = get_predictions(module_id=selected_module or None, limit=200)
        return render_template(
            "history.html",
            active_page="history",
            records=records,
            selected_module=selected_module,
        )

    @app.route("/reports")
    def reports_page():
        perfs = get_all_model_performance()
        counts = get_prediction_counts()
        ds_info = get_all_dataset_info()
        return render_template(
            "reports.html",
            active_page="reports",
            perfs=perfs,
            counts=counts,
            ds_info=ds_info,
            perfs_json=json.dumps(perfs),
            counts_json=json.dumps(counts["by_module"]),
        )

    @app.route("/about")
    def about_page():
        return render_template(
            "about.html",
            active_page="about",
        )

    # ------------------------------------------------------------------
    # REST API ROUTES
    # ------------------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        return jsonify({
            "status": "ok",
            "modules": len(MODULES),
            "timestamp": datetime.now().isoformat(),
        })

    @app.route("/api/predict/<module_id>", methods=["POST"])
    def api_predict(module_id: str):
        if module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 404
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request payload."}), 400
        try:
            outcome = predict_module(module_id, payload)
            return jsonify({"status": "success", **outcome})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:
            return jsonify({"error": f"Prediction failed: {exc}"}), 500

    @app.route("/api/history", methods=["GET"])
    def api_history():
        module_id = request.args.get("module")
        if module_id and module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 400
        limit = min(max(request.args.get("limit", default=100, type=int), 1), 500)
        return jsonify({"records": get_predictions(module_id=module_id, limit=limit)})

    @app.route("/api/history/<int:prediction_id>", methods=["DELETE"])
    def api_delete_history(prediction_id: int):
        ok = delete_prediction(prediction_id)
        if not ok:
            return jsonify({"error": "Prediction record not found."}), 404
        return jsonify({"status": "deleted", "id": prediction_id})

    @app.route("/api/history/<int:prediction_id>/download", methods=["GET"])
    def api_download_prediction(prediction_id: int):
        rec = get_prediction_by_id(prediction_id)
        if not rec:
            return jsonify({"error": "Prediction record not found."}), 404
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Field", "Value"])
        writer.writerow(["Prediction ID", rec["id"]])
        writer.writerow(["Module", rec["module_name"]])
        writer.writerow(["Timestamp", rec["created_at"]])
        writer.writerow(["Result Summary", rec["result_summary"]])
        writer.writerow(["Unit", rec["unit"]])
        for k, v in rec["inputs"].items():
            writer.writerow([f"Input: {k}", v])
        for k, v in rec["result"].items():
            if isinstance(v, (dict, list)):
                writer.writerow([f"Result: {k}", json.dumps(v)])
            else:
                writer.writerow([f"Result: {k}", v])
        csv_data = output.getvalue()
        filename = f"{rec['module_id']}_prediction_{rec['id']}.csv"
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    @app.route("/api/history/export", methods=["GET"])
    def api_export_all_history():
        module_id = request.args.get("module") or None
        records = get_predictions(module_id=module_id, limit=500)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Module", "Summary", "Unit", "Inputs", "Result", "Timestamp"])
        for r in records:
            writer.writerow([
                r["id"],
                r["module_name"],
                r["result_summary"],
                r["unit"],
                json.dumps(r["inputs"]),
                json.dumps(r["result"]),
                r["created_at"],
            ])
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=smart_city_prediction_history.csv"},
        )

    @app.route("/api/datasets/<module_id>/preview", methods=["GET"])
    def api_dataset_preview(module_id: str):
        if module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 404
        try:
            return jsonify(preview_dataset(module_id, limit=15))
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:
            return jsonify({"error": f"Could not preview dataset: {exc}"}), 500

    @app.route("/api/datasets/<module_id>/download", methods=["GET"])
    def api_dataset_download(module_id: str):
        if module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 404
        path = get_dataset_path(module_id)
        if not path.exists():
            return jsonify({"error": "Dataset file not found."}), 404
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.route("/api/datasets/<module_id>/upload", methods=["POST"])
    def api_dataset_upload(module_id: str):
        if module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 404
        file_obj = request.files.get("file")
        try:
            info = save_uploaded_dataset(module_id, file_obj)
            # Automatically retrain model on uploaded dataset
            train_res = train_module(module_id)
            return jsonify({
                "status": "success",
                "message": f"Dataset updated and {MODULES[module_id]['name']} model retrained successfully.",
                "dataset": info,
                "training": train_res,
            })
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Upload/retrain failed: {exc}"}), 500

    @app.route("/api/models/<module_id>/train", methods=["POST"])
    def api_train_model(module_id: str):
        if module_id not in MODULES:
            return jsonify({"error": f"Unknown module '{module_id}'."}), 404
        try:
            res = train_module(module_id)
            return jsonify({"status": "success", "training": res})
        except Exception as exc:
            return jsonify({"error": f"Training failed: {exc}"}), 500

    @app.route("/api/models/train-all", methods=["POST"])
    def api_train_all_models():
        try:
            results = train_all_models()
            return jsonify({"status": "success", "results": results})
        except Exception as exc:
            return jsonify({"error": f"Batch training failed: {exc}"}), 500

    @app.route("/api/models/performance", methods=["GET"])
    def api_models_performance():
        return jsonify({"models": get_all_model_performance()})

    @app.errorhandler(404)
    def not_found(_):
        return render_template("about.html", active_page="about", error_404=True), 404

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

