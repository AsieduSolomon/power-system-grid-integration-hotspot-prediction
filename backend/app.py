"""
Sunyani Grid Intelligence — Flask backend.

Replaces the old Streamlit app. Serves:
  - the static frontend (frontend/index.html)
  - a JSON prediction API backed by the real trained models

Run:
    cd backend
    pip install -r requirements.txt
    python app.py
Then open http://localhost:5000
"""
from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from predictor import BUS_COORDS, LINES_CONN, HotspotPredictor, PredictorError

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)  # allow the frontend to be served/opened from anywhere during dev

# Load the model bundle once at startup. If this fails, the process still
# starts (so /api/health reports the problem clearly) but /api/predict will
# return a 503 until the model file is fixed and the server restarted.
predictor: HotspotPredictor | None = None
load_error: str | None = None
try:
    predictor = HotspotPredictor()
except PredictorError as e:
    load_error = str(e)
    app.logger.error("Failed to load model bundle: %s", load_error)


# ─── FRONTEND ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


# ─── API ───────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    ready = predictor is not None and predictor.is_ready
    return jsonify({
        "status": "ok" if ready else "model_not_loaded",
        "model_loaded": ready,
        "error": None if ready else load_error,
    }), (200 if ready else 503)


@app.route("/api/config")
def config():
    """Static network metadata the frontend can use instead of hardcoding it."""
    return jsonify({
        "buses": BUS_COORDS,
        "lines": LINES_CONN,
        "features": predictor.feature_names if predictor else [],
        "metrics": predictor.metrics if predictor else {},
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if predictor is None or not predictor.is_ready:
        return jsonify({"error": load_error or "Model not loaded"}), 503

    body = request.get_json(silent=True) or {}
    try:
        hour = float(body.get("hour", 12.0))
        season = str(body.get("season", "dry"))
        day_type = str(body.get("day_type", "weekday"))
        cloud_factor = float(body.get("cloud_factor", 0.85))
        pv_penetration_pct = float(body.get("pv_penetration_pct", 30))
        pv_power_factor = float(body.get("pv_power_factor", 0.95))
        pv_buses = body.get("pv_buses")  # optional explicit list, e.g. [9, 10, 11]
        n_pv_buses = body.get("n_pv_buses")  # optional count, used if pv_buses absent
        extra_loads = body.get("extra_loads") or {}
        load_factor = body.get("load_factor")  # optional override
        model = str(body.get("model", "rf")).lower()
        if model in ("random forest", "randomforest"):
            model = "rf"
        elif model in ("gradient boosting", "gradientboosting"):
            model = "gb"

        output = predictor.predict(
            hour=hour,
            season=season,
            day_type=day_type,
            cloud_factor=cloud_factor,
            pv_penetration_pct=pv_penetration_pct,
            pv_power_factor=pv_power_factor,
            pv_buses=pv_buses,
            n_pv_buses=n_pv_buses,
            extra_loads=extra_loads,
            load_factor=float(load_factor) if load_factor is not None else None,
            model=model,
        )
        return jsonify(output)
    except PredictorError as e:
        return jsonify({"error": str(e)}), 400
    except (TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
