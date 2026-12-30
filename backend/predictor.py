"""
Sunyani Grid Hotspot Predictor — model loading + inference.

This module is intentionally framework-agnostic (no Flask, no Streamlit) so it
can be imported by the API layer, a CLI, or a test suite. It owns:

  - loading sunyani_models.pkl (the {rf, gb, rf_reason, le_reason, metrics,
    features} bundle produced by retrain_models.py)
  - the network topology / base-load constants
  - turning a scenario (hour, season, load, PV settings, ...) into per-bus
    feature rows and running them through the trained models

Raises PredictorError on any problem so the API layer can turn it into a
clean JSON error response instead of a 500 with a stack trace.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "sunyani_models.pkl"

# ─── NETWORK TOPOLOGY (Sunyani IEEE 13-bus feeder) ────────────────────────
BUS_COORDS = {
    1:  {"name": "Sunyani Substation",   "lat": 7.3409, "lon": -2.3272, "kv": 33.0},
    2:  {"name": "Abesim Junction",      "lat": 7.3621, "lon": -2.3105, "kv": 33.0},
    3:  {"name": "Fiapre Feeder",        "lat": 7.3190, "lon": -2.3480, "kv": 33.0},
    4:  {"name": "Nkoranza Road",        "lat": 7.3850, "lon": -2.2940, "kv": 33.0},
    5:  {"name": "Odumase Node",         "lat": 7.3710, "lon": -2.2780, "kv": 33.0},
    6:  {"name": "Awuah Junction",       "lat": 7.3320, "lon": -2.3620, "kv": 33.0},
    7:  {"name": "Cocoa Research Branch", "lat": 7.3050, "lon": -2.3750, "kv": 33.0},
    8:  {"name": "Sunyani West Terminal", "lat": 7.3560, "lon": -2.3540, "kv": 33.0},
    9:  {"name": "Municipal Hospital",   "lat": 7.3480, "lon": -2.3350, "kv": 11.0},
    10: {"name": "Sunyani Market",       "lat": 7.3440, "lon": -2.3200, "kv": 11.0},
    11: {"name": "Residential Zone A",   "lat": 7.3380, "lon": -2.3410, "kv": 11.0},
    12: {"name": "Residential Zone B",   "lat": 7.3300, "lon": -2.3280, "kv": 11.0},
    13: {"name": "Agric Station",        "lat": 7.3250, "lon": -2.3150, "kv": 11.0},
}

LINES_CONN = [
    (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7),
    (4, 8), (5, 6), (8, 9), (9, 10), (9, 11), (10, 12), (11, 13),
]

BASE_LOADS = {
    1:  {"Pd": 0.00, "Qd": 0.00},
    2:  {"Pd": 1.20, "Qd": 0.55},
    3:  {"Pd": 0.95, "Qd": 0.45},
    4:  {"Pd": 0.80, "Qd": 0.38},
    5:  {"Pd": 1.10, "Qd": 0.50},
    6:  {"Pd": 0.70, "Qd": 0.32},
    7:  {"Pd": 0.60, "Qd": 0.28},
    8:  {"Pd": 0.85, "Qd": 0.40},
    9:  {"Pd": 0.45, "Qd": 0.20},
    10: {"Pd": 0.55, "Qd": 0.25},
    11: {"Pd": 0.38, "Qd": 0.18},
    12: {"Pd": 0.42, "Qd": 0.19},
    13: {"Pd": 0.30, "Qd": 0.14},
}

# Default order in which buses get PV injection when the caller only says
# "how many PV buses", not which ones (mirrors the 11kV-first choice the
# original dashboard defaulted to).
DEFAULT_PV_BUS_ORDER = [9, 10, 11, 12, 13, 2, 3, 4, 5, 6, 7, 8]

DEFAULT_FEATURES = [
    "bus_kv", "is_11kV", "is_dry_season", "is_weekday",
    "hour_sin", "hour_cos", "high_pv_hour", "evening_peak",
    "cloud_factor", "load_factor", "Pd_MW", "Qd_MVAr",
    "pv_irradiance_norm", "pv_penetration_pct", "has_pv_injection",
    "pv_injection_MW", "pv_power_factor", "n_pv_buses",
    "V_mag_pu", "V_ang_deg", "P_inj_MW", "Q_inj_MVAr",
    "max_line_loading_pct", "total_line_loss_MW",
    "voltage_deviation_pu", "voltage_deviation_abs",
    "pv_load_ratio", "pv_times_irr", "load_x_voltage",
]

WEEKDAY_LOAD_PROFILE = {
    0: 0.45, 1: 0.42, 2: 0.40, 3: 0.40, 4: 0.42, 5: 0.48, 6: 0.60, 7: 0.78,
    8: 0.85, 9: 0.82, 10: 0.80, 11: 0.78, 12: 0.75, 13: 0.73, 14: 0.72,
    15: 0.74, 16: 0.78, 17: 0.85, 18: 0.95, 19: 1.00, 20: 0.98, 21: 0.90,
    22: 0.72, 23: 0.55,
}
WEEKEND_LOAD_PROFILE = {
    0: 0.48, 1: 0.44, 2: 0.41, 3: 0.40, 4: 0.41, 5: 0.45, 6: 0.55, 7: 0.65,
    8: 0.75, 9: 0.82, 10: 0.85, 11: 0.83, 12: 0.80, 13: 0.78, 14: 0.76,
    15: 0.77, 16: 0.80, 17: 0.87, 18: 0.96, 19: 1.00, 20: 0.97, 21: 0.88,
    22: 0.70, 23: 0.56,
}


class PredictorError(Exception):
    """Raised for any predictable, user-facing failure (bad input, model not
    loaded, etc). The API layer turns this into a 4xx/5xx JSON response."""


def solar_irradiance(hour: float, season: str, cloud_factor: float) -> float:
    peak = 0.95 if season == "dry" else 0.76
    peak_hour = 12.0 if season == "dry" else 12.5
    width = 6.5 if season == "dry" else 5.8
    if hour < 5.75 or hour > 18.25:
        return 0.0
    irr = peak * np.exp(-0.5 * ((hour - peak_hour) / (width / 2.35)) ** 2)
    return float(np.clip(irr * cloud_factor, 0, 1))


def default_load_factor(hour: float, day_type: str) -> float:
    profile = WEEKDAY_LOAD_PROFILE if day_type == "weekday" else WEEKEND_LOAD_PROFILE
    return profile[int(hour) % 24]


class HotspotPredictor:
    """Loads the model bundle once and serves predictions."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.bundle: dict[str, Any] | None = None
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            raise PredictorError(
                f"Model file not found at {self.model_path}. "
                "Run retrain_models.py to generate sunyani_models.pkl."
            )
        with open(self.model_path, "rb") as f:
            loaded = pickle.load(f)

        if isinstance(loaded, dict):
            bundle = loaded
        elif isinstance(loaded, (list, tuple)) and len(loaded) >= 3:
            bundle = {
                "rf": loaded[0],
                "gb": loaded[1],
                "rf_reason": loaded[2],
                "le_reason": loaded[3] if len(loaded) > 3 else None,
                "metrics": loaded[4] if len(loaded) > 4 else {},
            }
        else:
            raise PredictorError(
                f"sunyani_models.pkl does not contain a model bundle (got {type(loaded)}). "
                "Re-run retrain_models.py."
            )

        for key in ("rf", "gb"):
            mdl = bundle.get(key)
            if mdl is None or not hasattr(mdl, "predict_proba"):
                raise PredictorError(
                    f"sunyani_models.pkl loaded, but bundle['{key}'] is not a trained "
                    f"classifier (got {type(mdl)}). Re-run retrain_models.py."
                )

        self.bundle = bundle

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    @property
    def feature_names(self) -> list[str]:
        if self.bundle and self.bundle.get("features"):
            return list(self.bundle["features"])
        return list(DEFAULT_FEATURES)

    @property
    def metrics(self) -> dict:
        return (self.bundle or {}).get("metrics", {})

    def _resolve_pv_buses(self, pv_buses: list[int] | None, n_pv_buses: int | None) -> list[int]:
        if pv_buses:
            invalid = [b for b in pv_buses if b not in BUS_COORDS]
            if invalid:
                raise PredictorError(f"Unknown bus id(s) in pv_buses: {invalid}")
            return list(pv_buses)
        if n_pv_buses:
            n = max(0, min(int(n_pv_buses), len(DEFAULT_PV_BUS_ORDER)))
            return DEFAULT_PV_BUS_ORDER[:n]
        return []

    def predict(
        self,
        hour: float,
        season: str,
        day_type: str,
        cloud_factor: float,
        pv_penetration_pct: float,
        pv_power_factor: float = 0.95,
        pv_buses: list[int] | None = None,
        n_pv_buses: int | None = None,
        extra_loads: dict[int, float] | None = None,
        load_factor: float | None = None,
        model: str = "rf",
    ) -> dict:
        if not self.is_ready:
            raise PredictorError("Model not loaded.")

        season = (season or "dry").lower()
        if season not in ("dry", "wet"):
            raise PredictorError("season must be 'dry' or 'wet'")
        day_type = (day_type or "weekday").lower()
        if day_type not in ("weekday", "weekend"):
            raise PredictorError("day_type must be 'weekday' or 'weekend'")
        if model not in ("rf", "gb"):
            raise PredictorError("model must be 'rf' or 'gb'")
        if not (0.0 <= hour <= 23.9999):
            raise PredictorError("hour must be between 0 and 24")
        if not (0.0 <= cloud_factor <= 1.0):
            raise PredictorError("cloud_factor must be between 0 and 1")

        extra_loads = {int(k): float(v) for k, v in (extra_loads or {}).items()}
        pv_buses_resolved = self._resolve_pv_buses(pv_buses, n_pv_buses)

        lf = load_factor if load_factor is not None else default_load_factor(hour, day_type)
        irr = solar_irradiance(hour, season, cloud_factor)

        is_dry_season = 1 if season == "dry" else 0
        is_weekday = 1 if day_type == "weekday" else 0
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        high_pv_hour = 1 if 9 <= hour <= 16 else 0
        evening_peak = 1 if 17 <= hour <= 21 else 0

        n_pv = len(pv_buses_resolved)
        total_base_load = sum(v["Pd"] for v in BASE_LOADS.values())
        total_pv_mw = (pv_penetration_pct / 100) * total_base_load * irr
        pv_per_bus = total_pv_mw / max(n_pv, 1)

        bus_ids = list(range(1, 14))
        feature_rows, display_rows = [], []
        for bus_id in bus_ids:
            bus_kv = BUS_COORDS[bus_id]["kv"]
            Pd = (BASE_LOADS[bus_id]["Pd"] + extra_loads.get(bus_id, 0.0)) * lf
            Qd = BASE_LOADS[bus_id]["Qd"] * lf
            has_pv = 1 if bus_id in pv_buses_resolved else 0
            inj_mw = pv_per_bus if has_pv else 0.0

            v_est = 1.0 - 0.005 * (bus_id - 1) + 0.02 * (inj_mw / (Pd + 0.001))
            v_est = float(np.clip(v_est, 0.88, 1.10))
            ang_est = -0.3 * (bus_id - 1) * 0.1
            loading_est = min(100, (Pd / (bus_kv * 0.1 + 0.5)) * 50 + 20)
            loss_est = Pd * 0.03
            v_dev = v_est - 1.0
            v_risk = abs(v_dev)
            pv_load_ratio = inj_mw / (Pd + 0.001)
            v_viol = 1 if (v_est > 1.05 or v_est < 0.95) else 0
            t_viol = 1 if loading_est > 80 else 0
            is_11kv = 1 if bus_kv == 11.0 else 0
            p_inj = inj_mw - Pd
            q_inj = -Qd
            pv_times_irr = pv_penetration_pct * irr
            load_x_voltage = Pd * v_est

            feature_rows.append({
                "bus_kv": bus_kv, "is_11kV": is_11kv,
                "is_dry_season": is_dry_season, "is_weekday": is_weekday,
                "hour_sin": hour_sin, "hour_cos": hour_cos,
                "high_pv_hour": high_pv_hour, "evening_peak": evening_peak,
                "cloud_factor": cloud_factor, "load_factor": lf,
                "Pd_MW": Pd, "Qd_MVAr": Qd,
                "pv_irradiance_norm": irr, "pv_penetration_pct": pv_penetration_pct,
                "has_pv_injection": has_pv, "pv_injection_MW": inj_mw,
                "pv_power_factor": pv_power_factor, "n_pv_buses": n_pv,
                "V_mag_pu": v_est, "V_ang_deg": ang_est,
                "P_inj_MW": p_inj, "Q_inj_MVAr": q_inj,
                "max_line_loading_pct": loading_est, "total_line_loss_MW": loss_est,
                "voltage_deviation_pu": v_dev, "voltage_deviation_abs": v_risk,
                "pv_load_ratio": pv_load_ratio, "pv_times_irr": pv_times_irr,
                "load_x_voltage": load_x_voltage,
            })
            display_rows.append({
                "Pd_MW": Pd, "V_mag_est": v_est, "line_loading": loading_est,
                "pv_inj": inj_mw, "t_viol": t_viol, "v_viol": v_viol,
            })

        X = pd.DataFrame(feature_rows)[self.feature_names]

        mdl = self.bundle["rf"] if model == "rf" else self.bundle["gb"]
        try:
            probs = mdl.predict_proba(X)[:, 1]
            preds = mdl.predict(X)
        except Exception as e:  # noqa: BLE001
            raise PredictorError(f"Model inference failed: {e}") from e

        reason_mdl = self.bundle.get("rf_reason")
        le = self.bundle.get("le_reason")
        if reason_mdl is not None and le is not None and hasattr(reason_mdl, "predict"):
            reasons = le.inverse_transform(reason_mdl.predict(X))
        else:
            reasons = []
            for i, pred in enumerate(preds):
                if pred != 1:
                    reasons.append("none")
                elif display_rows[i]["t_viol"] == 1:
                    reasons.append("thermal_overload")
                elif display_rows[i]["v_viol"] == 1:
                    reasons.append("overvoltage" if display_rows[i]["V_mag_est"] > 1.05 else "undervoltage")
                else:
                    reasons.append("reverse_power_flow")

        results = []
        for i, bus_id in enumerate(bus_ids):
            results.append({
                "bus_id": bus_id,
                "bus_name": BUS_COORDS[bus_id]["name"],
                "lat": BUS_COORDS[bus_id]["lat"],
                "lon": BUS_COORDS[bus_id]["lon"],
                "kv": BUS_COORDS[bus_id]["kv"],
                "hotspot": int(preds[i]),
                "risk_prob": float(probs[i]),
                "reason": str(reasons[i]),
                "Pd_MW": round(float(display_rows[i]["Pd_MW"]), 4),
                "V_mag_est": round(float(display_rows[i]["V_mag_est"]), 4),
                "line_loading": round(float(display_rows[i]["line_loading"]), 2),
                "pv_inj": round(float(display_rows[i]["pv_inj"]), 4),
            })

        return {
            "results": results,
            "summary": {
                "n_hotspots": int(sum(r["hotspot"] for r in results)),
                "avg_risk": float(np.mean([r["risk_prob"] for r in results])),
                "max_risk": float(max(r["risk_prob"] for r in results)),
                "irradiance": irr,
                "load_factor": lf,
                "pv_buses_used": pv_buses_resolved,
                "model": model,
            },
        }
