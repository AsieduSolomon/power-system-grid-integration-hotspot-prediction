"""
Retrain Sunyani hotspot models and save them in the exact bundle format
that app.py expects from sunyani_models.pkl:

    {
        "rf":        RandomForestClassifier (hotspot 0/1),
        "gb":        GradientBoostingClassifier (hotspot 0/1),
        "rf_reason": RandomForestClassifier (hotspot_reason, multi-class),
        "le_reason": LabelEncoder for hotspot_reason,
        "metrics":   {...} performance dict used by the ML Insights tab,
        "features":  ordered list of the 29 feature names used at inference time,
    }

The previous sunyani_models.pkl / system/best_model.pkl / system/scaler.pkl
files on disk were NOT trained models — they were accidentally overwritten
with a bare numpy array of feature-name strings, which is why every call to
predict_all_buses() in app.py failed (mdl.predict_proba() doesn't exist on a
numpy array of strings) and returned [], which build_network_map() then
turns into an empty map.

This script regenerates real model objects from sunyani_grid_dataset.csv.
"""
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

print("=" * 65)
print("  SUNYANI HOTSPOT PREDICTOR — MODEL RETRAINING")
print("=" * 65)

df = pd.read_csv("sunyani_grid_dataset.csv")
print(f"\n  Dataset: {df.shape[0]:,} rows | Hotspot rate: {df['hotspot'].mean()*100:.1f}%")

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────
# This MUST stay in lockstep with the feature engineering block inside
# predict_all_buses() in app.py — same 29 names, same order.
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["pv_load_ratio"] = df["pv_injection_MW"] / (df["Pd_MW"] + 1e-6)
df["voltage_deviation_abs"] = df["voltage_deviation_pu"].abs()
df["is_11kV"] = (df["bus_kv"] == 11.0).astype(int)
df["is_dry_season"] = (df["season"] == "dry").astype(int)
df["is_weekday"] = (df["day_type"] == "weekday").astype(int)
df["pv_times_irr"] = df["pv_penetration_pct"] * df["pv_irradiance_norm"]
df["load_x_voltage"] = df["Pd_MW"] * df["V_mag_pu"]
df["high_pv_hour"] = ((df["hour"] >= 9) & (df["hour"] <= 16)).astype(int)
df["evening_peak"] = ((df["hour"] >= 17) & (df["hour"] <= 21)).astype(int)

FEATURES = [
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
assert len(FEATURES) == 29

X = df[FEATURES].fillna(0)
y = df["hotspot"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ─── RANDOM FOREST + GRADIENT BOOSTING (hotspot 0/1) ─────────────────────
print("\n  Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=15, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_prob)
rf_report = classification_report(y_test, rf_pred, output_dict=True)
print(f"    AUC={rf_auc:.4f}  F1={f1_score(y_test, rf_pred):.4f}")

print("  Training Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.08, max_depth=6,
    subsample=0.8, random_state=42,
)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_prob = gb.predict_proba(X_test)[:, 1]
gb_auc = roc_auc_score(y_test, gb_prob)
gb_report = classification_report(y_test, gb_pred, output_dict=True)
print(f"    AUC={gb_auc:.4f}  F1={f1_score(y_test, gb_pred):.4f}")

# Logistic regression kept only for the AUC comparison shown in the ML Insights tab
from sklearn.linear_model import LogisticRegression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr.fit(X_train_sc, y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_sc)[:, 1])
print(f"  Logistic Regression AUC={lr_auc:.4f}")

# ─── REASON CLASSIFIER (multi-class: none / thermal_overload / ...) ──────
print("\n  Training reason classifier...")
le_reason = LabelEncoder()
y_reason = le_reason.fit_transform(df["hotspot_reason"])
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X, y_reason, test_size=0.20, random_state=42, stratify=y_reason
)
rf_reason = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
rf_reason.fit(Xr_train, yr_train)
reason_acc = accuracy_score(yr_test, rf_reason.predict(Xr_test))
print(f"    Reason classifier accuracy={reason_acc:.4f}")
print(f"    Classes: {list(le_reason.classes_)}")

# ─── BUNDLE + SAVE (this is what app.py actually reads) ──────────────────
metrics = {
    "rf_auc": round(float(rf_auc), 4),
    "gb_auc": round(float(gb_auc), 4),
    "lr_auc": round(float(lr_auc), 4),
    "reason_acc": round(float(reason_acc), 4),
    "rf_report": rf_report,
    "gb_report": gb_report,
}

model_bundle = {
    "rf": rf,
    "gb": gb,
    "rf_reason": rf_reason,
    "le_reason": le_reason,
    "metrics": metrics,
    "features": FEATURES,
}

with open("sunyani_models.pkl", "wb") as f:
    pickle.dump(model_bundle, f)
print("\n  Saved sunyani_models.pkl (dict bundle: rf, gb, rf_reason, le_reason, metrics, features)")

# Keep system/*.pkl consistent too (not read by app.py, but referenced by README/training script)
import os
os.makedirs("system", exist_ok=True)
best_name, best_model = ("rf", rf) if rf_auc >= gb_auc else ("gb", gb)
joblib.dump(best_model, "system/best_model.pkl")
joblib.dump(scaler, "system/scaler.pkl")

feat_imp = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf.feature_importances_,
}).sort_values("importance", ascending=False)
feat_imp.to_csv("feature_importances.csv", index=False)
feat_imp.to_csv("system/feature_importance.csv", index=False)

print("  Saved system/best_model.pkl, system/scaler.pkl, feature_importances.csv")
print("\nDone.")
