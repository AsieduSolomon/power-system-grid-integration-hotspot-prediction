"""ML Training Pipeline for Sunyani Hotspot Predictor"""
import numpy as np
import pandas as pd
import json, joblib, warnings, os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score, classification_report)
warnings.filterwarnings("ignore")

print("="*65)
print("  SUNYANI HOTSPOT PREDICTOR — ML TRAINING PIPELINE")
print("="*65)

df = pd.read_csv("sunyani_grid_dataset.csv")
print(f"\n  Dataset: {df.shape[0]:,} rows × {df.shape[1]} cols | Hotspot rate: {df['hotspot'].mean()*100:.1f}%")

# Feature engineering
df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
df["pv_load_ratio"] = df["pv_injection_MW"] / (df["Pd_MW"] + 1e-6)
df["voltage_deviation_abs"] = df["voltage_deviation_pu"].abs()
df["is_11kV"] = (df["bus_kv"]==11.0).astype(int)
df["is_dry_season"] = (df["season"]=="dry").astype(int)
df["is_weekday"] = (df["day_type"]=="weekday").astype(int)
df["pv_times_irr"] = df["pv_penetration_pct"] * df["pv_irradiance_norm"]
df["load_x_voltage"] = df["Pd_MW"] * df["V_mag_pu"]
df["high_pv_hour"] = ((df["hour"]>=9)&(df["hour"]<=16)).astype(int)
df["evening_peak"] = ((df["hour"]>=17)&(df["hour"]<=21)).astype(int)

FEATURES = [
    "bus_kv","is_11kV","is_dry_season","is_weekday",
    "hour_sin","hour_cos","high_pv_hour","evening_peak",
    "cloud_factor","load_factor","Pd_MW","Qd_MVAr",
    "pv_irradiance_norm","pv_penetration_pct","has_pv_injection",
    "pv_injection_MW","pv_power_factor","n_pv_buses",
    "V_mag_pu","V_ang_deg","P_inj_MW","Q_inj_MVAr",
    "max_line_loading_pct","total_line_loss_MW",
    "voltage_deviation_pu","voltage_deviation_abs",
    "pv_load_ratio","pv_times_irr","load_x_voltage",
]

X = df[FEATURES].fillna(0)
y = df["hotspot"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=6, subsample=0.8, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42),
}

results = {}
print("\n  Training models...")
for name, model in models.items():
    print(f"    → {name}...", end="", flush=True)
    Xtr = X_train_sc if name == "Logistic Regression" else X_train
    Xte = X_test_sc  if name == "Logistic Regression" else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:,1]
    acc=accuracy_score(y_test,y_pred); f1=f1_score(y_test,y_pred)
    auc=roc_auc_score(y_test,y_prob); prec=precision_score(y_test,y_pred)
    rec=recall_score(y_test,y_pred)
    results[name] = {"model":model,"accuracy":acc,"f1":f1,"auc":auc,"precision":prec,"recall":rec,"y_pred":y_pred,"y_prob":y_prob}
    print(f" Acc={acc:.3f} F1={f1:.3f} AUC={auc:.3f}")

best_name = max(results, key=lambda k: results[k]["auc"])
best = results[best_name]
print(f"\n  Best model: {best_name} (AUC={best['auc']:.4f})")
print(classification_report(y_test, best["y_pred"], target_names=["Normal","Hotspot"]))

best_model = best["model"]
importances = best_model.feature_importances_ if hasattr(best_model,"feature_importances_") else np.abs(best_model.coef_[0])
feat_imp = pd.DataFrame({"feature":FEATURES,"importance":importances}).sort_values("importance",ascending=False)

# Bus risk profile
Xall = X_train_sc if best_name=="Logistic Regression" else X
df["hotspot_prob"] = best_model.predict_proba(Xall)[:,1] if best_name=="Logistic Regression" else best_model.predict_proba(X)[:,1]

bus_risk = df.groupby("bus_id").agg(
    bus_name=("bus_name","first"), bus_kv=("bus_kv","first"),
    hotspot_rate=("hotspot","mean"), mean_risk_prob=("hotspot_prob","mean"),
    max_risk_prob=("hotspot_prob","max"),
    mean_voltage=("V_mag_pu","mean"), min_voltage=("V_mag_pu","min"), max_voltage=("V_mag_pu","max"),
    mean_loading=("max_line_loading_pct","mean"), max_loading=("max_line_loading_pct","max"),
    voltage_violation_rate=("voltage_violation","mean"), thermal_violation_rate=("thermal_violation","mean"),
    mean_Pd=("Pd_MW","mean"), mean_pv_injection=("pv_injection_MW","mean"),
).reset_index()

os.makedirs("system", exist_ok=True)
joblib.dump(best_model, "system/best_model.pkl")
joblib.dump(scaler, "system/scaler.pkl")
feat_imp.to_csv("system/feature_importance.csv", index=False)
bus_risk.to_csv("system/bus_risk_profile.csv", index=False)

all_metrics = {n: {"accuracy":round(r["accuracy"],4),"f1":round(r["f1"],4),"auc":round(r["auc"],4),"precision":round(r["precision"],4),"recall":round(r["recall"],4)} for n,r in results.items()}

app_data = {
    "best_model_name": best_name,
    "all_metrics": all_metrics,
    "features": FEATURES,
    "feature_importance": feat_imp.head(15).to_dict(orient="records"),
    "bus_risk": bus_risk.to_dict(orient="records"),
    "dataset_stats": {
        "total_scenarios": int(df["scenario_id"].nunique()),
        "total_records": len(df),
        "hotspot_rate": round(df["hotspot"].mean()*100,2),
        "voltage_violation_rate": round(df["voltage_violation"].mean()*100,2),
        "thermal_violation_rate": round(df["thermal_violation"].mean()*100,2),
    }
}
with open("/system/app_data.json","w") as f:
    json.dump(app_data, f, indent=2)

print("  All artifacts saved.\n")
