# A Machine Learning Framework for Predicting Grid Integration Hotspots for Renewable Energy

A simulation and machine learning pipeline that predicts where a distribution feeder is likely to develop a voltage or thermal "hotspot" as solar PV is added to it, built around a 13-bus model of the Sunyani feeder in Ghana, with a Flask API and a map-based dashboard serving live predictions from the trained models.

## Background and Motivation

Adding rooftop or small-scale solar PV to a distribution feeder changes its voltage profile and loading in ways that are not obvious from inspection alone. A bus far from the substation with low load can paradoxically be at higher risk of a voltage violation than a heavily loaded bus close to the source, because of how far the current has to travel and how little headroom is left once PV pushes power back onto the line. Utilities need a way to flag which parts of a feeder are likely to run into trouble, voltage sags or swells, thermal overload, or reverse power flow, before approving new PV connections, rather than discovering it after the fact.

This project builds that capability from the ground up: a power-flow simulation of a representative feeder, a large synthetic dataset of operating scenarios covering different hours, seasons, loads, and PV penetration levels, a set of classifiers trained to predict hotspot risk directly from those conditions, and a web dashboard that puts the trained model behind a live, interactive prediction tool.

## System Overview

The project has three layers:

1. **Power-flow simulation.** A custom Newton-Raphson power-flow solver runs thousands of scenarios over a 13-bus feeder model parameterized to resemble the Sunyani distribution network in Ghana's Bono Region, recording voltage, line loading, and losses at every bus.
2. **Hotspot classification.** Random Forest and Gradient Boosting classifiers are trained on the simulated data to predict, from a given hour, season, load level, and PV configuration, which buses are at risk and why.
3. **Interactive dashboard.** A Flask API serves live predictions from the trained models to a map-based frontend, letting a user adjust conditions and see the predicted risk update in real time.

## The Feeder Model

The network is a 13-bus radial feeder with a dual voltage level structure: an upper 33 kV sub-transmission section (buses 1-8, descending from the substation) feeding into an 11 kV distribution section (buses 9-13) through a step-down transformer, on a 10 MVA base. Line parameters (resistance, reactance, length, and thermal rating) are set to resemble typical ECG (Electricity Company of Ghana) overhead ACSR conductor characteristics for each voltage level.

Each scenario varies four things: the hour of day, the season (dry or wet, which sets the solar irradiance and load multiplier), a load factor, and a PV configuration (how many buses have PV, how much capacity, and the resulting irradiance-driven output for that hour). The solver computes the resulting bus voltages, branch loadings, and losses for each of roughly 10,000 scenarios, giving 130,000 bus-level records in total (13 buses per scenario). Solar output follows a normalized irradiance profile for Sunyani (peak around 850 W/m^2 in the dry season, lower in the wet season), scaled by a cloud factor.

### Hotspot Criteria

A bus-scenario combination is labeled a hotspot if any of three conditions hold:

- **Voltage violation:** bus voltage outside 0.95-1.05 per unit
- **Thermal overload:** either line connected to the bus loaded above 80% of its rating
- **Reverse power flow:** power flowing backward toward the substation on an upstream line, below -0.10 MW, which signals PV output locally exceeding load

Across the generated dataset, 39.3% of all bus-scenario records are labeled a hotspot. Of the records flagged, thermal overload and undervoltage are the two leading causes (roughly 20,300 and 19,000 occurrences respectively), with reverse power flow from high PV output accounting for about 11,800, and plain overvoltage being rare (12 occurrences) under the parameter ranges simulated.

### Per-Bus Risk Profile

Hotspot rates vary sharply by location on the feeder. The highest-risk buses in the simulated dataset are a node several line-sections out on the 33 kV section (97.4% of its scenarios flagged) and a nearby junction (67.8%), both affected primarily by thermal loading on heavily used branches, while two buses that sit on lightly loaded spurs stay essentially hotspot-free (0.05% and 0.0%). The 11 kV distribution buses, further from the substation and subject to larger cumulative voltage drop, sit in a middle band of roughly 29-42% hotspot rate, driven mostly by undervoltage and reverse power flow from PV rather than thermal overload.

## Machine Learning Models

Three models are trained on the engineered feature set (29 features spanning electrical state, PV configuration, time encodings, and simple interaction terms such as load times voltage and PV output times irradiance):

| Model | Role | AUC |
|---|---|---|
| Random Forest | Primary hotspot classifier served by the API | 0.9998 |
| Gradient Boosting | Secondary classifier, also served by the API | 0.9997 |
| Logistic Regression | Linear baseline for comparison | 0.9273 |
| Reason classifier (Random Forest) | Predicts the cause of a flagged hotspot (undervoltage, overvoltage, thermal, reverse flow) | 98.9% accuracy |

On a held-out test split, the Random Forest reaches 99.3% overall accuracy, with 99.7% precision and 98.5% recall on the hotspot class specifically (so it rarely raises a false alarm, and catches the large majority of true hotspots). The Gradient Boosting model performs almost identically. The large gap to the Logistic Regression baseline reflects the genuinely nonlinear relationship between electrical quantities and hotspot risk, which a linear model cannot capture as well as a tree-based ensemble.

### Feature Importance

The single most informative feature is the maximum line loading at a bus's connecting branches (about 22% of total importance), followed by total feeder line loss (about 14%) and the voltage deviation from nominal, in both signed and absolute form (together about 20%). Together, electrical state features (loading, loss, voltage) dominate the model, which makes physical sense: these are the quantities the hotspot label is directly defined from. Load and PV-related features (active and reactive demand, load factor, the load-times-voltage interaction) contribute a further meaningful share, while cyclical time encodings and raw PV configuration flags (penetration percentage, power factor, cloud cover) each contribute comparatively little once the electrical state is already known.

## Interactive Dashboard

A Flask backend (`backend/app.py`, `backend/predictor.py`) loads the trained model bundle once at startup and exposes a small JSON API:

- `GET /api/health`: reports whether the model bundle loaded successfully
- `GET /api/config`: static network metadata (bus coordinates, line connections, feature order, stored training metrics) for the frontend to use instead of hardcoding it
- `POST /api/predict`: given an hour, season, day type, cloud factor, load factor, and a PV configuration (explicit bus list or a count of default candidate buses), runs the scenario through the chosen model (Random Forest or Gradient Boosting) and returns a per-bus hotspot prediction, risk probability, and predicted cause

The static frontend (`frontend/index.html`) is a single-page dashboard built around a Leaflet map of the feeder's real GPS coordinates around Sunyani, with bus markers color-coded by predicted risk. It includes a live prediction page (set conditions, call the API, see per-bus risk cards and an affected-area map update), alongside exploratory views (historical risk bars, feature importance, load growth and PV hosting-capacity scenarios, analytics, and alerts) built from the simulated dataset's statistics.

## Impact

A feeder-specific hotspot predictor like this gives a utility planner a fast, interactive way to screen a proposed PV interconnection against realistic operating conditions, across a full day and season, before committing to a detailed engineering study. Because the per-bus risk ranking is driven primarily by distance-related electrical effects (line loading and voltage drop) rather than any single input a planner would otherwise have to track by hand, it surfaces non-obvious risk, such as a lightly loaded but electrically distant bus being more fragile than a heavily loaded bus close to the substation, that a simple load-based review would miss. The reason classifier also helps target the right fix: a thermal-overload hotspot calls for conductor or transformer reinforcement, while a reverse-power-flow hotspot calls for voltage support or smarter inverter settings at the PV site itself.

## Limitations and Future Work

- All training data is generated by simulation rather than measured from the real feeder. The 13-bus model and its line parameters are representative rather than a validated as-built model of the actual Sunyani network, so predictions should be read as indicative of where risk concentrates, not as precise operational forecasts.
- Only solar PV is modeled as a renewable source; other distributed generation types (wind, small hydro, battery storage) are not represented.
- The feeder model does not include protective devices, voltage regulators, or capacitor banks, which a real utility would use to actively manage voltage and could change where hotspots actually appear.
- Extending the model to a larger, more detailed bus topology, incorporating measured load profiles in place of the synthetic multipliers, and validating predictions against SCADA data where available are natural next steps.

## Tech Stack

- **Simulation:** NumPy, SciPy (sparse linear algebra for the Newton-Raphson solver)
- **Machine learning:** scikit-learn (Random Forest, Gradient Boosting, Logistic Regression, StandardScaler)
- **Backend:** Flask, Flask-CORS
- **Frontend:** static HTML/JS dashboard with Leaflet for the map view

## Getting Started

```
cd backend
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000`. Flask serves the frontend directly and the dashboard calls the same server's `/api/predict` for live predictions, so no separate frontend server is needed.

If `sunyani_models.pkl` is ever missing or needs retraining from scratch, regenerate it from the dataset:

```
python retrain_models.py
```

run from the project root, since it reads `sunyani_grid_dataset.csv` and rewrites `sunyani_models.pkl` in place.

## Repository Contents

- `backend/app.py`, `backend/predictor.py`: the Flask API and model-serving logic
- `backend/requirements.txt`: backend dependencies
- `frontend/index.html`: the dashboard UI
- `sunyani_simulation.py`: the Newton-Raphson power-flow simulation engine used to generate the dataset
- `sunyani_grid_dataset.csv`: the generated 130,000-row dataset (10,000 scenarios across 13 buses)
- `sunyani_dataset_metadata.json`: dataset generation parameters and summary statistics
- `sunyani_models.pkl`: the trained model bundle (Random Forest, Gradient Boosting, reason classifier, scaler, and metrics) loaded by the API
- `sunyani_ml_training.py`: the original single-model training script, kept for reference
- `retrain_models.py`: regenerates `sunyani_models.pkl` from the dataset
- `feature_importances.csv`: Random Forest feature importance ranking
- `system/`: reference artifacts (an earlier single-model bundle, feature importance, and per-bus risk summary) from the original training script, not read by the live app
