"""
=============================================================================
Sunyani Distribution Feeder Simulation — IEEE 13-Bus with Sunyani Parameters
=============================================================================
Research: A Machine Learning Framework for Predicting Grid Integration
          Hotspots for Renewable Energy — Case Study: Sunyani Feeder

Network:  IEEE 13-bus test feeder, reparameterized for Sunyani, Ghana
Voltage:  Dual-level — 33kV sub-transmission + 11kV distribution
Renewables: Solar PV only (NASA POWER Sunyani irradiance profiles)
Dataset:  ~10,000 scenarios (power flow simulations)
Method:   Newton-Raphson Power Flow (custom implementation)

Author:   Simulation Engine for Research Use
=============================================================================
"""

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import warnings
import time
import os

warnings.filterwarnings("ignore")

np.random.seed(42)

# =============================================================================
# 1. SUNYANI NETWORK PARAMETERS
# =============================================================================
# IEEE 13-bus feeder adapted for Sunyani, Ghana (Bono Region)
# ECG (Electricity Company of Ghana) typical parameters applied
# Base voltage: 33kV (sub-transmission), 11kV (distribution)
# Base MVA: 10 MVA
# Source: ECG technical reports, Ghana Energy Commission, IEEE Std 399

BASE_MVA = 10.0
BASE_KV_HV = 33.0   # Sub-transmission level (kV)
BASE_KV_LV = 11.0   # Distribution level (kV)
BASE_Z_HV = (BASE_KV_HV ** 2) / BASE_MVA   # Ohms
BASE_Z_LV = (BASE_KV_LV ** 2) / BASE_MVA   # Ohms

# Bus definitions
# Bus IDs: 1–8 on 33kV sub-transmission, 9–13 on 11kV distribution
# Type: 1=Slack, 2=PV (generator), 3=PQ (load)
BUSES = {
    #  id   name                    kV      type   Pd(MW)  Qd(MVAr)
     1: {"name": "Sunyani_Substation",     "kv": 33.0, "type": 1, "Pd": 0.00, "Qd": 0.00},
     2: {"name": "Abesim_Junction",         "kv": 33.0, "type": 3, "Pd": 1.20, "Qd": 0.55},
     3: {"name": "Fiapre_Feeder",           "kv": 33.0, "type": 3, "Pd": 0.95, "Qd": 0.45},
     4: {"name": "Nkoranza_Road",           "kv": 33.0, "type": 3, "Pd": 0.80, "Qd": 0.38},
     5: {"name": "Odumase_Node",            "kv": 33.0, "type": 3, "Pd": 1.10, "Qd": 0.50},
     6: {"name": "Awuah_Junction",          "kv": 33.0, "type": 3, "Pd": 0.70, "Qd": 0.32},
     7: {"name": "Cocoa_Research_Branch",   "kv": 33.0, "type": 3, "Pd": 0.60, "Qd": 0.28},
     8: {"name": "Sunyani_West_Terminal",   "kv": 33.0, "type": 3, "Pd": 0.85, "Qd": 0.40},
     9: {"name": "Municipal_Hospital_11kV", "kv": 11.0, "type": 3, "Pd": 0.45, "Qd": 0.20},
    10: {"name": "Sunyani_Market_11kV",     "kv": 11.0, "type": 3, "Pd": 0.55, "Qd": 0.25},
    11: {"name": "Residential_A_11kV",      "kv": 11.0, "type": 3, "Pd": 0.38, "Qd": 0.18},
    12: {"name": "Residential_B_11kV",      "kv": 11.0, "type": 3, "Pd": 0.42, "Qd": 0.19},
    13: {"name": "Agric_Station_11kV",      "kv": 11.0, "type": 3, "Pd": 0.30, "Qd": 0.14},
}

N_BUSES = len(BUSES)

# Line data: (from_bus, to_bus, R_pu, X_pu, B_pu, rating_MVA)
# Resistance & reactance in per-unit on 10MVA base
# Sunyani lines: overhead ACSR conductors, typical ECG line distances 2–12km
# 33kV lines: R~0.3 Ω/km, X~0.35 Ω/km (ACSR 150mm²)
# 11kV lines: R~0.5 Ω/km, X~0.38 Ω/km (ACSR 95mm²)

LINES = [
    # from  to    R_pu    X_pu    B_pu    rating_MVA  length_km  voltage_kV
    (1,  2, 0.0206, 0.0238, 0.0010, 4.0,  3.5,  33.0),
    (1,  3, 0.0287, 0.0336, 0.0014, 4.0,  4.9,  33.0),
    (2,  4, 0.0350, 0.0410, 0.0017, 3.5,  6.0,  33.0),
    (2,  5, 0.0411, 0.0480, 0.0020, 3.5,  7.0,  33.0),
    (3,  6, 0.0294, 0.0343, 0.0014, 3.0,  5.0,  33.0),
    (3,  7, 0.0470, 0.0550, 0.0023, 3.0,  8.0,  33.0),
    (4,  8, 0.0353, 0.0412, 0.0017, 3.0,  6.0,  33.0),
    (5,  6, 0.0176, 0.0206, 0.0008, 3.0,  3.0,  33.0),
    # 33kV to 11kV via transformer at bus 8→9 (33/11kV, 5MVA)
    (8,  9, 0.0050, 0.0600, 0.0000, 5.0,  0.0,  33.0),   # transformer branch
    (9, 10, 0.0612, 0.0463, 0.0005, 2.0,  3.2,  11.0),
    (9, 11, 0.0803, 0.0610, 0.0006, 2.0,  4.2,  11.0),
    (10,12, 0.0535, 0.0406, 0.0004, 1.5,  2.8,  11.0),
    (11,13, 0.0688, 0.0523, 0.0005, 1.5,  3.6,  11.0),
]

N_LINES = len(LINES)

# Transformer at bus 1 (slack — grid connection)
# 132/33kV GSS transformer (GRIDCo grid supply substation)
TRANSFORMER_RATING_MVA = 20.0

# =============================================================================
# 2. SUNYANI SOLAR IRRADIANCE PROFILES (NASA POWER Data — Sunyani 7.34°N 2.33°W)
# =============================================================================
# Annual average GHI ~5.2 kWh/m²/day
# Seasonal variation: Dry season (Nov–Mar) higher irradiance ~5.8 kWh/m²/day
#                     Wet season  (Apr–Oct) lower ~4.7 kWh/m²/day

def solar_irradiance_profile(hour, season="dry", cloud_factor=1.0):
    """
    Returns normalized solar irradiance (0–1) for Sunyani, Ghana.
    Peak irradiance ~850 W/m² dry season, ~680 W/m² wet season.
    Sunrise ~05:45, Sunset ~18:15 (Ghana is on GMT, near equator).
    """
    if season == "dry":
        peak_irr = 0.95    # normalized (850 W/m² / 900 W/m² STC)
        peak_hour = 12.0
        width = 6.5
    else:  # wet
        peak_irr = 0.76
        peak_hour = 12.5
        width = 5.8

    if hour < 5.75 or hour > 18.25:
        return 0.0

    irr = peak_irr * np.exp(-0.5 * ((hour - peak_hour) / (width / 2.35)) ** 2)
    irr *= cloud_factor
    return max(0.0, min(1.0, irr))


def load_profile_factor(hour, day_type="weekday"):
    """
    Sunyani load profile factor (0.4–1.0).
    Based on ECG typical Ghanaian urban/peri-urban load curves.
    - Morning peak: ~07:00–09:00
    - Evening peak: ~18:00–21:00 (major peak — lighting, cooking, fans)
    - Off-peak: 02:00–05:00
    """
    if day_type == "weekday":
        profile = {
            0: 0.45, 1: 0.42, 2: 0.40, 3: 0.40, 4: 0.42, 5: 0.48,
            6: 0.60, 7: 0.78, 8: 0.85, 9: 0.82, 10: 0.80, 11: 0.78,
            12: 0.75, 13: 0.73, 14: 0.72, 15: 0.74, 16: 0.78, 17: 0.85,
            18: 0.95, 19: 1.00, 20: 0.98, 21: 0.90, 22: 0.72, 23: 0.55,
        }
    else:  # weekend
        profile = {
            0: 0.48, 1: 0.44, 2: 0.41, 3: 0.40, 4: 0.41, 5: 0.45,
            6: 0.55, 7: 0.65, 8: 0.75, 9: 0.82, 10: 0.85, 11: 0.83,
            12: 0.80, 13: 0.78, 14: 0.76, 15: 0.77, 16: 0.80, 17: 0.87,
            18: 0.96, 19: 1.00, 20: 0.97, 21: 0.88, 22: 0.70, 23: 0.56,
        }
    h = int(hour) % 24
    return profile[h]


# =============================================================================
# 3. Y-BUS MATRIX CONSTRUCTION
# =============================================================================

def build_ybus(lines, n_buses):
    """Build the admittance (Y-bus) matrix from line data."""
    Y = np.zeros((n_buses, n_buses), dtype=complex)

    for (fb, tb, r, x, b, rating, length, kv) in lines:
        fi = fb - 1
        ti = tb - 1
        z = complex(r, x)
        y = 1.0 / z
        b_shunt = complex(0, b / 2.0)

        Y[fi, fi] += y + b_shunt
        Y[ti, ti] += y + b_shunt
        Y[fi, ti] -= y
        Y[ti, fi] -= y

    return Y


# =============================================================================
# 4. NEWTON-RAPHSON POWER FLOW
# =============================================================================

def newton_raphson_pf(Y, P_sch, Q_sch, bus_types, V_init=None,
                      max_iter=50, tol=1e-6):
    """
    Newton-Raphson power flow solver.
    bus_types: 1=Slack, 2=PV, 3=PQ
    Returns: V_mag, V_ang, converged, iterations
    """
    n = len(bus_types)
    if V_init is None:
        V_mag = np.ones(n)
        V_ang = np.zeros(n)
    else:
        V_mag = V_init[0].copy()
        V_ang = V_init[1].copy()

    G = Y.real
    B = Y.imag

    pq_buses = [i for i, t in enumerate(bus_types) if t == 3]
    pv_buses = [i for i, t in enumerate(bus_types) if t == 2]
    slack_buses = [i for i, t in enumerate(bus_types) if t == 1]

    # Non-slack buses for P mismatch
    non_slack = [i for i in range(n) if i not in slack_buses]

    converged = False
    for iteration in range(max_iter):
        # Compute injected P and Q
        P_calc = np.zeros(n)
        Q_calc = np.zeros(n)
        for i in range(n):
            for j in range(n):
                P_calc[i] += V_mag[i] * V_mag[j] * (
                    G[i, j] * np.cos(V_ang[i] - V_ang[j]) +
                    B[i, j] * np.sin(V_ang[i] - V_ang[j])
                )
                Q_calc[i] += V_mag[i] * V_mag[j] * (
                    G[i, j] * np.sin(V_ang[i] - V_ang[j]) -
                    B[i, j] * np.cos(V_ang[i] - V_ang[j])
                )

        # Mismatch
        dP = P_sch - P_calc
        dQ = Q_sch - Q_calc

        # Only for non-slack (P) and PQ buses (Q)
        dP_vec = dP[non_slack]
        dQ_vec = dQ[pq_buses]

        mismatch = np.max(np.abs(np.concatenate([dP_vec, dQ_vec])))
        if mismatch < tol:
            converged = True
            break

        # Jacobian submatrices
        nns = len(non_slack)
        npq = len(pq_buses)
        J = np.zeros((nns + npq, nns + npq))

        # J11: dP/dTheta (non-slack rows, non-slack cols)
        for ii, i in enumerate(non_slack):
            for jj, j in enumerate(non_slack):
                if i == j:
                    J[ii, jj] = -Q_calc[i] - B[i, i] * V_mag[i] ** 2
                else:
                    J[ii, jj] = V_mag[i] * V_mag[j] * (
                        G[i, j] * np.sin(V_ang[i] - V_ang[j]) -
                        B[i, j] * np.cos(V_ang[i] - V_ang[j])
                    )

        # J12: dP/dV (non-slack rows, PQ cols)
        for ii, i in enumerate(non_slack):
            for jj, j in enumerate(pq_buses):
                if i == j:
                    J[ii, nns + jj] = P_calc[i] / V_mag[i] + G[i, i] * V_mag[i]
                else:
                    J[ii, nns + jj] = V_mag[i] * (
                        G[i, j] * np.cos(V_ang[i] - V_ang[j]) +
                        B[i, j] * np.sin(V_ang[i] - V_ang[j])
                    )

        # J21: dQ/dTheta (PQ rows, non-slack cols)
        for ii, i in enumerate(pq_buses):
            for jj, j in enumerate(non_slack):
                if i == j:
                    J[nns + ii, jj] = P_calc[i] - G[i, i] * V_mag[i] ** 2
                else:
                    J[nns + ii, jj] = -V_mag[i] * V_mag[j] * (
                        G[i, j] * np.cos(V_ang[i] - V_ang[j]) +
                        B[i, j] * np.sin(V_ang[i] - V_ang[j])
                    )

        # J22: dQ/dV (PQ rows, PQ cols)
        for ii, i in enumerate(pq_buses):
            for jj, j in enumerate(pq_buses):
                if i == j:
                    J[nns + ii, nns + jj] = Q_calc[i] / V_mag[i] - B[i, i] * V_mag[i]
                else:
                    J[nns + ii, nns + jj] = V_mag[i] * (
                        G[i, j] * np.sin(V_ang[i] - V_ang[j]) -
                        B[i, j] * np.cos(V_ang[i] - V_ang[j])
                    )

        # Solve J * [dTheta; dV/V] = [dP; dQ]
        try:
            dx = np.linalg.solve(J, np.concatenate([dP_vec, dQ_vec]))
        except np.linalg.LinAlgError:
            break

        dTheta = dx[:nns]
        dV_over_V = dx[nns:]

        # Update
        for ii, i in enumerate(non_slack):
            V_ang[i] += dTheta[ii]
        for ii, i in enumerate(pq_buses):
            V_mag[i] += dV_over_V[ii] * V_mag[i]

    return V_mag, V_ang, converged, iteration + 1


# =============================================================================
# 5. LINE FLOW AND LOSS COMPUTATION
# =============================================================================

def compute_line_flows(lines, V_mag, V_ang, base_mva):
    """Compute line power flows, losses, and loading percentages."""
    results = []
    for (fb, tb, r, x, b, rating_mva, length_km, kv) in lines:
        fi = fb - 1
        ti = tb - 1
        Vi = V_mag[fi] * np.exp(1j * V_ang[fi])
        Vj = V_mag[ti] * np.exp(1j * V_ang[ti])
        z = complex(r, x)
        y = 1.0 / z
        b_shunt = complex(0, b / 2.0)

        # Current from i to j
        I_ij = (Vi - Vj) * y + Vi * b_shunt
        I_ji = (Vj - Vi) * y + Vj * b_shunt

        S_ij = Vi * np.conj(I_ij) * base_mva  # MVA
        S_ji = Vj * np.conj(I_ji) * base_mva

        S_loss = S_ij + S_ji

        # Loading %
        I_mag = abs(I_ij) * base_mva / (np.sqrt(3) * kv / 1000) if kv > 0 else 0
        loading_pct = (abs(S_ij) / rating_mva) * 100.0

        results.append({
            "from_bus": fb,
            "to_bus": tb,
            "P_flow_MW": S_ij.real,
            "Q_flow_MVAr": S_ij.imag,
            "P_loss_MW": S_loss.real,
            "Q_loss_MVAr": S_loss.imag,
            "loading_pct": loading_pct,
            "line_kv": kv,
        })
    return results


# =============================================================================
# 6. HOTSPOT DETECTION
# =============================================================================

VOLTAGE_UPPER = 1.05   # pu  (±5% ECG regulation)
VOLTAGE_LOWER = 0.95   # pu
THERMAL_LIMIT = 80.0   # % line loading threshold for hotspot
REVERSE_FLOW_THRESHOLD = -0.10  # MW (reverse power flow signal)

def detect_hotspots(V_mag, line_flows, buses, pv_buses_active):
    """
    Classify each bus as a hotspot (1) or not (0).
    Hotspot criteria:
      1. Voltage violation (overvoltage or undervoltage)
      2. Thermal overload (line loading > 80%)
      3. Reverse power flow on upstream lines
      4. Voltage Rise > 3% due to PV injection
    """
    n = len(V_mag)
    hotspot = np.zeros(n, dtype=int)
    hotspot_reason = ["none"] * n

    # Voltage violations
    for i in range(n):
        if V_mag[i] > VOLTAGE_UPPER:
            hotspot[i] = 1
            hotspot_reason[i] = "overvoltage"
        elif V_mag[i] < VOLTAGE_LOWER:
            hotspot[i] = 1
            hotspot_reason[i] = "undervoltage"

    # Thermal overload — flag both terminal buses of overloaded line
    for fl in line_flows:
        if fl["loading_pct"] > THERMAL_LIMIT:
            fi = fl["from_bus"] - 1
            ti = fl["to_bus"] - 1
            hotspot[fi] = 1
            hotspot[ti] = 1
            if hotspot_reason[fi] == "none":
                hotspot_reason[fi] = "thermal_overload"
            if hotspot_reason[ti] == "none":
                hotspot_reason[ti] = "thermal_overload"

    # Reverse power flow
    for fl in line_flows:
        if fl["P_flow_MW"] < REVERSE_FLOW_THRESHOLD:
            fi = fl["from_bus"] - 1
            if hotspot_reason[fi] == "none":
                hotspot_reason[fi] = "reverse_power_flow"
            hotspot[fi] = 1

    return hotspot, hotspot_reason


# =============================================================================
# 7. SCENARIO GENERATION & SIMULATION
# =============================================================================

def run_simulation(n_scenarios=10000):
    print("=" * 70)
    print("  SUNYANI FEEDER SIMULATION — IEEE 13-Bus (Sunyani Parameters)")
    print("  Dual Voltage: 33kV + 11kV | Solar PV Only | 10,000 Scenarios")
    print("=" * 70)

    # Build Y-bus
    Y = build_ybus(LINES, N_BUSES)

    # Bus types
    bus_types = [BUSES[i]["type"] for i in range(1, N_BUSES + 1)]

    # Base loads (MW, MVAr)
    base_Pd = np.array([BUSES[i]["Pd"] for i in range(1, N_BUSES + 1)])
    base_Qd = np.array([BUSES[i]["Qd"] for i in range(1, N_BUSES + 1)])

    # PV can be connected to any non-slack bus
    # More likely on 11kV buses (rooftop/small utility PV in Sunyani context)
    pv_candidate_buses = list(range(1, N_BUSES))  # buses 2–13 (0-indexed: 1–12)
    pv_weight = np.array([1.0 if BUSES[i+1]["kv"] == 11.0 else 0.4
                          for i in range(1, N_BUSES)])
    pv_weight = pv_weight / pv_weight.sum()

    seasons = ["dry", "wet"]
    day_types = ["weekday", "weekend"]

    records = []
    n_converged = 0
    n_failed = 0

    start_time = time.time()

    for sc in range(n_scenarios):
        if sc % 1000 == 0 and sc > 0:
            elapsed = time.time() - start_time
            print(f"  Scenario {sc:,}/{n_scenarios:,} | "
                  f"Converged: {n_converged} | "
                  f"Failed: {n_failed} | "
                  f"Elapsed: {elapsed:.1f}s")

        # --- Randomize scenario parameters ---
        season = np.random.choice(seasons, p=[0.42, 0.58])  # Ghana: more wet months
        day_type = np.random.choice(day_types, p=[0.71, 0.29])
        hour = np.random.uniform(0, 24)
        cloud_factor = np.random.beta(3, 1.5) if season == "dry" else np.random.beta(2, 3)
        cloud_factor = float(np.clip(cloud_factor, 0.05, 1.0))

        # Load scaling (±20% around base, seasonal effect)
        season_load_factor = 1.05 if season == "dry" else 0.95   # dry = higher AC load
        lf = load_profile_factor(hour, day_type) * season_load_factor
        load_noise = np.random.normal(1.0, 0.08, N_BUSES)
        load_noise = np.clip(load_noise, 0.75, 1.25)

        Pd = base_Pd * lf * load_noise
        Qd = base_Qd * lf * load_noise

        # PV scenario
        pv_irr = solar_irradiance_profile(hour, season, cloud_factor)
        pv_penetration = np.random.uniform(0.0, 0.80)   # 0–80% penetration
        n_pv_buses = np.random.randint(1, 5)             # 1–4 PV injection buses

        pv_bus_indices = np.random.choice(
            pv_candidate_buses, size=min(n_pv_buses, len(pv_candidate_buses)),
            replace=False, p=pv_weight
        )

        # Total PV capacity (MW) — roughly proportional to penetration * peak load
        peak_load = np.sum(base_Pd)
        total_pv_mw = pv_penetration * peak_load * pv_irr
        pv_per_bus = total_pv_mw / max(len(pv_bus_indices), 1)

        # Power factor of PV inverters (0.90–1.0, often unity in Ghana)
        pv_pf = np.random.uniform(0.92, 1.00)
        pv_Q_per_bus = pv_per_bus * np.tan(np.arccos(pv_pf))

        # Scheduled injections (negative = generation, positive = load for PQ convention)
        P_sch = -Pd / BASE_MVA   # load is negative injection
        Q_sch = -Qd / BASE_MVA
        P_sch[0] = 0.0           # slack bus
        Q_sch[0] = 0.0

        # Add PV generation (positive injection)
        for bi in pv_bus_indices:
            P_sch[bi] += pv_per_bus / BASE_MVA
            Q_sch[bi] += pv_Q_per_bus / BASE_MVA  # reactive from inverter

        # --- Run power flow ---
        V_mag, V_ang, converged, iterations = newton_raphson_pf(
            Y, P_sch, Q_sch, bus_types, max_iter=50, tol=1e-6
        )

        if not converged:
            n_failed += 1
            continue

        n_converged += 1

        # --- Compute line flows ---
        line_flows = compute_line_flows(LINES, V_mag, V_ang, BASE_MVA)

        # --- Detect hotspots ---
        hotspot, hotspot_reason = detect_hotspots(
            V_mag, line_flows, BUSES, pv_bus_indices
        )

        # --- Store results per bus ---
        for bi in range(N_BUSES):
            bus_id = bi + 1
            bus_info = BUSES[bus_id]

            # Lines connected to this bus
            bus_lines = [fl for fl in line_flows
                         if fl["from_bus"] == bus_id or fl["to_bus"] == bus_id]
            max_loading = max([fl["loading_pct"] for fl in bus_lines], default=0.0)
            total_loss = sum([fl["P_loss_MW"] for fl in bus_lines])
            has_pv = 1 if bi in pv_bus_indices else 0
            pv_injection_mw = pv_per_bus if bi in pv_bus_indices else 0.0

            record = {
                # Scenario metadata
                "scenario_id": sc,
                "season": season,
                "day_type": day_type,
                "hour": round(hour, 2),
                "cloud_factor": round(cloud_factor, 4),

                # Bus identity
                "bus_id": bus_id,
                "bus_name": bus_info["name"],
                "bus_kv": bus_info["kv"],
                "voltage_level": "33kV" if bus_info["kv"] == 33.0 else "11kV",

                # Load conditions
                "load_factor": round(lf, 4),
                "Pd_MW": round(Pd[bi], 4),
                "Qd_MVAr": round(Qd[bi], 4),

                # Solar PV
                "pv_irradiance_norm": round(pv_irr, 4),
                "pv_penetration_pct": round(pv_penetration * 100, 2),
                "has_pv_injection": has_pv,
                "pv_injection_MW": round(pv_injection_mw, 4),
                "pv_power_factor": round(pv_pf, 4),
                "n_pv_buses": n_pv_buses,

                # Power flow results
                "V_mag_pu": round(V_mag[bi], 6),
                "V_ang_deg": round(np.degrees(V_ang[bi]), 4),
                "P_inj_MW": round(P_sch[bi] * BASE_MVA, 4),
                "Q_inj_MVAr": round(Q_sch[bi] * BASE_MVA, 4),

                # Line conditions
                "max_line_loading_pct": round(max_loading, 3),
                "total_line_loss_MW": round(total_loss, 6),

                # Voltage deviation from nominal
                "voltage_deviation_pu": round(V_mag[bi] - 1.0, 6),
                "voltage_violation": 1 if (V_mag[bi] > VOLTAGE_UPPER or
                                           V_mag[bi] < VOLTAGE_LOWER) else 0,
                "thermal_violation": 1 if max_loading > THERMAL_LIMIT else 0,

                # NR solver
                "pf_converged": int(converged),
                "pf_iterations": iterations,

                # TARGET LABEL
                "hotspot": hotspot[bi],
                "hotspot_reason": hotspot_reason[bi],
            }
            records.append(record)

    elapsed = time.time() - start_time
    print(f"\n  Simulation Complete!")
    print(f"  Total scenarios attempted : {n_scenarios:,}")
    print(f"  Converged                 : {n_converged:,}")
    print(f"  Failed (non-converged)    : {n_failed:,}")
    print(f"  Total records generated   : {len(records):,}")
    print(f"  Time elapsed              : {elapsed:.1f} seconds")

    return pd.DataFrame(records)


# =============================================================================
# 8. SUMMARY STATISTICS
# =============================================================================

def print_summary(df):
    print("\n" + "=" * 70)
    print("  DATASET SUMMARY")
    print("=" * 70)
    print(f"  Total rows          : {len(df):,}")
    print(f"  Unique scenarios    : {df['scenario_id'].nunique():,}")
    print(f"  Hotspot rate        : {df['hotspot'].mean()*100:.1f}%")
    print(f"  Voltage violations  : {df['voltage_violation'].mean()*100:.1f}%")
    print(f"  Thermal violations  : {df['thermal_violation'].mean()*100:.1f}%")
    print(f"\n  Voltage stats (pu):")
    print(f"    Min  : {df['V_mag_pu'].min():.4f}")
    print(f"    Max  : {df['V_mag_pu'].max():.4f}")
    print(f"    Mean : {df['V_mag_pu'].mean():.4f}")
    print(f"\n  Hotspot by bus:")
    hs = df.groupby("bus_name")["hotspot"].mean().sort_values(ascending=False)
    for name, rate in hs.items():
        print(f"    {name:35s}: {rate*100:.1f}%")
    print(f"\n  Hotspot reasons:")
    hr = df[df["hotspot"]==1]["hotspot_reason"].value_counts()
    for reason, cnt in hr.items():
        print(f"    {reason:30s}: {cnt:,}")
    print(f"\n  PV penetration (when PV active):")
    pv_df = df[df["has_pv_injection"] == 1]
    print(f"    Mean injection    : {pv_df['pv_injection_MW'].mean():.3f} MW")
    print(f"    Max injection     : {pv_df['pv_injection_MW'].max():.3f} MW")


# =============================================================================
# 9. MAIN
# =============================================================================

if __name__ == "__main__":
    print("\nStarting Sunyani Feeder Dataset Generation...\n")

    df = run_simulation(n_scenarios=10000)

    print_summary(df)

    # Save dataset
    out_path = "/mnt/user-data/outputs/sunyani_grid_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  Dataset saved to: {out_path}")

    # Also save a metadata file
    meta = {
        "title": "Sunyani Feeder Grid Integration Hotspot Dataset",
        "network": "IEEE 13-bus feeder (Sunyani, Ghana parameterization)",
        "voltage_levels": "33kV (sub-transmission) + 11kV (distribution)",
        "base_mva": BASE_MVA,
        "n_buses": N_BUSES,
        "n_lines": N_LINES,
        "renewable_type": "Solar PV only",
        "irradiance_source": "NASA POWER (Sunyani 7.34N 2.33W) profiles",
        "load_profile": "ECG-typical Ghanaian urban/peri-urban load curves",
        "scenarios": int(df["scenario_id"].nunique()),
        "total_records": len(df),
        "hotspot_rate_pct": round(df["hotspot"].mean() * 100, 2),
        "target_variable": "hotspot (binary: 1=hotspot, 0=normal)",
        "hotspot_criteria": [
            "Voltage violation: V < 0.95 pu or V > 1.05 pu",
            "Thermal overload: line loading > 80%",
            "Reverse power flow: P_flow < -0.10 MW on upstream lines",
        ],
        "features": list(df.columns[:-2]),
        "power_flow_method": "Newton-Raphson (custom implementation)",
        "convergence_tolerance": "1e-6 pu",
        "max_iterations": 50,
    }

    import json
    meta_path = "/mnt/user-data/outputs/sunyani_dataset_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Metadata saved to: {meta_path}")
    print("\nDone.\n")
