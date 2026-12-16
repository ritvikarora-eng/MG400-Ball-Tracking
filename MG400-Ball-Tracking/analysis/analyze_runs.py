"""Recompute every number used in the report from the three logged runs.

Usage (from repo root):  python analysis/analyze_runs.py
Outputs: results/metrics.json, results/metrics.csv
All metric definitions are stated in the docstrings below so the report text
and the code cannot drift apart.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HOME_XY = (284.57, 0.0)       # arm home pose in robot XY (mm)
ENGAGE_MOVE_MM = 5.0          # TCP moved more than this from home -> engaged
REST_SPEED_MM_S = 30.0        # ball considered stopped below this speed
SPEED_SMOOTH_FRAMES = 5       # centred moving average on finite-difference speed
MOVING_MM_S = 100.0           # "moving" split for NIS analysis
NIS_95 = 5.99                 # chi2(2) 95th percentile

RUNS = {
    "A": ("data/runA_raw_movl.xlsx", 0),
    "B": ("data/runB_kalman_lead_movl.xlsx", 0),
    "C": ("data/runC_adaptive_kalman_servop.xlsx", 0),
}


def load(path, sheet=0):
    d = pd.read_excel(path, sheet_name=sheet)
    d["t"] = d["T_Mono_s"] - d["T_Mono_s"].iloc[0]
    d["lag"] = np.hypot(d.Ball_Raw_X - d.Robot_Actual_X,
                        d.Ball_Raw_Y - d.Robot_Actual_Y)
    v = np.hypot(np.gradient(d.Ball_Raw_X.values, d.t.values),
                 np.gradient(d.Ball_Raw_Y.values, d.t.values))
    d["speed"] = pd.Series(v).rolling(SPEED_SMOOTH_FRAMES, center=True,
                                      min_periods=1).mean().values
    return d


def engaged_window(d):
    """First TCP movement (> 5 mm from home) to first frame where smoothed
    ball speed drops below 30 mm/s."""
    tcp = np.hypot(d.Robot_Actual_X - HOME_XY[0], d.Robot_Actual_Y - HOME_XY[1])
    i0 = int(np.argmax(tcp.values > ENGAGE_MOVE_MM))
    after = np.where((np.arange(len(d)) > i0) & (d.speed.values < REST_SPEED_MM_S))[0]
    i1 = int(after[0]) if len(after) else len(d) - 1
    return i0, i1


def analyse(name, path, sheet):
    d = load(path, sheet)
    i0, i1 = engaged_window(d)
    w = d.iloc[i0:i1 + 1]
    m = {"run": name, "n_frames": len(d), "duration_s": float(d.t.iloc[-1])}

    # perception / timing
    m["loop_median_ms"] = float(d.Loop_dt_ms.median())
    m["loop_p95_ms"] = float(d.Loop_dt_ms.quantile(.95))
    m["loop_max_ms"] = float(d.Loop_dt_ms.max())
    m["duplicate_frame_frac"] = float((d.Loop_dt_ms < 10).mean())

    # feedback freshness (age is relative to frame-loop stamp; can be < 0)
    m["feed_age_min_ms"] = float(d.Feed_Age_ms.min())
    m["feed_age_median_ms"] = float(d.Feed_Age_ms.median())
    m["feed_age_p95_ms"] = float(d.Feed_Age_ms.quantile(.95))
    m["feed_age_max_ms"] = float(d.Feed_Age_ms.max())
    m["feed_age_negative_frames"] = int((d.Feed_Age_ms < 0).sum())
    m["feed_age_frac_abs_lt_50ms"] = float((d.Feed_Age_ms.abs() < 50).mean())

    # closed-loop tracking in the engaged window
    m["engaged_start_s"] = float(d.t.iloc[i0])
    m["engaged_end_s"] = float(d.t.iloc[i1])
    m["engaged_n_frames"] = len(w)
    m["ball_speed_mean_mm_s"] = float(w.speed.mean())
    # displacement-based speed (robust to finite-difference noise)
    disp = np.hypot(w.Ball_Raw_X.iloc[-1] - w.Ball_Raw_X.iloc[0],
                    w.Ball_Raw_Y.iloc[-1] - w.Ball_Raw_Y.iloc[0])
    m["ball_speed_disp_mm_s"] = float(disp / (w.t.iloc[-1] - w.t.iloc[0]))
    m["lag_mean_mm"] = float(w.lag.mean())
    m["lag_median_mm"] = float(w.lag.median())
    m["lag_p95_mm"] = float(w.lag.quantile(.95))
    m["effective_latency_s"] = float(w.lag.mean() / w.speed.mean())
    m["commands_in_window"] = int(d.Cmd_ID.iloc[i1] - d.Cmd_ID.iloc[i0])
    m["commands_total"] = int(d.Cmd_ID.max())
    within = np.where(d.lag.values <= 15)[0]
    after = within[within > i0]
    m["first_le15mm_s"] = float(d.t.iloc[after[0]]) if len(after) else None
    # post-acquisition lag until the ball stops
    if len(after) and after[0] < i1:
        pa = d.iloc[after[0]:i1 + 1]
        m["post_acq_lag_mean_mm"] = float(pa.lag.mean())
        m["post_acq_lag_median_mm"] = float(pa.lag.median())
        m["post_acq_frac_le15"] = float((pa.lag <= 15).mean())
        m["post_acq_frac_le30"] = float((pa.lag <= 30).mean())
        m["post_acq_lag_max_mm"] = float(pa.lag.max())
    last4 = d[d.t >= d.t.iloc[-1] - 4.0]
    m["last4s_lag_mean_mm"] = float(last4.lag.mean())
    m["last4s_lag_max_mm"] = float(last4.lag.max())
    m["rest_scatter_x_mm"] = float(last4.Ball_Raw_X.std())
    m["rest_scatter_y_mm"] = float(last4.Ball_Raw_Y.std())

    # estimator consistency (runs B, C)
    if "Innovation_D2" in d:
        nis = d.Innovation_D2.iloc[1:]           # first row is initialisation
        mv = d.speed.iloc[1:] > MOVING_MM_S
        m["nis_mean_all"] = float(nis.mean())
        m["nis_mean_moving"] = float(nis[mv].mean())
        m["nis_mean_rest"] = float(nis[~mv].mean())
        m["nis_frac_gt_5.99_moving"] = float((nis[mv] > NIS_95).mean())
        m["nis_max"] = float(nis.max())
        m["nis_n_moving"] = int(mv.sum())
        m["sigma_p_min_mm"] = float(d.Position_Std_MM.min())
        m["sigma_p_max_mm"] = float(d.Position_Std_MM.max())
        m["sigma_z_median_mm"] = float(d.Measurement_Std_MM.median())
        m["sigma_z_min_mm"] = float(d.Measurement_Std_MM.min())
        m["sigma_z_max_mm"] = float(d.Measurement_Std_MM.max())
    # workspace gate flags (A and C)
    for col in ("Workspace_Target_Inside", "Target_Inside_Workspace"):
        if col in d:
            m["target_outside_frames"] = int((~d[col].astype(bool)).sum())
    return m


def main():
    os.makedirs("results", exist_ok=True)
    rows = [analyse(k, *v) for k, v in RUNS.items()]
    with open("results/metrics.json", "w") as f:
        json.dump(rows, f, indent=2)
    pd.DataFrame(rows).set_index("run").T.to_csv("results/metrics.csv")
    print(pd.DataFrame(rows).set_index("run").T.round(3).to_string())


if __name__ == "__main__":
    main()
