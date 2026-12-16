"""Two follow-up analyses on the logged runs.

1. Hard reset vs coasting through detection gaps > 0.25 s (runs B, C).
   'reset'  = hardware behaviour (state discarded after the gap).
   'coast'  = no reset; the filter predicts across the gap, covariance grows.
   Scored on the first K frames after each gap: error of the 0.1 s-ahead
   position prediction against the interpolated raw detection, and the
   position sigma at the first post-gap update (would G2 have blocked?).
   Only three gaps exist in the logs, so this is a case study, not a test.
2. Decomposition of run C's 30 mm overshoot: how far did the *target* (filtered
   ball position) go beyond the ball, versus how far did the TCP go?
Usage: python analysis/gap_and_overshoot.py (from repo root)
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import BallKalman, KFParams
from workspace import signed_distance

K = 5; H = 0.10
RUNS = {"B": "data/runB_kalman_lead_movl.xlsx", "C": "data/runC_adaptive_kalman_servop.xlsx"}


def run_filter(d, params):
    kf = BallKalman(params); out = []
    t = d.T_Mono_s.values
    for i, r in enumerate(d.itertuples()):
        if kf.initialized and r.T_Mono_s - kf.t > params.reset_gap_s:
            kf.reset()
        kf.update(r.Ball_Raw_X, r.Ball_Raw_Y, r.T_Mono_s, getattr(r, "Detection_Quality", 1.0))
        out.append((kf.X.copy(), kf.position_std()))
    return out


def truth(d, i, h):
    t, x, y = d.T_Mono_s.values, d.Ball_Raw_X.values, d.Ball_Raw_Y.values
    j = np.searchsorted(t, t[i] + h)
    if j >= len(t) or t[j] - t[j - 1] > 0.2: return None
    a = (t[i] + h - t[j - 1]) / (t[j] - t[j - 1])
    return x[j - 1] + a * (x[j] - x[j - 1]), y[j - 1] + a * (y[j] - y[j - 1])


res = {"gaps": [], "overshoot": {}}
methods = {"reset": KFParams(gate=1e9), "coast": KFParams(gate=1e9, reset_gap_s=1e9, max_dt=1.0)}
for k, f in RUNS.items():
    d = pd.read_excel(f); t = d.T_Mono_s.values
    st = {m: run_filter(d, p) for m, p in methods.items()}
    for i in np.where(np.diff(t) > 0.25)[0] + 1:
        row = {"run": k, "t_gap_start_s": float(t[i - 1] - t[0]), "gap_s": float(t[i] - t[i - 1])}
        for m in methods:
            errs = []
            for j in range(i, min(i + K, len(t))):
                tr = truth(d, j, H)
                if tr is None: continue
                X = st[m][j][0]
                errs.append(np.hypot(X[0] + X[2] * H - tr[0], X[1] + X[3] * H - tr[1]))
            row[m] = {"mean_err_0.1s_first5_mm": float(np.mean(errs)) if errs else None, "n": len(errs),
                      "sigma_p_first_post_gap_mm": float(st[m][i][1]),
                      "speed_first_post_gap_mm_s": float(np.hypot(*st[m][i][0][2:]))}
        res["gaps"].append(row)

# --- overshoot decomposition (run C) ---
d = pd.read_excel(RUNS["C"]); d["t"] = d.T_Mono_s - d.T_Mono_s.iloc[0]
w = d[(d.t > 2.3) & (d.t < 3.4)]
sd = np.array([signed_distance(x, y) for x, y in zip(d.Robot_Actual_X, d.Robot_Actual_Y)])
rest = d[d.t > d.t.iloc[-1] - 4]
res["overshoot"] = {
    "max_tcp_minus_ball_y_mm": float((w.Robot_Actual_Y - w.Ball_Raw_Y).max()),
    "max_target_minus_ball_y_mm": float((w.Target_Y - w.Ball_Raw_Y).max()),
    "max_filtered_minus_raw_ball_y_mm": float((w.Ball_Filt_Y - w.Ball_Raw_Y).max()),
    "ball_rest_y_mm": float(rest.Ball_Raw_Y.mean()),
    "ball_rest_x_mm": float(rest.Ball_Raw_X.mean()),
    "ball_rest_signed_distance_to_edge_mm": float(signed_distance(rest.Ball_Raw_X.mean(), rest.Ball_Raw_Y.mean())),
    "tcp_min_signed_distance_mm": float(sd.min()),
    "t_of_max_tcp_excess_s": float(w.t.iloc[int(np.argmax((w.Robot_Actual_Y - w.Ball_Raw_Y).values))]),
}
json.dump(res, open("results/gap_and_overshoot.json", "w"), indent=2)
print(json.dumps(res, indent=1))
