"""Can gate G2 (sigma_p <= 12 mm) ever fire?  (answers the peer-review question
on how the 12 mm threshold was chosen)

1. Replays runs B and C with their own filter settings and checks that the
   replayed post-update sigma_p equals the logged Position_Std_MM. That value is
   bounded by the sigma_z clip (B 6.0 mm, C 7.5 mm), so a 12 mm gate on it can
   never trigger.
2. For every accepted frame with the ball moving (> 100 mm/s), propagates the
   covariance forward at 31 Hz with no measurement (coasting) and records how long
   it takes for sigma_p to pass 12 mm, with the base process noise and with the
   largest adaptive scale the filter allows.

Usage: python analysis/g2_reachability.py   (from repo root)
"""
import json, sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from kalman import BallKalman, KFParams

THRESH = 12.0
FPS = 31.0
MOVING = 100.0
RUNS = {
    "B": ("data/runB_kalman_lead_movl.xlsx",
          KFParams(accel_std=250, accel_scale_max=4, gate=16, speed_factor=False,
                   meas_std_min=1.5, meas_std_max=6.0)),
    "C": ("data/runC_adaptive_kalman_servop.xlsx", KFParams()),
}


def coast_time(kf, scale):
    P = kf.P.copy()
    dt = 1.0 / FPS
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]], float)
    Q = G @ (np.eye(2) * kf.p.accel_std**2) @ G.T * scale
    for k in range(1, 1000):
        P = F @ P @ F.T + Q
        if np.sqrt(max(P[0, 0], P[1, 1])) > THRESH:
            return k * dt
    return float("inf")


def main():
    res = {"threshold_mm": THRESH, "fps": FPS}
    for run, (path, p) in RUNS.items():
        d = pd.read_excel(path)
        q = d["Detection_Quality"].fillna(1.0).values
        kf = BallKalman(p)
        sig, base, worst, logged = [], [], [], []
        for t, x, y, qq, lg in zip(d.T_Mono_s, d.Ball_Raw_X, d.Ball_Raw_Y, q, d.Position_Std_MM):
            if kf.initialized and t - kf.t > p.reset_gap_s:
                kf.reset()
            if not kf.update(x, y, t, qq):
                continue
            sig.append(kf.position_std()); logged.append(lg)
            v = float(np.linalg.norm(kf.X[2:]))
            if v > MOVING:
                base.append(coast_time(kf, 1.0))
                s = (1 + 0.35 * np.clip(v / 500, 0, 2.5)) if p.speed_factor else 1.0
                worst.append(coast_time(kf, s * p.accel_scale_max))
        sig, logged, base, worst = map(np.array, (sig, logged, base, worst))
        res[run] = {
            "sigma_z_clip_max_mm": p.meas_std_max,
            "sigma_p_max_mm": float(sig.max()),
            "sigma_p_max_abs_diff_vs_log_mm": float(np.nanmax(np.abs(sig - logged))),
            "n_moving_frames": int(len(base)),
            "coast_to_12mm_base_q_s": {"min": float(base.min()), "median": float(np.median(base)), "max": float(base.max())},
            "coast_to_12mm_max_q_s": {"min": float(worst.min()), "median": float(np.median(worst)), "max": float(worst.max())},
        }
    with open("results/g2_reachability.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
