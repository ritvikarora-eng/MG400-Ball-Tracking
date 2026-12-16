"""Offline replay of the logged detections (no new hardware data).

Question 1: does the Kalman estimate predict where the ball will be better than
            using the latest raw detection (or a raw finite-difference lead)?
Question 2: is the process-noise level sigma_a (run B 250, run C 180) a good
            choice when selected by leave-one-run-out cross-validation?

Truth for a prediction made at frame i for horizon h is the linearly
interpolated raw detection at t_i + h. Only frames with ball speed > 100 mm/s
and a bracketing sample gap <= 0.2 s are scored. Frames are correlated, so
confidence intervals use a moving-block bootstrap (block = 10 frames) and must
be read as indicative, not as independent-trial statistics.

Usage: python analysis/offline_prediction.py   (from repo root)
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from kalman import BallKalman, KFParams

RUNS = {"A": "data/runA_raw_movl.xlsx",
        "B": "data/runB_kalman_lead_movl.xlsx",
        "C": "data/runC_adaptive_kalman_servop.xlsx"}
HORIZONS = (0.05, 0.10, 0.20, 0.30)
MOVING = 100.0
WARMUP_UPDATES = 3
SIGMA_A_GRID = (50, 100, 180, 250, 400, 600, 1000, 1500, 2500)
RNG = np.random.default_rng(0)


def load(path):
    d = pd.read_excel(path)
    q = d["Detection_Quality"].values if "Detection_Quality" in d else np.ones(len(d))
    return (d.T_Mono_s.values, d.Ball_Raw_X.values, d.Ball_Raw_Y.values, q)


def replay(seq, params):
    t, x, y, q = seq
    kf = BallKalman(params)
    states, nis, n_upd = [], [], 0
    for i in range(len(t)):
        if kf.initialized and t[i] - kf.t > params.reset_gap_s:
            kf.reset(); n_upd = 0
        ok = kf.update(x[i], y[i], t[i], q[i])
        n_upd += int(ok)
        states.append(kf.X.copy() if ok else None)
        nis.append(kf.last_innovation_d2 if ok else np.nan)
        if not ok and not kf.initialized:
            states[-1] = None
        states[-1] = (states[-1], n_upd)
    return states, np.array(nis)


def raw_speed(seq):
    t, x, y, _ = seq
    v = np.hypot(np.gradient(x, t), np.gradient(y, t))
    return pd.Series(v).rolling(5, center=True, min_periods=1).mean().values


def score(seq, params, horizons=HORIZONS):
    """Per-frame absolute errors for hold / raw-lead / Kalman predictors."""
    t, x, y, _ = seq
    states, nis = replay(seq, params)
    sp = raw_speed(seq)
    out = {h: {"hold": [], "rawlead": [], "kf": []} for h in horizons}
    for i in range(2, len(t)):
        st, n_upd = states[i]
        if st is None or n_upd < WARMUP_UPDATES or sp[i] < MOVING:
            continue
        for h in horizons:
            tt = t[i] + h
            j = np.searchsorted(t, tt)
            if j >= len(t) or t[j] - t[j - 1] > 0.2:
                continue
            a = (tt - t[j - 1]) / (t[j] - t[j - 1])
            tx = x[j - 1] + a * (x[j] - x[j - 1])
            ty = y[j - 1] + a * (y[j] - y[j - 1])
            vx = (x[i] - x[i - 1]) / (t[i] - t[i - 1])
            vy = (y[i] - y[i - 1]) / (t[i] - t[i - 1])
            out[h]["hold"].append(np.hypot(x[i] - tx, y[i] - ty))
            out[h]["rawlead"].append(np.hypot(x[i] + vx * h - tx, y[i] + vy * h - ty))
            out[h]["kf"].append(np.hypot(st[0] + st[2] * h - tx, st[1] + st[3] * h - ty))
    return {h: {k: np.array(v) for k, v in d.items()} for h, d in out.items()}, nis, sp


def block_boot(vals, stat=np.median, B=2000, block=10):
    vals = np.asarray(vals)
    n = len(vals)
    if n < block * 2:
        return (np.nan, np.nan)
    nb = int(np.ceil(n / block))
    res = []
    for _ in range(B):
        starts = RNG.integers(0, n - block + 1, nb)
        res.append(stat(np.concatenate([vals[s:s + block] for s in starts])[:n]))
    return tuple(np.percentile(res, [2.5, 97.5]))


def main():
    os.makedirs("results", exist_ok=True)
    seqs = {k: load(v) for k, v in RUNS.items()}
    base = KFParams(gate=1e9)           # sequences were already screened online
    res = {"predictor_comparison": {}, "sigma_a_cv": {}, "nis_vs_sigma_a": {}}

    # ---- Q1: predictor comparison with run-C parameters -------------------
    scored = {k: score(s, base)[0] for k, s in seqs.items()}
    for h in HORIZONS:
        pooled = {p: np.concatenate([scored[k][h][p] for k in seqs]) for p in ("hold", "rawlead", "kf")}
        row = {"n_frames": int(len(pooled["hold"]))}
        for p, v in pooled.items():
            lo, hi = block_boot(v)
            row[p] = {"median_mm": float(np.median(v)), "mean_mm": float(v.mean()),
                      "ci95_median": [float(lo), float(hi)]}
        # paired improvement of KF over hold (per-frame difference)
        diff = pooled["hold"] - pooled["kf"]
        lo, hi = block_boot(diff, stat=np.mean)
        row["kf_minus_hold_mean_improvement_mm"] = {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
        row["per_run_median_mm"] = {k: {p: float(np.median(scored[k][h][p])) if len(scored[k][h][p]) else None
                                        for p in ("hold", "rawlead", "kf")} for k in seqs}
        res["predictor_comparison"][str(h)] = row

    # ---- Q2: leave-one-run-out selection of sigma_a ------------------------
    H_CV = 0.2
    for held in seqs:
        train = [k for k in seqs if k != held]
        errs = {}
        for sa in SIGMA_A_GRID:
            pr = KFParams(gate=1e9, accel_std=sa)
            e = np.concatenate([score(seqs[k], pr, (H_CV,))[0][H_CV]["kf"] for k in train])
            errs[sa] = float(e.mean())
        best = min(errs, key=errs.get)
        e_held = score(seqs[held], KFParams(gate=1e9, accel_std=best), (H_CV,))[0][H_CV]["kf"]
        e_c = score(seqs[held], KFParams(gate=1e9, accel_std=180), (H_CV,))[0][H_CV]["kf"]
        res["sigma_a_cv"][held] = {"train_mean_err_by_sigma_a": errs, "selected": best,
                                   "held_out_mean_err_selected": float(e_held.mean()),
                                   "held_out_mean_err_sigma_a_180": float(e_c.mean())}

    # NIS as a function of sigma_a (moving frames), pooled B and C
    for sa in SIGMA_A_GRID:
        vals = []
        for k in ("B", "C"):
            _, nis, sp = score(seqs[k], KFParams(gate=1e9, accel_std=sa), (0.1,))
            m = (sp > MOVING) & np.isfinite(nis)
            vals.append(nis[m])
        v = np.concatenate(vals)
        res["nis_vs_sigma_a"][str(sa)] = {"mean_nis_moving": float(v.mean()),
                                          "frac_gt_5.99": float((v > 5.99).mean()), "n": int(len(v))}

    # rest-jitter trade-off: std of the filtered position over the last 4 s of each run
    for sa in SIGMA_A_GRID:
        js = []
        for k in seqs:
            t, x, y, q = seqs[k]
            st, _ = replay(seqs[k], KFParams(gate=1e9, accel_std=sa))
            m = t >= t[-1] - 4.0
            fx = np.array([s_[0][0] for s_, mm in zip(st, m) if mm and s_[0] is not None])
            fy = np.array([s_[0][1] for s_, mm in zip(st, m) if mm and s_[0] is not None])
            js.append(0.5 * (fx.std() + fy.std()))
        res["nis_vs_sigma_a"][str(sa)]["rest_filtered_std_mm_mean_of_runs"] = float(np.mean(js))
    raw_js = [0.5 * (seqs[k][1][seqs[k][0] >= seqs[k][0][-1] - 4].std() + seqs[k][2][seqs[k][0] >= seqs[k][0][-1] - 4].std()) for k in seqs]
    res["rest_raw_std_mm_mean_of_runs"] = float(np.mean(raw_js))
    with open("results/offline_prediction.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
