"""Checks that the shipped logs reproduce the numbers quoted in the report.
Run from the repo root:  pytest -q
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis"))
from kalman import BallKalman, KFParams
from workspace import POLYGON, polygon_area_m2, signed_distance, inside_safe_workspace
import analyze_runs

RUN_C = ROOT / "data" / "runC_adaptive_kalman_servop.xlsx"


def test_polygon_is_convex_and_has_reported_area():
    assert cv2.isContourConvex(POLYGON)
    assert abs(polygon_area_m2() - 0.159) < 0.001


def test_margin_logic():
    cx, cy = POLYGON.reshape(-1, 2).mean(axis=0)
    assert inside_safe_workspace(cx, cy)
    assert not inside_safe_workspace(cx, 1000.0)
    assert not inside_safe_workspace(np.nan, 0.0)


def test_kalman_extraction_reproduces_logged_run_c_filter():
    """src/kalman.py must match the filter that actually ran on the robot."""
    d = pd.read_excel(RUN_C)
    kf = BallKalman(KFParams())
    err, nis = [], []
    for r in d.itertuples():
        if kf.initialized and r.T_Mono_s - kf.t > 0.25:
            kf.reset()
        assert kf.update(r.Ball_Raw_X, r.Ball_Raw_Y, r.T_Mono_s, r.Detection_Quality)
        err.append(np.hypot(kf.X[0] - r.Ball_Filt_X, kf.X[1] - r.Ball_Filt_Y))
        nis.append(abs(kf.last_innovation_d2 - r.Innovation_D2))
    assert max(err) < 1e-6 and max(nis) < 1e-6


def test_run_c_overshoot_margin():
    d = pd.read_excel(RUN_C)
    sd = np.array([signed_distance(x, y) for x, y in zip(d.Robot_Actual_X, d.Robot_Actual_Y)])
    assert abs(sd.min() - 6.24) < 0.05          # closest approach to the polygon edge
    assert (sd < 10).sum() == 5                  # five frames inside the 10 mm margin


def test_headline_metrics():
    m = {r["run"]: r for r in (analyze_runs.analyse(k, str(ROOT / p), s) for k, (p, s) in analyze_runs.RUNS.items())}
    assert all(m[k]["feed_age_max_ms"] < 8.0 for k in "ABC")
    assert [m[k]["commands_in_window"] for k in "ABC"] == [1, 4, 58]
    assert abs(m["C"]["lag_median_mm"] - 10.5) < 0.2
    assert abs(m["A"]["lag_median_mm"] - 325.3) < 0.5
    assert abs(m["B"]["nis_mean_moving"] - 2.23) < 0.02
    assert abs(m["C"]["nis_mean_moving"] - 1.66) < 0.02


def test_overshoot_decomposition_and_gaps():
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "analysis" / "gap_and_overshoot.py")], cwd=ROOT, check=True, capture_output=True)
    r = json.load(open(ROOT / "results" / "gap_and_overshoot.json"))
    o = r["overshoot"]
    assert abs(o["max_tcp_minus_ball_y_mm"] - 30.4) < 0.2        # arm overshoot
    assert o["max_target_minus_ball_y_mm"] < 3.5                 # estimator target did not overshoot
    assert abs(o["ball_rest_signed_distance_to_edge_mm"] - 21.3) < 0.3
    assert len(r["gaps"]) == 3


def test_g2_uncertainty_gate_cannot_fire_as_implemented():
    """Replayed post-update sigma_p equals the logged value and stays below the
    sigma_z clip (7.5 mm), so the 12 mm gate G2 cannot trigger (report, Sec. IX)."""
    d = pd.read_excel(RUN_C)
    kf = BallKalman(KFParams())
    sig, logged = [], []
    for t, x, y, q, lg in zip(d.T_Mono_s, d.Ball_Raw_X, d.Ball_Raw_Y,
                              d.Detection_Quality.fillna(1.0), d.Position_Std_MM):
        if kf.initialized and t - kf.t > kf.p.reset_gap_s:
            kf.reset()
        if kf.update(x, y, t, q):
            sig.append(kf.position_std()); logged.append(lg)
    sig, logged = np.array(sig), np.array(logged)
    assert np.nanmax(np.abs(sig - logged)) < 1e-9
    assert sig.max() <= KFParams().meas_std_max < 12.0
