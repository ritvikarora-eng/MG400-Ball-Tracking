# Predictive Ball Tracking with a Desktop Robot Arm (Dobot MG400)

Code, logs and report for *Predictive Ball Tracking with a Desktop Robot Arm: Calibrated
Uncertainty, a Runtime-Enforced Safe Workspace, and an Honest Evidence Ledger*
(Abdalla & Arora, EECS 7V90 / MECH 6V95 / SYSM 6V80, UT Dallas, Fall 2026).

Repository: https://github.com/ritvikarora-eng/MG400-Ball-Tracking
Project page: https://ritvikarora-eng.github.io/MG400-Ball-Tracking/

A webcam tracks a green ball rolled across a table; an adaptive Kalman filter estimates its
position, velocity and uncertainty; a Dobot MG400 follows it. Every motion command must pass five
logged gates (G1 admission, G2 uncertainty, G3 freshness, G4 safe workspace, G5 fault monitor).

## What you can reproduce without the robot (main result)

Everything in the report is regenerated from the three logged runs in `data/` (no hardware needed):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q tests                      # 7 checks: the shipped logs reproduce the quoted numbers
python analysis/analyze_runs.py      # Tables closed-loop / NIS / timing  -> results/metrics.{json,csv}
python analysis/offline_prediction.py# Predictor comparison + sigma_a cross-validation -> results/offline_prediction.json
python analysis/gap_and_overshoot.py # Reset-vs-coasting case study + overshoot decomposition -> results/gap_and_overshoot.json
python analysis/g2_reachability.py   # Can the 12 mm uncertainty gate G2 fire? -> results/g2_reachability.json
python analysis/make_figures.py      # -> figures/*.pdf
cd paper && latexmk -pdf main.tex    # -> paper/main.pdf   (needs IEEEtran.cls, see below)
```

Or simply `make reproduce`. Expect a few seconds of compute; the bootstrap uses a fixed seed.

**Headline numbers you should see** (`results/metrics.csv`): median ball-to-arm lag while the ball
moves 325 / 151 / 10.5 mm for runs A / B / C; robot feedback age median 3.3 / 3.7 / 3.1 ms, max 7.8 ms;
mean NIS while moving 2.23 (B) and 1.66 (C); offline 0.2 s median prediction error 10.2 mm (Kalman) vs
60.2 mm (hold the raw detection) vs 18.3 mm (raw finite-difference lead).

The G2 check shows the logged position sigma never exceeds 3.1 mm and is capped by the 7.5 mm measurement-noise clip, so the 12 mm gate cannot fire as implemented.

The overshoot analysis shows the estimator's target stayed within 3.0 mm of the ball while the TCP overshot by 30.4 mm.

`tests/test_reproduction.py` also verifies that `src/kalman.py` (the filter extracted for offline
use) reproduces the filtered state logged by the robot in run C to ~1e-13 mm.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | The three hardware logs from 16 Nov 2026 (`.xlsx`, measurement + event sheets) |
| `src/kalman.py` | Adaptive constant-velocity Kalman filter (run C), parameterised |
| `src/workspace.py` | Safe-workspace polygon geometry (gate G4), no hardware dependency |
| `src/experiments/` | The three hardware scripts that produced the logs (see below) |
| `analysis/` | `analyze_runs.py` (metrics), `offline_prediction.py` (replay, CV), `make_figures.py` |
| `results/` | Generated metrics (committed so the report can be checked without re-running) |
| `figures/` | Generated figures used by the report |
| `paper/` | `main.tex` (IEEE conference format) |
| `docs/` | Experiment protocol for the 2x2 ablation and fault injection |
| `tests/` | Reproduction tests |

## The three configurations (hardware scripts)

| Run | Script in `src/experiments/` | Target | Command |
|---|---|---|---|
| A, 13:22 | `run_A_raw_movl.py` | raw detection | `MovL`, arrival-gated |
| B, 14:48 | `run_B_kalman_lead_movl.py` | Kalman + 0.1 s lead | `MovL`, arrival-gated |
| C, 14:37 | `run_C_adaptive_kalman_servop.py` | adaptive Kalman | `ServoP`, 30 Hz |

These are the exact scripts that produced the logs (the report's Table I lists every parameter
difference). They are kept unedited; fixes belong in new, separately named scripts.

### Running on the robot (optional)

Hardware: Dobot MG400 at `192.168.1.6` (dashboard 29999, motion 30003, feedback 30004), a USB webcam
looking down at the table, six calibration stickers at the robot XY positions in `WORLD_POINTS`,
a green ball. Software: Python 3.10+, `opencv-python`, `numpy`, `pandas`, `openpyxl`, `matplotlib`.

```bash
python src/experiments/run_C_adaptive_kalman_servop.py
```

1. On first run the script asks you to click the six stickers **in the order of `WORLD_POINTS`**
   (`R` resets, `Q` cancels). It prints per-point residuals; the matrix is saved as `affine_matrix_6point.npy`.
2. The arm homes, then waits. Logging and video start when the ball is first detected.
3. The run ends when the arm stays within 5 mm of the target for 5 s with fresh feedback, or on `Q`.
4. Outputs go to `~/Desktop/week13/` (Excel log with `Events` sheet, plot, video).
   Do not move the camera after calibration.

Safety: the arm moves autonomously. Keep one person at the robot with access to the emergency stop; the
software has **no** hardware e-stop link and no halt-on-exit (see the report, Limitations section).

## Building the paper

`paper/main.tex` uses `\documentclass[conference]{IEEEtran}`. Overleaf and full TeX Live include the class;
otherwise install it (`tlmgr install IEEEtran`).

## Known limitations (see the report)

One run per configuration; the three runs differ in several factors at once; the uncertainty and
freshness gates never fired; no fault injection or end-to-end latency measurement; calibration residuals
are not saved with the matrix; `servo_p` has no workspace check of its own.

## AI-use disclosure

Claude (Anthropic) helped write the analysis code, recompute statistics from the logs and draft text.
All reported numbers are regenerated by the scripts above.
