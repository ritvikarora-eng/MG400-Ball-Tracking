# Protocol for the experiments the report does not contain

These close the open items in the report (Sec. "Limitations"). The analysis code already accepts any
number of runs: add logs, extend `RUNS` in `analysis/analyze_runs.py`, and re-run.

## 2x2 ablation: {raw target, Kalman target} x {MovL, ServoP}
- One calibration file for all runs; same session; randomised run order.
- Release the ball from a ramp (fixed height) for repeatable speed; record the speed.
- >= 10 runs per cell (30 if time allows). Same speed/accel settings in all four cells.
- Report per-cell medians of engaged-window lag with block/cluster bootstrap CIs, and the
  interaction (does the Kalman target help under ServoP but not under MovL?).

## Fault injection (exercises G2, G3, G4, G5)
- Block the camera for 0.3-1 s mid-run (G1, filter reset).
- Pause the feedback thread for 0.2 s (G3 must block).
- Force sigma_p above 12 mm (G2 must block).
- Place the ball outside the polygon mid-run (G4 must hold).
- Record: did the gate fire, what did the arm do, and how long until tracking resumed.

## Latency
- Flash an LED/screen visible to the camera at a logged time; measure camera-to-log delay.

## Optional third factor: feed-forward / PI on the actuation loop
Add target = x_hat + v_hat * tau (tau ~ measured delay) and a clamped PI term on TCP error, with the integrator
reset on every G4-blocked frame (anti-windup). Keep G4 downstream of any added loop. See report Sec. 'Would a PID controller help?'.

## Logging additions that unlock further analysis
Log every rejected frame with its reason (area, circularity, jump, Mahalanobis gate) and log sigma_p on prediction-only steps, so
rejected frames and gaps can be studied. Cap recovery retries (e.g. 3) and log the cap event.
