# Hardware scripts (exact scripts that produced the logged runs)

| Script | Log in `../../data/` | Configuration |
|---|---|---|
| `run_A_raw_movl.py` | `runA_raw_movl.xlsx` | raw detection target, `MovL`, arrival-gated |
| `run_B_kalman_lead_movl.py` | `runB_kalman_lead_movl.xlsx` | Kalman + 0.1 s lead, `MovL`, arrival-gated |
| `run_C_adaptive_kalman_servop.py` | `runC_adaptive_kalman_servop.xlsx` | adaptive Kalman, `ServoP` at 30 Hz |

Run from a directory where `affine_matrix.npy` (run A) or `affine_matrix_6point.npy` (B, C) may be written.
Outputs go to `~/Desktop/week13/`. Do not edit these after the fact; put fixes in new, separately named scripts.
