"""Adaptive constant-velocity Kalman filter used in run C.

Faithful extraction of ``BallKalman`` from ``run_C_adaptive_kalman_servop.py``
with the module-level constants turned into constructor arguments so the
offline analysis can replay and re-tune it without importing hardware code.
Defaults equal the run-C values.
State: [x, y, vx, vy] in robot millimetres.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class KFParams:
    meas_std: float = 2.0          # KF_MEAS_STD_MM
    meas_std_min: float = 1.25     # KF_MEAS_STD_MIN_MM
    meas_std_max: float = 7.5      # KF_MEAS_STD_MAX_MM
    accel_std: float = 180.0       # KF_ACCEL_STD   (run B used 250)
    accel_scale_max: float = 5.0   # KF_ACCEL_SCALE_MAX (run B used 4)
    init_vel_std: float = 500.0    # KF_INIT_VEL_STD
    gate: float = 12.0             # KF_GATE        (run B used 16)
    speed_factor: bool = True      # run C only: 1 + 0.35*clip(|v|/500, 0, 2.5)
    reset_gap_s: float = 0.25      # filter reset after this gap without updates
    max_dt: float = 0.2            # prediction step is clipped to this (hardware value 0.2 s)


class BallKalman:
    def __init__(self, p: KFParams = None):
        self.p = p or KFParams()
        self.reset()

    def reset(self):
        p = self.p
        self.X = np.zeros(4)
        self.P = np.diag([p.meas_std**2, p.meas_std**2,
                          p.init_vel_std**2, p.init_vel_std**2])
        self.t = None
        self.initialized = False
        self.last_measurement_std = p.meas_std
        self.last_innovation_d2 = np.nan
        self.last_process_scale = 1.0

    def _meas_std(self, quality):
        p = self.p
        q = float(np.clip(quality, 0.15, 1.0))
        return float(np.clip(p.meas_std / np.sqrt(q), p.meas_std_min, p.meas_std_max))

    def position_std(self):
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1], 0.0)))

    def velocity_std(self):
        return float(np.sqrt(max(self.P[2, 2], self.P[3, 3], 0.0)))

    def update(self, x, y, t, quality=1.0):
        """Returns True if the measurement was accepted."""
        p = self.p
        if not np.isfinite(x) or not np.isfinite(y):
            return False
        z = np.array([x, y], float)
        quality = float(np.clip(quality, 0.1, 1.0))
        meas_std = self._meas_std(quality)
        R = np.eye(2) * meas_std**2
        self.last_measurement_std = meas_std

        if not self.initialized:
            self.X[:2] = z
            self.P[:2, :2] = R
            self.t = t
            self.initialized = True
            self.last_innovation_d2 = 0.0
            self.last_process_scale = 1.0
            return True

        dt = float(np.clip(t - self.t, 0.001, p.max_dt))
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]], float)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

        xp = F @ self.X
        nu = z - H @ xp
        Q_base = G @ (np.eye(2) * p.accel_std**2) @ G.T
        S_base = H @ (F @ self.P @ F.T + Q_base) @ H.T + R
        d2_base = float(nu @ (np.linalg.pinv(S_base) @ nu))

        scale = float(np.clip(np.sqrt(max(d2_base, 1.0) / 4.0), 1.0, p.accel_scale_max))
        if p.speed_factor:
            speed = float(np.linalg.norm(self.X[2:]))
            scale *= 1.0 + 0.35 * np.clip(speed / 500.0, 0.0, 2.5)

        Pp = F @ self.P @ F.T + Q_base * scale
        S = H @ Pp @ H.T + R
        S_inv = np.linalg.pinv(S)
        d2 = float(nu @ (S_inv @ nu))
        self.last_innovation_d2 = d2
        self.last_process_scale = scale
        if d2 > p.gate:
            return False

        K = (Pp @ H.T) @ S_inv
        self.X = xp + K @ nu
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ Pp @ I_KH.T + K @ R @ K.T      # Joseph form
        self.P = (self.P + self.P.T) / 2
        self.t = t
        return True

    def predict_position(self, t):
        dt = max(0.0, t - self.t) if self.initialized else 0.0
        return tuple(float(v) for v in self.X[:2] + self.X[2:] * dt)
