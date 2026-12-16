import os
import cv2
import time
import socket
import struct
import threading
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt

ROBOT_IP, DASH_PORT, MOVE_PORT, FEED_PORT = "192.168.1.6", 29999, 30003, 30004
MATRIX_FILENAME = "affine_matrix_6point.npy"

CALIBRATION_PLANE_Z = -164.0
TRACK_Z = -83.0
MIN_MOVE_THRESHOLD_MM = 2.0
MAX_JUMP_MM = 80.0

# End condition: remain within 5 mm for 5 continuous seconds.
STOP_DISTANCE_MM = 5.0
STOP_DURATION_S = 5.0

CAMERA_INDEX, WIDTH, HEIGHT = 0, 640, 480
CAMERA_FPS_REQUEST = 60
CAMERA_BUFFER_SIZE = 1

# ---------------- SAFE WORKSPACE ----------------

WORKSPACE_MARGIN_MM = 10.0
WORKSPACE_PATH_SAMPLE_MM = 5.0

# ---------------- Kalman filter ----------------

KF_MEAS_STD_MM = 2.0
KF_MEAS_STD_MIN_MM = 1.25
KF_MEAS_STD_MAX_MM = 7.5
KF_ACCEL_STD = 180.0
KF_ACCEL_SCALE_MAX = 5.0
KF_INIT_VEL_STD = 500.0
KF_GATE = 12.0
KF_MAX_POSITION_STD_MM = 12.0

# ---------------- home pose ----------------

HOME_POSE = None
HOME_JOINTS = (0.0, 0.0, 0.0, 0.0)
HOME_MIN_WAIT = 0.6
HOME_SETTLE_WINDOW = 0.5
HOME_SETTLE_MM = 0.5
HOME_TOL_MM = 3.0
HOME_TIMEOUT = 20.0
HOME_SETTLE = 0.3

# ---------------- actuation settings ----------------

ARM_SPEED_PERCENT = 35
ARM_ACCEL_PERCENT = 20
CONTINUOUS_PATH_PERCENT = 20

TARGET_MAX_AGE = 0.08
SERVO_COMMAND_HZ = 30.0
RECOVER_COOLDOWN = 1.0
VERBOSE = False

# ---------------- colour tracking ----------------

GREEN_HSV_LOW = (30, 90, 90)
GREEN_HSV_HIGH = (90, 255, 255)
COLOR_MIN_AREA_PX = 40
COLOR_MAX_AREA_PX = 15000
COLOR_MIN_CIRCULARITY = 0.4
LOCK_RADIUS_PX = 120
LOCK_RADIUS_GROWTH_PX_S = 600.0
LOST_HOLD_S = 2.0
SHOW_MASK = False

# Six robot TCP calibration locations (X, Y in mm).
WORLD_POINTS = np.array([
    [87.803, -279.773],
    [268.444, -313.083],
    [382.865, -173.320],
    [401.070, 75.258],
    [289.752, 240.377],
    [78.537, 320.845],
], dtype=np.float64)

CALIBRATION_POINT_COUNT = len(WORLD_POINTS)
pixel_points = []

# ==================== SAFE WORKSPACE FUNCTIONS ====================

WORKSPACE_POLYGON = WORLD_POINTS.astype(
    np.float32
).reshape((-1, 1, 2))

if not cv2.isContourConvex(WORKSPACE_POLYGON):
    raise ValueError(
        "The six calibration points do not form a convex polygon "
        "in the supplied order."
    )


def inside_safe_workspace(x, y, margin=WORKSPACE_MARGIN_MM):
    if not np.isfinite([x, y]).all():
        return False

    signed_distance = cv2.pointPolygonTest(
        WORKSPACE_POLYGON,
        (float(x), float(y)),
        True
    )

    return signed_distance >= margin


def segment_inside_safe_workspace(x0, y0, x1, y1):
    if not np.isfinite([x0, y0, x1, y1]).all():
        return False

    distance = np.hypot(
        x1 - x0,
        y1 - y0
    )

    samples = max(
        2,
        int(np.ceil(distance / WORKSPACE_PATH_SAMPLE_MM))
    )

    for i in range(samples + 1):
        alpha = i / samples

        x = x0 + alpha * (x1 - x0)
        y = y0 + alpha * (y1 - y0)

        if not inside_safe_workspace(x, y):
            return False

    return True


def workspace_command_check(robot, target):
    if target is None:
        return False, "NO_TARGET"

    if not inside_safe_workspace(target[0], target[1]):
        return False, "TARGET_OUTSIDE"

    if not inside_safe_workspace(
        robot.actual_x,
        robot.actual_y
    ):
        return False, "TCP_OUTSIDE"

    if (
        robot.feed_time <= 0
        or time.perf_counter() - robot.feed_time > 0.1
    ):
        return False, "STALE_ROBOT_FEEDBACK"

    if not segment_inside_safe_workspace(
        robot.actual_x,
        robot.actual_y,
        target[0],
        target[1]
    ):
        return False, "PATH_OUTSIDE"

    return True, "SAFE"


# ==================== FILE PATHS ====================

desktop_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop"
)

folder_path = os.path.join(
    desktop_path,
    "week13"
)

os.makedirs(
    folder_path,
    exist_ok=True
)

run_timestamp_str = datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S"
)

excel_filepath = os.path.join(
    folder_path,
    f"adaptive_kalman_tracking_data_{run_timestamp_str}.xlsx"
)

plot_filepath = os.path.join(
    folder_path,
    f"adaptive_kalman_uncertainty_plot_{run_timestamp_str}.png"
)

video_filepath = os.path.join(
    folder_path,
    f"adaptive_kalman_tracking_video_{run_timestamp_str}.mp4"
)

VIDEO_FPS = 30

tracked_data_log, event_log = [], []


def log_event(name, detail=""):
    event_log.append([
        time.perf_counter(),
        name,
        str(detail)
    ])

    print(
        f"[EVENT] {name} {detail}"
    )


LOG_COLUMNS = [
    "Timestamp",
    "Ball_Raw_X",
    "Ball_Raw_Y",
    "Robot_Actual_X",
    "Robot_Actual_Y",
    "Robot_Z",
    "T_Mono_s",
    "Loop_dt_ms",
    "Feed_Age_ms",
    "Cmd_ID",
    "Cmd_X",
    "Cmd_Y",
    "Ball_Filt_X",
    "Ball_Filt_Y",
    "Ball_Vel_X",
    "Ball_Vel_Y",
    "Detection_Quality",
    "Measurement_Std_MM",
    "Position_Std_MM",
    "Velocity_Std_MM_S",
    "Innovation_D2",
    "Process_Noise_Scale",
    "Target_X",
    "Target_Y",
    "Target_Inside_Workspace",
    "TCP_Inside_Workspace",
    "Path_Inside_Workspace",
    "Motion_Allowed"
]


def save_and_plot_data():
    if not tracked_data_log:
        print(
            "[INFO] No data logged during this run (the ball was never detected)."
        )
        return

    df = pd.DataFrame(
        tracked_data_log,
        columns=LOG_COLUMNS
    )

    with pd.ExcelWriter(excel_filepath) as writer:
        df.to_excel(
            writer,
            sheet_name="Tracking Data",
            index=False
        )

        pd.DataFrame(
            event_log,
            columns=["T_Mono_s", "Event", "Detail"]
        ).to_excel(
            writer,
            sheet_name="Events",
            index=False
        )

    print(
        f"[INFO] Saved run data to {excel_filepath}"
    )

    try:
        df["Lag_Distance_MM"] = np.hypot(
            df["Ball_Raw_X"] - df["Robot_Actual_X"],
            df["Ball_Raw_Y"] - df["Robot_Actual_Y"]
        )

        t = (
            df["T_Mono_s"]
            - df["T_Mono_s"].iloc[0]
        )

        df["Ball_Speed"] = np.hypot(
            df["Ball_Vel_X"],
            df["Ball_Vel_Y"]
        )

        fig, axes = plt.subplots(
            5,
            1,
            figsize=(10, 18),
            sharex=True
        )

        axes[0].plot(
            t,
            df["Ball_Raw_X"],
            label="Ball Raw X",
            alpha=0.7
        )

        axes[0].plot(
            t,
            df["Robot_Actual_X"],
            label="Robot Actual X",
            linestyle="--",
            alpha=0.7
        )

        axes[0].set_title("X-Axis Physical Lag")
        axes[0].set_ylabel("X Position (mm)")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(
            t,
            df["Ball_Raw_Y"],
            label="Ball Raw Y",
            alpha=0.7
        )

        axes[1].plot(
            t,
            df["Robot_Actual_Y"],
            label="Robot Actual Y",
            linestyle="--",
            alpha=0.7
        )

        axes[1].set_title("Y-Axis Physical Lag")
        axes[1].set_ylabel("Y Position (mm)")
        axes[1].legend()
        axes[1].grid(True)

        axes[2].plot(
            t,
            df["Lag_Distance_MM"],
            label="Ball-Robot XY Difference",
            alpha=0.8
        )

        axes[2].set_title("Ball-Robot XY Position Difference")
        axes[2].set_ylabel("Distance (mm)")
        axes[2].legend()
        axes[2].grid(True)

        axes[3].plot(
            t,
            df["Ball_Vel_X"],
            label="Velocity X",
            alpha=0.7
        )

        axes[3].plot(
            t,
            df["Ball_Vel_Y"],
            label="Velocity Y",
            alpha=0.7
        )

        axes[3].plot(
            t,
            df["Ball_Speed"],
            label="Speed",
            alpha=0.8
        )

        axes[3].set_title("Kalman-Estimated Ball Velocity")
        axes[3].set_xlabel("Time since first sample (s)")
        axes[3].set_ylabel("Velocity (mm/s)")
        axes[3].legend()
        axes[3].grid(True)

        axes[4].plot(
            t,
            df["Position_Std_MM"],
            label="Position uncertainty (1σ)"
        )

        axes[4].plot(
            t,
            df["Measurement_Std_MM"],
            label="Adaptive measurement σ",
            alpha=0.8
        )

        axes[4].axhline(
            KF_MAX_POSITION_STD_MM,
            linestyle="--",
            label="Command uncertainty limit"
        )

        axes[4].set_title("Tracking Uncertainty")
        axes[4].set_xlabel("Time since first sample (s)")
        axes[4].set_ylabel("Uncertainty (mm)")
        axes[4].legend()
        axes[4].grid(True)

        plt.tight_layout()
        plt.savefig(plot_filepath)
        plt.close()

        print(
            f"[INFO] Saved run plot to {plot_filepath}"
        )

    except Exception as e:
        print(
            f"[WARN] Could not generate plot: {e}"
        )


# ==================== CAMERA ====================

class CameraStream:
    def __init__(self, src=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(src)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS_REQUEST)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, CAMERA_BUFFER_SIZE)

        if not self.cap.isOpened():
            raise RuntimeError("Camera unavailable")

        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.actual_width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.actual_height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        print(
            f"[CAMERA] Requested {CAMERA_FPS_REQUEST} FPS at "
            f"{WIDTH}x{HEIGHT}; reported mode is "
            f"{self.actual_width}x{self.actual_height} at "
            f"{self.actual_fps:.1f} FPS."
        )

        print(
            f"[CAMERA] Requested capture buffer size: "
            f"{CAMERA_BUFFER_SIZE} frame(s)."
        )

        ok, self.frame = self.cap.read()

        if not ok:
            raise RuntimeError("Initial camera read failed")

        self.lock = threading.Lock()
        self.stopped = False
        self.frame_id = 0

    def start(self):
        threading.Thread(
            target=self.update,
            daemon=True
        ).start()

        return self

    def update(self):
        while not self.stopped:
            ok, frame = self.cap.read()

            if ok:
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.frame.copy(), self.frame_id

    def stop(self):
        self.stopped = True
        self.cap.release()


# ==================== IMPROVED KALMAN FILTER ====================

class BallKalman:
    """Adaptive constant-velocity Kalman filter: state [x, y, vx, vy]."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.X = np.zeros(4, dtype=float)

        self.P = np.diag([
            KF_MEAS_STD_MM**2,
            KF_MEAS_STD_MM**2,
            KF_INIT_VEL_STD**2,
            KF_INIT_VEL_STD**2
        ])

        self.t = None
        self.initialized = False

        self.last_measurement_std = KF_MEAS_STD_MM
        self.last_position_std = KF_MEAS_STD_MM
        self.last_velocity_std = KF_INIT_VEL_STD
        self.last_innovation_d2 = np.nan
        self.last_process_scale = 1.0
        self.last_quality = 1.0

    @staticmethod
    def _quality_to_measurement_std(quality):
        q = float(np.clip(quality, 0.15, 1.0))
        sigma = KF_MEAS_STD_MM / np.sqrt(q)

        return float(
            np.clip(
                sigma,
                KF_MEAS_STD_MIN_MM,
                KF_MEAS_STD_MAX_MM
            )
        )

    def position_std(self):
        return float(
            np.sqrt(
                max(
                    self.P[0, 0],
                    self.P[1, 1],
                    0.0
                )
            )
        )

    def velocity_std(self):
        return float(
            np.sqrt(
                max(
                    self.P[2, 2],
                    self.P[3, 3],
                    0.0
                )
            )
        )

    def update(self, x, y, t, quality=1.0):
        if not np.isfinite(x) or not np.isfinite(y):
            return False

        z = np.array([x, y], dtype=float)

        quality = float(np.clip(quality, 0.1, 1.0))
        meas_std = self._quality_to_measurement_std(quality)
        R = np.eye(2) * meas_std**2

        self.last_measurement_std = meas_std
        self.last_quality = quality

        if not self.initialized:
            self.X[:2] = z
            self.P[:2, :2] = R
            self.t = t
            self.initialized = True

            self.last_position_std = self.position_std()
            self.last_velocity_std = self.velocity_std()
            self.last_innovation_d2 = 0.0
            self.last_process_scale = 1.0

            return True

        dt = float(np.clip(t - self.t, 0.001, 0.2))

        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        G = np.array([
            [dt**2 / 2, 0],
            [0, dt**2 / 2],
            [dt, 0],
            [0, dt]
        ], dtype=float)

        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        xp = F @ self.X
        innovation = z - H @ xp

        Q_base = (
            G
            @ (np.eye(2) * KF_ACCEL_STD**2)
            @ G.T
        )

        Pp_base = F @ self.P @ F.T + Q_base
        S_base = H @ Pp_base @ H.T + R

        try:
            S_base_inv = np.linalg.pinv(S_base)
            d2_base = float(innovation @ (S_base_inv @ innovation))
        except np.linalg.LinAlgError:
            return False

        speed = float(np.linalg.norm(self.X[2:]))
        dynamic_scale = 1.0 + 0.35 * np.clip(speed / 500.0, 0.0, 2.5)

        process_scale = float(
            np.clip(
                np.sqrt(max(d2_base, 1.0) / 4.0),
                1.0,
                KF_ACCEL_SCALE_MAX
            )
            * dynamic_scale
        )

        Q = Q_base * process_scale
        Pp = F @ self.P @ F.T + Q
        S = H @ Pp @ H.T + R

        try:
            S_inv = np.linalg.pinv(S)
            d2 = float(innovation @ (S_inv @ innovation))
        except np.linalg.LinAlgError:
            return False

        self.last_innovation_d2 = d2
        self.last_process_scale = process_scale

        if d2 > KF_GATE:
            return False

        K = (Pp @ H.T) @ S_inv

        self.X = xp + K @ innovation

        I_KH = np.eye(4) - K @ H

        self.P = (
            I_KH @ Pp @ I_KH.T
            + K @ R @ K.T
        )

        self.P = (self.P + self.P.T) / 2
        self.t = t

        self.last_position_std = self.position_std()
        self.last_velocity_std = self.velocity_std()

        return True

    def position(self):
        return float(self.X[0]), float(self.X[1])

    def predict_position(self, t):
        dt = (
            max(0.0, t - self.t)
            if self.initialized
            else 0.0
        )

        p = self.X[:2] + self.X[2:] * dt

        return float(p[0]), float(p[1])

# ==================== VIDEO RECORDER ====================

class VideoRecorder(threading.Thread):
    def __init__(self, camera, path, fps=VIDEO_FPS):
        super().__init__(daemon=True)

        self.camera = camera
        self.path = path
        self.fps = fps

        frame, _ = camera.read()
        h, w = frame.shape[:2]

        self.writer = cv2.VideoWriter(
            path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h)
        )

        self.ok = self.writer.isOpened()

        if not self.ok:
            print(
                "[WARN] Could not open video writer; video will not be saved"
            )

        self.lock = threading.Lock()
        self.overlay = {}
        self.running = True
        self.frames_written = 0
        self.t_start = None

    def start_recording(self):
        self.start()
        return self

    def set_overlay(self, **kw):
        with self.lock:
            self.overlay = kw

    def _draw(self, frame):
        with self.lock:
            o = dict(self.overlay)

        box = o.get("box")
        center = o.get("center")

        if box:
            cv2.rectangle(
                frame,
                (box[0], box[1]),
                (box[2], box[3]),
                (0, 255, 0),
                2
            )

        if center:
            cv2.circle(
                frame,
                center,
                5,
                (0, 0, 255),
                -1
            )

        detected = o.get("detected", False)

        cv2.putText(
            frame,
            "BALL TRACKED" if detected else "SEARCHING",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if detected else (0, 0, 255),
            2
        )

        target = o.get("target")

        if target:
            cv2.putText(
                frame,
                f"Position: X={target[0]:.1f} Y={target[1]:.1f} mm",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

        velocity = o.get("velocity")

        if velocity is not None:
            vx, vy = velocity

            cv2.putText(
                frame,
                f"Velocity: Vx={vx:.1f} Vy={vy:.1f} mm/s",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Speed: {np.hypot(vx, vy):.1f} mm/s",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        position_std = o.get("position_std")

        if position_std is not None:
            cv2.putText(
                frame,
                f"Position uncertainty: +/-{position_std:.1f} mm",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2
            )

        workspace_label = o.get("workspace_label")

        if workspace_label:
            workspace_color = o.get(
                "workspace_color",
                (0, 0, 255)
            )

            cv2.putText(
                frame,
                workspace_label,
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                workspace_color,
                2
            )

    def run(self):
        if not self.ok:
            return

        self.t_start = time.perf_counter()

        while self.running:
            due = (
                int(
                    (time.perf_counter() - self.t_start)
                    * self.fps
                )
                + 1
                - self.frames_written
            )

            if due <= 0:
                time.sleep(0.002)
                continue

            frame, _ = self.camera.read()
            self._draw(frame)

            for _ in range(due):
                self.writer.write(frame)

            self.frames_written += due

    def stop(self):
        self.running = False

        if self.is_alive():
            self.join(timeout=2)

        if self.ok:
            self.writer.release()

            print(
                f"[INFO] Saved video to {self.path} "
                f"({self.frames_written} frames, "
                f"{self.frames_written / self.fps:.1f}s)"
            )


# ==================== SIX-POINT CALIBRATION ====================

def mouse_click(event, x, y, flags, param):
    if (
        event == cv2.EVENT_LBUTTONDOWN
        and len(pixel_points) < CALIBRATION_POINT_COUNT
    ):
        pixel_points.append([x, y])

        idx = len(pixel_points)
        wx, wy = WORLD_POINTS[idx - 1]

        print(
            f"Point {idx}/{CALIBRATION_POINT_COUNT}: "
            f"pixel=({x}, {y}) "
            f"-> robot=({wx:.3f}, {wy:.3f}) mm"
        )


def valid_matrix(M):
    return (
        M is not None
        and M.shape == (2, 3)
        and np.isfinite(M).all()
        and abs(np.linalg.det(M[:, :2])) > 1e-10
    )


def fit_affine_least_squares(image_points, world_points):
    image_points = np.asarray(
        image_points,
        dtype=np.float64
    )

    world_points = np.asarray(
        world_points,
        dtype=np.float64
    )

    if image_points.shape != (CALIBRATION_POINT_COUNT, 2):
        raise ValueError(
            f"Expected {CALIBRATION_POINT_COUNT} image points"
        )

    if world_points.shape != (CALIBRATION_POINT_COUNT, 2):
        raise ValueError(
            f"Expected {CALIBRATION_POINT_COUNT} world points"
        )

    A = np.column_stack((
        image_points,
        np.ones(len(image_points))
    ))

    if np.linalg.matrix_rank(A) < 3:
        raise ValueError(
            "Calibration points are collinear or poorly distributed in the image"
        )

    coeff, _, _, _ = np.linalg.lstsq(
        A,
        world_points,
        rcond=None
    )

    M = coeff.T.astype(np.float64)
    predicted = A @ coeff

    errors = np.linalg.norm(
        predicted - world_points,
        axis=1
    )

    return M, errors


def run_calibration():
    global pixel_points

    pixel_points = []

    cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Calibration camera unavailable")

    print(
        f"Click the SIX calibration stickers in the supplied order "
        f"(1 to {CALIBRATION_POINT_COUNT}). R resets; Q cancels."
    )

    print(
        f"Calibration XY points are on the object plane at "
        f"approximately Z={CALIBRATION_PLANE_Z:.1f} mm; "
        f"the end effector will track at Z={TRACK_Z:.1f} mm."
    )

    print(
        "Keep the camera position and lens settings unchanged after calibration."
    )

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_click)

    M = None

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                continue

            for i, p in enumerate(pixel_points):
                color = (
                    (0, 255, 0)
                    if i < 2
                    else (255, 0, 0)
                    if i < 4
                    else (0, 255, 255)
                )

                cv2.circle(frame, tuple(p), 7, color, -1)

                cv2.putText(
                    frame,
                    f"P{i+1}",
                    (p[0] + 10, p[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            prompt = (
                f"Click sticker "
                f"{len(pixel_points)+1}/{CALIBRATION_POINT_COUNT}"
            )

            if len(pixel_points) < CALIBRATION_POINT_COUNT:
                wx, wy = WORLD_POINTS[len(pixel_points)]

                prompt += (
                    f"  Robot XY=({wx:.1f}, {wy:.1f}) mm"
                )
            else:
                prompt = "Six points captured - fitting calibration"

            cv2.putText(
                frame,
                prompt,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2
            )

            cv2.imshow("Calibration", frame)

            k = cv2.waitKey(1) & 0xFF

            if k == ord("q"):
                break

            if k == ord("r"):
                pixel_points = []
                print("Calibration points reset.")

            if len(pixel_points) == CALIBRATION_POINT_COUNT:
                try:
                    M, errors = fit_affine_least_squares(
                        pixel_points,
                        WORLD_POINTS
                    )

                    if not valid_matrix(M):
                        raise ValueError(
                            "Fitted affine matrix is invalid"
                        )

                    rms = float(
                        np.sqrt(np.mean(errors ** 2))
                    )

                    max_error = float(np.max(errors))

                    print("\nCalibration residuals:")

                    for i, err in enumerate(errors, 1):
                        print(f"  Point {i}: {err:.2f} mm")

                    print(
                        f"RMS error: {rms:.2f} mm; "
                        f"maximum error: {max_error:.2f} mm"
                    )

                    if rms > 10.0 or max_error > 20.0:
                        print(
                            "[WARNING] Calibration residual is high; "
                            "check sticker clicks and point order."
                        )

                    np.save(MATRIX_FILENAME, M)

                    print(f"Calibration saved: {MATRIX_FILENAME}")
                    print("Pixel-to-world affine matrix:")
                    print(M)

                except (ValueError, np.linalg.LinAlgError) as exc:
                    print(f"[ERROR] Calibration failed: {exc}")
                    M = None

                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    return M


def load_calibration():
    if os.path.exists(MATRIX_FILENAME):
        try:
            M = np.load(MATRIX_FILENAME)

            if (
                valid_matrix(M)
                and input(
                    "Recalibrate six stickers? (y/n): "
                ).strip().lower() != "y"
            ):
                return M

        except (OSError, ValueError):
            pass

    return run_calibration()


def pixel_to_world(u, v, M):
    p = cv2.transform(
        np.array([[[u, v]]], np.float32),
        M.astype(np.float32)
    )[0, 0]

    return float(p[0]), float(p[1])


# ==================== DOBOT CONTROLLER ====================

class DobotMG400Controller:
    def __init__(self, ip=ROBOT_IP):
        self.ip = ip

        self.dash_sock = None
        self.move_sock = None
        self.feed_sock = None

        self.connected = False
        self.receiver_running = False
        self.error = False

        self.send_lock = threading.Lock()
        self.dash_lock = threading.Lock()

        self.receiver_thread = None
        self.feed_thread = None

        self.last_error = ""

        self.actual_x = 0.0
        self.actual_y = 0.0
        self.actual_z = 0.0

        self.feed_time = 0.0

    def dashboard_command(self, command, quiet=False):
        with self.dash_lock:
            self.dash_sock.sendall(
                (command + "\r\n").encode("ascii")
            )

            response = self.dash_sock.recv(4096)

        if not response:
            raise ConnectionError("Dashboard disconnected")

        response = response.decode(
            errors="replace"
        ).strip()

        if not quiet:
            print(f"[DASHBOARD] {command} -> {response}")

        return response

    def clear_and_enable(self):
        print("[INFO] Clearing robot errors...")
        clear = self.dashboard_command("ClearError()")

        time.sleep(0.3)

        print("[INFO] Enabling robot...")
        enable = self.dashboard_command("EnableRobot()")

        time.sleep(0.5)

        print(
            f"[INFO] ClearError: {clear} | "
            f"EnableRobot: {enable}"
        )

    def configure_speed(self):
        for cmd in (
            f"SpeedFactor({ARM_SPEED_PERCENT})",
            f"AccL({ARM_ACCEL_PERCENT})",
            f"SpeedL({ARM_SPEED_PERCENT})"
        ):
            try:
                self.dashboard_command(cmd)
            except Exception as e:
                print(f"[WARN] {cmd} failed: {e}")

    def recover(self):
        t0 = time.perf_counter()

        log_event("recover_start", self.last_error)

        try:
            self.dashboard_command("GetErrorID()")
            self.clear_and_enable()
        except Exception as e:
            log_event("recover_failed", e)

        self.error = False

        log_event(
            "recover_end",
            f"{time.perf_counter() - t0:.2f}s"
        )

    def connect(self):
        print(f"[INFO] Connecting to MG400 at {self.ip}...")

        try:
            self.dash_sock = socket.create_connection(
                (self.ip, DASH_PORT),
                timeout=3
            )

            self.dash_sock.settimeout(3)

            self.dash_sock.setsockopt(
                socket.IPPROTO_TCP,
                socket.TCP_NODELAY,
                1
            )

            print("[INFO] Running Auto-Clear & Enable...")
            self.clear_and_enable()
            self.configure_speed()

            self.move_sock = socket.create_connection(
                (self.ip, MOVE_PORT),
                timeout=3
            )

            self.move_sock.settimeout(0.2)

            self.move_sock.setsockopt(
                socket.IPPROTO_TCP,
                socket.TCP_NODELAY,
                1
            )

            self.feed_sock = socket.create_connection(
                (self.ip, FEED_PORT),
                timeout=3
            )

            self.feed_sock.settimeout(0.2)

            self.feed_sock.setsockopt(
                socket.IPPROTO_TCP,
                socket.TCP_NODELAY,
                1
            )

            self.feed_sock.setsockopt(
                socket.SOL_SOCKET,
                socket.SO_RCVBUF,
                1440 * 8
            )

            self.receiver_running = True

            self.receiver_thread = threading.Thread(
                target=self.receive_motion,
                daemon=True
            )

            self.receiver_thread.start()

            self.feed_thread = threading.Thread(
                target=self.receive_feedback,
                daemon=True
            )

            self.feed_thread.start()

            self.connected = True

            print(
                "[SUCCESS] MG400 connected "
                "(including real-time feedback port)"
            )

        except Exception:
            self.close()
            raise

    def receive_motion(self):
        buf = ""

        while self.receiver_running:
            try:
                data = self.move_sock.recv(4096)

                if not data:
                    self.connected = False
                    print("[ERROR] Motion socket disconnected")
                    break

                buf += data.decode(errors="replace")

                *complete, buf = buf.split(";")

                for line in complete:
                    line = line.strip()

                    if not line:
                        continue

                    if VERBOSE:
                        print("[MOTION RX]", line)

                    if line.split(",", 1)[0].strip() != "0":
                        self.last_error = line
                        self.error = True
                        log_event("motion_error", line)

            except socket.timeout:
                continue

            except OSError as e:
                if self.receiver_running:
                    print("[MOTION RX ERROR]", e)

                self.connected = False
                break

    def receive_feedback(self):
        FEED_PACKET_SIZE = 1440
        COEF_OFFSET = 624

        buffer = b""

        while self.receiver_running and self.feed_sock:
            try:
                packet = self.feed_sock.recv(4096)

                if not packet:
                    break

                buffer += packet

                n = len(buffer) // FEED_PACKET_SIZE

                if n == 0:
                    continue

                start = (n - 1) * FEED_PACKET_SIZE

                coords = struct.unpack_from(
                    "<6d",
                    buffer,
                    start + COEF_OFFSET
                )

                buffer = buffer[n * FEED_PACKET_SIZE:]

                if np.isfinite(coords[:3]).all():
                    (
                        self.actual_x,
                        self.actual_y,
                        self.actual_z
                    ) = map(float, coords[:3])

                    self.feed_time = time.perf_counter()

            except socket.timeout:
                continue

            except Exception:
                time.sleep(0.01)

    def go_home(self):
        if not self.connected:
            raise ConnectionError("Robot connection lost")

        t0 = time.perf_counter()

        while (
            self.feed_time == 0.0
            and time.perf_counter() - t0 < 3
        ):
            time.sleep(0.01)

        if self.feed_time == 0.0:
            raise RuntimeError(
                "No feedback from robot; cannot verify homing"
            )

        j1, j2, j3, j4 = HOME_JOINTS

        print(
            f"[INFO] Homing to joints "
            f"J1={j1} J2={j2} J3={j3} J4={j4} ..."
        )

        with self.send_lock:
            self.move_sock.sendall(
                (
                    f"JointMovJ("
                    f"{j1:.2f},{j2:.2f},"
                    f"{j3:.2f},{j4:.2f})\r\n"
                ).encode("ascii")
            )

        log_event(
            "homing_start",
            f"joints={j1},{j2},{j3},{j4}"
        )

        if HOME_POSE is None:
            return self._wait_until_settled()

        x, y, z, r = HOME_POSE

        t0 = time.perf_counter()

        while time.perf_counter() - t0 < HOME_TIMEOUT:
            if self.error:
                raise RuntimeError(
                    f"Robot error while homing: {self.last_error}"
                )

            dist = np.linalg.norm([
                self.actual_x - x,
                self.actual_y - y,
                self.actual_z - z
            ])

            if dist <= HOME_TOL_MM:
                time.sleep(HOME_SETTLE)

                log_event(
                    "homing_done",
                    f"{time.perf_counter() - t0:.2f}s"
                )

                print("[SUCCESS] Arm is at home position")
                return

            time.sleep(0.02)

        raise RuntimeError(
            f"Homing timed out after {HOME_TIMEOUT:.0f}s "
            f"(at {self.actual_x:.1f}, "
            f"{self.actual_y:.1f}, "
            f"{self.actual_z:.1f})"
        )

    def _wait_until_settled(self):
        t_start = time.perf_counter()
        window = []

        while time.perf_counter() - t_start < HOME_TIMEOUT:
            if self.error:
                raise RuntimeError(
                    f"Robot error while homing: {self.last_error}"
                )

            now = time.perf_counter()

            window.append((
                now,
                self.actual_x,
                self.actual_y,
                self.actual_z
            ))

            window = [
                w for w in window
                if now - w[0] <= HOME_SETTLE_WINDOW
            ]

            fresh = now - self.feed_time < 0.1

            if (
                fresh
                and now - t_start >= HOME_MIN_WAIT
                and window[-1][0] - window[0][0]
                >= 0.9 * HOME_SETTLE_WINDOW
            ):
                spread = max(
                    np.ptp([w[i] for w in window])
                    for i in (1, 2, 3)
                )

                if spread < HOME_SETTLE_MM:
                    log_event(
                        "homing_done",
                        f"{now - t_start:.2f}s at "
                        f"{self.actual_x:.1f},"
                        f"{self.actual_y:.1f},"
                        f"{self.actual_z:.1f}"
                    )

                    print(
                        "[SUCCESS] Arm is at home position "
                        f"(X={self.actual_x:.1f} "
                        f"Y={self.actual_y:.1f} "
                        f"Z={self.actual_z:.1f})"
                    )

                    return

            time.sleep(0.02)

        raise RuntimeError(
            f"Homing did not settle within {HOME_TIMEOUT:.0f}s "
            f"(at {self.actual_x:.1f}, "
            f"{self.actual_y:.1f}, "
            f"{self.actual_z:.1f})"
        )

    def movl(self, x, y, z, r=0.0):
        if not self.connected:
            raise ConnectionError("Robot connection lost")

        if not np.isfinite([x, y, z, r]).all():
            raise ValueError("Invalid coordinates")

        cmd = (
            f"MovL("
            f"{x:.2f},{y:.2f},"
            f"{z:.2f},{r:.2f},"
            f"SpeedL={ARM_SPEED_PERCENT},"
            f"AccL={ARM_ACCEL_PERCENT},"
            f"CP={CONTINUOUS_PATH_PERCENT})\r\n"
        )

        with self.send_lock:
            if not self.connected:
                raise ConnectionError("Robot connection lost")

            self.move_sock.sendall(cmd.encode("ascii"))

        if VERBOSE:
            print("[TX]", cmd.strip())

    def servo_p(self, x, y, z, r=0.0):
        if not self.connected:
            raise ConnectionError("Robot connection lost")

        if not np.isfinite([x, y, z, r]).all():
            raise ValueError("Invalid servo coordinates")

        cmd = f"ServoP({x:.2f},{y:.2f},{z:.2f},{r:.2f})\r\n"

        with self.send_lock:
            if not self.connected:
                raise ConnectionError("Robot connection lost")

            self.move_sock.sendall(cmd.encode("ascii"))

        if VERBOSE:
            print("[TX]", cmd.strip())

    def close(self):
        self.receiver_running = False
        self.connected = False

        for s in (
            self.feed_sock,
            self.move_sock,
            self.dash_sock
        ):
            if s:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

                try:
                    s.close()
                except OSError:
                    pass

        if self.receiver_thread and self.receiver_thread.is_alive():
            self.receiver_thread.join(timeout=1)

        if self.feed_thread and self.feed_thread.is_alive():
            self.feed_thread.join(timeout=1)

        self.feed_sock = None
        self.move_sock = None
        self.dash_sock = None

        print("[INFO] Robot sockets closed")


# ==================== MOTION WORKER ====================

class MotionWorker(threading.Thread):
    def __init__(self, robot):
        super().__init__(daemon=True)

        self.robot = robot
        self.lock = threading.Lock()

        self.target = None
        self.target_time = 0.0

        self.sent = None
        self.sent_time = 0.0
        self.sent_id = 0

        self.running = True
        self.last_recover = 0.0

        self.last_workspace_state = None

    def set_target(self, x, y):
        with self.lock:
            self.target = (float(x), float(y))
            self.target_time = time.perf_counter()

    def clear_target(self):
        with self.lock:
            self.target = None
            self.target_time = 0.0

    def last_command(self):
        with self.lock:
            return self.sent_id, self.sent

    def stop(self):
        self.running = False

    def run(self):
        r = self.robot

        next_tick = time.perf_counter()
        tick = 1.0 / SERVO_COMMAND_HZ

        while self.running:
            next_tick += tick

            delay = next_tick - time.perf_counter()

            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()

            if not r.connected:
                continue

            now = time.perf_counter()

            if r.error:
                if now - self.last_recover >= RECOVER_COOLDOWN:
                    self.last_recover = now
                    r.recover()

                    with self.lock:
                        self.sent = None

                continue

            with self.lock:
                tgt = self.target
                tgt_time = self.target_time

            target_fresh = (
                tgt is not None
                and now - tgt_time <= TARGET_MAX_AGE
            )

            if target_fresh:
                allowed, reason = workspace_command_check(r, tgt)
            else:
                reason = "STALE_TARGET"
                allowed = False

            if not allowed:
                if self.last_workspace_state != reason:
                    target_label = (
                        f"({tgt[0]:.1f},{tgt[1]:.1f})"
                        if tgt is not None
                        else "none"
                    )
                    log_event(
                        "workspace_motion_blocked",
                        f"reason={reason}, "
                        f"TCP=({r.actual_x:.1f},{r.actual_y:.1f}), "
                        f"target={target_label}"
                    )

                self.last_workspace_state = reason
                if (
                    r.feed_time <= 0
                    or now - r.feed_time > 0.1
                ):
                    continue

                tgt = (r.actual_x, r.actual_y)
                hold_allowed, _ = workspace_command_check(r, tgt)

                if not hold_allowed:
                    continue
            else:
                if self.last_workspace_state != "SAFE":
                    log_event(
                        "workspace_tracking_resumed",
                        f"target=({tgt[0]:.1f},{tgt[1]:.1f})"
                    )

                self.last_workspace_state = "SAFE"

            try:
                r.servo_p(tgt[0], tgt[1], TRACK_Z)

            except (
                ValueError,
                ConnectionError,
                OSError
            ) as e:
                log_event("servo_target_rejected", e)
                continue

            with self.lock:
                self.sent = tgt
                self.sent_time = now
                self.sent_id += 1


# ==================== COLOUR DETECTION ====================

def green_mask(img):
    img = cv2.GaussianBlur(img, (5, 5), 0)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array(GREEN_HSV_LOW, np.uint8),
        np.array(GREEN_HSV_HIGH, np.uint8)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )


def _best_green_blob(img, ox, oy):
    contours, _ = cv2.findContours(
        green_mask(img),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best = None
    best_score = 0.0
    best_circ = 0.0

    for c in contours:
        area = cv2.contourArea(c)

        if area < COLOR_MIN_AREA_PX or area > COLOR_MAX_AREA_PX:
            continue

        perim = cv2.arcLength(c, True)

        circ = (
            4 * np.pi * area / (perim * perim)
            if perim > 0
            else 0.0
        )

        if circ < COLOR_MIN_CIRCULARITY:
            continue

        if area * circ > best_score:
            best = c
            best_score = area * circ
            best_circ = circ

    if best is None:
        return None

    bx, by, bw, bh = cv2.boundingRect(best)

    return (
        ox + bx + bw // 2,
        oy + by + bh // 2,
        ox + bx,
        oy + by,
        ox + bx + bw,
        oy + by + bh,
        best_circ,
        "color"
    )


def detect_ball(frame, previous=None, since_seen=0.0):
    h, w = frame.shape[:2]
    regions = []

    if previous is not None:
        r = int(
            LOCK_RADIUS_PX
            + LOCK_RADIUS_GROWTH_PX_S * since_seen
        )

        regions.append((
            max(0, previous[0] - r),
            max(0, previous[1] - r),
            min(w, previous[0] + r),
            min(h, previous[1] + r)
        ))

    regions.append((0, 0, w, h))

    for x0, y0, x1, y1 in regions:
        if x1 <= x0 or y1 <= y0:
            continue

        hit = _best_green_blob(
            frame[y0:y1, x0:x1],
            x0,
            y0
        )

        if hit:
            return hit

    return None


# ==================== MAIN ====================

def main():
    robot = None
    camera = None
    worker = None
    recorder = None

    # Tracks how long the robot has continuously remained within
    # STOP_DISTANCE_MM of the Kalman-filtered target.
    stop_condition_start = None

    try:
        M = load_calibration()

        if M is None:
            print("[ERROR] Calibration failed")
            return

        camera = CameraStream().start()
        time.sleep(0.5)

        robot = DobotMG400Controller()
        robot.connect()
        robot.go_home()

        worker = MotionWorker(robot)
        worker.start()

        print(
            f"[INFO] Tracking plane Z={CALIBRATION_PLANE_Z:.1f} mm; "
            f"end-effector command height Z={TRACK_Z:.1f} mm."
        )

        print(
            "[INFO] Safe workspace is the polygon formed by the six calibration points."
        )

        print(
            f"[INFO] Workspace inward margin: {WORKSPACE_MARGIN_MM:.1f} mm."
        )

        print(
            "[INFO] Ball tracking continues outside the workspace; "
            "movement commands are blocked there."
        )

        print("[INFO] No separate rectangular XY or radial limits are applied.")

        print(f"[INFO] Data will be saved in: {folder_path}")

        print(
            "[INFO] Data logging and video will start "
            "when the ball is first detected."
        )

        print(
            f"[INFO] End condition: robot must remain within "
            f"{STOP_DISTANCE_MM:.1f} mm of the target for "
            f"{STOP_DURATION_S:.1f} continuous seconds."
        )

        kf = BallKalman()

        previous_center = None
        last_seen = 0.0

        frame_id_last = -1
        prev_frame_t = time.perf_counter()

        fps_start = time.perf_counter()
        fps_count = 0
        fps = 0.0

        following = False

        while True:
            frame, frame_id = camera.read()

            if frame_id == frame_id_last:
                time.sleep(0.001)
                continue

            frame_id_last = frame_id

            now = time.perf_counter()

            loop_dt = now - prev_frame_t
            prev_frame_t = now

            if following and loop_dt > 0.15:
                log_event(
                    "loop_stall",
                    f"{loop_dt * 1000:.0f} ms"
                )

            detection = detect_ball(
                frame,
                previous_center,
                now - last_seen
            )

            target = None
            detected = False
            box = None
            center = None

            raw_ball_x = np.nan
            raw_ball_y = np.nan

            if detection:
                (
                    u,
                    v,
                    x1,
                    y1,
                    x2,
                    y2,
                    conf,
                    src
                ) = detection

                box = (x1, y1, x2, y2)
                center = (u, v)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (u, v),
                    5,
                    (0, 0, 255),
                    -1
                )

                x, y = pixel_to_world(u, v, M)

                raw_ball_x = x
                raw_ball_y = y

                px, py = (
                    kf.predict_position(now)
                    if kf.initialized
                    else (x, y)
                )

                if (
                    np.hypot(x - px, y - py) <= MAX_JUMP_MM
                    and kf.update(x, y, now, quality=conf)
                ):
                    fx, fy = kf.position()
                    position_std = kf.position_std()

                    if position_std <= KF_MAX_POSITION_STD_MM:
                        target = (fx, fy)
                        detected = True

                        previous_center = (u, v)
                        last_seen = now

            if not detected and now - last_seen > 0.25:
                kf.reset()

            if not detected and now - last_seen > LOST_HOLD_S:
                previous_center = None

            # Workspace status is checked independently of detection.
            workspace_label = "NO VALID TARGET"
            workspace_color = (0, 0, 255)

            target_inside = False

            tcp_inside = inside_safe_workspace(
                robot.actual_x,
                robot.actual_y
            )

            path_inside = False
            motion_allowed = False
            workspace_reason = "NO_VALID_TARGET"

            # Default to resetting the end-condition timer unless
            # every required condition is valid in this frame.
            stop_condition_valid = False
            current_distance = np.nan

            if detected:
                target_inside = inside_safe_workspace(
                    target[0],
                    target[1]
                )

                path_inside = segment_inside_safe_workspace(
                    robot.actual_x,
                    robot.actual_y,
                    target[0],
                    target[1]
                )

                motion_allowed, workspace_reason = (
                    workspace_command_check(robot, target)
                )

                if motion_allowed:
                    workspace_label = "SAFE WORKSPACE - MOTION ALLOWED"
                    workspace_color = (0, 255, 0)
                else:
                    workspace_label = (
                        f"MOTION BLOCKED: {workspace_reason}"
                    )
                    workspace_color = (0, 0, 255)

                worker.set_target(*target)

                cmd_id, cmd = worker.last_command()

                if not following:
                    following = True

                    log_event(
                        "ball_detected_logging_started",
                        f"ball=({raw_ball_x:.1f},{raw_ball_y:.1f})"
                    )

                    recorder = VideoRecorder(
                        camera,
                        video_filepath
                    ).start_recording()

                tracked_data_log.append([
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    )[:-3],

                    raw_ball_x,
                    raw_ball_y,

                    robot.actual_x,
                    robot.actual_y,
                    robot.actual_z,

                    now,
                    loop_dt * 1000.0,
                    (now - robot.feed_time) * 1000.0,

                    cmd_id,
                    cmd[0] if cmd else np.nan,
                    cmd[1] if cmd else np.nan,

                    kf.X[0],
                    kf.X[1],
                    kf.X[2],
                    kf.X[3],

                    conf,
                    kf.last_measurement_std,
                    kf.position_std(),
                    kf.velocity_std(),
                    kf.last_innovation_d2,
                    kf.last_process_scale,

                    target[0],
                    target[1],

                    target_inside,
                    tcp_inside,
                    path_inside,
                    motion_allowed
                ])

                # ---------------- END CONDITION ----------------

                current_distance = np.hypot(
                    target[0] - robot.actual_x,
                    target[1] - robot.actual_y
                )

                feedback_fresh = (
                    robot.feed_time > 0
                    and now - robot.feed_time <= 0.1
                )

                stop_condition_valid = (
                    detected
                    and target_inside
                    and tcp_inside
                    and feedback_fresh
                    and motion_allowed
                    and current_distance <= STOP_DISTANCE_MM
                )

                if stop_condition_valid:
                    if stop_condition_start is None:
                        stop_condition_start = now

                        log_event(
                            "stop_condition_started",
                            f"distance={current_distance:.2f} mm"
                        )

                    stop_duration = now - stop_condition_start

                    if stop_duration >= STOP_DURATION_S:
                        log_event(
                            "stop_condition_completed",
                            f"distance={current_distance:.2f} mm, "
                            f"duration={stop_duration:.2f} s"
                        )

                        print(
                            f"\n[SUCCESS] Stop condition met: "
                            f"robot remained within "
                            f"{STOP_DISTANCE_MM:.1f} mm of the target "
                            f"for {stop_duration:.2f} seconds."
                        )

                        break

                else:
                    if stop_condition_start is not None:
                        log_event(
                            "stop_condition_reset",
                            f"distance={current_distance:.2f} mm, "
                            f"valid={stop_condition_valid}"
                        )

                    stop_condition_start = None

            else:
                worker.clear_target()

                if stop_condition_start is not None:
                    log_event(
                        "stop_condition_reset",
                        "ball_not_detected"
                    )

                stop_condition_start = None

            # ---------------------------------------------------

            fps_count += 1

            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:
                fps = fps_count / elapsed
                fps_count = 0
                fps_start = time.perf_counter()

            cv2.putText(
                frame,
                "BALL TRACKED" if detected else "SEARCHING",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if detected else (0, 0, 255),
                2
            )

            if target:
                cv2.putText(
                    frame,
                    f"Position: X={target[0]:.1f} "
                    f"Y={target[1]:.1f} mm",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                workspace_label,
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                workspace_color,
                2
            )

            if detected and np.isfinite(current_distance):
                cv2.putText(
                    frame,
                    f"Robot-target distance: {current_distance:.2f} mm",
                    (20, 215),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

            if stop_condition_start is not None:
                stop_elapsed = now - stop_condition_start

                cv2.putText(
                    frame,
                    f"End condition: {stop_elapsed:.1f}/{STOP_DURATION_S:.1f} s",
                    (20, 245),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

            velocity = None

            if kf.initialized:
                vx = float(kf.X[2])
                vy = float(kf.X[3])

                velocity = (vx, vy)

                cv2.putText(
                    frame,
                    f"Velocity: Vx={vx:.1f} Vy={vy:.1f} mm/s",
                    (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Speed: {np.hypot(vx, vy):.1f} mm/s",
                    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Position uncertainty: "
                    f"+/-{kf.position_std():.1f} mm",
                    (20, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 200, 0),
                    2
                )

            cv2.putText(
                frame,
                f"FPS:{fps:.1f}",
                (500, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            if recorder:
                recorder.set_overlay(
                    box=box,
                    center=center,
                    detected=detected,
                    target=target,
                    velocity=velocity,
                    position_std=(
                        kf.position_std()
                        if kf.initialized
                        else None
                    ),
                    workspace_label=workspace_label,
                    workspace_color=workspace_color
                )

            if SHOW_MASK:
                cv2.imshow("Green mask", green_mask(frame))

            cv2.imshow("MG400 Ball Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")

    except Exception as e:
        print(f"[FATAL ERROR] {e}")

    finally:
        if worker:
            worker.stop()
            worker.join(timeout=1)

        if recorder:
            recorder.stop()

        save_and_plot_data()

        if camera:
            camera.stop()

        cv2.destroyAllWindows()

        if robot:
            robot.close()


if __name__ == "__main__":
    main()
