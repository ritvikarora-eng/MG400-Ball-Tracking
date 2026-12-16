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
MATRIX_FILENAME = "affine_matrix.npy"

TRACK_Z = -83.0
CALIBRATION_PLANE_Z = -164.0
MIN_MOVE_THRESHOLD_MM = 2.0
MAX_JUMP_MM = 80.0

CAMERA_INDEX, WIDTH, HEIGHT = 0, 640, 480

# ---------------- safe workspace ----------------

WORLD_POINTS = np.array([
    [87.803, -279.773],
    [268.444, -313.083],
    [382.865, -173.320],
    [401.070, 75.258],
    [289.752, 240.377],
    [78.537, 320.845]
], dtype=np.float32)

WORKSPACE_MARGIN_MM = 10.0
WORKSPACE_PATH_SAMPLE_MM = 5.0
FEEDBACK_MAX_AGE = 0.10

WORKSPACE_POLYGON = WORLD_POINTS.reshape((-1, 1, 2))

# Stop only after remaining within 5 mm continuously for 5 seconds.
STOP_DISTANCE_MM = 5.0
STOP_DURATION_S = 5.0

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

ARM_SPEED_PERCENT = 80
ARRIVE_MM = 15.0
MAX_MOVE_WAIT = 1.5
MIN_SEND_INTERVAL = 0.03
TARGET_MAX_AGE = 0.30
WORKER_HZ = 200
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

pixel_points = []

# ==================== RUN FILE PATHS ====================

desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
folder_path = os.path.join(desktop_path, "week13")
os.makedirs(folder_path, exist_ok=True)

run_timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

excel_filepath = os.path.join(
    folder_path, f"raw_tracking_data_{run_timestamp_str}.xlsx"
)
plot_filepath = os.path.join(
    folder_path, f"raw_tracking_lag_plot_{run_timestamp_str}.png"
)
video_filepath = os.path.join(
    folder_path, f"raw_tracking_video_{run_timestamp_str}.mp4"
)

VIDEO_FPS = 30

tracked_data_log = []
event_log = []


def log_event(name, detail=""):
    event_log.append([
        time.perf_counter(),
        name,
        str(detail)
    ])
    print(f"[EVENT] {name} {detail}")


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
    "Target_X",
    "Target_Y",
    "Workspace_Target_Inside",
    "Workspace_TCP_Inside",
    "Workspace_Path_Inside",
    "Workspace_Feedback_Fresh",
    "Workspace_Command_Allowed",
    "Workspace_Status"
]


def save_and_plot_data():
    if not tracked_data_log:
        print("[INFO] No data logged during this run.")
        return

    df = pd.DataFrame(tracked_data_log, columns=LOG_COLUMNS)

    with pd.ExcelWriter(excel_filepath) as writer:
        df.to_excel(writer, sheet_name="Measurements", index=False)

        pd.DataFrame(
            event_log,
            columns=["T_Mono_s", "Event", "Detail"]
        ).to_excel(writer, sheet_name="Events", index=False)

    print(f"[INFO] Saved run data to {excel_filepath}")

    try:
        df["Lag_Distance_MM"] = np.hypot(
            df["Ball_Raw_X"] - df["Robot_Actual_X"],
            df["Ball_Raw_Y"] - df["Robot_Actual_Y"]
        )

        t = df["T_Mono_s"] - df["T_Mono_s"].iloc[0]

        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

        axes[0].plot(
            t, df["Ball_Raw_X"],
            label="Ball Raw X",
            alpha=0.8
        )
        axes[0].plot(
            t, df["Robot_Actual_X"],
            label="Robot Actual X",
            linestyle="--",
            alpha=0.8
        )
        axes[0].set_title("X Position: Ball vs Robot")
        axes[0].set_ylabel("X Position (mm)")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(
            t, df["Ball_Raw_Y"],
            label="Ball Raw Y",
            alpha=0.8
        )
        axes[1].plot(
            t, df["Robot_Actual_Y"],
            label="Robot Actual Y",
            linestyle="--",
            alpha=0.8
        )
        axes[1].set_title("Y Position: Ball vs Robot")
        axes[1].set_ylabel("Y Position (mm)")
        axes[1].legend()
        axes[1].grid(True)

        axes[2].plot(
            t,
            df["Lag_Distance_MM"],
            label="XY Position Difference",
            alpha=0.8
        )
        axes[2].set_title("Ball-to-Robot XY Position Difference")
        axes[2].set_xlabel("Time since first sample (s)")
        axes[2].set_ylabel("Distance (mm)")
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        plt.savefig(plot_filepath)
        plt.close()

        print(f"[INFO] Saved run plot to {plot_filepath}")

    except Exception as e:
        print(f"[WARN] Could not generate plot: {e}")


# ==================== WORKSPACE CHECKS ====================

def inside_safe_workspace(x, y, margin=WORKSPACE_MARGIN_MM):
    if not np.isfinite([x, y]).all():
        return False

    distance = cv2.pointPolygonTest(
        WORKSPACE_POLYGON,
        (float(x), float(y)),
        True
    )

    return distance >= margin


def segment_inside_safe_workspace(
    x1, y1, x2, y2,
    margin=WORKSPACE_MARGIN_MM
):
    distance = np.hypot(x2 - x1, y2 - y1)

    samples = max(
        2,
        int(np.ceil(distance / WORKSPACE_PATH_SAMPLE_MM))
    )

    for i in range(samples + 1):
        fraction = i / samples

        x = x1 + fraction * (x2 - x1)
        y = y1 + fraction * (y2 - y1)

        if not inside_safe_workspace(x, y, margin):
            return False

    return True


def check_workspace(robot, target):
    now = time.perf_counter()

    feedback_fresh = (
        robot.feed_time > 0
        and now - robot.feed_time <= FEEDBACK_MAX_AGE
    )

    target_inside = (
        target is not None
        and inside_safe_workspace(target[0], target[1])
    )

    tcp_inside = (
        feedback_fresh
        and inside_safe_workspace(robot.actual_x, robot.actual_y)
    )

    path_inside = False

    if target_inside and tcp_inside:
        path_inside = segment_inside_safe_workspace(
            robot.actual_x,
            robot.actual_y,
            target[0],
            target[1]
        )

    if not feedback_fresh:
        status = "STALE_FEEDBACK"
    elif not target_inside:
        status = "TARGET_OUTSIDE"
    elif not tcp_inside:
        status = "TCP_OUTSIDE"
    elif not path_inside:
        status = "PATH_OUTSIDE"
    else:
        status = "SAFE"

    command_allowed = (
        feedback_fresh
        and target_inside
        and tcp_inside
        and path_inside
    )

    return (
        target_inside,
        tcp_inside,
        path_inside,
        feedback_fresh,
        command_allowed,
        status
    )


# ==================== CAMERA ====================

class CameraStream:
    def __init__(self, src=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(src)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError("Camera unavailable")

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
            print("[WARN] Could not open video writer; video will not be saved")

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
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

        detected = o.get("detected", False)
        allowed = o.get("command_allowed", False)
        status = o.get("workspace_status", "UNKNOWN")

        cv2.putText(
            frame,
            "BALL TRACKED" if detected else "SEARCHING",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if detected else (0, 0, 255),
            2
        )

        if detected and not allowed:
            cv2.putText(
                frame,
                f"MOTION BLOCKED: {status}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        if o.get("target"):
            cv2.putText(
                frame,
                f"X:{o['target'][0]:.1f} Y:{o['target'][1]:.1f} mm",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        if o.get("stop_timer") is not None:
            cv2.putText(
                frame,
                f"STOP TIMER: {o['stop_timer']:.1f}/{STOP_DURATION_S:.1f}s",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

    def run(self):
        if not self.ok:
            return

        self.t_start = time.perf_counter()

        while self.running:
            due = (
                int((time.perf_counter() - self.t_start) * self.fps)
                + 1 - self.frames_written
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

            dur = self.frames_written / self.fps

            print(
                f"[INFO] Saved video to {self.path} "
                f"({self.frames_written} frames, {dur:.1f}s @ {self.fps} fps)"
            )


# ==================== CALIBRATION ====================

def mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(pixel_points) < 6:
        pixel_points.append([x, y])
        print(f"Point {len(pixel_points)}: ({x}, {y})")


def valid_matrix(M):
    return (
        M is not None
        and M.shape == (2, 3)
        and np.isfinite(M).all()
        and abs(np.linalg.det(M[:, :2])) > 1e-10
    )


def run_calibration():
    global pixel_points

    pixel_points = []

    cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Calibration camera unavailable")

    print(
        "Click the SIX calibration stickers in the same order as WORLD_POINTS."
    )
    print("R resets; Q cancels.")

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_click)

    M = None

    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 0),
        (0, 165, 255)
    ]

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                continue

            for i, p in enumerate(pixel_points):
                c = colors[i]

                cv2.circle(frame, tuple(p), 7, c, -1)

                cv2.putText(
                    frame,
                    f"P{i+1}",
                    (p[0] + 10, p[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    c,
                    2
                )

            cv2.putText(
                frame,
                f"Click sticker {len(pixel_points)+1}/6",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow("Calibration", frame)

            k = cv2.waitKey(1) & 0xFF

            if k == ord("q"):
                break

            if k == ord("r"):
                pixel_points = []

            if len(pixel_points) == 6:
                src = np.array(pixel_points, np.float32)
                dst = WORLD_POINTS.astype(np.float32)

                M, _ = cv2.estimateAffine2D(
                    src,
                    dst,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0
                )

                if valid_matrix(M):
                    np.save(MATRIX_FILENAME, M)
                    print(f"[SUCCESS] Calibration saved: {MATRIX_FILENAME}")
                else:
                    print("[ERROR] Calibration matrix invalid")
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
                and input("Recalibrate stickers? (y/n): ").strip().lower() != "y"
            ):
                return M

        except (OSError, ValueError):
            pass

    return run_calibration()


def pixel_to_world(u, v, M):
    p = cv2.transform(
        np.array([[[u, v]]], np.float32),
        M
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

        response = response.decode(errors="replace").strip()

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
            f"[INFO] ClearError: {clear} | EnableRobot: {enable}"
        )

    def configure_speed(self):
        for cmd in (
            f"SpeedFactor({ARM_SPEED_PERCENT})",
            f"AccL({ARM_SPEED_PERCENT})",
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

            print("[INFO] Running Auto-Clear & Enable...")
            self.clear_and_enable()
            self.configure_speed()

            self.move_sock = socket.create_connection(
                (self.ip, MOVE_PORT),
                timeout=3
            )

            self.move_sock.settimeout(0.2)

            self.feed_sock = socket.create_connection(
                (self.ip, FEED_PORT),
                timeout=3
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

                    code = line.split(",", 1)[0].strip()

                    if code != "0":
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

        buffer = bytes()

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
                    self.actual_x = float(coords[0])
                    self.actual_y = float(coords[1])
                    self.actual_z = float(coords[2])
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
            and time.perf_counter() - t0 < 3.0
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

        cmd = (
            f"JointMovJ({j1:.2f},{j2:.2f},"
            f"{j3:.2f},{j4:.2f})\r\n"
        )

        with self.send_lock:
            self.move_sock.sendall(cmd.encode("ascii"))

        log_event(
            "homing_start",
            f"joints={j1},{j2},{j3},{j4}"
        )

        if HOME_POSE is None:
            self._wait_until_settled()
            return

        x, y, z, r = HOME_POSE
        t0 = time.perf_counter()

        while time.perf_counter() - t0 < HOME_TIMEOUT:
            if self.error:
                raise RuntimeError(
                    f"Robot error while homing: {self.last_error}"
                )

            dist = np.sqrt(
                (self.actual_x - x) ** 2
                + (self.actual_y - y) ** 2
                + (self.actual_z - z) ** 2
            )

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
            f"{self.actual_y:.1f}, {self.actual_z:.1f})"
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

            fresh = (now - self.feed_time) < 0.1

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
                        f"[SUCCESS] Arm is at home position "
                        f"(X={self.actual_x:.1f} "
                        f"Y={self.actual_y:.1f} "
                        f"Z={self.actual_z:.1f})"
                    )

                    return

            time.sleep(0.02)

        raise RuntimeError(
            f"Homing did not settle within {HOME_TIMEOUT:.0f}s "
            f"(at {self.actual_x:.1f}, "
            f"{self.actual_y:.1f}, {self.actual_z:.1f})"
        )

    def movl(self, x, y, z, r=0.0):
        if not self.connected:
            raise ConnectionError("Robot connection lost")

        if not np.isfinite([x, y, z, r]).all():
            raise ValueError("Invalid coordinates")

        # Independent final target-polygon protection.
        if not inside_safe_workspace(x, y):
            raise ValueError(
                f"Target outside safe workspace: {x:.2f}, {y:.2f}"
            )

        cmd = f"MovL({x:.2f},{y:.2f},{z:.2f},{r:.2f})\r\n"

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

        if (
            self.receiver_thread
            and self.receiver_thread.is_alive()
        ):
            self.receiver_thread.join(timeout=1)

        if (
            self.feed_thread
            and self.feed_thread.is_alive()
        ):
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
        """
        Always replace the previous target, including when the new
        target is outside the polygon.

        This prevents an older safe target from being reused after
        the ball has moved outside the workspace.
        """

        with self.lock:
            self.target = (float(x), float(y))
            self.target_time = time.perf_counter()

        if not inside_safe_workspace(x, y):
            log_event(
                "ball_outside_workspace",
                f"target=({x:.1f},{y:.1f}); no motion command permitted"
            )

    def last_command(self):
        with self.lock:
            return self.sent_id, self.sent

    def stop(self):
        self.running = False

    def run(self):
        r = self.robot

        while self.running:
            time.sleep(1.0 / WORKER_HZ)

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

            # Read the current target.
            with self.lock:
                tgt = self.target
                tgt_time = self.target_time
                sent = self.sent
                sent_time = self.sent_time

            if tgt is None:
                continue

            if now - tgt_time > TARGET_MAX_AGE:
                continue

            # Explicit target-only polygon check.
            # No command can proceed if the ball is outside the
            # calibrated polygon with the required safety margin.
            if not inside_safe_workspace(tgt[0], tgt[1]):
                if self.last_workspace_state != "TARGET_OUTSIDE":
                    log_event(
                        "motion_blocked_target_outside",
                        f"target=({tgt[0]:.1f},{tgt[1]:.1f})"
                    )

                self.last_workspace_state = "TARGET_OUTSIDE"
                continue

            (
                target_inside,
                tcp_inside,
                path_inside,
                feedback_fresh,
                command_allowed,
                status
            ) = check_workspace(r, tgt)

            if status != self.last_workspace_state:
                log_event(
                    "workspace_state",
                    f"{status}; target=({tgt[0]:.1f},{tgt[1]:.1f}); "
                    f"TCP=({r.actual_x:.1f},{r.actual_y:.1f})"
                )

                self.last_workspace_state = status

            if not command_allowed:
                continue

            if now - sent_time < MIN_SEND_INTERVAL:
                continue

            if sent is not None:
                to_sent = np.hypot(
                    r.actual_x - sent[0],
                    r.actual_y - sent[1]
                )

                if (
                    to_sent > ARRIVE_MM
                    and now - sent_time < MAX_MOVE_WAIT
                ):
                    continue

                if (
                    np.hypot(
                        tgt[0] - sent[0],
                        tgt[1] - sent[1]
                    ) < MIN_MOVE_THRESHOLD_MM
                ):
                    continue

            if (
                np.hypot(
                    tgt[0] - r.actual_x,
                    tgt[1] - r.actual_y
                ) < MIN_MOVE_THRESHOLD_MM
            ):
                continue

            # Final check:
            # Hold the target lock while checking and sending.
            # The main tracking loop cannot replace the target
            # between this final check and the command transmission.
            with self.lock:

                latest_target = self.target
                latest_target_time = self.target_time

                if latest_target is None:
                    continue

                if latest_target != tgt:
                    continue

                if time.perf_counter() - latest_target_time > TARGET_MAX_AGE:
                    continue

                # Explicit polygon check immediately before transmission.
                if not inside_safe_workspace(
                    latest_target[0],
                    latest_target[1]
                ):
                    if self.last_workspace_state != "TARGET_OUTSIDE":
                        log_event(
                            "motion_blocked_target_outside",
                            f"target=({latest_target[0]:.1f},"
                            f"{latest_target[1]:.1f})"
                        )

                    self.last_workspace_state = "TARGET_OUTSIDE"
                    continue

                (
                    target_inside,
                    tcp_inside,
                    path_inside,
                    feedback_fresh,
                    command_allowed,
                    status
                ) = check_workspace(r, latest_target)

                if not command_allowed:
                    if status != self.last_workspace_state:
                        log_event(
                            "motion_blocked_final_check",
                            status
                        )

                    self.last_workspace_state = status
                    continue

                try:
                    r.movl(
                        latest_target[0],
                        latest_target[1],
                        TRACK_Z
                    )

                except (ValueError, ConnectionError) as e:
                    log_event("movl_rejected", e)
                    continue

                # Record the command only after it was transmitted.
                self.sent = latest_target
                self.sent_time = time.perf_counter()
                self.sent_id += 1

                log_event(
                    "motion_command_sent",
                    f"ID={self.sent_id}; "
                    f"target=({latest_target[0]:.1f},"
                    f"{latest_target[1]:.1f})"
                )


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

        print(f"[INFO] Raw tracking active (Z={TRACK_Z}).")
        print("[INFO] Press Q to quit.")
        print("[INFO] Data logging and video start when the ball is detected.")
        print(f"[INFO] Workspace margin: {WORKSPACE_MARGIN_MM:.1f} mm")
        print(f"[INFO] Output folder: {folder_path}")
        print("[SAFETY] No tracking MovL command is sent if the ball is outside the safe polygon.")
        print(
            f"[INFO] Stop condition: TCP within {STOP_DISTANCE_MM:.1f} mm "
            f"of ball continuously for {STOP_DURATION_S:.1f} seconds."
        )

        last_raw_world = None
        previous_center = None
        last_seen = 0.0

        frame_id_last = -1
        prev_frame_t = time.perf_counter()

        fps_start = time.perf_counter()
        fps_count = 0
        fps = 0.0

        following = False

        # Timer starts only when all stop conditions are satisfied.
        stop_condition_start = None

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

            if detection:
                (
                    u, v,
                    x1, y1, x2, y2,
                    conf, src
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

                # No coordinate smoothing or Kalman filtering.
                # The raw detected position is used directly.
                if (
                    last_raw_world is None
                    or np.hypot(
                        x - last_raw_world[0],
                        y - last_raw_world[1]
                    ) <= MAX_JUMP_MM
                ):
                    target = (x, y)
                    detected = True

                    last_raw_world = (x, y)
                    previous_center = (u, v)
                    last_seen = now

            if not detected and now - last_seen > 0.25:
                last_raw_world = None

            if not detected and now - last_seen > LOST_HOLD_S:
                previous_center = None

            stop_timer_elapsed = None

            if detected:
                # Update the worker with every accepted detection,
                # including detections outside the safe polygon.
                worker.set_target(*target)

                (
                    target_inside,
                    tcp_inside,
                    path_inside,
                    feedback_fresh,
                    command_allowed,
                    workspace_status
                ) = check_workspace(robot, target)

                current_distance = np.hypot(
                    raw_ball_x - robot.actual_x,
                    raw_ball_y - robot.actual_y
                )

                # All conditions must remain true continuously:
                # 1. Ball target is inside the safe workspace.
                # 2. Robot TCP is inside the safe workspace.
                # 3. Feedback is fresh.
                # 4. TCP-to-ball XY distance is <= 5 mm.
                stop_condition_valid = (
                    target_inside
                    and tcp_inside
                    and feedback_fresh
                    and current_distance <= STOP_DISTANCE_MM
                )

                if stop_condition_valid:
                    if stop_condition_start is None:
                        stop_condition_start = now

                        log_event(
                            "stop_condition_started",
                            f"distance={current_distance:.2f} mm"
                        )

                    stop_timer_elapsed = (
                        now - stop_condition_start
                    )

                    if stop_timer_elapsed >= STOP_DURATION_S:
                        log_event(
                            "stop_condition_completed",
                            f"distance={current_distance:.2f} mm; "
                            f"duration={stop_timer_elapsed:.2f}s"
                        )

                        print(
                            f"\n[SUCCESS] Stop condition triggered! "
                            f"TCP remained within {STOP_DISTANCE_MM:.1f} mm "
                            f"of the ball for {stop_timer_elapsed:.2f} seconds."
                        )

                        break

                else:
                    if stop_condition_start is not None:
                        log_event(
                            "stop_condition_reset",
                            f"distance={current_distance:.2f} mm; "
                            f"target_inside={target_inside}; "
                            f"tcp_inside={tcp_inside}; "
                            f"feedback_fresh={feedback_fresh}"
                        )

                    stop_condition_start = None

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

                feed_age_ms = (
                    (now - robot.feed_time) * 1000.0
                    if robot.feed_time > 0
                    else np.nan
                )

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
                    feed_age_ms,

                    cmd_id,
                    cmd[0] if cmd else np.nan,
                    cmd[1] if cmd else np.nan,

                    target[0],
                    target[1],

                    target_inside,
                    tcp_inside,
                    path_inside,
                    feedback_fresh,
                    command_allowed,
                    workspace_status
                ])

            else:
                # Losing the ball immediately resets the 5-second timer.
                if stop_condition_start is not None:
                    log_event(
                        "stop_condition_reset",
                        "ball_not_detected"
                    )

                stop_condition_start = None

                target_inside = False
                tcp_inside = False
                path_inside = False
                feedback_fresh = (
                    robot.feed_time > 0
                    and now - robot.feed_time <= FEEDBACK_MAX_AGE
                )
                command_allowed = False
                workspace_status = "NO_DETECTION"

            fps_count += 1
            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:
                fps = fps_count / elapsed
                fps_count = 0
                fps_start = time.perf_counter()

            status = "BALL TRACKED" if detected else "SEARCHING"

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if detected else (0, 0, 255),
                2
            )

            if detected and target:
                cv2.putText(
                    frame,
                    f"X:{target[0]:.1f} Y:{target[1]:.1f} mm",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                if not command_allowed:
                    cv2.putText(
                        frame,
                        f"MOTION BLOCKED: {workspace_status}",
                        (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                if stop_timer_elapsed is not None:
                    cv2.putText(
                        frame,
                        f"STOP TIMER: {stop_timer_elapsed:.1f}/{STOP_DURATION_S:.1f}s",
                        (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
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
                    command_allowed=command_allowed,
                    workspace_status=workspace_status,
                    stop_timer=stop_timer_elapsed
                )

            if SHOW_MASK:
                cv2.imshow(
                    "Green mask",
                    green_mask(frame)
                )

            cv2.imshow(
                "MG400 Ball Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")

    except Exception as e:
        print(f"[FATAL ERROR] {e}")

    finally:
        if worker:
            worker.stop()
            worker.join(timeout=2)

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
