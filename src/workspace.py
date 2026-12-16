"""Safe-workspace geometry (gate G4): the six calibration points form a convex
hexagon; commands are allowed only 10 mm inside it. Pure NumPy/OpenCV, no hardware."""
import cv2
import numpy as np

WORLD_POINTS = np.array([
    [87.803, -279.773], [268.444, -313.083], [382.865, -173.320],
    [401.070, 75.258], [289.752, 240.377], [78.537, 320.845],
], dtype=np.float32)
WORKSPACE_MARGIN_MM = 10.0
POLYGON = WORLD_POINTS.reshape((-1, 1, 2))


def signed_distance(x, y):
    """Signed distance (mm) from (x, y) to the polygon edge; positive = inside."""
    return cv2.pointPolygonTest(POLYGON, (float(x), float(y)), True)


def inside_safe_workspace(x, y, margin=WORKSPACE_MARGIN_MM):
    return bool(np.isfinite([x, y]).all() and signed_distance(x, y) >= margin)


def polygon_area_m2():
    return float(cv2.contourArea(POLYGON)) / 1e6
