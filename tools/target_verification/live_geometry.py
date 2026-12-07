"""Calibrate a plan to the session and project world bounds into its camera."""

from itertools import product
from math import atan2, cos, sin

import numpy as np


def map_alignment(world_from_base, map_from_base):
    world_angle = atan2(world_from_base[1, 0], world_from_base[0, 0])
    map_angle = atan2(map_from_base[1, 0], map_from_base[0, 0])
    angle = atan2(sin(world_angle - map_angle), cos(world_angle - map_angle))
    x, y = map_from_base[:2, 3]
    ox, oy = world_from_base[:2, 3]
    return [float(ox - cos(angle) * x + sin(angle) * y), float(oy - sin(angle) * x - cos(angle) * y), angle]


def project_hint(candidate, world_from_camera, intrinsics):
    """Use a hint only when the candidate center is in front and in view."""
    low, high = np.asarray(candidate["bbox_world_m"], dtype=float)
    center = np.asarray(candidate["center_world_m"])
    if not np.isfinite([*low, *high, *center]).all() or (low > high).any():
        raise ValueError("Candidate has invalid world bounds")
    corners = list(product(*zip(low, high)))
    world = np.vstack((center, corners))
    camera = (world - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
    if (camera[:, 2] <= 0.05).any():
        return None
    x, y = camera[:, :2].T / camera[:, 2]
    x = x * intrinsics["fx"] + intrinsics["cx"]
    y = y * intrinsics["fy"] + intrinsics["cy"]
    width, height = intrinsics["width"], intrinsics["height"]
    if not (0 <= x[0] < width and 0 <= y[0] < height):
        return None
    return {
        "gaze_uv": [float(x[0]), float(y[0])],
        "box_xyxy": [float(max(0, min(x))), float(max(0, min(y))), float(min(width, max(x))), float(min(height, max(y)))],
        "optical_z_m": float(camera[0, 2]),
    }
