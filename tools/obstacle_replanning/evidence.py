"""Geometry for obstacle-replanning measurements. Distances are in metres."""

import math

import numpy as np


def transform_xy(pose, xy):
    """Apply a planar parent-from-child transform to an XY point."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1])


def align_frames(map_pair, world_pair):
    """Fit a rigid map-to-stage transform from independent stationary chassis poses."""
    def heading(pair):
        return math.atan2(pair[1][1] - pair[0][1], pair[1][0] - pair[0][0])

    map_length = math.dist(*map_pair)
    if map_length < 2 or abs(map_length - math.dist(*world_pair)) > 0.35:
        raise ValueError("Calibration needs two distinct, metrically consistent points")
    yaw = heading(world_pair) - heading(map_pair)
    x, y = transform_xy((0, 0, yaw), map_pair[0])
    return (world_pair[0][0] - x, world_pair[0][1] - y, yaw)


def grid_counts(values, resolution, origin, center, size):
    """Count lethal cells at the box and inflated cells around it, even in a rotated rolling grid."""
    x, y, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = center[0] - x, center[1] - y
    col = (c * dx + s * dy) / resolution
    row = (-s * dx + c * dy) / resolution
    half_x, half_y = size[0] / 2, size[1] / 2
    radius = math.ceil((math.hypot(half_x, half_y) + 1.2) / resolution)
    y0, y1 = max(0, int(row) - radius), min(values.shape[0], int(row) + radius + 1)
    x0, x1 = max(0, int(col) - radius), min(values.shape[1], int(col) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    rows, cols = np.ogrid[y0:y1, x0:x1]
    u, v = (cols + 0.5) * resolution, (rows + 0.5) * resolution
    mx = np.abs(x + c * u - s * v - center[0]) - half_x
    my = np.abs(y + s * u + c * v - center[1]) - half_y
    near = (mx <= 0.15) & (my <= 0.15)
    band = (~near) & (np.hypot(np.maximum(mx, 0), np.maximum(my, 0)) <= 0.8)
    patch = values[y0:y1, x0:x1]
    if not np.any(near & (patch >= 0)):
        return None
    return {
        "lethal": int(np.count_nonzero(near & (patch == 100))),
        "inflated": int(np.count_nonzero(band & (patch > 0) & (patch < 100))),
    }


def scan_hits(ranges, angle_min, increment, limits, translation, rotation, center, size):
    """Project actual laser endpoints into the map using the full sensor quaternion."""
    distance = np.asarray(ranges, dtype=float)
    good = np.isfinite(distance) & (distance >= limits[0]) & (distance <= limits[1])
    angles = angle_min + np.flatnonzero(good) * increment
    u, v = distance[good] * np.cos(angles), distance[good] * np.sin(angles)
    x, y, z, w = rotation
    mx = translation[0] + (1 - 2 * (y*y + z*z)) * u + 2 * (x*y - z*w) * v
    my = translation[1] + 2 * (x*y + z*w) * u + (1 - 2 * (x*x + z*z)) * v
    near = (np.abs(mx - center[0]) <= size[0] / 2 + 0.15) & (
        np.abs(my - center[1]) <= size[1] / 2 + 0.15
    )
    return int(np.count_nonzero(near))


def crossing_offset(points, start, goal, center):
    """Signed lateral offset where a forward path actually crosses the box's transverse plane."""
    length = math.dist(start[:2], goal[:2])
    ux, uy = (goal[0] - start[0]) / length, (goal[1] - start[1]) / length
    for a, b in zip(points, points[1:]):
        ax, ay = a[0] - center[0], a[1] - center[1]
        bx, by = b[0] - center[0], b[1] - center[1]
        ta, tb = ax * ux + ay * uy, bx * ux + by * uy
        if ta <= 0 <= tb and tb > ta:
            t = -ta / (tb - ta)
            return -uy * (ax + t * (bx - ax)) + ux * (ay + t * (by - ay))
    return None
