"""Plan a standoff view only with a calibrated map and an explicit path check."""

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, isfinite, pi, sin

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class WorldFromMap:
    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self):
        if not all(isfinite(value) for value in (self.x_m, self.y_m, self.yaw_rad)):
            raise ValueError("The map-to-world transform must be finite")

    def xy_to_map(self, x, y):
        offset_x, offset_y = x - self.x_m, y - self.y_m
        return (
            cos(self.yaw_rad) * offset_x + sin(self.yaw_rad) * offset_y,
            -sin(self.yaw_rad) * offset_x + cos(self.yaw_rad) * offset_y,
        )


class Costmap:
    def __init__(self, cells, resolution, origin):
        self.cells = np.asarray(cells, dtype=np.int16)
        self.resolution = float(resolution)
        self.origin = WorldFromMap(*origin)
        if self.cells.ndim != 2 or not self.cells.size or not isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("Invalid occupancy grid or resolution")
        if ((self.cells < -1) | (self.cells > 100)).any():
            raise ValueError("Use an OccupancyGrid with -1 unknown and values through 100")
        self.free = (self.cells >= 0) & (self.cells < 65)
        # Inflation represents clearance for the robot base. Only lethal and
        # unknown cells obstruct the planar camera ray.
        self.line_free = (self.cells >= 0) & (self.cells < 100)
        self.clearance = (
            distance_transform_edt(np.pad(self.free, 1))[1:-1, 1:-1] * self.resolution
            - self.resolution / 2
        )

    def cell(self, point):
        x, y = self.origin.xy_to_map(*point)
        col, row = floor(x / self.resolution), floor(y / self.resolution)
        if 0 <= row < self.cells.shape[0] and 0 <= col < self.cells.shape[1]:
            return row, col
        return None

    def distance_to_obstacle(self, point):
        cell = self.cell(point)
        return float(self.clearance[cell]) if cell is not None else 0.0

    def footprint_free(self, point, yaw, footprint):
        front, rear, half_width = footprint
        padding = self.resolution / 2
        step = self.resolution / 2
        x = np.linspace(-rear - padding, front + padding, 1 + ceil((rear + front + 2 * padding) / step))
        y = np.linspace(-half_width - padding, half_width + padding, 1 + ceil(2 * (half_width + padding) / step))
        c, s = cos(yaw), sin(yaw)
        world_x = point[0] + c * x[:, None] - s * y
        world_y = point[1] + s * x[:, None] + c * y
        rx, ry = world_x - self.origin.x_m, world_y - self.origin.y_m
        c, s = cos(self.origin.yaw_rad), sin(self.origin.yaw_rad)
        col = np.floor((c * rx + s * ry) / self.resolution).astype(np.intp)
        row = np.floor((-s * rx + c * ry) / self.resolution).astype(np.intp)
        if ((row < 0) | (col < 0) | (row >= self.cells.shape[0]) | (col >= self.cells.shape[1])).any():
            return False
        return bool(self.line_free[row, col].all())

    def visible(self, start, stop):
        sx, sy = start
        dx, dy = stop[0] - sx, stop[1] - sy
        steps = max(1, ceil(hypot(dx, dy) / (self.resolution / 2)))
        for step in range(steps + 1):
            ratio = step / steps
            cell = self.cell((sx + ratio * dx, sy + ratio * dy))
            if cell is None or not self.line_free[cell]:
                return False
        return True


def select_observation_pose(candidate, calibration=None, grid=None, compute_path=None, max_checks=8,
                            standoffs_m=(0.95, 1.35, 1.75), *, footprint=None, diagnostics=None):
    """Return a verified plan candidate without calling a navigation action."""
    if not candidate.get("eligible_for_approach_planning", False):
        return {"status": "query_unresolved", "goal": None, "path_checks": 0}
    if calibration is None or grid is None or compute_path is None:
        return {"status": "awaiting_navigation_context", "goal": None, "path_checks": 0}
    if not 1 <= max_checks <= 24:
        raise ValueError("Path checks must be within 1–24")
    if not standoffs_m or any(not isfinite(value) or value < 0.75 for value in standoffs_m):
        raise ValueError("Observation distances must be finite and at least 0.75 m")
    preferred = standoffs_m[len(standoffs_m) // 2]
    if footprint is not None:
        if len(footprint) != 3 or not all(isfinite(value) and value > 0 for value in footprint):
            raise ValueError("Expected positive front, rear, and half-width footprint dimensions")
        physical = distance_transform_edt(np.pad(grid.line_free, 1))[1:-1, 1:-1] * grid.resolution
    if candidate.get("coordinate_frame") != "Isaac Sim world":
        raise ValueError("The cluster needs an Isaac Sim world bounding box")
    (low_x, low_y, _), (high_x, high_y, _) = candidate["bbox_world_m"]
    if not all(isfinite(v) for v in (low_x, low_y, high_x, high_y)) or low_x > high_x or low_y > high_y:
        raise ValueError("Invalid observation bounding box")
    x, y = (low_x + high_x) / 2, (low_y + high_y) / 2
    half_x, half_y = max(0.025, (high_x - low_x) / 2), max(0.025, (high_y - low_y) / 2)
    target = calibration.xy_to_map(x, y)
    alternatives = []
    for angle_index in range(16):
        angle = angle_index * pi / 8
        vx, vy = cos(angle), sin(angle)
        edge = min(
            half_x / abs(vx) if abs(vx) > 1e-9 else float("inf"),
            half_y / abs(vy) if abs(vy) > 1e-9 else float("inf"),
        )
        for standoff in standoffs_m:
            extent = edge + standoff
            point = calibration.xy_to_map(x + vx * extent, y + vy * extent)
            yaw = atan2(target[1] - point[1], target[0] - point[0])
            clearance = grid.distance_to_obstacle(point)
            reason = None
            if footprint is None:
                if clearance < 0.75:
                    reason = "inflated_clearance"
            else:
                cell = grid.cell(point)
                if cell is None:
                    reason = "outside_costmap"
                elif not grid.footprint_free(point, yaw, footprint):
                    reason = "occupied_footprint"
                else:
                    clearance = float(physical[cell] - grid.resolution / 2)
            ray_end = calibration.xy_to_map(x + vx * (edge + 0.20), y + vy * (edge + 0.20))
            if not reason and not grid.visible(point, ray_end):
                reason = "blocked_sightline"
            if diagnostics is not None:
                diagnostics.append({"x_m": point[0], "y_m": point[1], "yaw_rad": yaw, "standoff_m": standoff,
                                    "clearance_m": clearance, "rejection": reason})
            if reason:
                continue
            quality = min(clearance, 2.0) - abs(standoff - preferred)
            alternatives.append((quality, {"frame_id": "map", "x_m": point[0], "y_m": point[1], "yaw_rad": yaw,
                                           "clearance_m": clearance, "standoff_m": standoff}))
    alternatives.sort(key=lambda item: -item[0])
    checked, ranked = 0, []
    for quality, pose in alternatives[:max_checks]:
        checked += 1
        length = compute_path(pose)
        if length is not None and isfinite(length) and length >= 0:
            ranked.append((quality - 0.10 * length, {**pose, "verified_path_length_m": length}))
    if not ranked:
        return {"status": "no_reachable_pose", "goal": None, "path_checks": checked}
    _, best = max(ranked, key=lambda item: item[0])
    return {"status": "path_checked", "goal": best, "path_checks": checked}
