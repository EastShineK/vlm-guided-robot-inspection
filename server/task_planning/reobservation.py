"""Single-move reobservation state and geometry-only candidate ranking."""

from datetime import datetime, timezone
from math import atan2, cos, degrees, hypot, pi, radians, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

from tools.target_verification.live_geometry import project_hint


def effective_decision(verdict, quality, threshold):
    if quality["occluded"] or quality["too_small"]:
        return "uncertain"
    if verdict["decision"] == "verified":
        if (verdict["confidence"] >= threshold and verdict["matched_evidence"]
                and not verdict["missing_evidence"] and not verdict["contradicting_evidence"]):
            return "verified"
        return "uncertain"
    if verdict["decision"] == "rejected" and verdict["contradicting_evidence"]:
        return "rejected"
    return "uncertain"


def view_quality(hint, depth, policy):
    if hint is None:
        return {"too_small": True, "occluded": False, "visible_span_px": None, "foreground_depth_m": None}
    left, _, right, _ = hint["box_xyxy"]
    u, v = map(round, hint["gaze_uv"])
    sample = depth[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
    values = sample[np.isfinite(sample) & (sample >= 0.1)]
    median = float(np.median(values)) if values.size >= 12 else None
    return {
        "too_small": right - left < policy["minimum_target_width_px"],
        "occluded": median is not None and median < hint["optical_z_m"] - policy["occlusion_depth_margin_m"],
        "visible_span_px": right - left,
        "foreground_depth_m": median,
        "predicted_depth_m": hint["optical_z_m"],
    }


class ObservationState:
    def __init__(self, task_id, cluster_id):
        self.task_id = task_id
        self.cluster_id = cluster_id
        self.transitions = []
        self.verification_count = 0
        self.reobservation_count = 0
        self.max_reobservations = 1
        self.previous_goal = None
        self.previous_view_pose = None
        self.missing_evidence = []
        self.candidate_goals = []
        self.navigation_result = None
        self.state = None
        self.move("VERIFY", "initial observation ready")

    def move(self, state, reason):
        self.state = state
        self.transitions.append({"state": state, "reason": reason, "timestamp": datetime.now(timezone.utc).isoformat()})

    def observe(self, decision, missing):
        if self.state not in ("VERIFY", "VERIFY_AGAIN"):
            raise ValueError("Verification received outside observation state")
        self.verification_count += 1
        self.missing_evidence = list(missing)
        if decision == "verified":
            self.move("SUCCESS", "live evidence verified")
        elif decision == "uncertain" and self.reobservation_count < self.max_reobservations:
            self.move("PLAN_REOBSERVATION", "live evidence is insufficient")
        else:
            self.move("FAILED", f"verification ended as {decision}")

    def dispatch(self, selected):
        if self.state != "PLAN_REOBSERVATION" or self.reobservation_count >= self.max_reobservations:
            raise ValueError("Reobservation dispatch is outside its one-move budget")
        if not selected or not selected["reachable"]:
            self.move("FAILED", "no_reachable_reobservation")
            return False
        self.reobservation_count += 1
        self.move("NAVIGATE_REOBSERVATION", selected["goal_id"])
        return True

    def arrived(self, result):
        if self.state != "NAVIGATE_REOBSERVATION":
            raise ValueError("Unexpected navigation result")
        self.navigation_result = result
        self.move("VERIFY_AGAIN" if result["status"] == "succeeded" else "FAILED", result["status"])

    def as_dict(self):
        return {**vars(self), "target_cluster_id": self.cluster_id}


def camera_at(world_xy, yaw, camera_in_base):
    c, s = cos(yaw), sin(yaw)
    world_from_base = np.array([[c, -s, 0, world_xy[0]], [s, c, 0, world_xy[1]], [0, 0, 1, 0], [0, 0, 0, 1]])
    return world_from_base @ camera_in_base


def plan_reobservation(candidate, calibration, grid, previous_camera, camera_in_base, intrinsics,
                       quality, missing_evidence, policy, compute_path, keepout_m=None):
    low, high = np.asarray(candidate["bbox_world_m"], dtype=float)
    target = np.asarray(candidate["center_world_m"], dtype=float)
    if candidate.get("coordinate_frame") != "Isaac Sim world" or not np.isfinite([*low, *high, *target]).all() or (low > high).any():
        raise ValueError("Reobservation candidate has invalid Isaac world bounds")
    center = (low[:2] + high[:2]) / 2
    half = np.maximum((high[:2] - low[:2]) / 2, 0.025)
    target_map = calibration.xy_to_map(*target[:2])
    previous_xy = previous_camera[:2, 3]
    previous_offset = previous_xy - target[:2]
    previous_angle = atan2(previous_offset[1], previous_offset[0])
    previous_range = float(np.linalg.norm(previous_offset))
    physical_clearance = (distance_transform_edt(np.pad(grid.line_free, 1))[1:-1, 1:-1] * grid.resolution
                          - grid.resolution / 2)
    missing = " ".join(missing_evidence).lower()
    wants_closer = quality["too_small"] or any(term in missing for term in ("small", "far", "distance", "멀", "작"))
    wants_side = quality["occluded"] or any(term in missing for term in ("occlud", "blocked", "가림", "가려"))
    rows, assessable = [], []
    for azimuth in policy["angles_deg"]:
        angle = radians(azimuth)
        ray = np.array([cos(angle), sin(angle)])
        edge = min(half[i] / abs(ray[i]) for i in (0, 1) if abs(ray[i]) > 1e-8)
        for radius in policy["radii_m"]:
            world_xy = center + ray * (edge + radius)
            goal_xy = calibration.xy_to_map(*world_xy)
            yaw_world = atan2(target[1] - world_xy[1], target[0] - world_xy[0])
            yaw = atan2(target_map[1] - goal_xy[1], target_map[0] - goal_xy[0])
            camera = camera_at(world_xy, yaw_world, camera_in_base)
            row = {
                "goal_id": f"view_{len(rows):03}", "azimuth_deg": azimuth, "standoff_m": radius,
                "pose": {"frame_id": "map", "x_m": goal_xy[0], "y_m": goal_xy[1], "yaw_rad": yaw},
                "camera_pose_world": camera.tolist(), "reachable": False, "rejection_reason": None,
                "path_length_m": None, "utility": None, "scores": None,
            }
            rows.append(row)
            cell = grid.cell(goal_xy)
            reason = None
            if cell is None:
                reason = "outside_costmap"
            elif keepout_m is not None and hypot(*(world_xy - center)) <= keepout_m:
                reason = "fixture_keepout"
            elif not 0 <= grid.cells[cell] < 99:
                reason = "occupied_or_unknown"
            elif physical_clearance[cell] < policy["minimum_clearance_m"]:
                reason = "insufficient_footprint_clearance"
            new_offset = camera[:2, 3] - target[:2]
            new_angle = atan2(new_offset[1], new_offset[0])
            delta = abs(atan2(sin(new_angle - previous_angle), cos(new_angle - previous_angle)))
            baseline = float(np.linalg.norm(camera[:2, 3] - previous_xy))
            new_range = float(np.linalg.norm(new_offset))
            row.update(camera_baseline_m=baseline, camera_baseline_deg=degrees(delta), camera_range_m=new_range)
            if not reason and (baseline < policy["minimum_camera_baseline_m"] or degrees(delta) < policy["minimum_baseline_deg"]):
                reason = "too_similar_to_previous_camera"
            if not reason and wants_closer and new_range >= previous_range - 0.25:
                reason = "camera_not_closer"
            hint = project_hint(candidate, camera, intrinsics) if not reason else None
            if not reason and hint is None:
                reason = "target_outside_camera"
            if not reason:
                ray_end = calibration.xy_to_map(*(center + ray * (edge + 0.26)))
                if not grid.visible(calibration.xy_to_map(*camera[:2, 3]), ray_end):
                    reason = "occluded_in_costmap"
            if reason:
                row["rejection_reason"] = reason
                continue
            span = hint["box_xyxy"][2] - hint["box_xyxy"][0]
            diversity = min(1, delta / (pi / 2))
            closer = float(np.clip((previous_range - new_range) / max(previous_range, .1), 0, 1))
            cost = float(max(0, grid.cells[cell]) / 100)
            row["clearance_m"] = float(physical_clearance[cell])
            row["scores"] = {
                "expected_visibility": min(1, span / (1.65 * policy["minimum_target_width_px"])),
                "view_diversity": diversity,
                "evidence_relevance": closer if wants_closer else diversity if wants_side else (diversity + closer) / 2,
                "clearance_score": min(1, row["clearance_m"] / 1.8),
                "normalized_path_cost": 0.0,
                "collision_risk": cost,
            }
            row["projected_width_px"] = span
            row["geometric_utility"] = sum(policy["weights"][key] * value for key, value in row["scores"].items())
            assessable.append(row)
    assessable.sort(key=lambda row: (-row["geometric_utility"], row["goal_id"]))
    for index, row in enumerate(assessable):
        if index >= policy["max_path_checks"]:
            row["rejection_reason"] = "outside_path_query_budget"
            continue
        route = compute_path(row["pose"])
        row["nav2"] = route
        if route["status"] != "reachable":
            row["rejection_reason"] = route["status"]
            continue
        row["path_length_m"] = route["length_m"]
        if route["length_m"] > policy["max_path_m"]:
            row["rejection_reason"] = "path_cost_limit"
            continue
        row["reachable"] = True
        row["scores"]["normalized_path_cost"] = route["length_m"] / policy["max_path_m"]
        row["utility"] = sum(policy["weights"][key] * value for key, value in row["scores"].items())
    reachable = [row for row in assessable if row["reachable"]]
    selected = max(reachable, key=lambda row: (row["utility"], -row["path_length_m"]), default=None)
    return {"status": "path_checked" if selected else "no_reachable_reobservation",
            "selected": selected, "candidates": rows, "visibility_source": "calibrated_projection_and_costmap"}
