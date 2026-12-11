"""Run a single reset warehouse inspection and retain all sensor and action evidence."""

import argparse
import base64
from collections import Counter
from io import BytesIO
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
import random
import sys
import time
import traceback

from nav_msgs.msg import Path as RosPathMessage
import numpy as np
from PIL import Image
import rclpy
from rclpy.executors import SingleThreadedExecutor

from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from rgbd_capture.rgbd_capture_node import preflight, stamp_ns
from rgbd_capture.rgbd_dataset_writer import depth_meters, rgb_pixels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import METHODS, NAVIGATION_TIMEOUT_SEC, non_floor_contacts
from server.target_verification.protocol import call, validate_verdict, write_json
from server.task_planning.observation_pose import WorldFromMap, select_observation_pose
from server.task_planning.reobservation import effective_decision, plan_reobservation, view_quality
from tools.active_reobservation.warehouse_suite import RgbdObserver, Suite
from tools.target_verification.live_geometry import project_hint
from tools.target_verification.run_episode import health_from_tunnel, open_tunnel, read, until


# Carter's front, rear and half-width from the padded Nav2 footprint.
CARTER_FOOTPRINT = (.39, .857, .50)
APPROACH_STANDOFFS = (.95, 1.35, 1.75, 2.35, 2.85)


def intersects_fixture(route, obstacle, transform):
    center_x, center_y, _ = obstacle["world_center_m"]
    width, length, _ = obstacle["size_m"]
    c, s = cos(transform.yaw_rad), sin(transform.yaw_rad)
    return any(abs(transform.x_m + c * x - s * y - center_x) <= width / 2
               and abs(transform.y_m + s * x + c * y - center_y) <= length / 2 for x, y in route)


class Episode(Suite):
    def __init__(self, session, config, connection, observer, executor):
        super().__init__(session, config, connection, observer, executor)
        self.task_input = config["public"]
        self.method = config["method"]
        self.mode, self.reference, self.reobserve = METHODS[self.method]
        self.current_id = self.task_input["id"]
        self.routes = []
        self.watch_plans = False
        self.observer.create_subscription(RosPathMessage, "/plan", self.on_plan, 10)
        self.result = {"id": self.current_id, "method": self.method, "split": self.task_input["split"],
                       "category": self.task_input["category"], "navigation": [], "verification": [],
                       "candidates": [], "reobserve": False}

    def on_plan(self, message):
        if self.watch_plans and message.header.frame_id == "map" and message.poses:
            self.routes.append([[pose.pose.position.x, pose.pose.position.y] for pose in message.poses])

    def rpc(self, route, payload):
        code, response = call(self.connection["port"], route, payload, timeout=170)
        if code != 200:
            raise RuntimeError(f"{route}: HTTP {code}: {response.get('error', response)}")
        return response

    def capture_rgbd(self, name):
        folder = self.session / name
        folder.mkdir()
        self.observer.still_since = None
        until(self.executor, self.observer.stationary, 45, "Robot did not settle before capturing")
        after = self.observer.clock_ns
        msg, stamp, info_ns, intrinsics, camera, depth_msg = until(
            self.executor, lambda: self.observer.fresh_pair(after), 50, "No fresh synchronized RGB-D plus TF")
        image = folder / "live_rgb.png"
        Image.fromarray(rgb_pixels(msg)).save(image)
        depth = depth_meters(depth_msg)
        buffer = BytesIO()
        np.save(buffer, depth, allow_pickle=False)
        (folder / "depth.npy").write_bytes(buffer.getvalue())
        metadata = {"request_timestamp_ns": after, "rgb_timestamp_ns": stamp,
                    "depth_timestamp_ns": stamp_ns(depth_msg.header.stamp), "camera_info_timestamp_ns": info_ns,
                    "T_world_camera": camera.tolist(), "intrinsics": intrinsics}
        write_json(folder / "capture.json", metadata)
        return folder, image, depth, camera, metadata

    def render(self, candidate, intrinsics, views, rgb):
        return self.rpc("/render", {"cluster_id": candidate["cluster_id"], "intrinsics": intrinsics,
                                    "views": views, "rgb": rgb})

    def verify_view(self, capture, task, candidate):
        folder, image, depth, camera, metadata = capture
        intrinsics = metadata["intrinsics"]
        hint = project_hint(candidate, camera, intrinsics)
        quality = view_quality(hint, depth, self.policy)
        prior = None
        if self.reference == "gaussian":
            source = self.render(candidate, intrinsics, [{"id": "live_pose", "camera": camera.tolist()}], True)
            if source["views"]:
                prior = source["views"][0].pop("image")
                (folder / "prior_rgb.png").write_bytes(base64.b64decode(prior))
            self.result.setdefault("render_seconds", []).append(source["latency_sec"])
            write_json(folder / "render.json", source)
        response = self.rpc("/verify", {
            "method": self.method, "candidate": candidate, "prior_rgb": prior,
            "request": {"instruction": self.task_input["instruction"], "task": task,
                        "cluster_id": candidate["cluster_id"], "frame_timestamp_ns": metadata["rgb_timestamp_ns"],
                        "target_box_xyxy": hint["box_xyxy"] if hint else None,
                        "live_rgb_png": base64.b64encode(image.read_bytes()).decode("ascii")},
        })
        if response["verdict"] is None:
            verdict, decision = None, "uncertain"
        else:
            verdict = validate_verdict(response["verdict"], task["task_id"], candidate["cluster_id"])
            decision = effective_decision(verdict, quality, self.connection["threshold"])
        row = {"decision": decision, "verdict": verdict, "quality": quality,
               "latency_sec": response["latency_sec"], "image_roles": response["image_roles"]}
        write_json(folder / "response.json", response)
        write_json(folder / "verification.json", row)
        self.result["verification"].append(row)
        return row

    def drive(self, pose, obstacle=None, transform=None, *, timeout=NAVIGATION_TIMEOUT_SEC):
        node = NavigateToPoseClient(pose["x_m"], pose["y_m"], pose["yaw_rad"])
        self.executor.add_node(node)
        start = time.monotonic()
        first_plan = len(self.routes)
        activation = None

        def spin(seconds):
            nonlocal activation
            self.spin(seconds)
            if obstacle and activation is None and node.path_length_m >= self.config["seed_config"]["trigger_travel_m"]:
                activation = {"feedback_travel_m": node.path_length_m, "plan_index": len(self.routes),
                              "clock_ns": self.observer.clock_ns}
                first_routes = self.routes[first_plan:]
                activation["planned_route_intersected_fixture"] = (
                    intersects_fixture(first_routes[0], obstacle, transform) if first_routes else None)
                activation["fixture"] = self.fixture("spawn", **obstacle)

        self.watch_plans = True
        try:
            result = node.execute(timeout, spin)
        finally:
            self.watch_plans = False
            self.executor.remove_node(node)
            node.destroy_node()
        if activation:
            after = self.routes[activation["plan_index"]:]
            activation["published_avoiding_plan"] = bool(
                activation["planned_route_intersected_fixture"]
                and any(not intersects_fixture(route, obstacle, transform) for route in after))
        return {**result, "target_pose": pose, "wall_time_sec": time.monotonic() - start,
                "feedback_path_length_m": node.path_length_m, "feedback_count": node.feedback_count,
                "last_feedback_pose": node.final_pose, "recoveries": node.recovery_count,
                "published_plans": len(self.routes) - first_plan, "obstacle_activation": activation,
                "plans_after_obstacle": len(self.routes) - activation["plan_index"] if activation else None}

    def align(self):
        alignment = until(self.executor, self.observer.align, 65, "Live map/world calibration is unavailable")
        return alignment, WorldFromMap(*alignment["world_from_map"])

    def execute_trial(self):
        self.progress("checking the frozen simulation start")
        alignment, transform = self.align()
        x, y, yaw = self.task_input["initial_world_pose"]
        actual = np.asarray(alignment["world_from_base"])
        actual_yaw = atan2(actual[1, 0], actual[0, 0])
        self.result["actual_start_world"] = [float(actual[0, 3]), float(actual[1, 3]), actual_yaw]
        write_json(self.session / "map_alignment.json", alignment)
        start_error = hypot(actual[0, 3] - x, actual[1, 3] - y)
        start_yaw_error = abs((actual_yaw - yaw + pi) % (2 * pi) - pi)
        self.result.update(start_error_m=start_error, start_yaw_error_rad=start_yaw_error)
        if start_error > .12 or start_yaw_error > .12:
            return "initial_pose_failure"
        if hypot(transform.x_m, transform.y_m) > .40 or abs(transform.yaw_rad) > .12:
            return "map_alignment_failure"
        setting = self.config["seed_config"]
        self.fixture("spawn", **setting["obstacle"]) if setting["fixture"] == "occluder" else self.fixture("clear")
        self.progress("capturing the first view")
        initial = self.capture_rgbd("initial_view")
        if self.mode == "oracle":
            oracle = read(self.session / "oracle_baseline.json")
            candidates = [{**obj, "cluster_id": obj["id"], "coordinate_frame": "Isaac Sim world",
                           "eligible_for_approach_planning": True}
                          for obj in oracle["targets"]]
            task = None
        else:
            _, image, _, camera, meta = initial
            capture = None
            if self.mode == "live":
                capture = {"rgb": base64.b64encode(image.read_bytes()).decode("ascii"),
                           "depth": base64.b64encode((initial[0] / "depth.npy").read_bytes()).decode("ascii"),
                           "camera": camera.tolist(), "intrinsics": meta["intrinsics"]}
            query = self.rpc("/retrieve", {"method": self.method, "id": self.current_id,
                                          "instruction": self.task_input["instruction"], "capture": capture,
                                          "map_yaw": transform.yaw_rad, "robot_yaw": actual_yaw})
            write_json(self.session / "retrieval.json", query)
            task = query["parser"]["task"]
            self.result.update(parser_latency_sec=query["parser"]["latency_sec"],
                               query_latency_sec=query.get("latency_sec"), detector_latency_sec=query.get("detector_latency_sec"))
            if task is None:
                return "parser_failure"
            candidates = query["query"]["candidates"]
            self.result["candidates"] = candidates
            if query["query"]["status"] != "matched":
                return "retrieval_failure"
            task["max_reobservations"] = int(self.reobserve)
        self.result["candidates"] = candidates
        if not candidates:
            return "retrieval_failure"
        self.progress("checking reachable observation goals")
        candidate = candidates[0]
        self.result["selected"] = candidate
        # This stratum tests what happens when the first verification view is
        # obscured. Every inference method receives its own fresh view from
        # the same reset pose, regardless of how it retrieved the candidate.
        if self.mode != "oracle" and setting["fixture"] == "occluder":
            capture = initial
            self.result["verification_from_frozen_start"] = True
        else:
            capture = self.approach(candidate, setting, transform)
            if isinstance(capture, str):
                return capture
        self.result["final_camera_world"] = capture[3][:3, 3].tolist()
        if self.mode == "oracle":
            return "oracle_arrived"
        self.progress("verifying the live view")
        verified = self.verify_view(capture, task, candidate)
        if verified["decision"] != "uncertain" or not self.reobserve:
            return verified["decision"]
        return self.reobserve_candidate(candidate, capture, verified, task, transform)

    def approach(self, candidate, setting, transform):
        grid = self.planner.snapshot(time.monotonic())
        np.savez_compressed(self.session / "approach_costmap.npz", cells=grid.cells, resolution=grid.resolution,
                            origin=[grid.origin.x_m, grid.origin.y_m, grid.origin.yaw_rad])
        checked, diagnostics = [], []

        def path(pose):
            plan = self.planner.compute(pose)
            checked.append({"pose": pose, **plan})
            return plan.get("length_m") if plan["status"] == "reachable" else None

        plan = select_observation_pose(candidate, transform, grid, path, standoffs_m=APPROACH_STANDOFFS,
                                       footprint=CARTER_FOOTPRINT, diagnostics=diagnostics)
        write_json(self.session / "approach_plan.json", {"selection": plan, "candidates": diagnostics, "nav2_checks": checked})
        self.result["shortest_checked_m"] = min((row["length_m"] for row in checked if row["status"] == "reachable"), default=None)
        pose = plan["goal"]
        if pose is None:
            return "planning_failure"
        self.progress("navigating to the selected candidate")
        navigation = self.drive(pose, setting["obstacle"] if setting["fixture"] == "path_box" else None, transform)
        self.result["navigation"].append(navigation)
        write_json(self.session / "approach_navigation.json", navigation)
        if navigation["status"] != "succeeded":
            return "system_timeout" if "timeout" in navigation["status"] else "navigation_failure"
        return self.capture_rgbd("arrival_view")

    def reobserve_candidate(self, candidate, capture, verified, task, transform):
        self.progress("checking the shared reobservation candidates")
        plan = plan_reobservation(
            candidate, transform, self.planner.snapshot(time.monotonic()), capture[3], self.camera_in_base,
            capture[4]["intrinsics"], verified["quality"],
            verified["verdict"]["missing_evidence"] if verified["verdict"] else [],
            self.policy, self.planner.compute,
        )
        rows = [row for row in plan["candidates"] if row["reachable"]]
        selected = plan["selected"]
        if rows and self.reference == "gaussian":
            views = [{"id": row["goal_id"], "camera": row["camera_pose_world"]} for row in rows]
            rendered = self.render(candidate, capture[4]["intrinsics"], views, False)
            self.result.setdefault("render_seconds", []).append(rendered["latency_sec"])
            write_json(self.session / "reobservation_render.json", rendered)
            by_id = {row["id"]: row for row in rendered["views"]}
            if by_id:
                for row in rows:
                    source = by_id[row["goal_id"]]
                    row["gaussian_utility"] = row["utility"] + source["visibility"] * min(1., source["alpha_pixels"] / 35.)
                selected = max(rows, key=lambda row: (row["gaussian_utility"], -row["path_length_m"]))
        write_json(self.session / "reobservation_plan.json", {**plan, "geometry_selected": plan["selected"], "selected": selected})
        if not selected:
            return "reobservation_failure"
        self.result["reobserve"] = True
        self.progress("navigating to reobserve")
        navigation = self.drive(selected["pose"])
        self.result["navigation"].append(navigation)
        self.result["reobservation_navigation"] = navigation
        write_json(self.session / "reobservation_navigation.json", navigation)
        if navigation["status"] != "succeeded":
            return "system_timeout" if "timeout" in navigation["status"] else "reobservation_failure"
        second = self.capture_rgbd("second_view")
        self.result["final_camera_world"] = second[3][:3, 3].tolist()
        return self.verify_view(second, task, candidate)["decision"]

    def execute(self):
        start = time.monotonic()
        baseline = self.fixture("contacts")
        terminal = self.execute_trial()
        contacts = Counter(self.fixture("contacts")["contacts"]) - Counter(baseline["contacts"])
        non_floor = non_floor_contacts(contacts, read(self.session / "floor_markings.json"))
        self.result.update(terminal=terminal, wall_time_sec=time.monotonic() - start,
                           contact_reports=sum(non_floor.values()), contact_by_object=non_floor,
                           raw_contact_by_object=dict(contacts))
        write_json(self.session / "published_paths.json", self.routes)
        write_json(self.session / "episode_result.json", {**self.result, "state": "passed"})
        return 0


def run(session):
    request = read(session / "episode_request.json")
    config, connection = request["trial"], request["connection"]
    seed = config["public"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    tunnel = None
    observer = executor = episode = None
    try:
        if config["method"] != "usd_oracle":
            tunnel = open_tunnel(session, connection)
            health = health_from_tunnel(tunnel, connection["port"])
            connection["threshold"] = health["verification_threshold"]
            write_json(session / "services.json", health)
        rclpy.init(args=[])
        preflight(session / "navigation_health.json")
        observer = RgbdObserver(read(session / "camera_config.json"))
        executor = SingleThreadedExecutor()
        executor.add_node(observer)
        episode = Episode(session, config, connection, observer, executor)
        return episode.execute()
    except Exception as error:
        (session / "episode_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        result = episode.result if episode else {"id": config["public"]["id"], "method": config["method"]}
        write_json(session / "episode_result.json", {**result, "state": "failed", "terminal": "system_crash", "error": str(error)})
        return 1
    finally:
        if executor:
            executor.remove_node(observer)
            observer.destroy_node()
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    sys.exit(run(cli.parse_args().session.resolve()))
