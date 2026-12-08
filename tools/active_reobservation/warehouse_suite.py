"""Run four controlled warehouse episodes with one optional extra observation."""

import argparse
import base64
from collections import Counter, deque
import json
from math import atan2
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image as PillowImage
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from rgbd_capture.rgbd_capture_node import preflight, stamp_ns
from rgbd_capture.rgbd_dataset_writer import depth_meters, rgb_pixels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.target_verification.protocol import call, validate_verdict, write_json
from server.task_planning.observation_pose import WorldFromMap
from server.task_planning.reobservation import ObservationState, effective_decision, plan_reobservation, view_quality
from tools.object_query.ros_path import RosPath
from tools.target_verification.live_geometry import project_hint
from tools.target_verification.run_episode import Observer, health_from_tunnel, open_tunnel, read, until


CONFIG = ROOT / "configs/active_reobservation/warehouse_scenarios.json"


class RgbdObserver(Observer):
    def __init__(self, camera):
        super().__init__(camera)
        self.depth = deque(maxlen=24)
        self.create_subscription(Image, camera["depth_topic"], self.on_depth, qos_profile_sensor_data)

    def on_depth(self, image):
        self.depth.append(image)

    def fresh_pair(self, after):
        rgb = self.fresh_rgb(after)
        if rgb is None:
            return None
        image, stamp, *_ = rgb
        aligned = next((depth for depth in reversed(self.depth)
                        if stamp_ns(depth.header.stamp) == stamp
                        and depth.header.frame_id == image.header.frame_id
                        and (depth.width, depth.height) == (image.width, image.height)), None)
        return (*rgb, aligned) if aligned is not None else None


class Suite:
    def __init__(self, session, config, connection, observer, executor):
        self.session = session
        self.config = config
        self.policy = config["policy"]
        if self.policy["max_reobservations"] != 1:
            raise ValueError("Exactly one extra observation is allowed")
        self.connection = connection
        self.observer = observer
        self.executor = executor
        self.planner = RosPath(observer, self.spin)
        self.camera_in_base = np.asarray(read(session / "scene_ready.json")["T_base_camera"], dtype=float)
        self.request_count = 0
        self.current_id = ""

    def progress(self, phase, **kwargs):
        write_json(self.session / "episode_progress.json", {"case": self.current_id, "phase": phase, **kwargs})

    def spin(self, seconds):
        self.executor.spin_once(timeout_sec=seconds)

    def fixture(self, action, **kwargs):
        folder = self.session / "fixture"
        if not (folder / "ready.json").is_file():
            raise RuntimeError("PhysX fixture and contact monitor did not load")
        self.request_count += 1
        stem = f"fixture_{self.request_count:03}"
        request = folder / f"{stem}.request.json"
        response = folder / f"{stem}.response.json"
        write_json(request, {"action": action, **kwargs})
        until(self.executor, response.is_file, 20, "Isaac Sim fixture request timed out")
        result = read(response)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def navigate(self, pose):
        node = NavigateToPoseClient(pose["x_m"], pose["y_m"], pose["yaw_rad"])
        self.executor.add_node(node)
        started = time.monotonic()
        try:
            result = node.execute(230, self.spin)
            return {**result, "wall_time_sec": time.monotonic() - started,
                    "feedback_path_length_m": node.path_length_m, "feedback_count": node.feedback_count,
                    "last_feedback_pose": node.final_pose}
        finally:
            self.executor.remove_node(node)
            node.destroy_node()

    def capture(self, folder, instruction, task, candidate):
        folder.mkdir()
        self.observer.still_since = None
        until(self.executor, self.observer.stationary, 45, "Robot did not settle before capturing")
        after = self.observer.clock_ns
        packet = until(self.executor, lambda: self.observer.fresh_pair(after), 50, "No new synchronized RGB-D frame and TF")
        image, stamp, info_ns, intrinsics, camera, depth = packet
        pixels = depth_meters(depth)
        hint = project_hint(candidate, camera, intrinsics)
        quality = view_quality(hint, pixels, self.policy)
        rgb = folder / "live_rgb.png"
        PillowImage.fromarray(rgb_pixels(image)).save(rgb)
        np.savez_compressed(folder / "depth.npz", optical_z_m=pixels)
        write_json(folder / "capture.json", {
            "request_timestamp_ns": after, "rgb_timestamp_ns": stamp, "depth_timestamp_ns": stamp_ns(depth.header.stamp),
            "camera_info_timestamp_ns": info_ns, "T_world_camera": camera.tolist(), "intrinsics": intrinsics,
            "target_hint": hint, "quality": quality,
        })
        request = {
            "instruction": instruction, "task": task, "cluster_id": candidate["cluster_id"],
            "frame_timestamp_ns": stamp, "target_box_xyxy": hint["box_xyxy"] if hint else None,
        }
        write_json(folder / "request.json", {**request, "image": rgb.name})
        code, response = call(self.connection["port"], "/verify", {
            **request, "live_rgb_png": base64.b64encode(rgb.read_bytes()).decode("ascii"),
        })
        write_json(folder / "response.json", {"http_status": code, "response": response})
        if code != 200:
            raise RuntimeError(f"Verifier returned HTTP {code}")
        verdict = validate_verdict(response["verdict"], task["task_id"], candidate["cluster_id"])
        decision = effective_decision(verdict, quality, self.connection["threshold"])
        result = {"verdict": verdict, "decision": decision, "quality": quality}
        write_json(folder / "verification.json", result)
        return result, camera, intrinsics

    def case(self, index, cfg):
        self.current_id = cfg["id"]
        folder = self.session / "cases" / cfg["id"]
        folder.mkdir()
        requests = Path(self.connection["query_requests"])
        query = read(requests / f"{cfg['task_record']}.json")
        selection = query if "candidate_record" not in cfg else read(requests / f"{cfg['candidate_record']}.json")
        candidate = next(row for row in selection["query"]["candidates"] if row["cluster_id"] == cfg["cluster_id"]
                         and row["eligible_for_approach_planning"])
        if query["query"]["status"] != "matched" or query["parser"]["task"]["target"]["category"] != candidate["label"]:
            raise ValueError("Scenario needs a resolved task and a candidate of the same category")
        task = {**query["parser"]["task"], "max_reobservations": 1}
        write_json(folder / "scenario.json", cfg)
        write_json(folder / "task.json", task)
        write_json(folder / "candidate.json", candidate)
        self.progress("preparing initial warehouse view", case_index=index)
        initial_contacts = self.fixture("spawn", **cfg["occluder"]) if "occluder" in cfg else self.fixture("clear")
        alignment = until(self.executor, self.observer.align, 65, "Live map/world calibration is unavailable")
        write_json(folder / "map_alignment.json", alignment)
        transform = WorldFromMap(*alignment["world_from_map"])
        x, y = transform.xy_to_map(*cfg["initial_world_xy"])
        target_x, target_y = transform.xy_to_map(*candidate["center_world_m"][:2])
        initial_goal = {"frame_id": "map", "x_m": x, "y_m": y, "yaw_rad": atan2(target_y - y, target_x - x)}
        route = self.planner.compute(initial_goal)
        write_json(folder / "initial_plan.json", {"pose": initial_goal, "nav2": route})
        if route["status"] != "reachable":
            raise RuntimeError(f"Initial viewpoint has no checked path: {route}")
        self.progress("navigating to initial view", case_index=index)
        navigation = self.navigate(initial_goal)
        write_json(folder / "initial_navigation.json", navigation)
        if navigation["status"] != "succeeded":
            raise RuntimeError(f"Initial navigation {navigation['status']}")
        state = ObservationState(task["task_id"], candidate["cluster_id"])
        self.progress("evaluating initial live RGB-D", case_index=index)
        first, camera, intrinsics = self.capture(folder / "initial_view", query["instruction"], task, candidate)
        state.previous_view_pose = camera.tolist()
        state.previous_goal = initial_goal
        state.observe(first["decision"], first["verdict"]["missing_evidence"])
        write_json(folder / "state_machine.json", state.as_dict())
        second = selected = follow_navigation = None
        terminal = "success" if state.state == "SUCCESS" else "wrong_target_rejected"
        if state.state == "PLAN_REOBSERVATION":
            self.progress("ranking and path-checking reobservation views", case_index=index)
            grid = self.planner.snapshot(time.monotonic())
            origin = grid.origin
            np.savez_compressed(folder / "costmap.npz", cells=grid.cells, resolution=grid.resolution,
                                origin=[origin.x_m, origin.y_m, origin.yaw_rad])
            plan = plan_reobservation(
                candidate, transform, grid, camera, self.camera_in_base, intrinsics, first["quality"],
                state.missing_evidence, self.policy, self.planner.compute, cfg.get("fixture_keepout_radius_m"),
            )
            write_json(folder / "candidate_goals.json", plan)
            state.candidate_goals = plan["candidates"]
            selected = plan["selected"]
            allowed = state.dispatch(selected)
            write_json(folder / "state_machine.json", state.as_dict())
            if not allowed:
                terminal = "no_reachable_reobservation"
            else:
                self.progress("navigating to distinct reobservation pose", case_index=index)
                follow_navigation = self.navigate(selected["pose"])
                write_json(folder / "reobservation_navigation.json", follow_navigation)
                state.arrived(follow_navigation)
                write_json(folder / "state_machine.json", state.as_dict())
                if state.state == "VERIFY_AGAIN":
                    self.progress("verifying second fresh camera view", case_index=index)
                    second, second_camera, _ = self.capture(folder / "second_view", query["instruction"], task, candidate)
                    state.observe(second["decision"], second["verdict"]["missing_evidence"])
                    center = np.asarray(candidate["center_world_m"])[:2]
                    before = camera[:2, 3] - center
                    after = second_camera[:2, 3] - center
                    second["actual_shift_m"] = float(np.linalg.norm(before - after))
                    second["actual_camera_angle_deg"] = float(np.degrees(np.arccos(np.clip(
                        np.dot(before, after) / max(1e-6, np.linalg.norm(before) * np.linalg.norm(after)), -1, 1))))
                    terminal = "success" if state.state == "SUCCESS" else "wrong_target_rejected" if cfg["id"] == "wrong_candidate" else "second_verification_failed"
                else:
                    terminal = "reobservation_navigation_failed"
        write_json(folder / "state_machine.json", state.as_dict())
        ending = self.fixture("contacts")
        contact_counts = Counter(ending["contacts"]) - Counter(initial_contacts["contacts"])
        passed = terminal == cfg["expected_terminal"] and not contact_counts
        if cfg["expected_terminal"] == "success":
            passed = (passed and first["decision"] == "uncertain" and second is not None
                      and second["actual_shift_m"] >= self.policy["minimum_camera_baseline_m"]
                      and second["actual_camera_angle_deg"] >= self.policy["minimum_baseline_deg"])
            if cfg["id"] == "partial_occlusion":
                passed = passed and first["quality"]["occluded"] and not second["quality"]["occluded"]
            if cfg["id"] == "distant_observation":
                passed = (passed and first["quality"]["too_small"] and not second["quality"]["too_small"]
                          and second["quality"]["predicted_depth_m"] < first["quality"]["predicted_depth_m"])
        if cfg["expected_terminal"] == "no_reachable_reobservation":
            passed = passed and state.reobservation_count == 0 and follow_navigation is None
        result = {
            "id": cfg["id"], "passed": bool(passed), "terminal": terminal, "initial": first, "second": second,
            "initial_expectation": cfg["expected_initial"], "reobservation_count": state.reobservation_count,
            "reobservation_navigation": follow_navigation, "non_floor_contact_reports": sum(contact_counts.values()),
            "contact_by_object": dict(contact_counts), "selected_pose": selected,
        }
        write_json(folder / "result.json", result)
        return result

    def execute(self):
        (self.session / "cases").mkdir()
        results = []
        for index, scenario in enumerate(self.config["scenarios"], 1):
            try:
                result = self.case(index, scenario)
            except Exception as error:
                (self.session / "cases" / scenario["id"] / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                result = {"id": scenario["id"], "passed": False, "terminal": "runtime_error", "error": str(error)}
            results.append(result)
            write_json(self.session / "case_results.json", results)
        completed = [row for row in results if "initial" in row]
        planned = [row for row in completed if row["reobservation_navigation"]]
        uncertain = [row for row in completed if row["initial"]["decision"] == "uncertain"]
        non_uncertain = [row for row in completed if row["initial"]["decision"] != "uncertain"]
        positives = [row for row in completed if row["id"] in ("partial_occlusion", "distant_observation")]
        report = {
            "state": "passed" if all(r["passed"] for r in results) else "failed",
            "visibility_source": "calibrated_projection_and_costmap",
            "cases": results, "scenario_count": len(results), "completed": len(completed),
            "initial_verification_accuracy": sum(row["initial"]["decision"] == row["initial_expectation"] for row in completed) / len(results),
            "final_scenario_accuracy": sum(row["passed"] for row in results) / len(results),
            "positive_verification_before": sum(row["initial"]["decision"] == "verified" for row in positives),
            "positive_verification_after": sum(row["terminal"] == "success" for row in positives),
            "uncertain_count": len(uncertain), "uncertain_to_verified": sum(row["terminal"] == "success" for row in uncertain),
            "unnecessary_reobservation_count": sum(row["reobservation_count"] > 0 for row in non_uncertain),
            "initial_non_uncertain_count": len(non_uncertain),
            "reobservation_navigation_attempts": len(planned),
            "reobservation_navigation_successes": sum(row["reobservation_navigation"]["status"] == "succeeded" for row in planned),
            "additional_feedback_path_length_m": sum(row["reobservation_navigation"]["feedback_path_length_m"] for row in planned),
            "additional_wall_time_sec": sum(row["reobservation_navigation"]["wall_time_sec"] for row in planned),
            "non_floor_contact_reports": sum(row["non_floor_contact_reports"] for row in completed),
            "no_candidate_safe_failures": sum(row["terminal"] == "no_reachable_reobservation" and row["passed"] for row in completed),
        }
        write_json(self.session / "episode_result.json", report)
        self.progress("suite completed", state=report["state"])
        return 0 if report["state"] == "passed" else 1


def run(session):
    connection = read(session / "episode_request.json")
    config = read(Path(connection["scenario_config"])) if "scenario_config" in connection else read(CONFIG)
    write_json(session / "scenario_config.json", config)
    tunnel = open_tunnel(session, connection)
    executor = observer = None
    try:
        health = health_from_tunnel(tunnel, connection["port"])
        write_json(session / "verifier_health.json", health)
        connection["threshold"] = health["verification_threshold"]
        rclpy.init(args=[])
        preflight(session / "navigation_health.json")
        observer = RgbdObserver(read(session / "camera_config.json"))
        executor = SingleThreadedExecutor()
        executor.add_node(observer)
        return Suite(session, config, connection, observer, executor).execute()
    finally:
        if executor:
            executor.remove_node(observer)
            observer.destroy_node()
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        if tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    sys.exit(run(cli.parse_args().session.resolve()))
