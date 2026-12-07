"""Run one clock-aligned Nav2 and RGB verification episode in Isaac Sim."""

import argparse
import base64
from collections import deque
import json
from math import hypot
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image as PillowImage
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from rgbd_capture.camera_transforms import matrix_from_transform
from rgbd_capture.rgbd_capture_node import pinhole_intrinsics, preflight, stamp_ns
from rgbd_capture.rgbd_dataset_writer import rgb_pixels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.target_verification.protocol import call, disposition, validate_verdict, write_json
from tools.target_verification.live_geometry import map_alignment, project_hint


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Observer(Node):
    def __init__(self, camera):
        super().__init__("warehouse_live_verifier")
        self.camera = camera
        self.images = deque(maxlen=16)
        self.infos = deque(maxlen=24)
        self.clock_ns = 0
        self.latest_odom_ns = 0
        self.still_since = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(Image, camera["rgb_topic"], self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, camera["info_topic"], self.on_info, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/chassis/odom", self.on_odom, qos_profile_sensor_data)

    def on_clock(self, message):
        self.clock_ns = stamp_ns(message.clock)

    def on_image(self, message):
        self.images.append(message)

    def on_info(self, message):
        self.infos.append(message)

    def on_odom(self, message):
        twist = message.twist.twist
        stamp = stamp_ns(message.header.stamp)
        self.latest_odom_ns = stamp
        if hypot(twist.linear.x, twist.linear.y) <= 0.025 and abs(twist.angular.z) <= 0.04:
            if self.still_since is None:
                self.still_since = stamp
        else:
            self.still_since = None

    def stationary(self):
        return (self.still_since is not None and self.clock_ns > 0
                and self.latest_odom_ns - self.still_since >= 500_000_000
                and abs(self.clock_ns - self.latest_odom_ns) <= 500_000_000)

    def align(self):
        if not self.stationary():
            return None
        try:
            world = self.tf.lookup_transform(self.camera["world_frame"], self.camera["base_frame"], Time())
            stamp = Time.from_msg(world.header.stamp)
            in_map = self.tf.lookup_transform("map", "base_link", stamp)
        except TransformException:
            return None
        a, b = matrix_from_transform(world.transform), matrix_from_transform(in_map.transform)
        return {"world_from_map": map_alignment(a, b), "stamp_ns": stamp.nanoseconds,
                "world_from_base": a.tolist(), "map_from_base": b.tolist()}

    def fresh_rgb(self, after):
        if not self.stationary():
            return None
        for image in reversed(self.images):
            ns = stamp_ns(image.header.stamp)
            if ns <= after or image.header.frame_id != self.camera["optical_frame"]:
                continue
            infos = [item for item in self.infos if item.header.frame_id == image.header.frame_id
                     and (item.width, item.height) == (image.width, image.height)]
            if not infos:
                continue
            info = min(infos, key=lambda item: abs(stamp_ns(item.header.stamp) - ns))
            info_ns = stamp_ns(info.header.stamp)
            if abs(info_ns - ns) > 500_000_000:
                continue
            try:
                pose = self.tf.lookup_transform(self.camera["world_frame"], image.header.frame_id, Time.from_msg(image.header.stamp))
            except TransformException:
                continue
            if stamp_ns(pose.header.stamp) != ns:
                continue
            return image, ns, info_ns, pinhole_intrinsics(info), matrix_from_transform(pose.transform)
        return None


def until(executor, method, timeout, message):
    end = time.monotonic() + timeout
    while rclpy.ok() and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.1)
        value = method()
        if value is not None and value is not False:
            return value
    raise RuntimeError(message)


def open_tunnel(session, config):
    port = config["port"]
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid API port")
    with (session / "tunnel.log").open("wb") as log:
        return subprocess.Popen([
            "ssh", "-N", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", config["server"],
        ], stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)


def health_from_tunnel(process, port):
    for _ in range(20):
        if process.poll() is not None:
            raise RuntimeError("The SSH tunnel exited. See tunnel.log")
        try:
            code, health = call(port, "/health", timeout=2)
            if code == 200 and health["backend"] == "qwen":
                return health
        except (OSError, ValueError):
            pass
        time.sleep(0.3)
    raise RuntimeError("The Qwen verification endpoint is unavailable through the tunnel")


def run(session):
    config = read(session / "episode_request.json")
    query_file = Path(config["query_result"]).resolve()
    record = read(query_file)
    cluster_id = config["cluster_id"]
    if record["parser"]["status"] != "parsed" or record["query"]["status"] != "matched":
        raise ValueError("Select a parsed and matched object query")
    candidate = next((row for row in record["query"]["candidates"] if row["cluster_id"] == cluster_id), None)
    if not candidate or not candidate["eligible_for_approach_planning"]:
        raise ValueError("Selected cluster is ineligible for approach planning")
    task = record["parser"]["task"]
    write_json(session / "task_request.json", {"task_id": task["task_id"], "instruction": record["instruction"]})
    write_json(session / "task_plan.json", task)
    write_json(session / "candidates.json", record["query"])
    phase = "opening private tunnel"

    def progress(next_phase):
        nonlocal phase
        phase = next_phase
        write_json(session / "episode_progress.json", {"phase": phase})

    tunnel = None
    observer = None
    navigation = None
    executor = None
    try:
        tunnel = open_tunnel(session, config)
        health = health_from_tunnel(tunnel, config["port"])
        write_json(session / "verifier_health.json", health)
        progress("checking current Nav2 and camera transforms")
        rclpy.init(args=[])
        preflight(session / "navigation_health.json")
        observer = Observer(read(session / "camera_config.json"))
        executor = SingleThreadedExecutor()
        executor.add_node(observer)
        alignment = until(executor, observer.align, 65, "No stationary synchronized world/map base transform")
        write_json(session / "map_alignment.json", alignment)
        progress("checking observation pose with current Nav2")
        plan_path = session / "planner_result.json"
        plan = subprocess.run([
            sys.executable, str(ROOT / "tools/object_query/check_observation_pose.py"),
            "--request-result", str(query_file), "--cluster-id", cluster_id,
            "--world-from-map", *(f"{v:.9f}" for v in alignment["world_from_map"]),
            "--standoff-m", *(str(v) for v in config["standoffs_m"]),
            "--output", str(plan_path),
            "--costmap-output", str(session / "costmap.npz"),
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
           timeout=100, creationflags=subprocess.CREATE_NO_WINDOW)
        (session / "planner.err.log").write_text(plan.stderr, encoding="utf-8")
        (session / "planner.out.log").write_text(plan.stdout, encoding="utf-8")
        if not plan_path.is_file():
            raise RuntimeError(f"Pose planner exited with code {plan.returncode}; see planner logs")
        goal = read(plan_path)
        if plan.returncode or goal["status"] != "path_checked":
            raise RuntimeError(f"Pose planner returned {goal['status']}; see planner logs")
        write_json(session / "selected_goal.json", goal)
        progress("navigating to checked observation pose")
        point = goal["goal"]
        navigation = NavigateToPoseClient(point["x_m"], point["y_m"], point["yaw_rad"])
        executor.add_node(navigation)
        nav = navigation.execute(200, lambda seconds: executor.spin_once(timeout_sec=seconds))
        write_json(session / "navigation_result.json", nav)
        if not nav["accepted"] or nav["status"] != "succeeded":
            raise RuntimeError(f"Nav2 ended as {nav['status']}")
        progress("capturing after arrival and stationary odometry")
        observer.still_since = None
        until(executor, observer.stationary, 45, "Robot did not report stationary odometry")
        requested_ns = observer.clock_ns
        capture = until(executor, lambda: observer.fresh_rgb(requested_ns), 60, "No new RGB frame with matching optical TF")
        image, stamp, info_ns, intrinsics, pose = capture
        rgb = session / "live_rgb.png"
        PillowImage.fromarray(rgb_pixels(image)).save(rgb)
        hint = project_hint(candidate, pose, intrinsics)
        write_json(session / "capture.json", {
            "request_timestamp_ns": requested_ns, "rgb_timestamp_ns": stamp, "camera_info_timestamp_ns": info_ns,
            "optical_frame": image.header.frame_id, "T_world_camera": pose.tolist(), "intrinsics": intrinsics,
            "target_hint": hint, "image": rgb.name, "encoding": "PNG",
        })
        progress("verifying the live RGB")
        request = {
            "instruction": record["instruction"], "task": task, "cluster_id": cluster_id,
            "frame_timestamp_ns": stamp, "target_box_xyxy": hint["box_xyxy"] if hint else None,
        }
        write_json(session / "vlm_request.json", {**request, "image": rgb.name})
        code, envelope = call(config["port"], "/verify", {
            **request, "live_rgb_png": base64.b64encode(rgb.read_bytes()).decode("ascii"),
        })
        write_json(session / "vlm_http_response.json", {"http_status": code, "response": envelope})
        (session / "vlm_raw_response.txt").write_text(
            "\n\n".join(attempt["raw"] for attempt in envelope.get("attempts", [])), encoding="utf-8",
        )
        if code != 200:
            raise RuntimeError(f"The verification endpoint returned HTTP {code}")
        verdict = validate_verdict(envelope["verdict"], task["task_id"], cluster_id)
        write_json(session / "verification.json", verdict)
        action = disposition(verdict, health["verification_threshold"], 0, task["max_reobservations"])
        result = {"state": "passed" if action == "finish" else "failed", "phase": phase, "action": action,
                  "task_id": task["task_id"], "cluster_id": cluster_id, "decision": verdict["decision"],
                  "confidence": verdict["confidence"], "session": session.name, "navigation_status": nav["status"]}
        write_json(session / "episode_result.json", result)
        return 0 if result["state"] == "passed" else 2
    except Exception as error:
        (session / "episode_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(session / "episode_result.json", {
            "state": "failed", "phase": phase, "session": session.name, "error": str(error),
        })
        return 1
    finally:
        if executor:
            if navigation:
                executor.remove_node(navigation)
                navigation.destroy_node()
            executor.remove_node(observer)
            observer.destroy_node()
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    sys.exit(run(parser.parse_args().session.resolve()))
