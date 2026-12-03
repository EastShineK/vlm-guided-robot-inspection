"""Record time-aligned camera frames while surveying the warehouse with Nav2."""

import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import shutil
import sys
import time

import message_filters
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from inspection_navigation.navigation_health_check import NavigationHealthCheck, evaluate_health

from .camera_transforms import body_from_camera, is_rigid, matrix_from_transform, pose_delta
from .rgbd_dataset_writer import DatasetWriter, atomic_json, depth_mask, depth_meters, rgb_pixels


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def pinhole_intrinsics(info):
    k = [float(v) for v in info.k]
    distortion = np.asarray(info.d)
    if (len(k) != 9 or not np.isfinite(k).all() or min(k[0], k[4]) <= 0
            or not np.allclose([k[1], k[3], k[6], k[7], k[8]], [0, 0, 0, 0, 1])
            or not np.allclose(distortion, 0, atol=1e-10)):
        raise ValueError("CameraInfo does not describe an undistorted pinhole camera")
    return dict(width=info.width, height=info.height, model="pinhole", K_row_major=k,
                fx=k[0], fy=k[4], cx=k[2], cy=k[5], distortion_model="none",
                distortion_coefficients=[], source_distortion_model=info.distortion_model,
                optical_frame=info.header.frame_id)


class CaptureNode(Node):
    def __init__(self, config, mode, writer, metadata):
        super().__init__("rgbd_capture")
        self.camera = config["camera"]
        self.capture = config["capture"]
        self.limit = config[mode]["max_frames"]
        self.writer = writer
        self.counts = Counter()
        self.infos = deque(maxlen=40)
        self.pending = deque(maxlen=24)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.last_pose = None
        self.last_ns = -1
        self.reference = np.asarray(metadata["T_base_camera"], dtype=float)
        if not is_rigid(self.reference):
            raise ValueError("Authored camera mount is not a rigid transform")
        self.create_subscription(CameraInfo, self.camera["info_topic"], self.on_camera_info, qos_profile_sensor_data)
        rgb = message_filters.Subscriber(self, Image, self.camera["rgb_topic"], qos_profile=qos_profile_sensor_data)
        depth = message_filters.Subscriber(self, Image, self.camera["depth_topic"], qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb, depth], queue_size=18, slop=self.capture["sync_limit_ms"] / 1000,
        )
        self.sync.registerCallback(self.push_pair)

    def on_camera_info(self, info):
        self.infos.append(info)

    def push_pair(self, rgb, depth):
        self.counts["synchronized_pairs"] += 1
        if len(self.pending) == self.pending.maxlen:
            self.counts["queue_overflow"] += 1
        self.pending.append((time.monotonic(), rgb, depth))

    def drain(self):
        if self.writer.count >= self.limit:
            self.pending.clear()
            return
        while self.pending:
            arrived, rgb, depth = self.pending[0]
            try:
                self.try_frame(rgb, depth)
            except TransformException:
                if time.monotonic() - arrived < 3:
                    return
                self.counts["tf_timeout"] += 1
            self.pending.popleft()
            if self.writer.count >= self.limit:
                return

    def try_frame(self, rgb, depth):
        ns = stamp_ns(rgb.header.stamp)
        depth_ns = stamp_ns(depth.header.stamp)
        too_soon = self.last_ns >= 0 and ns - self.last_ns < int(1e9 / self.capture["max_hz"])
        if ns <= 0 or too_soon:
            self.counts["rate_or_stamp"] += 1
            return
        if abs(ns - depth_ns) > self.capture["sync_limit_ms"] * 1e6:
            self.counts["timestamp_skew"] += 1
            return
        optical = self.camera["optical_frame"]
        expected_shape = self.camera["width"], self.camera["height"]
        if not ((rgb.width, rgb.height) == (depth.width, depth.height) == expected_shape
                and rgb.header.frame_id == depth.header.frame_id == optical):
            self.counts["camera_frame_or_shape"] += 1
            return
        infos = [i for i in self.infos if i.header.frame_id == optical
                 and (i.width, i.height) == expected_shape]
        if not infos:
            self.counts["missing_camera_info"] += 1
            return
        info = min(infos, key=lambda i: abs(stamp_ns(i.header.stamp) - ns))
        if abs(stamp_ns(info.header.stamp) - ns) > 0.5e9:
            self.counts["stale_camera_info"] += 1
            return
        world = self.camera["world_frame"]
        stamp = Time.from_msg(rgb.header.stamp)
        camera_tf = self.tf.lookup_transform(world, optical, stamp)
        base_tf = self.tf.lookup_transform(world, self.camera["base_frame"], stamp)
        if ns != stamp_ns(camera_tf.header.stamp) or ns != stamp_ns(base_tf.header.stamp):
            raise RuntimeError("TF lookup did not return the requested capture time")
        camera_pose = matrix_from_transform(camera_tf.transform)
        base_pose = matrix_from_transform(base_tf.transform)
        motion = pose_delta(self.reference, body_from_camera(base_pose, camera_pose))
        if motion[0] > 0.008 or motion[1] > 0.4:
            raise RuntimeError(f"Runtime TF differs from the USD mount: {motion} (m, degrees)")
        if self.last_pose is not None:
            translation, angle = pose_delta(self.last_pose, camera_pose)
            if translation < self.capture["min_translation_m"] and angle < self.capture["min_rotation_deg"]:
                self.counts["near_duplicate_pose"] += 1
                return
        try:
            intrinsics = pinhole_intrinsics(info)
            color = rgb_pixels(rgb)
            raw = depth_meters(depth)
        except ValueError:
            self.counts["invalid_encoding_or_intrinsics"] += 1
            return
        ratio = float(depth_mask(raw, self.camera["clipping_m"]).mean())
        if ratio < self.capture["min_valid_depth_ratio"]:
            self.counts["invalid_depth_ratio"] += 1
            return
        pose = dict(parent_frame=world, child_frame=optical, transform_type="T_world_camera",
                    matrix=camera_pose.tolist(), robot_base_frame=self.camera["base_frame"],
                    T_world_base=base_pose.tolist(), tf_timestamp_ns=stamp_ns(camera_tf.header.stamp))
        fields = dict(rgb_timestamp_ns=ns, depth_timestamp_ns=depth_ns, timestamp_sec=ns / 1e9,
                      camera_info_timestamp_ns=stamp_ns(info.header.stamp), optical_frame=optical,
                      rgb_encoding=rgb.encoding, depth_encoding=depth.encoding, depth_valid_ratio=ratio)
        self.writer.write(color, raw, pose, intrinsics, fields)
        self.last_pose, self.last_ns = camera_pose, ns
        if self.writer.count == 1 or self.writer.count % 25 == 0:
            print(f"Saved {self.writer.count} frames", flush=True)


def preflight(path):
    until = time.monotonic() + 120
    while True:
        health = NavigationHealthCheck()
        try:
            snapshot = health.collect(15)
            ready, failures = evaluate_health(snapshot)
        finally:
            health.destroy_node()
        atomic_json(path, dict(ready=ready, failures=failures, snapshot=snapshot))
        if ready:
            return
        if time.monotonic() >= until:
            raise RuntimeError(f"Nav2 preflight failed: {failures}")
        time.sleep(1)


def survey(node, executor, config, results, mode):
    def spin(seconds=0.05):
        executor.spin_once(timeout_sec=seconds)
        node.drain()

    until = time.monotonic() + 75
    while node.writer.count == 0 and time.monotonic() < until:
        spin()
    if node.writer.count == 0:
        counts = dict(node.counts)
        counts["camera_info_received"] = len(node.infos)
        raise RuntimeError(f"No aligned RGB-D frame with exact timestamp TF: {counts}")
    print("RGB-D, CameraInfo and exact-time TF confirmed", flush=True)
    until = time.monotonic() + 40
    while True:
        try:
            frame = node.tf.lookup_transform("map", "base_link", Time()).transform.translation
            break
        except TransformException as error:
            if time.monotonic() >= until:
                raise RuntimeError("Nav2 map-to-base TF did not warm up in the capture node") from error
        spin()
    previous = frame.x, frame.y
    for index, target in enumerate(config[mode]["waypoints"], start=1):
        heading = math.atan2(target[1] - previous[1], target[0] - previous[0])
        goal = [*target, heading]
        print(f"{mode} waypoint {index}: {goal}", flush=True)
        client = NavigateToPoseClient(*goal, node_name=f"rgbd_capture_{mode}_goal_{index}")
        executor.add_node(client)
        try:
            report = client.execute(config["capture"]["goal_timeout_sec"], spin)
            results.append(dict(report, target=goal, frames=node.writer.count, recoveries=client.recovery_count))
            atomic_json(node.writer.directory / "navigation.json", results)
            if client.final_pose:
                previous = client.final_pose["x"], client.final_pose["y"]
        finally:
            executor.remove_node(client)
            client.destroy_node()
        if len(results) >= 2 and all(r["status"] != "succeeded" for r in results[-2:]):
            raise RuntimeError("Two consecutive survey waypoints failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-metadata", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "survey"], default="survey")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metadata = json.loads(args.scene_metadata.read_text(encoding="utf-8"))
    writer = DatasetWriter(args.output_dir)
    shutil.copyfile(args.config, writer.directory / "capture_config.yaml")
    atomic_json(writer.directory / "scene.json", metadata)
    rclpy.init()
    executor = SingleThreadedExecutor()
    node = None
    results = []
    complete = False
    try:
        preflight(writer.directory / "health.json")
        node = CaptureNode(config, args.mode, writer, metadata)
        executor.add_node(node)
        survey(node, executor, config, results, args.mode)
        complete = True
    finally:
        writer.close(dict(schema_version=1, mode=args.mode, collection_complete=complete,
                          world_frame=config["camera"]["world_frame"], units="m",
                          T_world_camera="row-major camera optical coordinates to Isaac world",
                          optical_axes="x-right y-down z-forward", depth_type="optical_z_float32_m",
                          counts=dict(node.counts) if node else {}, waypoints=len(results)))
        if node is not None:
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
