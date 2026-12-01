"""Check that the ROS 2 navigation stack is safe to accept a goal."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import rclpy
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from rosgraph_msgs.msg import Clock
from tf2_ros import Buffer, TransformListener


LIFECYCLE_NODES = ("bt_navigator", "planner_server", "controller_server")


def evaluate_health(snapshot: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return the overall health and stable names for failed checks."""
    failed: list[str] = []

    clock = snapshot["clock"]
    if clock["message_count"] < 2 or not clock["advancing"]:
        failed.append("clock_not_advancing")

    if snapshot["odom"]["message_count"] < 1:
        failed.append("odom_not_received")

    if not snapshot["navigate_to_pose_action"]["ready"]:
        failed.append("navigate_to_pose_action_unavailable")

    for node_name, state in snapshot["lifecycle"].items():
        if state != "active":
            failed.append(f"{node_name}_not_active")

    if not snapshot["tf"]["map_to_base_link_available"]:
        failed.append("map_to_base_link_unavailable")

    return not failed, failed


class NavigationHealthCheck(Node):
    """Collect a bounded snapshot of the inputs required by NavigateToPose."""

    def __init__(self, node_name: str = "inspection_navigation_health_check") -> None:
        super().__init__(node_name)
        self._clock_count = 0
        self._clock_first_ns: int | None = None
        self._clock_last_ns: int | None = None
        self._odom_count = 0
        self._odom_sample: dict[str, float] | None = None

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/chassis/odom", self._on_odom, 10)

        self._action_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self._state_clients = {
            name: self.create_client(GetState, f"/{name}/get_state")
            for name in LIFECYCLE_NODES
        }
        self._state_futures: dict[str, Any] = {}
        self._states: dict[str, str | None] = {name: None for name in LIFECYCLE_NODES}

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=False)

    def _on_clock(self, message: Clock) -> None:
        stamp_ns = message.clock.sec * 1_000_000_000 + message.clock.nanosec
        self._clock_count += 1
        if self._clock_first_ns is None:
            self._clock_first_ns = stamp_ns
        self._clock_last_ns = stamp_ns

    def _on_odom(self, message: Odometry) -> None:
        self._odom_count += 1
        pose = message.pose.pose
        self._odom_sample = {
            "x": pose.position.x,
            "y": pose.position.y,
            "yaw": math.atan2(
                2.0 * (pose.orientation.w * pose.orientation.z),
                1.0 - 2.0 * pose.orientation.z * pose.orientation.z,
            ),
        }

    def _request_lifecycle_states(self) -> None:
        for name, client in self._state_clients.items():
            if name not in self._state_futures and client.service_is_ready():
                self._state_futures[name] = client.call_async(GetState.Request())

        for name, future in self._state_futures.items():
            if self._states[name] is not None or not future.done():
                continue
            try:
                response = future.result()
                self._states[name] = response.current_state.label if response else "no_response"
            except Exception as error:  # noqa: BLE001 - report ROS service failures in JSON
                self._states[name] = f"error: {error}"

    def collect(self, timeout_sec: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        transform = None

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            self._request_lifecycle_states()

            if transform is None:
                try:
                    transform = self._tf_buffer.lookup_transform(
                        "map", "base_link", rclpy.time.Time()
                    )
                except Exception:  # noqa: BLE001 - absence is the health result
                    pass

            clock_advancing = (
                self._clock_first_ns is not None
                and self._clock_last_ns is not None
                and self._clock_last_ns > self._clock_first_ns
            )
            complete = (
                clock_advancing
                and self._odom_count > 0
                and self._action_client.server_is_ready()
                and all(state is not None for state in self._states.values())
                and transform is not None
            )
            if complete:
                break

        tf_sample = None
        if transform is not None:
            tf_sample = {
                "x": transform.transform.translation.x,
                "y": transform.transform.translation.y,
                "z": transform.transform.translation.z,
                "qz": transform.transform.rotation.z,
                "qw": transform.transform.rotation.w,
            }

        return {
            "clock": {
                "topic": "/clock",
                "message_count": self._clock_count,
                "first_time_ns": self._clock_first_ns,
                "last_time_ns": self._clock_last_ns,
                "advancing": (
                    self._clock_first_ns is not None
                    and self._clock_last_ns is not None
                    and self._clock_last_ns > self._clock_first_ns
                ),
            },
            "odom": {
                "topic": "/chassis/odom",
                "message_count": self._odom_count,
                "sample": self._odom_sample,
            },
            "navigate_to_pose_action": {
                "name": "/navigate_to_pose",
                "ready": self._action_client.server_is_ready(),
            },
            "lifecycle": self._states,
            "tf": {
                "target_frame": "map",
                "source_frame": "base_link",
                "map_to_base_link_available": transform is not None,
                "sample": tf_sample,
            },
        }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify ROS 2/Nav2 health before sending a navigation goal."
    )
    parser.add_argument("--timeout-sec", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(remove_ros_args(args=sys.argv)[1:])


def main() -> None:
    args = parse_arguments()
    if args.timeout_sec <= 0:
        raise SystemExit("--timeout-sec must be positive")

    rclpy.init(args=sys.argv)
    node = NavigationHealthCheck()
    try:
        snapshot = node.collect(args.timeout_sec)
        healthy, failed_checks = evaluate_health(snapshot)
        report = {
            "schema_version": "1.0",
            "status": "healthy" if healthy else "unhealthy",
            "checked_at_unix_sec": time.time(),
            "timeout_sec": args.timeout_sec,
            "failed_checks": failed_checks,
            "checks": snapshot,
            "recommended_action": None if healthy else "restart_local_ros_stack",
        }
        output = json.dumps(report, indent=2, sort_keys=True)
        print(output)

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")

        raise SystemExit(0 if healthy else 1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
