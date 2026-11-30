"""Send one Nav2 NavigateToPose goal and persist a structured result."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from inspection_navigation.navigation_health_check import (
    NavigationHealthCheck,
    evaluate_health,
)
from inspection_navigation.result_writer import write_result


STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "unknown",
    GoalStatus.STATUS_ACCEPTED: "accepted",
    GoalStatus.STATUS_EXECUTING: "executing",
    GoalStatus.STATUS_CANCELING: "canceling",
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_CANCELED: "canceled",
    GoalStatus.STATUS_ABORTED: "aborted",
}


def yaw_to_quaternion(yaw: float) -> dict[str, float]:
    """Return a normalized Z-axis quaternion for a planar yaw angle."""
    return {
        "x": 0.0,
        "y": 0.0,
        "z": math.sin(yaw / 2.0),
        "w": math.cos(yaw / 2.0),
    }


def quaternion_to_yaw(z: float, w: float) -> float:
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


def duration_to_seconds(duration: Any) -> float | None:
    if duration is None:
        return None
    return float(duration.sec) + float(duration.nanosec) / 1_000_000_000.0


class NavigateToPoseClient(Node):
    """A bounded, one-goal action client with compact feedback aggregation."""

    def __init__(
        self,
        goal_x: float,
        goal_y: float,
        goal_yaw: float,
        node_name: str = "rx_navigate_to_pose_client",
    ) -> None:
        super().__init__(node_name)
        self._goal_x = goal_x
        self._goal_y = goal_y
        self._goal_yaw = goal_yaw
        self._action_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.feedback_count = 0
        self.path_length_m = 0.0
        self.recovery_count: int | None = None
        self.navigation_time_sec: float | None = None
        self.distance_remaining_m: float | None = None
        self.final_pose: dict[str, float] | None = None
        self._previous_feedback_xy: tuple[float, float] | None = None

    def _on_feedback(self, feedback_message: Any) -> None:
        feedback = feedback_message.feedback
        pose = feedback.current_pose.pose
        current_xy = (float(pose.position.x), float(pose.position.y))

        if self._previous_feedback_xy is not None:
            segment = math.dist(self._previous_feedback_xy, current_xy)
            if segment > 1e-4:
                self.path_length_m += segment
        self._previous_feedback_xy = current_xy

        self.feedback_count += 1
        self.recovery_count = int(feedback.number_of_recoveries)
        self.navigation_time_sec = duration_to_seconds(feedback.navigation_time)
        self.distance_remaining_m = float(feedback.distance_remaining)
        self.final_pose = {
            "x": current_xy[0],
            "y": current_xy[1],
            "yaw": quaternion_to_yaw(
                float(pose.orientation.z), float(pose.orientation.w)
            ),
        }

    def _make_goal(self) -> NavigateToPose.Goal:
        quaternion = yaw_to_quaternion(self._goal_yaw)
        pose = PoseStamped()
        pose.header.frame_id = "map"
        # A zero stamp requests the latest available transform in Nav2.
        pose.pose.position.x = self._goal_x
        pose.pose.position.y = self._goal_y
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = quaternion["x"]
        pose.pose.orientation.y = quaternion["y"]
        pose.pose.orientation.z = quaternion["z"]
        pose.pose.orientation.w = quaternion["w"]

        goal = NavigateToPose.Goal()
        goal.pose = pose
        return goal

    def execute(
        self,
        timeout_sec: float,
        spin_once: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Execute one goal while optionally spinning a shared executor."""
        def spin(timeout: float) -> None:
            if spin_once is None:
                rclpy.spin_once(self, timeout_sec=timeout)
            else:
                spin_once(timeout)

        started = time.monotonic()
        deadline = started + timeout_sec
        result: dict[str, Any] = {
            "accepted": False,
            "goal_id": None,
            "status": "action_server_unavailable",
            "failure_reason": "navigate_to_pose action server was not ready",
            "nav2_error_code": None,
            "nav2_error_msg": None,
        }

        while rclpy.ok() and time.monotonic() < deadline:
            spin(0.1)
            if self._action_client.server_is_ready():
                break
        else:
            return result

        send_future = self._action_client.send_goal_async(
            self._make_goal(), feedback_callback=self._on_feedback
        )
        while rclpy.ok() and not send_future.done() and time.monotonic() < deadline:
            spin(0.1)

        if not send_future.done() or send_future.result() is None:
            result.update(
                status="goal_response_timeout",
                failure_reason="timed out waiting for goal acceptance",
            )
            return result

        goal_handle = send_future.result()
        result["accepted"] = bool(goal_handle.accepted)
        result["goal_id"] = bytes(goal_handle.goal_id.uuid).hex()
        if not goal_handle.accepted:
            result.update(status="rejected", failure_reason="Nav2 rejected the goal")
            return result

        result.update(status="executing", failure_reason=None)
        action_result_future = goal_handle.get_result_async()
        while (
            rclpy.ok()
            and not action_result_future.done()
            and time.monotonic() < deadline
        ):
            spin(0.1)

        if not action_result_future.done():
            cancel_future = goal_handle.cancel_goal_async()
            cancel_deadline = time.monotonic() + 5.0
            while (
                rclpy.ok()
                and not cancel_future.done()
                and time.monotonic() < cancel_deadline
            ):
                spin(0.1)
            result.update(
                status="timeout_canceled" if cancel_future.done() else "timeout_cancel_failed",
                failure_reason=f"navigation exceeded {timeout_sec:.3f} seconds",
            )
            return result

        wrapped_result = action_result_future.result()
        status_code = int(wrapped_result.status)
        result["status"] = STATUS_NAMES.get(status_code, f"status_{status_code}")
        nav2_result = wrapped_result.result
        result["nav2_error_code"] = getattr(nav2_result, "error_code", None)
        result["nav2_error_msg"] = getattr(nav2_result, "error_msg", None) or None
        if result["status"] != "succeeded":
            result["failure_reason"] = (
                result["nav2_error_msg"] or f"Nav2 returned {result['status']}"
            )
        return result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send one validated Nav2 goal.")
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--yaw", type=float, required=True)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--health-timeout-sec", type=float, default=25.0)
    parser.add_argument("--run-id", default=f"goal_{uuid.uuid4().hex[:12]}")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(remove_ros_args(args=sys.argv)[1:])


def make_base_result(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "run_id": args.run_id,
        "goal_frame": "map",
        "requested_goal": {"x": args.x, "y": args.y, "yaw": args.yaw},
        "accepted": False,
        "status": "not_started",
        "navigation_time_sec": None,
        "wall_time_sec": None,
        "path_length_m": None,
        "recovery_count": None,
        "final_pose": None,
        "final_distance_to_goal_m": None,
        "failure_reason": None,
        "goal_id": None,
        "nav2_error_code": None,
        "nav2_error_msg": None,
        "feedback_count": 0,
        "health_check": None,
    }


def main() -> None:
    args = parse_arguments()
    report = make_base_result(args)
    wall_started = time.monotonic()
    exit_code = 1

    if args.timeout_sec <= 0 or args.health_timeout_sec <= 0:
        report.update(
            status="invalid_arguments",
            failure_reason="timeout values must be positive",
        )
        write_result(args.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(exit_code)

    rclpy.init(args=sys.argv)
    health_node: NavigationHealthCheck | None = None
    navigation_node: NavigateToPoseClient | None = None
    try:
        health_node = NavigationHealthCheck()
        snapshot = health_node.collect(args.health_timeout_sec)
        healthy, failed_checks = evaluate_health(snapshot)
        report["health_check"] = {
            "status": "healthy" if healthy else "unhealthy",
            "failed_checks": failed_checks,
            "checks": snapshot,
        }
        health_node.destroy_node()
        health_node = None

        if not healthy:
            report.update(
                status="preflight_failed",
                failure_reason=", ".join(failed_checks),
            )
        else:
            navigation_node = NavigateToPoseClient(args.x, args.y, args.yaw)
            action_result = navigation_node.execute(args.timeout_sec)
            report.update(action_result)
            report["navigation_time_sec"] = navigation_node.navigation_time_sec
            report["path_length_m"] = navigation_node.path_length_m
            report["recovery_count"] = navigation_node.recovery_count
            report["final_pose"] = navigation_node.final_pose
            report["feedback_count"] = navigation_node.feedback_count
            if navigation_node.final_pose is not None:
                report["final_distance_to_goal_m"] = math.dist(
                    (navigation_node.final_pose["x"], navigation_node.final_pose["y"]),
                    (args.x, args.y),
                )
            exit_code = 0 if report["status"] == "succeeded" else 1
    except Exception as error:  # noqa: BLE001 - always leave a result artifact
        report.update(status="client_error", failure_reason=str(error))
    finally:
        report["wall_time_sec"] = time.monotonic() - wall_started
        write_result(args.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        if navigation_node is not None:
            navigation_node.destroy_node()
        if health_node is not None:
            health_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(exit_code)
