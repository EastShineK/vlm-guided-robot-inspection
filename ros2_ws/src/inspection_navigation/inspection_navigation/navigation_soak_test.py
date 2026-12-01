"""Observe an idle navigation stack and probe it using the same ROS 2 context."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from rosgraph_msgs.msg import Clock
from tf2_ros import Buffer, TransformListener

from inspection_navigation.navigate_goal_batch import make_goal_result
from inspection_navigation.navigate_to_pose_client import (
    NavigateToPoseClient,
    quaternion_to_yaw,
)
from inspection_navigation.navigation_health_check import NavigationHealthCheck, evaluate_health
from inspection_navigation.result_writer import write_result


def evaluate_soak_sample(sample: dict[str, Any]) -> list[str]:
    """Return stable failure labels for one passive interval sample."""
    failures: list[str] = []
    if sample["clock_message_delta"] < 1 or sample["simulation_time_delta_ns"] <= 0:
        failures.append("clock_not_advancing")
    if sample["odom_message_delta"] < 1:
        failures.append("odom_not_received")
    if not sample["tf_available"]:
        failures.append("map_to_base_link_unavailable")
    if not sample["navigate_to_pose_action_ready"]:
        failures.append("navigate_to_pose_action_unavailable")
    if sample["wall_gap_sec"] > sample["expected_period_sec"] * 2.0:
        failures.append("host_scheduling_or_suspend_gap")
    return failures


def classify_soak_result(
    samples: list[dict[str, Any]],
    end_health_ok: bool,
    post_idle_goal_status: str | None,
) -> str:
    """Classify the same-session result without guessing about late joiners."""
    labels = {
        label
        for sample in samples
        for label in sample.get("failures", evaluate_soak_sample(sample))
    }
    if "host_scheduling_or_suspend_gap" in labels:
        return "host_gap_detected"
    if "clock_not_advancing" in labels or "odom_not_received" in labels:
        return "simulation_stream_stalled"
    if "map_to_base_link_unavailable" in labels:
        return "tf_path_lost"
    if "navigate_to_pose_action_unavailable" in labels or not end_health_ok:
        return "navigation_graph_or_discovery_lost"
    if post_idle_goal_status != "succeeded":
        return "action_execution_failed_after_idle"
    return "same_session_no_disconnect_reproduced"


class WindowsSleepGuard:
    """Temporarily keep Windows awake without changing the power plan."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.active = False

    def acquire(self) -> None:
        if not self.enabled or os.name != "nt":
            return
        result = ctypes.windll.kernel32.SetThreadExecutionState(
            self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
        )
        if result == 0:
            raise OSError("SetThreadExecutionState failed")
        self.active = True

    def release(self) -> None:
        if not self.active or os.name != "nt":
            return
        ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
        self.active = False


class NavigationSoakMonitor(Node):
    """Passively count core streams and inspect the local graph cache."""

    def __init__(self) -> None:
        super().__init__("inspection_navigation_soak_monitor")
        self.clock_count = 0
        self.clock_last_ns: int | None = None
        self.odom_count = 0
        self.odom_last: dict[str, float] | None = None
        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/chassis/odom", self._on_odom, 10)
        self.action_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self, spin_thread=False
        )

    def _on_clock(self, message: Clock) -> None:
        self.clock_count += 1
        self.clock_last_ns = (
            message.clock.sec * 1_000_000_000 + message.clock.nanosec
        )

    def _on_odom(self, message: Odometry) -> None:
        self.odom_count += 1
        pose = message.pose.pose
        self.odom_last = {
            "x": float(pose.position.x),
            "y": float(pose.position.y),
            "yaw": quaternion_to_yaw(
                float(pose.orientation.z), float(pose.orientation.w)
            ),
        }

    def sample(
        self,
        previous: dict[str, Any],
        expected_period_sec: float,
        expected_wall_time: float,
    ) -> dict[str, Any]:
        now_wall = time.time()
        now_monotonic = time.monotonic()
        tf_pose = None
        try:
            transform = self.tf_buffer.lookup_transform(
                "map", "base_link", rclpy.time.Time()
            )
            rotation = transform.transform.rotation
            tf_pose = {
                "x": float(transform.transform.translation.x),
                "y": float(transform.transform.translation.y),
                "yaw": quaternion_to_yaw(float(rotation.z), float(rotation.w)),
            }
        except Exception:  # noqa: BLE001 - absence is recorded, not raised
            pass

        clock_previous = previous.get("clock_last_ns")
        sample = {
            "wall_time_unix_sec": now_wall,
            "monotonic_sec": now_monotonic,
            "expected_period_sec": expected_period_sec,
            "wall_gap_sec": max(0.0, now_monotonic - expected_wall_time),
            "clock_message_count": self.clock_count,
            "clock_message_delta": self.clock_count
            - int(previous.get("clock_count", 0)),
            "simulation_time_ns": self.clock_last_ns,
            "simulation_time_delta_ns": (
                0
                if self.clock_last_ns is None or clock_previous is None
                else self.clock_last_ns - int(clock_previous)
            ),
            "odom_message_count": self.odom_count,
            "odom_message_delta": self.odom_count - int(previous.get("odom_count", 0)),
            "odom_sample": self.odom_last,
            "tf_available": tf_pose is not None,
            "tf_pose": tf_pose,
            "navigate_to_pose_action_ready": self.action_client.server_is_ready(),
        }
        sample["failures"] = evaluate_soak_sample(sample)
        return sample


def health_report(node_name: str, timeout_sec: float) -> dict[str, Any]:
    node = NavigationHealthCheck(node_name)
    try:
        snapshot = node.collect(timeout_sec)
        healthy, failed_checks = evaluate_health(snapshot)
        return {
            "status": "healthy" if healthy else "unhealthy",
            "failed_checks": failed_checks,
            "checks": snapshot,
        }
    finally:
        node.destroy_node()


def execute_post_idle_goal(
    args: argparse.Namespace,
    monitor: NavigationSoakMonitor,
    executor: SingleThreadedExecutor,
) -> dict[str, Any]:
    goal = {
        "run_id": "step03_post_idle_goal",
        "x": args.post_idle_x,
        "y": args.post_idle_y,
        "yaw": args.post_idle_yaw,
    }
    report = make_goal_result(goal)
    started = time.monotonic()
    node = NavigateToPoseClient(
        goal["x"], goal["y"], goal["yaw"], node_name="rx_post_idle_goal"
    )
    executor.add_node(node)
    try:
        report.update(
            node.execute(
                args.goal_timeout_sec,
                spin_once=lambda timeout: executor.spin_once(timeout_sec=timeout),
            )
        )
        report["navigation_time_sec"] = node.navigation_time_sec
        report["path_length_m"] = node.path_length_m
        report["recovery_count"] = node.recovery_count
        report["final_pose"] = node.final_pose
        report["feedback_count"] = node.feedback_count
        if node.final_pose is not None:
            report["final_distance_to_goal_m"] = math.dist(
                (node.final_pose["x"], node.final_pose["y"]),
                (goal["x"], goal["y"]),
            )
    except Exception as error:  # noqa: BLE001
        report.update(status="client_error", failure_reason=str(error))
    finally:
        report["wall_time_sec"] = time.monotonic() - started
        executor.remove_node(node)
        node.destroy_node()
    return report


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor an idle Nav2 stack and send a same-session probe goal."
    )
    parser.add_argument("--duration-sec", type=float, default=3600.0)
    parser.add_argument("--sample-period-sec", type=float, default=30.0)
    parser.add_argument("--health-timeout-sec", type=float, default=30.0)
    parser.add_argument("--goal-timeout-sec", type=float, default=180.0)
    parser.add_argument("--post-idle-x", type=float, required=True)
    parser.add_argument("--post-idle-y", type=float, required=True)
    parser.add_argument("--post-idle-yaw", type=float, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prevent-system-sleep", action="store_true")
    return parser.parse_args(remove_ros_args(args=sys.argv)[1:])


def main() -> None:
    args = parse_arguments()
    started = time.monotonic()
    exit_code = 1
    monitor: NavigationSoakMonitor | None = None
    executor: SingleThreadedExecutor | None = None
    guard = WindowsSleepGuard(args.prevent_system_sleep)
    samples: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "not_started",
        "same_ros_context": True,
        "duration_sec": args.duration_sec,
        "sample_period_sec": args.sample_period_sec,
        "prevent_system_sleep": args.prevent_system_sleep,
        "start_health": None,
        "end_health": None,
        "sample_count": 0,
        "unhealthy_sample_count": 0,
        "classification": None,
        "post_idle_goal": None,
        "samples_output": str(args.samples_output.resolve()),
        "wall_time_sec": None,
        "failure_reason": None,
    }

    try:
        if not all(
            value > 0
            for value in (
                args.duration_sec,
                args.sample_period_sec,
                args.health_timeout_sec,
                args.goal_timeout_sec,
            )
        ):
            raise ValueError("duration, period, and timeout values must be positive")

        args.samples_output.parent.mkdir(parents=True, exist_ok=True)
        rclpy.init(args=sys.argv)
        report["start_health"] = health_report(
            "rx_soak_start_health", args.health_timeout_sec
        )
        if report["start_health"]["status"] != "healthy":
            report.update(
                status="preflight_failed",
                failure_reason=", ".join(
                    report["start_health"]["failed_checks"]
                ),
            )
        else:
            monitor = NavigationSoakMonitor()
            executor = SingleThreadedExecutor()
            executor.add_node(monitor)
            guard.acquire()
            report["status"] = "monitoring"
            warmup_deadline = time.monotonic() + min(2.0, args.sample_period_sec)
            while rclpy.ok() and time.monotonic() < warmup_deadline:
                executor.spin_once(timeout_sec=0.1)
            previous = {
                "clock_count": monitor.clock_count,
                "clock_last_ns": monitor.clock_last_ns,
                "odom_count": monitor.odom_count,
            }
            deadline = time.monotonic() + args.duration_sec
            next_sample = time.monotonic() + args.sample_period_sec
            with args.samples_output.open("w", encoding="utf-8") as stream:
                while rclpy.ok() and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=0.1)
                    if time.monotonic() < next_sample:
                        continue
                    sample = monitor.sample(
                        previous,
                        expected_period_sec=args.sample_period_sec,
                        expected_wall_time=next_sample,
                    )
                    samples.append(sample)
                    stream.write(json.dumps(sample, sort_keys=True) + "\n")
                    stream.flush()
                    print(
                        json.dumps(
                            {
                                "sample": len(samples),
                                "failures": sample["failures"],
                                "simulation_time_ns": sample["simulation_time_ns"],
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    previous = {
                        "clock_count": sample["clock_message_count"],
                        "clock_last_ns": sample["simulation_time_ns"],
                        "odom_count": sample["odom_message_count"],
                    }
                    next_sample += args.sample_period_sec

            guard.release()
            report["end_health"] = health_report(
                "rx_soak_end_health", args.health_timeout_sec
            )
            report["post_idle_goal"] = execute_post_idle_goal(
                args, monitor, executor
            )
            report["sample_count"] = len(samples)
            report["unhealthy_sample_count"] = sum(
                bool(sample["failures"]) for sample in samples
            )
            end_healthy = report["end_health"]["status"] == "healthy"
            post_status = report["post_idle_goal"]["status"]
            report["classification"] = classify_soak_result(
                samples, end_healthy, post_status
            )
            succeeded = (
                bool(samples)
                and report["unhealthy_sample_count"] == 0
                and end_healthy
                and post_status == "succeeded"
            )
            report["status"] = "succeeded" if succeeded else "failed"
            if not succeeded:
                report["failure_reason"] = report["classification"]
            exit_code = 0 if succeeded else 1
    except Exception as error:  # noqa: BLE001 - always persist the soak result
        report.update(status="runner_error", failure_reason=str(error))
    finally:
        guard.release()
        report["wall_time_sec"] = time.monotonic() - started
        write_result(args.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        if executor is not None:
            if monitor is not None:
                executor.remove_node(monitor)
            executor.shutdown()
        if monitor is not None:
            monitor.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(exit_code)
