"""Run fixed-start Nav2 trials and record a diagnostic rosbag."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformListener

from inspection_navigation.diagnostic_bag import (
    DEFAULT_BAG_TOPICS,
    DiagnosticBagRecorder,
    evaluate_bag_coverage,
)
from inspection_navigation.navigate_goal_batch import load_goals, make_goal_result
from inspection_navigation.navigate_to_pose_client import (
    NavigateToPoseClient,
    quaternion_to_yaw,
)
from inspection_navigation.navigation_health_check import NavigationHealthCheck, evaluate_health
from inspection_navigation.result_writer import write_result


def angular_error(actual: float, expected: float) -> float:
    """Return the smallest absolute angle difference in radians."""
    return abs((actual - expected + math.pi) % (2.0 * math.pi) - math.pi)


def evaluate_start_pose(
    pose: dict[str, float] | None,
    home: dict[str, float],
    position_tolerance_m: float,
    yaw_tolerance_rad: float,
) -> dict[str, Any]:
    """Measure whether a trial really started from the configured home pose."""
    if pose is None:
        return {
            "pose": None,
            "position_error_m": None,
            "yaw_error_rad": None,
            "within_tolerance": False,
        }
    position_error = math.dist((pose["x"], pose["y"]), (home["x"], home["y"]))
    yaw_error = angular_error(pose["yaw"], home["yaw"])
    return {
        "pose": pose,
        "position_error_m": position_error,
        "yaw_error_rad": yaw_error,
        "within_tolerance": (
            position_error <= position_tolerance_m
            and yaw_error <= yaw_tolerance_rad
        ),
    }


class MapPoseProbe(Node):
    """Keep the latest map-to-base transform in the shared ROS 2 context."""

    def __init__(self) -> None:
        super().__init__("rx_step03_map_pose_probe")
        self._buffer = Buffer()
        self._listener = TransformListener(self._buffer, self, spin_thread=False)

    def current_pose(self) -> dict[str, float] | None:
        try:
            transform = self._buffer.lookup_transform(
                "map", "base_link", rclpy.time.Time()
            )
        except Exception:  # noqa: BLE001 - missing TF is a trial result
            return None
        rotation = transform.transform.rotation
        return {
            "x": float(transform.transform.translation.x),
            "y": float(transform.transform.translation.y),
            "yaw": quaternion_to_yaw(float(rotation.z), float(rotation.w)),
        }


def wait_for_pose(
    probe: MapPoseProbe,
    executor: SingleThreadedExecutor,
    timeout_sec: float,
) -> dict[str, float] | None:
    deadline = time.monotonic() + timeout_sec
    pose = None
    while rclpy.ok() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.1)
        pose = probe.current_pose()
        if pose is not None:
            break
    return pose


def execute_goal(
    goal: dict[str, Any],
    node_name: str,
    timeout_sec: float,
    executor: SingleThreadedExecutor,
) -> dict[str, Any]:
    """Execute one goal and return the standard persisted result schema."""
    report = make_goal_result(goal)
    started = time.monotonic()
    node = NavigateToPoseClient(
        goal["x"], goal["y"], goal["yaw"], node_name=node_name
    )
    executor.add_node(node)
    try:
        report.update(
            node.execute(
                timeout_sec,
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
    except Exception as error:  # noqa: BLE001 - preserve every trial outcome
        report.update(status="client_error", failure_reason=str(error))
    finally:
        report["wall_time_sec"] = time.monotonic() - started
        executor.remove_node(node)
        node.destroy_node()
    return report


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run five Nav2 goals from the same measured home pose."
    )
    parser.add_argument("--goals-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--bag-output", type=Path, required=True)
    parser.add_argument("--home-x", type=float, required=True)
    parser.add_argument("--home-y", type=float, required=True)
    parser.add_argument("--home-yaw", type=float, required=True)
    parser.add_argument("--position-tolerance-m", type=float, default=0.25)
    parser.add_argument("--yaw-tolerance-rad", type=float, default=0.25)
    parser.add_argument("--goal-timeout-sec", type=float, default=180.0)
    parser.add_argument("--health-timeout-sec", type=float, default=30.0)
    parser.add_argument("--pose-timeout-sec", type=float, default=10.0)
    parser.add_argument("--expected-trials", type=int, default=5)
    parser.add_argument("--continue-on-failure", action="store_true")
    parser.add_argument(
        "--bag-topic",
        action="append",
        dest="bag_topics",
        help="Topic to record; repeat the option. Defaults to navigation diagnostics.",
    )
    return parser.parse_args(remove_ros_args(args=sys.argv)[1:])


def main() -> None:
    args = parse_arguments()
    started = time.monotonic()
    exit_code = 1
    executor: SingleThreadedExecutor | None = None
    health_node: NavigationHealthCheck | None = None
    pose_probe: MapPoseProbe | None = None
    recorder: DiagnosticBagRecorder | None = None
    home = {"x": args.home_x, "y": args.home_y, "yaw": args.home_yaw}
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "not_started",
        "home": home,
        "position_tolerance_m": args.position_tolerance_m,
        "yaw_tolerance_rad": args.yaw_tolerance_rad,
        "expected_trials": args.expected_trials,
        "trial_count": 0,
        "accepted_count": 0,
        "succeeded_count": 0,
        "same_start_count": 0,
        "health_check": None,
        "bag": None,
        "trials": [],
        "wall_time_sec": None,
        "failure_reason": None,
    }

    try:
        numeric_values = (
            args.position_tolerance_m,
            args.yaw_tolerance_rad,
            args.goal_timeout_sec,
            args.health_timeout_sec,
            args.pose_timeout_sec,
        )
        if args.expected_trials <= 0 or not all(value > 0 for value in numeric_values):
            raise ValueError("trial count and timeout/tolerance values must be positive")
        goals = load_goals(args.goals_file)
        if len(goals) != args.expected_trials:
            raise ValueError(
                f"expected {args.expected_trials} goals, found {len(goals)}"
            )

        rclpy.init(args=sys.argv)
        health_node = NavigationHealthCheck("rx_step03_strict_preflight")
        snapshot = health_node.collect(args.health_timeout_sec)
        healthy, failed_checks = evaluate_health(snapshot)
        summary["health_check"] = {
            "status": "healthy" if healthy else "unhealthy",
            "failed_checks": failed_checks,
            "checks": snapshot,
        }
        health_node.destroy_node()
        health_node = None
        if not healthy:
            summary.update(
                status="preflight_failed",
                failure_reason=", ".join(failed_checks),
            )
        else:
            executor = SingleThreadedExecutor()
            pose_probe = MapPoseProbe()
            recorder = DiagnosticBagRecorder(
                args.bag_output,
                args.bag_topics or DEFAULT_BAG_TOPICS,
            )
            executor.add_node(pose_probe)
            executor.add_node(recorder)
            recorder.discover_and_subscribe(
                timeout_sec=10.0,
                spin_once=lambda timeout: executor.spin_once(timeout_sec=timeout),
            )

            summary["status"] = "running"
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for index, target in enumerate(goals, start=1):
                home_goal = {
                    "run_id": f"step03_home_{index:02d}",
                    **home,
                }
                home_result = execute_goal(
                    home_goal,
                    node_name=f"rx_step03_home_{index:02d}",
                    timeout_sec=args.goal_timeout_sec,
                    executor=executor,
                )
                start_pose = wait_for_pose(
                    pose_probe, executor, timeout_sec=args.pose_timeout_sec
                )
                start_check = evaluate_start_pose(
                    start_pose,
                    home,
                    args.position_tolerance_m,
                    args.yaw_tolerance_rad,
                )
                target_result = make_goal_result(target)
                if home_result["status"] != "succeeded":
                    target_result.update(
                        status="home_failed",
                        failure_reason="home navigation did not succeed",
                    )
                elif not start_check["within_tolerance"]:
                    target_result.update(
                        status="start_pose_out_of_tolerance",
                        failure_reason="measured start pose was outside home tolerance",
                    )
                else:
                    target_result = execute_goal(
                        target,
                        node_name=f"rx_step03_trial_{index:02d}",
                        timeout_sec=args.goal_timeout_sec,
                        executor=executor,
                    )

                trial = {
                    "trial_index": index,
                    "home_result": home_result,
                    "start_check": start_check,
                    "target_result": target_result,
                }
                summary["trials"].append(trial)
                write_result(args.output_dir / f"strict_trial_{index:02d}.json", trial)

                failed = (
                    home_result["status"] != "succeeded"
                    or not start_check["within_tolerance"]
                    or target_result["status"] != "succeeded"
                )
                if failed and not args.continue_on_failure:
                    break

            for _ in range(10):
                executor.spin_once(timeout_sec=0.1)

            recorder.close()
            coverage_ok, missing_groups = evaluate_bag_coverage(recorder.topic_counts)
            summary["bag"] = {
                "output": str(recorder.output),
                "topic_types": recorder.topic_types,
                "topic_counts": recorder.topic_counts,
                "coverage_ok": coverage_ok,
                "missing_required_groups": missing_groups,
            }
            summary["trial_count"] = len(summary["trials"])
            summary["accepted_count"] = sum(
                bool(trial["target_result"]["accepted"])
                for trial in summary["trials"]
            )
            summary["succeeded_count"] = sum(
                trial["target_result"]["status"] == "succeeded"
                for trial in summary["trials"]
            )
            summary["same_start_count"] = sum(
                bool(trial["start_check"]["within_tolerance"])
                for trial in summary["trials"]
            )
            complete = (
                summary["trial_count"] == args.expected_trials
                and summary["accepted_count"] == args.expected_trials
                and summary["succeeded_count"] == args.expected_trials
                and summary["same_start_count"] == args.expected_trials
                and coverage_ok
            )
            summary["status"] = "succeeded" if complete else "failed"
            if not complete:
                summary["failure_reason"] = (
                    "one or more fixed-start trials or bag requirements failed"
                )
            exit_code = 0 if complete else 1
    except Exception as error:  # noqa: BLE001 - always persist a result artifact
        summary.update(status="runner_error", failure_reason=str(error))
    finally:
        if recorder is not None and summary["bag"] is None:
            try:
                recorder.close()
                coverage_ok, missing_groups = evaluate_bag_coverage(
                    recorder.topic_counts
                )
                summary["bag"] = {
                    "output": str(recorder.output),
                    "topic_types": recorder.topic_types,
                    "topic_counts": recorder.topic_counts,
                    "coverage_ok": coverage_ok,
                    "missing_required_groups": missing_groups,
                }
            except Exception as close_error:  # noqa: BLE001
                summary["bag"] = {"close_error": str(close_error)}
        summary["wall_time_sec"] = time.monotonic() - started
        write_result(args.summary_output, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))

        if executor is not None:
            if recorder is not None:
                executor.remove_node(recorder)
            if pose_probe is not None:
                executor.remove_node(pose_probe)
            executor.shutdown()
        if recorder is not None:
            recorder.destroy_node()
        if pose_probe is not None:
            pose_probe.destroy_node()
        if health_node is not None:
            health_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(exit_code)
