"""Run multiple Nav2 goals in one long-lived ROS 2 context."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import rclpy
from rclpy.utilities import remove_ros_args

from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from inspection_navigation.navigation_health_check import NavigationHealthCheck, evaluate_health
from inspection_navigation.result_writer import write_result


def load_goals(path: Path) -> list[dict[str, Any]]:
    """Load and validate a non-empty JSON array of planar navigation goals."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("goals file must contain a non-empty JSON array")

    goals: list[dict[str, Any]] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"goal {index} must be a JSON object")
        try:
            x = float(item["x"])
            y = float(item["y"])
            yaw = float(item["yaw"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"goal {index} requires numeric x, y, and yaw") from error
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError(f"goal {index} contains a non-finite value")
        goals.append(
            {
                "run_id": str(item.get("run_id") or f"goal_{index:02d}"),
                "x": x,
                "y": y,
                "yaw": yaw,
            }
        )
    return goals


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute a JSON list of Nav2 goals in one ROS 2 process."
    )
    parser.add_argument("--goals-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--health-timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue with later goals after a rejected, aborted, or timed-out goal.",
    )
    return parser.parse_args(remove_ros_args(args=sys.argv)[1:])


def make_goal_result(goal: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "run_id": goal["run_id"],
        "goal_frame": "map",
        "requested_goal": {key: goal[key] for key in ("x", "y", "yaw")},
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
    }


def main() -> None:
    args = parse_arguments()
    batch_started = time.monotonic()
    exit_code = 1
    health_node: NavigationHealthCheck | None = None
    navigation_node: NavigateToPoseClient | None = None
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "not_started",
        "goals_file": str(args.goals_file.resolve()),
        "goal_count": 0,
        "accepted_count": 0,
        "succeeded_count": 0,
        "failed_count": 0,
        "wall_time_sec": None,
        "health_check": None,
        "results": [],
        "failure_reason": None,
    }

    try:
        if args.timeout_sec <= 0 or args.health_timeout_sec <= 0:
            raise ValueError("timeout values must be positive")
        goals = load_goals(args.goals_file)
        summary["goal_count"] = len(goals)

        rclpy.init(args=sys.argv)
        health_node = NavigationHealthCheck()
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
            summary["status"] = "running"
            for goal_index, goal in enumerate(goals, start=1):
                goal_started = time.monotonic()
                report = make_goal_result(goal)
                navigation_node = NavigateToPoseClient(
                    goal["x"],
                    goal["y"],
                    goal["yaw"],
                    node_name=f"rx_navigate_to_pose_trial_{goal_index:02d}",
                )
                try:
                    action_result = navigation_node.execute(args.timeout_sec)
                    report.update(action_result)
                    report["navigation_time_sec"] = navigation_node.navigation_time_sec
                    report["path_length_m"] = navigation_node.path_length_m
                    report["recovery_count"] = navigation_node.recovery_count
                    report["final_pose"] = navigation_node.final_pose
                    report["feedback_count"] = navigation_node.feedback_count
                    if navigation_node.final_pose is not None:
                        report["final_distance_to_goal_m"] = math.dist(
                            (
                                navigation_node.final_pose["x"],
                                navigation_node.final_pose["y"],
                            ),
                            (goal["x"], goal["y"]),
                        )
                except Exception as error:  # noqa: BLE001 - persist every outcome
                    report.update(status="client_error", failure_reason=str(error))
                finally:
                    report["wall_time_sec"] = time.monotonic() - goal_started
                    result_path = args.output_dir / f"{goal['run_id']}.json"
                    write_result(result_path, report)
                    summary["results"].append(
                        {
                            "run_id": goal["run_id"],
                            "output": str(result_path.resolve()),
                            "accepted": report["accepted"],
                            "status": report["status"],
                            "final_distance_to_goal_m": report[
                                "final_distance_to_goal_m"
                            ],
                        }
                    )
                    navigation_node.destroy_node()
                    navigation_node = None

                if not report["accepted"] or report["status"] != "succeeded":
                    if not args.continue_on_failure:
                        break

            summary["accepted_count"] = sum(
                bool(item["accepted"]) for item in summary["results"]
            )
            summary["succeeded_count"] = sum(
                item["status"] == "succeeded" for item in summary["results"]
            )
            summary["failed_count"] = len(summary["results"]) - summary[
                "succeeded_count"
            ]
            complete = summary["succeeded_count"] == summary["goal_count"]
            summary["status"] = "succeeded" if complete else "failed"
            if not complete:
                summary["failure_reason"] = "one or more navigation goals failed"
            exit_code = 0 if complete else 1
    except Exception as error:  # noqa: BLE001 - always write a summary artifact
        summary.update(status="batch_error", failure_reason=str(error))
    finally:
        summary["wall_time_sec"] = time.monotonic() - batch_started
        write_result(args.summary_output, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if navigation_node is not None:
            navigation_node.destroy_node()
        if health_node is not None:
            health_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(exit_code)
