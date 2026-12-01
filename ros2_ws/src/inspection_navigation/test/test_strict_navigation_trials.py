import math

import pytest

from inspection_navigation.diagnostic_bag import evaluate_bag_coverage
from inspection_navigation.strict_navigation_trials import angular_error, evaluate_start_pose


def test_angular_error_wraps_across_pi():
    assert angular_error(-math.pi + 0.1, math.pi - 0.1) == pytest.approx(0.2)


def test_evaluate_start_pose_accepts_pose_inside_both_tolerances():
    result = evaluate_start_pose(
        {"x": -6.0, "y": -1.0, "yaw": math.pi - 0.1},
        {"x": -6.03, "y": -1.0, "yaw": math.pi},
        position_tolerance_m=0.25,
        yaw_tolerance_rad=0.25,
    )
    assert result["within_tolerance"] is True


def test_evaluate_start_pose_rejects_missing_pose():
    assert not evaluate_start_pose(
        None,
        {"x": 0.0, "y": 0.0, "yaw": 0.0},
        position_tolerance_m=0.25,
        yaw_tolerance_rad=0.25,
    )["within_tolerance"]


def test_bag_coverage_accepts_one_topic_from_each_alternative_group():
    counts = {
        "/clock": 10,
        "/tf": 20,
        "/chassis/odom": 10,
        "/plan_smoothed": 2,
        "/local_plan": 4,
        "/cmd_vel_nav": 30,
    }
    assert evaluate_bag_coverage(counts) == (True, [])


def test_bag_coverage_reports_missing_group():
    ok, missing = evaluate_bag_coverage(
        {"/clock": 1, "/tf": 1, "/chassis/odom": 1}
    )
    assert ok is False
    assert set(missing) == {"global_plan", "local_plan", "cmd_vel"}
