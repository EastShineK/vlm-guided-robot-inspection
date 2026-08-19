from inspection_navigation.navigation_health_check import evaluate_health


def make_snapshot() -> dict:
    return {
        "clock": {"message_count": 2, "advancing": True},
        "odom": {"message_count": 1},
        "navigate_to_pose_action": {"ready": True},
        "lifecycle": {
            "bt_navigator": "active",
            "planner_server": "active",
            "controller_server": "active",
        },
        "tf": {"map_to_base_link_available": True},
    }


def test_healthy_snapshot_passes() -> None:
    healthy, failed = evaluate_health(make_snapshot())

    assert healthy is True
    assert failed == []


def test_missing_tf_fails_with_stable_reason() -> None:
    snapshot = make_snapshot()
    snapshot["tf"]["map_to_base_link_available"] = False

    healthy, failed = evaluate_health(snapshot)

    assert healthy is False
    assert failed == ["map_to_base_link_unavailable"]


def test_reports_all_navigation_failures() -> None:
    snapshot = make_snapshot()
    snapshot["clock"] = {"message_count": 1, "advancing": False}
    snapshot["odom"]["message_count"] = 0
    snapshot["navigate_to_pose_action"]["ready"] = False
    snapshot["lifecycle"]["planner_server"] = None

    healthy, failed = evaluate_health(snapshot)

    assert healthy is False
    assert failed == [
        "clock_not_advancing",
        "odom_not_received",
        "navigate_to_pose_action_unavailable",
        "planner_server_not_active",
    ]
