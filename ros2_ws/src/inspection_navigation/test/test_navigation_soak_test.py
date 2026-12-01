from inspection_navigation.navigation_soak_test import (
    classify_soak_result,
    evaluate_soak_sample,
)


def healthy_sample():
    return {
        "clock_message_delta": 20,
        "simulation_time_delta_ns": 1_000_000_000,
        "odom_message_delta": 20,
        "tf_available": True,
        "navigate_to_pose_action_ready": True,
        "wall_gap_sec": 0.01,
        "expected_period_sec": 1.0,
    }


def test_evaluate_soak_sample_accepts_healthy_interval():
    assert evaluate_soak_sample(healthy_sample()) == []


def test_evaluate_soak_sample_reports_independent_failures():
    sample = healthy_sample()
    sample.update(
        clock_message_delta=0,
        simulation_time_delta_ns=0,
        tf_available=False,
        navigate_to_pose_action_ready=False,
    )
    assert evaluate_soak_sample(sample) == [
        "clock_not_advancing",
        "map_to_base_link_unavailable",
        "navigate_to_pose_action_unavailable",
    ]


def test_classify_soak_result_reports_no_same_session_disconnect():
    sample = healthy_sample()
    sample["failures"] = []
    assert (
        classify_soak_result([sample], True, "succeeded")
        == "same_session_no_disconnect_reproduced"
    )


def test_classify_soak_result_prioritizes_host_gap():
    sample = healthy_sample()
    sample["failures"] = ["host_scheduling_or_suspend_gap"]
    assert classify_soak_result([sample], False, "aborted") == "host_gap_detected"
