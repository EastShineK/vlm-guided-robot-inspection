"""Offline regression tests for obstacle-replanning measurements and evidence."""

import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pytest
from PIL import Image
import yaml

from analyze_experiment import BAG_REQUIRED, FLOORS, bag_result, contact_result, static_map_check, video_result
from evidence import align_frames, crossing_offset, grid_counts, scan_hits, transform_xy


def test_stationary_pairs_recover_rotated_translated_frame():
    angle = math.radians(37)
    original = (6.4, -2.9, angle)
    samples = [(2.0, -1.0), (-3.8, 1.4)]
    truth = [transform_xy(original, xy) for xy in samples]
    recovered = align_frames(samples, truth)
    assert transform_xy(recovered, (-2.45, 2)) == pytest.approx(transform_xy(original, (-2.45, 2)))


@pytest.mark.parametrize("observed,world", [
    ([(0, 0), (0.9, 0)], [(4, 4), (4.9, 4)]),
    ([(0, 0), (5.0, 0)], [(4, 4), (11.0, 4)]),
])
def test_calibration_rejects_ambiguous_frames(observed, world):
    with pytest.raises(ValueError):
        align_frames(observed, world)


def test_scan_uses_sensor_orientation_translation_and_valid_ranges():
    root_half = math.sqrt(0.5)
    # Only valid measurement at angle zero points from (1,1) to (1,3) after yaw.
    distances = [np.nan, np.inf, 2.0, 0.01, 9.0]
    hits = scan_hits(distances, -0.4, 0.2, (0.1, 6), (1, 1), (0, 0, root_half, root_half),
                     (1, 3), (0.4, 0.4, 0.9))
    assert hits == 1


def test_lidar_projected_from_tilted_mount():
    root_half = math.sqrt(0.5)
    # Scan-plane +Y rotates into world +Z.
    assert scan_hits([2.0], math.pi / 2, 0, (0, 10), (4, 1), (root_half, 0, 0, root_half),
                     (4, 1), (0.2, 0.2, 0.9)) == 1


def test_rolling_grid_origin_rotation_and_unknown_cells():
    values = np.zeros((35, 35), dtype=np.int8)
    origin = (5, 7, math.pi / 2)
    center = transform_xy(origin, (1.05, 1.05))
    size = (0.4, 0.4, 0.9)
    assert grid_counts(values, 0.1, origin, center, size) == {"lethal": 0, "inflated": 0}
    values[10, 10] = 100
    values[10, 16] = 70
    values[10, 17] = -1
    assert grid_counts(values, 0.1, origin, center, size) == {"lethal": 1, "inflated": 1}
    assert grid_counts(values, 0.1, origin, (-20, -20), size) is None
    assert grid_counts(np.full_like(values, -1), 0.1, origin, center, size) is None


def test_path_crossing_requires_forward_progress_through_obstacle_plane():
    route = ((0, 2), (-6, 2), (-2.5, 2))
    assert crossing_offset([(0, 2), (-5, 2)], *route) == pytest.approx(0.0)
    assert crossing_offset([(-2, 2.4), (-3, 3.0)], *route) == pytest.approx(-0.7)
    assert crossing_offset([(-3, 3.0), (-2, 2.4)], *route) is None
    assert crossing_offset([(-3, 2), (-5, 2)], *route) is None
    assert crossing_offset([], *route) is None


def test_physics_requires_live_ground_control_and_flags_every_other_collider():
    assert contact_result({}) == (0, {}, None)
    ground = next(iter(FLOORS))
    assert contact_result({ground: 9}) == (9, {}, False)
    box = "/World/ObstacleReplanning/Box"
    assert contact_result({ground: 9, box: 3}) == (9, {box: 3}, True)
    assert contact_result({"/unfamiliar/floor": 7})[2] is True


def test_bag_verification_requires_actual_saved_messages(tmp_path):
    counts = {topic: 1 for topic in BAG_REQUIRED}
    (tmp_path / "metadata.yaml").write_text("rosbag2_bagfile_information: {}", encoding="utf-8")
    with sqlite3.connect(tmp_path / "trial.db3") as db:
        db.execute("CREATE TABLE topics(id INTEGER, name TEXT)")
        db.execute("CREATE TABLE messages(id INTEGER, topic_id INTEGER, timestamp INTEGER)")
        for i, topic in enumerate(sorted(counts), start=1):
            db.execute("INSERT INTO topics VALUES (?,?)", (i, topic))
            db.execute("INSERT INTO messages VALUES (?,?,?)", (i, i, 1000 + i))
    assert bag_result(tmp_path, counts)["verified"]
    with sqlite3.connect(tmp_path / "trial.db3") as db:
        db.execute("DELETE FROM messages WHERE topic_id=(SELECT id FROM topics WHERE name='/scan')")
    report = bag_result(tmp_path, counts)
    assert not report["verified"]
    assert report["missing"] == ["/scan"]


def test_video_requires_all_timestamped_frames(tmp_path):
    (tmp_path / "frame_times.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete viewport"):
        video_result(tmp_path, 0)
    frames = [{"file": f"{i:06d}.png", "wall_ns": i * 250000000} for i in range(2)]
    (tmp_path / "frame_times.json").write_text(json.dumps(frames), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing viewport frame"):
        video_result(tmp_path, 2)


def test_static_map_reads_ros_image_bottom_up_and_rejects_unknown(tmp_path):
    descriptor = tmp_path / "map.yaml"
    descriptor.write_text("image: map.png\nresolution: 1\norigin: [0,0,0]\nnegate: 0\nfree_thresh: 0.196\n")
    Image.fromarray(np.array([[205, 0], [254, 254]], dtype=np.uint8)).save(tmp_path / "map.png")
    box = {"map_xy": [0.5, 0.5], "size_xyz": [0.8, 0.6, 0.9]}
    assert static_map_check(descriptor, box)["all_free"]
    box["map_xy"] = [0.5, 1.5]
    assert not static_map_check(descriptor, box)["all_free"]
    box["map_xy"] = [10, 10]
    assert not static_map_check(descriptor, box)["all_free"]


@pytest.mark.parametrize("side,static", [("local", "static_map_layer"), ("global", "static_layer")])
def test_live_observations_survive_layer_composition(side, static):
    config = Path(__file__).resolve().parents[2] / "configs/nav2/carter_replanning.yaml"
    costmap = f"{side}_costmap"
    params = yaml.safe_load(config.read_text())[costmap][costmap]["ros__parameters"]
    layers = params["plugins"]
    assert layers.index(static) < layers.index("obstacle_layer") < layers.index("inflation_layer")
    scan = params["obstacle_layer"]["scan"]
    assert scan["topic"] == "/scan" and scan["marking"] and scan["clearing"]


def test_project_collision_monitor_can_trigger_on_lidar_returns():
    config = Path(__file__).resolve().parents[2] / "configs/nav2/carter_replanning.yaml"
    params = yaml.safe_load(config.read_text())
    monitor = params["collision_monitor"]["ros__parameters"]
    approach = monitor["FootprintApproach"]
    assert "FootprintApproach" in monitor["polygons"]
    assert approach["enabled"] and approach["action_type"] == "approach"
    assert approach["min_points"] == 4
    assert monitor["scan"]["enabled"] and monitor["scan"]["topic"] == "/scan"
    assert monitor["cmd_vel_in_topic"] == "cmd_vel_smoothed"
    assert monitor["cmd_vel_out_topic"] == "cmd_vel"
