import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rgbd_capture.camera_transforms import body_from_camera, is_rigid, matrix_from_transform, pose_delta
from rgbd_capture.rgbd_dataset_writer import DatasetWriter, atomic_json, depth_mask, depth_meters, rgb_pixels
from rgbd_capture.validate_rgbd_dataset import project_pixels, validate


def test_pack_bgr_rows_with_padding_and_convert_to_rgb():
    msg = SimpleNamespace(width=1, height=2, step=5, encoding="bgr8",
                          data=bytes([1, 2, 3, 9, 9, 4, 5, 6, 9, 9]))
    assert rgb_pixels(msg).tolist() == [[[3, 2, 1]], [[6, 5, 4]]]
    msg.step = 8
    with pytest.raises(ValueError, match="stride"):
        rgb_pixels(msg)


@pytest.mark.parametrize("dtype, encoding, units", [(">u2", "16UC1", [300, 1500]), (">f4", "32FC1", [0.3, 1.5])])
def test_depth_is_float32_metres_even_for_big_endian_messages(dtype, encoding, units):
    values = np.array(units, dtype=dtype)
    raw = values.tobytes() + b"pad"
    msg = SimpleNamespace(width=2, height=1, step=len(raw), encoding=encoding, is_bigendian=True, data=raw)
    result = depth_meters(msg)
    assert result.dtype == np.float32
    assert result.ravel() == pytest.approx([0.3, 1.5])
    assert depth_mask(np.array([0.0, 1.0, np.nan, np.inf, 30.0]), [0.1, 25]).tolist() == [False, True, False, False, False]


def test_camera_optical_pose_with_known_quaternion_and_relative_transform():
    q = SimpleNamespace(x=0.0, y=0.0, z=math.sqrt(0.5), w=math.sqrt(0.5))
    t = SimpleNamespace(translation=SimpleNamespace(x=3.0, y=0.0, z=2.0), rotation=q)
    base = matrix_from_transform(t)
    assert is_rigid(base)
    assert pose_delta(np.eye(4), base) == pytest.approx([math.sqrt(13), 90])
    offset = np.eye(4)
    offset[0, 3] = 0.18
    assert body_from_camera(base, base @ offset) == pytest.approx(offset)
    invalid = base.copy()
    invalid[3, 1] = 2
    assert not is_rigid(invalid)
    invalid = base.copy()
    invalid[:3, 0] *= -1
    assert not is_rigid(invalid)


def test_adjacent_view_projection_uses_optical_z_and_pose_direction():
    k = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1]], dtype=float)
    target = np.eye(4)
    target[0, 3] = 0.2
    pixels, depths = project_pixels(np.array([[320, 240], [100, 120]]), np.array([2.0, 4.0]),
                                    k, k, np.eye(4), target)
    np.testing.assert_allclose(pixels, [[280, 240], [80, 120]])
    np.testing.assert_allclose(depths, [2.0, 4.0])


def test_dataset_files_calibration_motion_and_reprojection_are_verified(tmp_path):
    root = tmp_path / "capture"
    writer = DatasetWriter(root)
    rgb = np.full((480, 640, 3), [140, 149, 168], dtype=np.uint8)
    depth = np.full((480, 640), 6, dtype=np.float32)
    config = {
        "camera": {"width": 640, "height": 480, "world_frame": "world", "optical_frame": "optical",
                   "clipping_m": [0.1, 25]},
        "capture": {"min_valid_depth_ratio": 0.45, "min_translation_m": 0.085,
                    "min_rotation_deg": 6.0, "sync_limit_ms": 20},
        "smoke": {"min_frames": 12, "max_frames": 20, "waypoints": [[0, 0]]},
    }
    (root / "capture_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    atomic_json(root / "scene.json", {"T_base_camera": np.eye(4).tolist()})
    atomic_json(root / "navigation.json", [{"status": "succeeded"}])
    intrinsics = {"width": 640, "height": 480, "model": "pinhole", "distortion_coefficients": [],
                  "K_row_major": [416, 0, 320, 0, 416, 240, 0, 0, 1]}
    for i in range(12):
        matrix = np.eye(4)
        matrix[0, 3] = i * 0.5
        stamp = (i+1)*400_000_000
        pose = dict(parent_frame="world", child_frame="optical", transform_type="T_world_camera",
                    matrix=matrix.tolist(), T_world_base=matrix.tolist(), tf_timestamp_ns=stamp)
        writer.write(rgb, depth, pose, intrinsics, dict(rgb_timestamp_ns=stamp, depth_timestamp_ns=stamp,
                     depth_valid_ratio=1.0, optical_frame="optical"))
    writer.close(dict(mode="smoke", collection_complete=True))
    result = validate(root)
    assert result["passed"]
    assert result["camera_path_m"] == 5.5
    assert result["median_reprojection_depth_agreement"] == 1.0
    assert result["max_rgb_depth_skew_ms"] == 0
    assert (root / "preview/reprojection_01.jpg").is_file()
    pose_path = root / "poses/000007.json"
    damaged = json.loads(pose_path.read_text(encoding="utf-8"))
    damaged["tf_timestamp_ns"] += 70_000_000
    atomic_json(pose_path, damaged)
    with pytest.raises(ValueError, match="pose/timestamp"):
        validate(root)


def test_rclpy_can_register_camera_info_callback(tmp_path):
    import rclpy
    from sensor_msgs.msg import CameraInfo

    from rgbd_capture.rgbd_capture_node import CaptureNode

    config = {
        "camera": {"info_topic": "/test/camera_info", "rgb_topic": "/test/rgb", "depth_topic": "/test/depth"},
        "capture": {"sync_limit_ms": 20.0},
        "smoke": {"max_frames": 50},
    }
    writer = DatasetWriter(tmp_path / "dataset")
    rclpy.init(domain_id=48)
    node = None
    try:
        node = CaptureNode(config, "smoke", writer, {"T_base_camera": np.eye(4).tolist()})
        msg = CameraInfo(width=640, height=480)
        node.on_camera_info(msg)
        assert node.infos[-1] is msg
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        writer.close(dict(mode="smoke", collection_complete=False))
