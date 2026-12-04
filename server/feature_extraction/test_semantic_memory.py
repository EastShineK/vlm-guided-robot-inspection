"""Regression tests for metric projection, association and frozen row order."""

import json

import numpy as np
import pytest

from .associate import associate
from .build_semantic_memory import infer_frame, prepare_evidence, validate_sidecars
from .evaluate_semantic_memory import iou
from .gaussian_memory import sha256, visible_weight
from .rgbd import project
from .segment_image import canonical_label


def test_masked_metric_backprojection():
    depth = np.array([[0, np.nan, 2], [2, 2, np.inf], [10, 0, 2]], dtype=np.float32)
    rgb = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    pose = np.eye(4)
    pose[:3, 3] = [1, -3, 0.4]
    points, ratio = project(np.ones((3, 3), bool), (rgb, depth, (2, 2, 1, 1), pose), 0.01, 1.5)
    indexed = {tuple(pixel): index for index, pixel in enumerate(points["pixel_uv"])}
    assert ratio == pytest.approx(5 / 9)
    assert len(indexed) == 4
    assert (0, 2) not in indexed
    i = indexed[2, 0]
    np.testing.assert_allclose(points["xyz_world"][i], [2, -4, 2.4])
    np.testing.assert_array_equal(points["rgb"][i], rgb[0, 2])
    assert points["depth"][i] == 2.0


def test_consistent_depth_and_mask_required_for_gaussian_visibility():
    depth = np.full((5, 5), 2, dtype=np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[2, 2] = True
    positions = np.array([[0, 0, 2], [0, 0, 2.3], [0, 0, -2], [1, 1, 2], [0, 0, 2.05]])
    result = visible_weight(positions, mask, depth, [2, 2, 2, 2], np.eye(4))
    np.testing.assert_allclose(result, [1, 0, 0, 0, np.exp(-0.5)], rtol=1e-6)


def test_distinct_objects_and_camera_baseline():
    observations = []
    for frame in range(3):
        for index, center in enumerate((0, 0.34)):
            center += frame * 0.005
            observations.append({
                "detection_id": f"{frame}_{index}", "frame_id": str(frame), "label": "barrel",
                "center_world_m": [center, 0, 1],
                "bbox_world_m": [[center - 0.13, -0.13, 0.5], [center + 0.13, 0.13, 1.5]],
                "camera_world_m": [0, frame * 0.13, 0.3],
            })
    config = {"geometry": {"barrel": [0.42, 1.65]}, "min_views": 3, "min_camera_span_m": 0.22}
    groups, rejected = associate(observations, config)
    assert not rejected
    assert [[item["detection_id"] for item in group] for group, _ in groups] == [
        ["0_0", "1_0", "2_0"], ["0_1", "1_1", "2_1"],
    ]
    config["min_camera_span_m"] = 0.27
    assert not associate(observations, config)[0]


def test_manifest_rejects_mismatched_checkpoint_and_rows(tmp_path):
    (tmp_path / "semantic_clusters.json").write_text(json.dumps([{"cluster_id": "cluster_0000"}]))
    np.save(tmp_path / "gaussian_cluster_ids.npy", np.array([0, -1], dtype=np.int32))
    np.save(tmp_path / "gaussian_semantic_confidence.npy", np.array([0.3, 0], dtype=np.float32))
    manifest = {
        "base_checkpoint_sha256": "expected", "gaussian_count": 2,
        "artifact_sha256": {file.name: sha256(file) for file in tmp_path.iterdir()},
        "cluster_id_by_index": ["cluster_0000"],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    base = {"checkpoint_sha256": "expected", "gaussian_count": 2}
    validate_sidecars(tmp_path, base)
    with pytest.raises(ValueError, match="incompatible"):
        validate_sidecars(tmp_path, {**base, "checkpoint_sha256": "different"})
    np.save(tmp_path / "gaussian_cluster_ids.npy", np.array([-1, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="checksum"):
        validate_sidecars(tmp_path, base)


def test_label_and_box_overlap():
    assert canonical_label("blue drum", ["barrel", "cardboard box"]) == "barrel"
    assert canonical_label("barrel box", ["barrel", "cardboard box"]) is None
    assert canonical_label("rack", ["barrel", "wooden pallet"]) is None
    assert iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)


def test_usable_geometry_is_saved_as_native_json(tmp_path):
    class Capture:
        def load(self, frame_id):
            return np.zeros((8, 8, 3), np.uint8), np.full((8, 8), 2, np.float32), [16, 16, 4, 4], np.eye(4)

    def segment(image):
        return [({"label": "barrel", "mask_score": 0.9, "box_score": 0.8}, np.ones((8, 8), bool))]

    prepare_evidence(tmp_path)
    config = {"geometry": {"barrel": [0.5, 2.0]}, "voxel_m": 0.04, "mask_threshold": 0.58}
    records, _ = infer_frame(segment, Capture(), "000001", tmp_path, config)
    saved = json.loads((tmp_path / "detections/000001.json").read_text())
    assert saved["detections"][0]["frame_geometry_usable"] is True
    assert (tmp_path / records[0]["points_path"]).is_file()
