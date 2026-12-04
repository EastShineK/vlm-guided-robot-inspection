"""Load synchronized capture frames and preserve metric point evidence."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


class Capture:
    def __init__(self, root):
        self.root = Path(root)
        manifest = read_json(self.root / "manifest.json")
        if (
            not manifest["collection_complete"] or manifest["world_frame"] != "world"
            or manifest["units"] != "m" or manifest["depth_type"] != "optical_z_float32_m"
            or manifest["optical_axes"] != "x-right y-down z-forward"
        ):
            raise ValueError("Unsupported capture frame convention")
        entries = [json.loads(line) for line in (self.root / "frames.jsonl").read_text().splitlines()]
        self.frames = {entry["frame_id"]: entry for entry in entries}
        if len(entries) != len(self.frames) or len(entries) != manifest["frame_count"]:
            raise ValueError("Capture manifest frame count does not match frame index")
        self.cameras = {
            name: read_json(self.root / "intrinsics" / f"{name}.json")
            for name in manifest["camera_ids"]
        }

    def load(self, frame_id):
        row = self.frames[frame_id]
        camera = self.cameras[row["camera_id"]]
        pose = read_json(self.root / row["pose"])
        stamp = row["rgb_timestamp_ns"]
        if (
            row["depth_timestamp_ns"] != stamp or row["camera_info_timestamp_ns"] != stamp
            or pose["tf_timestamp_ns"] != stamp or pose["timestamp_ns"] != stamp
            or pose["frame_id"] != frame_id or pose["parent_frame"] != "world"
            or pose["transform_type"] != "T_world_camera"
            or pose["child_frame"] != row["optical_frame"] or camera["optical_frame"] != row["optical_frame"]
            or camera["model"] != "pinhole" or camera["distortion_model"] != "none"
        ):
            raise ValueError(f"Frame {frame_id} is not synchronized and rectified")
        matrix = np.asarray(pose["matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid pose for frame {frame_id}")
        rotation = matrix[:3, :3]
        if not (
            np.allclose(matrix[3], [0, 0, 0, 1])
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(rotation), 1.0)
        ):
            raise ValueError(f"Frame {frame_id} does not contain a rigid camera pose")
        intrinsics = np.array([camera[key] for key in ("fx", "fy", "cx", "cy")], dtype=np.float64)
        if not np.isfinite(intrinsics).all() or (intrinsics[:2] <= 0).any():
            raise ValueError(f"Invalid intrinsics for frame {frame_id}")
        depth = np.load(self.root / row["depth"], allow_pickle=False)
        with Image.open(self.root / row["rgb"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        shape = (camera["height"], camera["width"])
        if depth.dtype != np.float32 or depth.shape != shape or rgb.shape != (*shape, 3):
            raise ValueError(f"Unexpected RGB or depth shape for frame {frame_id}")
        return rgb, depth, intrinsics, matrix


def voxel_indices(points, voxel_m):
    if voxel_m <= 0:
        raise ValueError("Voxel size must be positive")
    cells = np.floor(points / voxel_m).astype(np.int64)
    _, indices = np.unique(cells, axis=0, return_index=True)
    return indices


def project(mask, frame, voxel_m, extent_m):
    rgb, depth, intrinsics, pose = frame
    if mask.shape != depth.shape:
        raise ValueError("Mask and optical depth dimensions differ")
    mask = np.asarray(mask, dtype=bool)
    valid = np.isfinite(depth) & (depth >= 0.10) & (depth <= 25.0)
    valid_ratio = float(np.count_nonzero(mask & valid) / max(1, mask.sum()))
    interior = binary_erosion(mask, iterations=1)
    if interior.sum() > max(12, 0.45 * mask.sum()):
        mask = interior
    v, u = np.nonzero(mask & valid)
    z = depth[v, u]
    if z.size:
        median = np.median(z)
        mad = np.median(np.abs(z - median))
        tolerance = np.clip(3.5 * 1.4826 * mad, 0.14, extent_m)
        keep = np.abs(z - median) <= tolerance
        v, u, z = v[keep], u[keep], z[keep]
    fx, fy, cx, cy = intrinsics
    camera = np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=1)
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    above_floor = np.flatnonzero(world[:, 2] >= 0.055)
    keep = above_floor[voxel_indices(world[above_floor], voxel_m)]
    return {
        "xyz_world": world[keep].astype(np.float32),
        "rgb": rgb[v[keep], u[keep]],
        "depth": z[keep],
        "pixel_uv": np.stack((u[keep], v[keep]), axis=1).astype(np.int32),
    }, valid_ratio


def geometry(points):
    return {
        "center_world_m": np.median(points, axis=0).tolist(),
        "centroid_world_m": points.mean(axis=0).tolist(),
        "bbox_world_m": np.quantile(points, [0.05, 0.95], axis=0).tolist(),
        "point_count": len(points),
    }


def bbox_gap(first, second):
    a, b = np.asarray(first), np.asarray(second)
    return float(np.linalg.norm(np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0)))
