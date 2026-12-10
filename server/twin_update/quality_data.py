"""Read fixed camera groups and extract sensor-supported Gaussian samples."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from server.feature_extraction.rgbd import voxel_indices
from server.twin_update.evidence import Frame, signed_changes, world_mask, world_points


@dataclass(frozen=True)
class View:
    name: str
    group: str
    case: str
    split: str
    rgb: Path
    depth: Path
    camera: tuple
    k: tuple


def frame_spec(name, group, case, split, rgb, depth, pose, intrinsic):
    return View(name, group, case, split, rgb, depth, tuple(tuple(row) for row in pose),
                tuple((key, intrinsic[key]) for key in ("fx", "fy", "cx", "cy", "width", "height")))


def read_manifest(folder):
    data = json.loads((folder / "sensor_manifest.json").read_text(encoding="utf-8"))
    if (data["coordinate_frame"], data["depth_convention"], data["length_unit"]) != ("Isaac Sim world", "optical z", "m"):
        raise ValueError("Expected metric optical depth in the registered Isaac world")
    items = []
    for row in data["frames"]:
        name = row["id"]
        if not name.replace("_", "").isalnum():
            raise ValueError("Invalid frame identifier")
        loc = folder / "frames" / name
        items.append(frame_spec(name, row["zone"], row["case"], row["split"], loc / "rgb.png",
                                loc / "depth.npy", row["T_world_camera"], row["intrinsics"]))
    if len({item.name for item in items}) != len(items):
        raise ValueError("Repeated frame identifier")
    return items


def legacy_views(folder, split_file):
    split = json.loads(split_file.read_text(encoding="utf-8"))
    partition = {Path(name).stem: key for key in ("train", "test") for name in split[key]}
    items = []
    for line in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = row["frame_id"]
        camera = json.loads((folder / "intrinsics" / f"{row['camera_id']}.json").read_text(encoding="utf-8"))
        pose = json.loads((folder / row["pose"]).read_text(encoding="utf-8"))["matrix"]
        items.append(frame_spec(f"legacy_{name}", "legacy", "reference", partition[name], folder / row["rgb"],
                                folder / row["depth"], pose, camera))
    return items


@lru_cache(maxsize=18)
def image(view):
    with Image.open(view.rgb) as rgb:
        colors = np.array(rgb.convert("RGB"))
    z = np.load(view.depth, allow_pickle=False)
    k = dict(view.k)
    pose = np.asarray(view.camera, dtype=np.float64)
    if (colors.shape != (k["height"], k["width"], 3) or z.shape != colors.shape[:2]
            or z.dtype != np.float32 or not np.isfinite(pose).all() or pose.shape != (4, 4)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError(f"Invalid robot image or calibration for {view.name}")
    return Frame(colors, z, pose, k)


def context_seeds(views, old_points, limit, rng):
    tree = cKDTree(old_points)
    points, colors = [], []
    for view in views:
        if view.split != "train" or view.group == "legacy":
            continue
        current = image(view)
        mask = np.zeros(current.depth.shape, dtype=bool)
        stride = 9 if view.group == "focus" else 16
        mask[::stride, ::stride] = True
        xyz, uv = world_points(current.depth, current, mask)
        distance, _ = tree.query(xyz, distance_upper_bound=.014 if view.group == "focus" else .034)
        keep = ~np.isfinite(distance)
        points.append(xyz[keep])
        colors.append(current.rgb[uv][keep])
    points, colors = np.concatenate(points), np.concatenate(colors)
    keep = voxel_indices(points, .017)
    if len(keep) > limit:
        keep = np.sort(rng.choice(keep, limit, replace=False))
    return points[keep], colors[keep]


@lru_cache(maxsize=20)
def patch_evidence(view, reference, bounds):
    live = image(view)
    old, nearer, farther = signed_changes(image(reference), live)
    relevant = world_mask(live.depth if view.case == "a" else old, live, bounds, .10)
    sign = nearer if view.case == "a" else farther
    return live, relevant, relevant & sign


def patch_samples(views, refs, bounds):
    point_sets, color_sets, useful = [], [], []
    for view in views:
        if view.split != "train":
            continue
        live, _, mask = patch_evidence(view, refs[view.name[:-1] + "reference"], bounds)
        if mask.sum() < 80:
            continue
        points, uv = world_points(live.depth, live, mask)
        point_sets.append(points[::2])
        color_sets.append(live.rgb[uv][::2])
        useful.append(view)
    if len(useful) < 6:
        raise ValueError("Insufficient high-resolution training views support the confirmed change")
    points, colors = np.concatenate(point_sets), np.concatenate(color_sets)
    ids = voxel_indices(points, .009)
    return points[ids], colors[ids], useful


def edit_window(mask, margin=48):
    yy, xx = np.nonzero(mask)
    if len(yy) < 20:
        raise ValueError("The changed area is outside the camera")
    h, w = mask.shape
    return (max(0, int(yy.min()) - margin), min(h, int(yy.max()) + margin + 1),
            max(0, int(xx.min()) - margin), min(w, int(xx.max()) + margin + 1))


def outside_region(mask):
    return ~binary_dilation(mask, iterations=24)
