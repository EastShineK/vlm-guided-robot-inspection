"""Attach semantic sidecars in the frozen checkpoint's original row order."""

import hashlib

import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.spatial import cKDTree

from .rgbd import read_json


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_base(manifest_path, source_manifest):
    import torch

    base = read_json(manifest_path)
    if (
        not base["passed"] or base["mode"] != "full"
        or base["coordinate_frame"] != "Isaac Sim world" or base["length_unit"] != "m"
        or not np.array_equal(base["parser_world_transform"], np.eye(4))
        or base["source_manifest_sha256"] != sha256(source_manifest)
    ):
        raise ValueError("Step 06 and the inference capture must agree in dataset and world coordinates")
    checkpoint = manifest_path.parent / base["checkpoint"]
    if sha256(checkpoint) != base["checkpoint_sha256"]:
        raise ValueError("Frozen base checkpoint SHA-256 mismatch")
    splats = torch.load(checkpoint, weights_only=True, map_location="cpu")["splats"]
    means = splats["means"].detach().numpy()
    logits = splats["opacities"].detach().numpy().reshape(-1)
    if (
        means.shape != (base["gaussian_count"], 3) or logits.shape != (len(means),)
        or not np.isfinite(means).all() or not np.isfinite(logits).all()
    ):
        raise ValueError("Frozen base checkpoint has invalid Gaussian positions or opacities")
    return base, means, expit(logits)


def visible_weight(points, mask, depth, intrinsics, pose):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    ranges = camera[:, 2]
    best = np.zeros(len(points), dtype=np.float32)
    front = np.flatnonzero(ranges >= 0.10)
    fx, fy, cx, cy = intrinsics
    x = fx * camera[front, 0] / ranges[front] + cx
    y = fy * camera[front, 1] / ranges[front] + cy
    inside = (x >= 0) & (y >= 0) & (x <= depth.shape[1] - 1) & (y <= depth.shape[0] - 1)
    indices = front[inside]
    u, v = np.rint(x[inside]).astype(int), np.rint(y[inside]).astype(int)
    measured = depth[v, u]
    delta = np.abs(ranges[indices] - measured)
    tolerance = np.maximum(0.10, measured * 0.03)
    good = mask[v, u] & np.isfinite(measured) & (measured >= 0.10) & (delta <= tolerance)
    best[indices[good]] = np.exp(-delta[good] / tolerance[good])
    return best


def attach(capture, means, opacity, clusters, support, evidence_dir, config):
    ids = np.full(len(means), -1, dtype=np.int32)
    confidence = np.zeros(len(means), dtype=np.float32)
    tree = cKDTree(means)
    radius = config["gaussian_support_distance_m"]
    for index, (cluster, (surface, views)) in enumerate(zip(clusters, support, strict=True)):
        low, high = np.min(surface, axis=0) - radius, np.max(surface, axis=0) + radius
        candidates = np.asarray(tree.query_ball_point((low + high) / 2, np.linalg.norm(high - low) / 2), dtype=int)
        points = means[candidates]
        candidates = candidates[
            np.all((points >= low) & (points <= high), axis=1)
            & (opacity[candidates] >= config["gaussian_min_opacity"])
        ]
        distance, _ = cKDTree(surface).query(means[candidates], distance_upper_bound=radius)
        candidates = candidates[distance <= radius]
        distance = distance[distance <= radius]
        if len(candidates) == 0:
            continue
        votes = np.zeros(len(candidates), dtype=np.int32)
        strength = np.zeros(len(candidates), dtype=np.float32)
        for view in views:
            _, depth, intrinsics, pose = capture.load(view["frame_id"])
            with Image.open(evidence_dir / view["mask_path"]) as png:
                mask = np.asarray(png) > 0
            weight = visible_weight(means[candidates], mask, depth, intrinsics, pose)
            votes += weight > 0
            strength += view["confidence"] * weight
        score = strength / np.maximum(votes, 1) * opacity[candidates] * np.exp(-distance / radius)
        eligible = (votes >= 2) & (score > confidence[candidates])
        ids[candidates[eligible]] = index
        confidence[candidates[eligible]] = score[eligible]
    for index, cluster in enumerate(clusters):
        cluster["gaussian_count"] = int((ids == index).sum())
    return ids, confidence
