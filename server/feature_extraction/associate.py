"""Associate observations across camera poses and pick representative evidence."""

import numpy as np
from PIL import Image

from .rgbd import bbox_gap, geometry, voxel_indices


def diverse_views(observations, limit=8):
    chosen = []
    for item in sorted(observations, key=lambda row: (-row["confidence"], row["detection_id"])):
        position = np.asarray(item["camera_world_m"])
        if all(np.linalg.norm(position - view["camera_world_m"]) >= 0.20 for view in chosen):
            chosen.append(item)
        if len(chosen) == limit:
            break
    return chosen


def associate(observations, config):
    by_frame = {}
    for item in observations:
        by_frame.setdefault(item["frame_id"], []).append(item)
    groups = []
    for frame_id, frame in sorted(by_frame.items()):
        candidates = []
        for index, group in enumerate(groups):
            label = group[0]["label"]
            radius, extent = config["geometry"][label]
            center = np.median([item["center_world_m"] for item in group], axis=0)
            bbox = np.median([item["bbox_world_m"] for item in group], axis=0)
            for other, item in enumerate(frame):
                if item["label"] != label:
                    continue
                distance = np.linalg.norm(center - item["center_world_m"])
                gap = bbox_gap(bbox, item["bbox_world_m"])
                merged_bounds = np.stack((
                    np.minimum(bbox[0], item["bbox_world_m"][0]),
                    np.maximum(bbox[1], item["bbox_world_m"][1]),
                ))
                if distance <= radius and gap <= 0.30 * radius and np.ptp(merged_bounds, axis=0).max() <= extent:
                    candidates.append((distance + 2 * gap, index, other))
        used_groups, used_items = set(), set()
        for _, index, other in sorted(candidates):
            if index not in used_groups and other not in used_items:
                groups[index].append(frame[other])
                used_groups.add(index)
                used_items.add(other)
        groups.extend([item] for index, item in enumerate(frame) if index not in used_items)

    supported, rejected = [], []
    for group in groups:
        cameras = np.array([item["camera_world_m"] for item in group])
        span = float(np.linalg.norm(cameras[:, None, :] - cameras[None, :, :], axis=2).max())
        if len(group) >= config["min_views"] and span >= config["min_camera_span_m"]:
            supported.append((group, span))
        else:
            rejected.append({
                "label": group[0]["label"], "camera_span_m": span,
                "detection_ids": [item["detection_id"] for item in group],
            })
    return supported, rejected


def describe_color(rgb):
    pixels = np.asarray(Image.fromarray(rgb[None, :, :]).convert("HSV"))[0]
    hue, saturation, value = pixels.T
    names = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]
    bins = np.digitize(hue, [9, 24, 45, 100, 128, 177, 218, 245]) % len(names)
    chromatic = (saturation >= 68) & (value >= 54)
    counts = np.bincount(bins[chromatic], minlength=len(names))
    if counts.max() / len(pixels) >= 0.20:
        index = int(counts.argmax())
        return {"name": names[index], "fraction": float(counts[index] / len(pixels))}
    neutral = (value < 65, (value >= 65) & (value < 185), value >= 185)
    counts = [int(np.sum(item & ~chromatic)) for item in neutral]
    index = int(np.argmax(counts))
    return {"name": ["black", "gray", "white"][index], "fraction": counts[index] / len(pixels)}


def describe_cluster(group, span, config, evidence_dir):
    samples, colors = [], []
    for item in group:
        with np.load(evidence_dir / item["points_path"], allow_pickle=False) as points:
            selection = np.linspace(0, len(points["xyz_world"]) - 1, min(1500, item["point_count"]), dtype=int)
            samples.append(points["xyz_world"][selection])
            colors.append(points["rgb"][selection])
    points = np.concatenate(samples)
    rgb = np.concatenate(colors)
    keep = voxel_indices(points, config["voxel_m"])
    descriptor = geometry(points[keep])
    descriptor.update({
        "label": group[0]["label"],
        "coordinate_frame": "Isaac Sim world",
        "source_backend": "rgb_open_vocabulary",
        "confidence": float(np.median([item["confidence"] for item in group])),
        "semantic_hypotheses": [{"label": group[0]["label"], "observation_count": len(group)}],
        "color": describe_color(rgb[keep]),
        "median_rgb": np.median(rgb[keep], axis=0).astype(int).tolist(),
        "camera_span_m": span,
        "observation_count": len(group),
        "detection_ids": [item["detection_id"] for item in group],
    })
    return descriptor, points[keep], diverse_views(group)
