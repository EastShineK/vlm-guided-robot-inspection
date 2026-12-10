"""Infer persistent changes from robot RGB-D and the existing semantic map."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, label, maximum_filter, minimum_filter

from server.feature_extraction.rgbd import geometry, voxel_indices, write_json


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    camera: np.ndarray
    intrinsic: dict

    @classmethod
    def read(cls, folder):
        metadata = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
        if not (metadata["rgb_timestamp_ns"] == metadata["depth_timestamp_ns"] > metadata["request_timestamp_ns"]):
            raise ValueError("Expected a fresh synchronized robot capture")
        with Image.open(folder / "live_rgb.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        depth = np.load(folder / "depth.npy", allow_pickle=False)
        camera = np.asarray(metadata["T_world_camera"], dtype=float)
        intrinsic = metadata["intrinsics"]
        if (rgb.shape[:2] != depth.shape or depth.shape != (intrinsic["height"], intrinsic["width"])
                or camera.shape != (4, 4) or not np.isfinite(camera).all()
                or not np.allclose(camera[3], [0, 0, 0, 1])
                or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-4)):
            raise ValueError("Unexpected camera or RGB-D geometry")
        return cls(rgb, depth, camera, intrinsic)


def world_points(depth, frame, mask=None):
    valid = (depth >= .12) & (depth < 24.) & np.isfinite(depth)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid)
    z = depth[v, u]
    k = frame.intrinsic
    xyz = np.stack(((u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z), axis=-1)
    return (xyz @ frame.camera[:3, :3].T + frame.camera[:3, 3]).astype(np.float32), (v, u)


def aligned_depth(reference, live):
    relative_rotation = reference.camera[:3, :3].T @ live.camera[:3, :3]
    angle = np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))
    shift = np.linalg.norm(reference.camera[:3, 3] - live.camera[:3, 3])
    if shift > .08 or angle > .045:
        raise ValueError(f"Paired view moved too far: {shift:.4f} m, {angle:.4f} rad")
    if shift < .001 and angle < .001 and reference.intrinsic == live.intrinsic:
        return reference.depth
    xyz, _ = world_points(reference.depth, reference)
    xyz = (xyz - live.camera[:3, 3]) @ live.camera[:3, :3]
    xyz = xyz[xyz[:, 2] > .12]
    k = live.intrinsic
    u = np.rint(k["fx"] * xyz[:, 0] / xyz[:, 2] + k["cx"]).astype(int)
    v = np.rint(k["fy"] * xyz[:, 1] / xyz[:, 2] + k["cy"]).astype(int)
    inside = (u >= 0) & (u < k["width"]) & (v >= 0) & (v < k["height"])
    image = np.full(live.depth.shape, np.inf, dtype=np.float32)
    np.minimum.at(image, (v[inside], u[inside]), xyz[inside, 2])
    return image


def clean_components(mask, min_pixels=12):
    opened = binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    ids, _ = label(opened)
    counts = np.bincount(ids.reshape(-1))
    keep = counts >= min_pixels
    keep[0] = False
    return keep[ids]


def signed_changes(reference, current):
    before = aligned_depth(reference, current)
    valid_ref = np.isfinite(before) & (before >= .12) & (before < 24.)
    valid_now = np.isfinite(current.depth) & (current.depth >= .12) & (current.depth < 24.)
    lower = minimum_filter(np.where(valid_ref, before, np.inf), size=3)
    upper = maximum_filter(np.where(valid_ref, before, -np.inf), size=3)
    supported = valid_ref & valid_now & (lower != np.inf) & (upper != -np.inf)
    threshold = .065 + .018 * np.where(valid_now, current.depth, 0)
    return before, clean_components(supported & (current.depth + threshold < lower)), \
        clean_components(supported & (current.depth - threshold > upper))


def world_mask(depth, frame, bbox, padding=0.0):
    points, indices = world_points(depth, frame)
    low, high = np.asarray(bbox, dtype=float)
    keep = np.all((points >= low - padding) & (points <= high + padding), axis=1)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[indices[0][keep], indices[1][keep]] = True
    return mask


def downsample(points, colors, voxel=.018):
    indices = voxel_indices(points, voxel)
    return points[indices], colors[indices]


def prepare(input_dir):
    manifest = json.loads((input_dir / "survey_index.json").read_text(encoding="utf-8"))
    if manifest["coordinate_frame"] != "Isaac Sim world" or manifest["depth_convention"] != "optical z":
        raise ValueError("Unrecognized survey geometry")
    pairs = defaultdict(lambda: defaultdict(list))
    for row in manifest["frames"]:
        path = (input_dir / row["path"]).resolve()
        if not path.is_relative_to(input_dir.resolve()):
            raise ValueError("Capture paths must stay in the input bundle")
        pairs[row["exposure"]][row["view"]].append((row["holdout"], path))
    views = sorted(pairs["reference"])
    if not views or any(set(group) != set(views) for group in pairs.values()):
        raise ValueError("Exposures lack paired reference viewpoints")
    cameras = []
    for view in views:
        marked = pairs["reference"][view][0][0]
        if any(len(rows[view]) < 2 or any(holdout != marked for holdout, _ in rows[view]) for rows in pairs.values()):
            raise ValueError("Each visit needs two frames and consistent held-out metadata")
        if not marked:
            cameras.append(Frame.read(pairs["reference"][view][0][1]).camera[:3, 3])
    if len(cameras) < 2 or any(np.linalg.norm(a - b) < .25 for index, a in enumerate(cameras) for b in cameras[:index]):
        raise ValueError("The edit must receive distinct robot viewpoints")
    return pairs, views


def visit(pairs, case, view):
    rows = pairs[case][view]
    live = Frame.read(rows[0][1])
    reference = Frame.read(pairs["reference"][view][0][1])
    before, near, far = signed_changes(reference, live)
    # Both captures at the same visit must show the same depth sign.
    for _, path in rows[1:]:
        _, near2, far2 = signed_changes(reference, Frame.read(path))
        near &= maximum_filter(near2, size=3)
        far &= maximum_filter(far2, size=3)
    return live, before, near, far


def additions(frame, near, segment, view):
    observations = []
    if near.sum() < 35:
        return observations
    components, size = label(near)
    counts = np.bincount(components.ravel())
    for index in sorted(range(1, size + 1), key=lambda value: -counts[value])[:4]:
        n = int(counts[index])
        if n < 65:
            continue
        region = components == index
        xyz, (v, u) = world_points(frame.depth, frame, region)
        if len(xyz) < 65 or np.median(xyz[:, 2]) < .12:
            continue
        points, colors = downsample(xyz, frame.rgb[v, u])
        space = geometry(points)
        if np.max(np.ptp(space["bbox_world_m"], axis=0)) > 2.3:
            continue
        margin = max(12, int(max(np.ptp(u), np.ptp(v)) * .14))
        vx = slice(max(0, v.min() - margin), min(frame.rgb.shape[0], v.max() + margin + 1))
        ux = slice(max(0, u.min() - margin), min(frame.rgb.shape[1], u.max() + margin + 1))
        support = region[vx, ux]
        votes = {}
        for info, mask in segment(Image.fromarray(frame.rgb[vx, ux])):
            overlap = (support & mask).sum()
            recall, precision = overlap / n, overlap / max(1, mask.sum())
            if info["mask_score"] >= .56 and recall >= .32 and precision >= .24:
                name = info["label"]
                score = float(info["box_score"] * info["mask_score"] * (recall * precision) ** .5)
                votes[name] = max(votes.get(name, 0.), score)
        crop = frame.rgb[vx, ux].copy()
        crop[~support] = (crop[~support].astype(np.float32) * .35 + 98).astype(np.uint8)
        observations.append({"view": view, "votes": votes, "points": points, "colors": colors,
                             "center": np.asarray(space["center_world_m"]), "pixels": n, "crop": crop})
    return observations


def link_additions(observations):
    tracks = []
    for obs in observations:
        def close(track):
            delta = np.mean([r["center"] for r in track], axis=0) - obs["center"]
            return np.linalg.norm(delta[:2]) <= .80 and abs(delta[2]) <= .26

        match = next((track for track in tracks if close(track)), None)
        if match is None:
            tracks.append([obs])
        elif all(row["view"] != obs["view"] for row in match):
            match.append(obs)
    return tracks


def analyze(input_dir, memory, configs, output):
    from server.feature_extraction.segment_image import Segmenter

    input_dir, output = Path(input_dir), Path(output)
    pairs, views = prepare(input_dir)
    clusters = json.loads((Path(memory) / "semantic_clusters.json").read_text(encoding="utf-8"))
    detector = Segmenter(json.loads(Path(configs).read_text(encoding="utf-8")))
    output.mkdir(parents=True)
    for case in sorted(set(pairs) - {"reference"}):
        added, removal, details = [], defaultdict(list), []
        for view in views:
            if pairs[case][view][0][0]:
                continue
            image, old, near, far = visit(pairs, case, view)
            added.extend(additions(image, near, detector, view))
            item = {"view": view, "near_pixels": int(near.sum()), "far_pixels": int(far.sum()), "old_map": []}
            old_xyz, (v, u) = world_points(old, image)
            for cluster in clusters:
                if not cluster.get("gaussian_count"):
                    continue
                low, high = np.asarray(cluster["bbox_world_m"])
                if np.linalg.norm((low + high) / 2 - image.camera[:3, 3]) > 12.:
                    continue
                close = np.all((old_xyz >= low - .07) & (old_xyz <= high + .07), axis=1)
                count = int(close.sum())
                if count < 20:
                    continue
                support = np.zeros(old.shape, dtype=bool)
                support[v[close], u[close]] = True
                common = support & far
                missing, covered = int(common.sum()), int((support & near).sum())
                if not (missing >= 8 or covered >= 8):
                    continue
                snapshot = {"view": view, "support_pixels": count, "far_pixels": missing, "foreground_pixels": covered,
                            "cluster_id": cluster["cluster_id"]}
                item["old_map"].append(snapshot)
                if missing >= 18 and missing / count >= .40 and covered / count < .12:
                    old_points, _ = world_points(old, image, common)
                    fill, uv = world_points(image.depth, image, common)
                    removal[cluster["cluster_id"]].append((view, old_points, fill, image.rgb[uv]))
            details.append(item)
        cases = output / case
        cases.mkdir()
        operations, tentative = [], []
        for track in link_additions(added):
            distinct = sorted({row["view"] for row in track})
            totals = defaultdict(float)
            for observation in track:
                for key, score in observation["votes"].items():
                    totals[key] += score
            label_name = max(totals, key=totals.get, default=None)
            if len(distinct) < 2:
                tentative.append({"kind": "add", "label": label_name, "views": distinct, "label_scores": dict(totals)})
                continue
            points, colors = downsample(np.concatenate([row["points"] for row in track]),
                                        np.concatenate([row["colors"] for row in track]))
            tag = f"new_{len(operations):03d}"
            np.savez_compressed(cases / f"{tag}.npz", xyz=points, rgb=colors)
            crops = []
            for item in track:
                name = f"{tag}_view_{item['view']:02}.png"
                Image.fromarray(item["crop"]).save(cases / name)
                crops.append(name)
            operations.append({"kind": "add", "id": tag, "label": label_name, "views": distinct, "label_scores": dict(totals),
                               "crops": crops, "points": len(points), **geometry(points)})
        for cluster in clusters:
            key = cluster["cluster_id"]
            rows = removal[key]
            distinct = sorted({row[0] for row in rows})
            if len(distinct) < 2:
                if distinct:
                    tentative.append({"kind": "remove", "id": key, "views": distinct})
                continue
            old = np.concatenate([row[1] for row in rows])
            points, colors = downsample(np.concatenate([row[2] for row in rows]), np.concatenate([row[3] for row in rows]))
            np.savez_compressed(cases / f"{key}.npz", old=old, xyz=points, rgb=colors)
            operations.append({"kind": "remove", "id": key, "label": cluster["label"], "views": distinct,
                               "center_world_m": cluster["center_world_m"], "bbox_world_m": cluster["bbox_world_m"]})
        write_json(cases / "evidence.json", {"case": case, "operations": operations, "tentative": tentative,
                                            "observations": details, "held_out_views": [
                                                view for view in views if pairs[case][view][0][0]]})


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "memory", "detector-config", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.input_dir, args.memory, args.detector_config, args.output)
