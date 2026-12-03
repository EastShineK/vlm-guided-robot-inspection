"""Validate dataset integrity, metric geometry and adjacent-view reprojection."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import yaml

from .camera_transforms import body_from_camera, is_rigid, pose_delta
from .rgbd_dataset_writer import atomic_json, depth_mask


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_pixels(uv, z, source_k, target_k, world_from_source, world_from_target):
    rays = np.linalg.solve(source_k, np.column_stack([uv, np.ones(len(uv))]).T).T
    points = rays * z[:, None]
    target_from_source = np.linalg.solve(world_from_target, world_from_source)
    target = points @ target_from_source[:3, :3].T + target_from_source[:3, 3]
    projected = target @ target_k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = projected[:, :2] / projected[:, 2:3]
    return pixels, target[:, 2]


def reproject_pair(source_rgb, source_depth, src_pose, src_k, target_rgb, target_depth, dst_pose, dst_k, clip):
    h, w = source_depth.shape
    yy, xx = np.mgrid[20:h-20:26, 20:w-20:26]
    z = source_depth[yy.ravel(), xx.ravel()]
    keep = depth_mask(z, clip)
    uv = np.column_stack([xx.ravel(), yy.ravel()])[keep]
    target, target_z = project_pixels(uv, z[keep], src_k, dst_k, src_pose, dst_pose)
    th, tw = target_depth.shape
    inside = (np.isfinite(target).all(axis=1) & (target_z >= clip[0])
              & (target[:, 0] >= 2) & (target[:, 0] < tw-2)
              & (target[:, 1] >= 2) & (target[:, 1] < th-2))
    p = np.rint(target[inside]).astype(int)
    d = target_depth[p[:, 1], p[:, 0]]
    valid = depth_mask(d, clip)
    p, d = p[valid], d[valid]
    q = uv[inside][valid]
    expected = target_z[inside][valid]
    error = np.abs(expected - d)
    tolerance = np.maximum(0.08, 0.025 * d)
    occluded = expected > d + tolerance
    agreed = error <= tolerance
    count = int((~occluded).sum())
    score = float(agreed.sum() / count) if count else 0
    left, right = source_rgb.copy(), target_rgb.copy()
    first, second = ImageDraw.Draw(left), ImageDraw.Draw(right)
    for index, ((x1, y1), (x2, y2)) in enumerate(zip(q, p)):
        if occluded[index]:
            continue
        color = (58, 229, 150) if agreed[index] else (255, 66, 81)
        first.ellipse((x1-2, y1-2, x1+2, y1+2), fill=color)
        second.ellipse((x2-2, y2-2, x2+2, y2+2), fill=color)
    return left, right, dict(depth_agreement=score, non_occluded_points=count,
                             projected_points=int(len(d)), occluded_points=int(occluded.sum()))


def rgb_from(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.format != "PNG":
            raise ValueError(f"Expected an RGB PNG: {path}")
        image.load()
        return image.copy()


def load_view(root, row, poses, cameras):
    index = int(row["frame_id"])
    return (rgb_from(root / row["rgb"]), np.load(root / row["depth"], allow_pickle=False),
            poses[index], cameras[row["camera_id"]])


def make_preview(root, rows, poses, cameras, clip):
    eligible = []
    for index in range(len(rows) - 1):
        for candidate in range(index+1, min(index+5, len(rows))):
            delta, angle = pose_delta(poses[index], poses[candidate])
            if 0.085 <= delta <= 0.6 and angle <= 17:
                eligible.append((index, candidate))
                break
    sample = np.linspace(0, len(eligible)-1, min(len(eligible), 20), dtype=int)
    sheets = []
    pairs = []
    for n in sample:
        start, end = eligible[n]
        first = load_view(root, rows[start], poses, cameras)
        second = load_view(root, rows[end], poses, cameras)
        left, right, result = reproject_pair(*first, *second, clip)
        pairs.append(dict(source=rows[start]["frame_id"], target=rows[end]["frame_id"], **result))
        panel = Image.new("RGB", (960, 390), "#17222e")
        left.thumbnail((480, 360))
        right.thumbnail((480, 360))
        panel.paste(left, (0, 30))
        panel.paste(right, (480, 30))
        caption = (f"{pairs[-1]['source']} to {pairs[-1]['target']}   "
                   f"{result['depth_agreement']:.1%} depth agreement   "
                   "Green: agrees   Red: depth mismatch")
        ImageDraw.Draw(panel).text((12, 8), caption, fill="white")
        sheets.append(panel)
    for start in range(0, len(sheets), 5):
        batch = sheets[start:start+5]
        sheet = Image.new("RGB", (960, 390 * len(batch)))
        for i, panel in enumerate(batch):
            sheet.paste(panel, (0, 390*i))
        sheet.save(root / f"preview/reprojection_{start//5+1:02d}.jpg", quality=90)
    return pairs


def hash_inventory(root):
    outputs = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    parts = []
    for path in outputs:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        parts.append(f"{digest}  {path.relative_to(root).as_posix()}\n")
    (root / "SHA256SUMS").write_text("".join(parts), encoding="utf-8", newline="\n")
    return len(parts)


def validate(root):
    manifest = read_json(root / "manifest.json")
    scene = read_json(root / "scene.json")
    config = yaml.safe_load((root / "capture_config.yaml").read_text(encoding="utf-8"))
    with (root / "frames.jsonl").open(encoding="utf-8") as index:
        rows = [json.loads(line) for line in index]
    camera_cfg = config["camera"]
    settings = config["capture"]
    mode = config[manifest["mode"]]
    width, height = camera_cfg["width"], camera_cfg["height"]
    intrinsics = {}
    for identifier in manifest["camera_ids"]:
        disk = root / f"intrinsics/{identifier}.json"
        k = read_json(disk)
        raw = np.asarray(k["K_row_major"], dtype=float).reshape(3, 3)
        if (k["width"] != width or k["height"] != height or k["model"] != "pinhole"
                or k["distortion_coefficients"] or not np.isfinite(raw).all()
                or min(raw[0, 0], raw[1, 1]) <= 0 or not np.allclose(raw[2], [0, 0, 1])):
            raise ValueError(f"Invalid camera intrinsics in {disk}")
        intrinsics[identifier] = raw
    reference = np.asarray(scene["T_base_camera"])
    if not is_rigid(reference):
        raise ValueError("Invalid expected camera mounting transform")
    timings, depths, poses, translations, rotations = [], [], [], [], []
    stamp = -1
    for i, row in enumerate(rows):
        tag = f"{i:06d}"
        expected = dict(rgb=f"rgb/{tag}.png", depth=f"depth/{tag}.npy", pose=f"poses/{tag}.json")
        if row["frame_id"] != tag or any(row[k] != v for k, v in expected.items()):
            raise ValueError(f"Nonconsecutive filenames at frame {tag}")
        pose = read_json(root / row["pose"])
        matrix, base = np.array(pose["matrix"]), np.array(pose["T_world_base"])
        t = row["rgb_timestamp_ns"]
        if (not is_rigid(matrix) or not is_rigid(base) or pose["frame_id"] != tag
                or pose["transform_type"] != "T_world_camera"
                or pose["parent_frame"] != camera_cfg["world_frame"]
                or pose["child_frame"] != row["optical_frame"] or row["optical_frame"] != camera_cfg["optical_frame"]
                or not (t == pose["timestamp_ns"] == pose["tf_timestamp_ns"] and t > stamp)):
            raise ValueError(f"Invalid or mismatched pose/timestamp in frame {tag}")
        shift, angle = pose_delta(reference, body_from_camera(base, matrix))
        if shift > 0.008 or angle > 0.4:
            raise ValueError(f"Camera mount disagrees with runtime TF in frame {tag}")
        if poses:
            distance, turn = pose_delta(poses[-1], matrix)
            translations.append(distance)
            rotations.append(turn)
        poses.append(matrix)
        stamp = t
        skew_ms = abs(t - row["depth_timestamp_ns"]) / 1e6
        timings.append(skew_ms)
        if skew_ms > settings["sync_limit_ms"] or row["camera_id"] not in intrinsics:
            raise ValueError(f"Missing calibration or excessive RGB-D skew in frame {tag}")
        if rgb_from(root / row["rgb"]).size != (width, height):
            raise ValueError(f"RGB resolution changed in frame {tag}")
        depth = np.load(root / row["depth"], allow_pickle=False)
        if depth.dtype != np.float32 or depth.shape != (height, width):
            raise ValueError(f"Invalid depth encoding or shape in frame {tag}")
        ratio = float(depth_mask(depth, camera_cfg["clipping_m"]).mean())
        depths.append(ratio)
        if ratio < settings["min_valid_depth_ratio"] or not math.isclose(ratio, row["depth_valid_ratio"], abs_tol=1e-10):
            raise ValueError(f"Invalid metric depth fraction in frame {tag}")
    count = len(rows)
    if manifest["frame_count"] != count or any(len(list((root / kind).iterdir())) != count for kind in ("rgb", "depth", "poses")):
        raise ValueError("The frame index and files have different counts")
    route = read_json(root / "navigation.json")
    succeeded = sum(r["status"] == "succeeded" for r in route)
    path_m = float(sum(translations))
    near_duplicates = sum(d < settings["min_translation_m"] - 1e-6 and
                          a < settings["min_rotation_deg"] - 1e-6 for d, a in zip(translations, rotations))
    pairs = make_preview(root, rows, poses, intrinsics, camera_cfg["clipping_m"])
    usable = [p["depth_agreement"] for p in pairs if p["non_occluded_points"] >= 80]
    checks = {
        "finished": manifest["collection_complete"],
        "frame_range": mode["min_frames"] <= count <= mode["max_frames"],
        "survey_waypoints": len(route) == len(mode["waypoints"]) and succeeded >= math.ceil(len(route)*0.8),
        "camera_moved": path_m >= (5.0 if manifest["mode"] == "smoke" else 25.0),
        "no_consecutive_duplicate_poses": near_duplicates == 0,
        "reprojection": len(usable) >= 10 and float(np.median(usable)) >= 0.8,
    }
    return dict(passed=all(checks.values()), checks=checks, frame_count=count, cameras=len(intrinsics),
                camera_path_m=path_m, max_rgb_depth_skew_ms=max(timings, default=None),
                min_valid_depth_ratio=min(depths, default=None), near_duplicate_poses=near_duplicates,
                goal_count=len(route), goals_succeeded=succeeded, reprojection=pairs,
                visual_review="pending", median_reprojection_depth_agreement=float(np.median(usable)) if usable else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    try:
        report = validate(args.dataset)
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = dict(passed=False, error=str(error))
    atomic_json(args.dataset / "validation_report.json", report)
    if report["passed"]:
        count = hash_inventory(args.dataset)
        print(f"Wrote checksums for {count} files", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "reprojection"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
