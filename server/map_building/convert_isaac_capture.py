"""Convert VRI RGB-D, calibrated optical poses and metric depth to COLMAP."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from colmap_binary import write_binary_model


@dataclass
class View:
    row: dict
    matrix: np.ndarray
    calibration: np.ndarray
    camera_id: int
    size: tuple[int, int]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rigid(matrix):
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return False
    r = matrix[:3, :3]
    return (np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(r), 1, atol=1e-6))


def colmap_extrinsic(camera_to_world):
    world_to_camera = np.linalg.inv(camera_to_world)
    x, y, z, w = Rotation.from_matrix(world_to_camera[:3, :3]).as_quat()
    q = np.array([w, x, y, z])
    if q[0] < 0:
        q = -q
    return q, world_to_camera[:3, 3]


def restore_colmap_pose(wxyz, translation):
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = Rotation.from_quat([*wxyz[1:], wxyz[0]]).as_matrix()
    world_to_camera[:3, 3] = translation
    return np.linalg.inv(world_to_camera)


def backproject(pixels, depth, calibration, camera_to_world):
    rays = np.linalg.solve(calibration, np.column_stack([pixels, np.ones(len(pixels))]).T).T
    xyz = rays * depth[:, None]
    return xyz @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def project(points, calibration, camera_to_world):
    world_to_camera = np.linalg.inv(camera_to_world)
    cam = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    xyw = cam @ calibration.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = xyw[:, :2] / xyw[:, 2:]
    return pixels, cam[:, 2]


def view_data(source, manifest, limit):
    cameras = {}
    for i, name in enumerate(manifest["camera_ids"], start=1):
        item = read_json(source / "intrinsics" / (name + ".json"))
        k = np.array(item["K_row_major"], dtype=float).reshape(3, 3)
        if (item["model"] != "pinhole" or item["distortion_coefficients"]
                or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[[0, 1], [1, 0]], 0) or not np.allclose(k[2], [0, 0, 1])):
            raise ValueError(f"Unsupported intrinsics: {name}")
        cameras[name] = (k, i, (item["width"], item["height"]))
    with (source / "frames.jsonl").open(encoding="utf-8") as handle:
        rows = sorted((json.loads(line) for line in handle), key=lambda row: row["frame_id"])
    if len(rows) != manifest["frame_count"] or [r["frame_id"] for r in rows] != [f"{n:06d}" for n in range(len(rows))]:
        raise ValueError("Frame count or numbering disagrees with the manifest")
    if limit is not None and len(rows) > limit:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit, dtype=int)]
    views = []
    for row in rows:
        identifier = row["frame_id"]
        if any(row[key] != f"{folder}/{identifier}.{extension}" for key, folder, extension in
               (("rgb", "rgb", "png"), ("depth", "depth", "npy"), ("pose", "poses", "json"))):
            raise ValueError(f"Unexpected file paths at {identifier}")
        pose = read_json(source / row["pose"])
        matrix = np.array(pose["matrix"], dtype=float)
        if (pose["transform_type"] != "T_world_camera" or pose["parent_frame"] != manifest["world_frame"]
                or pose["child_frame"] != row["optical_frame"] or not rigid(matrix)):
            raise ValueError(f"Invalid known camera pose: {identifier}")
        if row["rgb_timestamp_ns"] != pose["timestamp_ns"] or row["rgb_timestamp_ns"] != pose["tf_timestamp_ns"]:
            raise ValueError(f"Pose does not share the RGB timestamp: {identifier}")
        views.append(View(row, matrix, *cameras[row["camera_id"]]))
    return views, cameras


def load_depth(source, view):
    depth = np.load(source / view.row["depth"], allow_pickle=False)
    if depth.shape[::-1] != view.size or depth.dtype != np.float32:
        raise ValueError(f"Invalid optical-depth format for {view.row['frame_id']}")
    return depth


def seed_cloud(source, views, train, cap, voxel):
    xyz, colors, observations = [], [], []
    # Shuffle before the voxel reduction so the first few camera views do not dominate the seeds.
    rng = np.random.default_rng(42)
    for i in rng.permutation(train):
        view = views[i]
        depth = load_depth(source, view)
        h, w = depth.shape
        y, x = np.mgrid[5:h:9, 5:w:9]
        z = depth[y.ravel(), x.ravel()]
        valid = np.isfinite(z) & (z >= 0.1) & (z <= 25)
        uv = np.column_stack([x.ravel(), y.ravel()])[valid]
        xyz.append(backproject(uv, z[valid], view.calibration, view.matrix))
        with Image.open(source / view.row["rgb"]) as image:
            pixels = np.asarray(image.convert("RGB"))
        colors.append(pixels[uv[:, 1], uv[:, 0]])
        observations.append(np.column_stack([np.full(len(uv), i), uv]))
    xyz = np.concatenate(xyz)
    rgb = np.concatenate(colors)
    obs = np.concatenate(observations)
    _, chosen = np.unique(np.floor(xyz / voxel).astype(np.int64), axis=0, return_index=True)
    if len(chosen) > cap:
        chosen = rng.choice(chosen, size=cap, replace=False)
    chosen.sort()
    if len(chosen) < 10:
        raise ValueError("Too few usable depth points for initialization")
    return xyz[chosen], rgb[chosen], obs[chosen]


def geometry_check(source, views, colmap_poses):
    errors = [np.linalg.norm(v.matrix[:3, 3] - t[:3, 3]) for v, t in zip(views, colmap_poses)]
    angles = [Rotation.from_matrix(v.matrix[:3, :3].T @ t[:3, :3]).magnitude()
              for v, t in zip(views, colmap_poses)]
    scores = []
    for i in np.linspace(0, len(views) - 2, min(24, len(views) - 1), dtype=int):
        a, b = views[i:i+2]
        baseline = np.linalg.norm(a.matrix[:3, 3] - b.matrix[:3, 3])
        if not 0.07 <= baseline <= 0.95:
            continue
        depth = load_depth(source, a)
        target = load_depth(source, b)
        y, x = np.mgrid[20:depth.shape[0]-20:25, 20:depth.shape[1]-20:25]
        uv = np.column_stack([x.ravel(), y.ravel()])
        z = depth[y.ravel(), x.ravel()]
        valid = np.isfinite(z) & (z >= 0.1) & (z <= 25)
        points = backproject(uv[valid], z[valid], a.calibration, colmap_poses[i])
        uv2, z2 = project(points, b.calibration, colmap_poses[i+1])
        valid = (np.isfinite(uv2).all(axis=1) & (z2 > 0)
                 & (uv2[:, 0] >= 1) & (uv2[:, 0] < b.size[0] - 2)
                 & (uv2[:, 1] >= 1) & (uv2[:, 1] < b.size[1] - 2))
        yz = np.rint(uv2[valid]).astype(int)
        z2 = z2[valid]
        measured = target[yz[:, 1], yz[:, 0]]
        tolerance = np.maximum(0.08, measured * 0.025)
        visible = np.isfinite(measured) & (measured >= 0.1) & (measured <= 25) & (z2 <= measured + tolerance)
        if visible.sum() >= 60:
            scores.append(float((np.abs(z2[visible] - measured[visible]) <= tolerance[visible]).mean()))
    median = float(np.median(scores)) if scores else 0.0
    report = dict(passed=max(errors) < 1e-6 and max(angles) < 1e-6 and len(scores) >= 5 and median >= 0.85,
                  center_error_m_max=float(max(errors)), rotation_error_rad_max=float(max(angles)),
                  adjacent_pairs=len(scores), median_depth_agreement=median,
                  source_frame="Isaac Sim world, Z-up, metres",
                  camera_axes="x-right y-down z-forward", world_transform=np.eye(4).tolist())
    return report


def convert(source, output, max_frames, point_cap, test_every, voxel):
    manifest = read_json(source / "manifest.json")
    report = read_json(source / "validation_report.json")
    if (not report["passed"] or report["visual_review"] != "passed"
            or manifest["optical_axes"] != "x-right y-down z-forward"
            or manifest["units"] != "m" or manifest["depth_type"] != "optical_z_float32_m"):
        raise ValueError("Expected a validated pinhole RGB-D capture in optical coordinates")
    if test_every < 2 or voxel <= 0:
        raise ValueError("Invalid holdout stride or depth voxel resolution")
    views, cameras = view_data(source, manifest, max_frames)
    if len(views) < 40:
        raise ValueError("Too few valid source frames for the training/held-out split")
    test = [i for i in range(len(views)) if i % test_every == 0]
    train = [i for i in range(len(views)) if i % test_every != 0]
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    sparse = output / "sparse/0"
    sparse.mkdir(parents=True)
    metadata = output / "rx_metadata"
    metadata.mkdir()
    cloud, rgb, obs = seed_cloud(source, views, train, point_cap, voxel)
    # Each depth seed has one direct observation in its source training image.
    tracks = [[] for _ in views]
    with (sparse / "points3D.txt").open("w", encoding="utf-8") as handle:
        for pid, (p, color, (i, u, v)) in enumerate(zip(cloud, rgb, obs), start=1):
            j = len(tracks[i])
            tracks[i].append(f"{u} {v} {pid}")
            handle.write(f"{pid} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} "
                         f"{color[0]} {color[1]} {color[2]} 0 {i+1} {j}\n")
    with (sparse / "cameras.txt").open("w", encoding="utf-8") as handle:
        for k, i, (w, h) in cameras.values():
            handle.write(f"{i} PINHOLE {w} {h} {k[0,0]:.12g} {k[1,1]:.12g} {k[0,2]:.12g} {k[1,2]:.12g}\n")
    restored = []
    with (sparse / "images.txt").open("w", encoding="utf-8") as handle:
        for i, (view, observations) in enumerate(zip(views, tracks), start=1):
            src = source / view.row["rgb"]
            with Image.open(src) as image:
                if image.size != view.size or image.mode != "RGB":
                    raise ValueError(f"Invalid RGB size/encoding: {src}")
            shutil.copyfile(src, output / "images" / src.name)
            q, t = colmap_extrinsic(view.matrix)
            encoded = [f"{x:.16g}" for x in (*q, *t)]
            saved = np.asarray(encoded, dtype=float)
            restored.append(restore_colmap_pose(saved[:4], saved[4:]))
            handle.write(f"{i} {' '.join(encoded)} {view.camera_id} {src.name}\n")
            handle.write(" ".join(observations) + "\n")
    transform = geometry_check(source, views, restored)
    transform.update(images=len(views), depth_seed_points=len(cloud), voxel_m=voxel,
                     seed_views="training split", camera_path_m=float(
                         sum(np.linalg.norm(b.matrix[:3, 3] - a.matrix[:3, 3]) for a, b in zip(views, views[1:]))))
    write_json(metadata / "transform_report.json", transform)
    write_json(metadata / "split.json", dict(test_every=test_every,
               train=[Path(views[i].row["rgb"]).name for i in train],
               test=[Path(views[i].row["rgb"]).name for i in test]))
    shutil.copyfile(source / "manifest.json", metadata / "source_manifest.json")
    print(json.dumps(transform, indent=2), flush=True)
    if not transform["passed"]:
        raise ValueError("COLMAP coordinate/reprojection validation failed")
    print(f"Wrote COLMAP binaries: {write_binary_model(sparse)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--depth-init-points", type=int, default=200_000)
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--voxel-m", type=float, default=0.045)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    convert(args.input.resolve(), args.output.resolve(), args.max_frames,
            args.depth_init_points, args.test_every, args.voxel_m)


if __name__ == "__main__":
    main()
