"""Apply an evidence-only edit and export a versioned 3DGS and semantic map."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from time import perf_counter

import gsplat
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch

from server.feature_extraction.associate import describe_color
from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import read_json, write_json
from server.twin_update.evidence import Frame, prepare, world_mask


SH_C0 = 0.28209479177387814
SPLAT_KEYS = {"means", "opacities", "quats", "scales", "sh0", "shN"}


def read_base(manifest, memory):
    base = read_json(manifest)
    semantic = read_json(memory / "manifest.json")
    checkpoint = manifest.parent / base["checkpoint"]
    if (base["checkpoint_sha256"] != sha256(checkpoint) or semantic["base_checkpoint_sha256"] != base["checkpoint_sha256"]
            or semantic["base_manifest_sha256"] != sha256(manifest) or base["coordinate_frame"] != "Isaac Sim world"
            or base["length_unit"] != "m" or base["gaussian_count"] != semantic["gaussian_count"]):
        raise ValueError("Source checkpoint, coordinate frame and semantic map do not match")
    for name, digest in semantic["artifact_sha256"].items():
        if sha256(memory / name) != digest:
            raise ValueError(f"Semantic source hash mismatch for {name}")
    splats = torch.load(checkpoint, weights_only=True, map_location="cpu")["splats"]
    ids = np.load(memory / "gaussian_cluster_ids.npy", allow_pickle=False)
    confidence = np.load(memory / "gaussian_semantic_confidence.npy", allow_pickle=False)
    clusters = read_json(memory / "semantic_clusters.json")
    if (set(splats) != SPLAT_KEYS or len(ids) != base["gaussian_count"] or len(confidence) != len(ids)
            or any(len(tensor) != len(ids) for tensor in splats.values())
            or not np.all((ids >= -1) & (ids < len(clusters)))
            or [row["cluster_id"] for row in clusters] != semantic["cluster_id_by_index"]):
        raise ValueError("The checkpoint and semantic row assignments do not match")
    return base, semantic, splats, ids, confidence, clusters


def added_splats(points, colors, source):
    n = len(points)
    identity = torch.zeros((n, 4), dtype=source["quats"].dtype)
    identity[:, 0] = 1
    neighbors, _ = cKDTree(points).query(points, k=min(4, n))
    distance = neighbors[:, -1] if n > 1 else np.full(n, .016)
    scales = np.clip(distance * .70, .012, .033)
    return {
        "means": torch.from_numpy(points).to(source["means"].dtype),
        "opacities": torch.full((n,), 1.35, dtype=source["opacities"].dtype),
        "quats": identity,
        "scales": torch.from_numpy(np.repeat(np.log(scales)[:, None], 3, 1)).to(source["scales"].dtype),
        "sh0": torch.from_numpy((colors.astype(np.float32) / 255. - .5)[:, None, :] / SH_C0),
        "shN": source["shN"].new_zeros((n, *source["shN"].shape[1:])),
    }


def edit(source, evidence):
    base, _, splats, ids, confidence, clusters = source
    decisions = read_json(evidence / "evidence.json")
    operations = decisions["operations"]
    means = splats["means"].numpy()
    keep = np.ones(len(ids), dtype=bool)
    by_id = {row["cluster_id"]: i for i, row in enumerate(clusters)}
    removed = set()
    statistics, append = [], []
    for operation in operations:
        key = operation["id"]
        with np.load(evidence / f"{key}.npz", allow_pickle=False) as sample:
            xyz, rgb = sample["xyz"], sample["rgb"]
            if operation["kind"] == "remove":
                index = by_id[key]
                lower, upper = np.asarray(operation["bbox_world_m"])
                possible = np.flatnonzero((ids < 0) & np.all((means >= lower - .13) & (means <= upper + .13), axis=1))
                old_distance, _ = cKDTree(sample["old"]).query(means[possible], distance_upper_bound=.085)
                nearby = possible[np.isfinite(old_distance)]
                mask = ids == index
                mask[nearby] = True
                keep &= ~mask
                removed.add(index)
                append.append((-1, xyz, rgb, key))
                statistics.append({"id": key, "assigned_removed": int((ids == index).sum()),
                                   "unassigned_removed": len(nearby)})
            elif operation["kind"] == "add":
                index = len(clusters) + len([item for item in append if item[0] >= 0])
                append.append((index, xyz, rgb, key))
            else:
                raise ValueError("Unsupported change decision")
    updated_clusters = [deepcopy(row) for index, row in enumerate(clusters) if index not in removed]
    remap = np.full(len(clusters) + len(append) + 1, -1, dtype=np.int32)
    old_order = np.asarray([index for index in range(len(clusters)) if index not in removed])
    remap[old_order] = np.arange(len(old_order))
    remaining = np.where(ids[keep] >= 0, remap[ids[keep]], -1).astype(np.int32)
    if np.any((ids[keep] >= 0) & (remaining < 0)):
        raise RuntimeError("An untouched Gaussian lost its semantic association")
    pieces = {name: [value[torch.from_numpy(keep)]] for name, value in splats.items()}
    label_rows, confidence_rows = [remaining], [confidence[keep]]
    old_tree = cKDTree(means[keep]) if removed else None
    for index, xyz, rgb, key in append:
        if index < 0:
            distance, _ = old_tree.query(xyz, distance_upper_bound=.026)
            missing = ~np.isfinite(distance)
            xyz, rgb = xyz[missing], rgb[missing]
            row_id, strength = -1, 0.
        else:
            row_id, strength = len(updated_clusters), .8
            operation = next(entry for entry in operations if entry["id"] == key)
            cluster = {name: value for name, value in operation.items() if name not in ("id", "kind")}
            cluster.update(cluster_id=key, confidence=strength, coordinate_frame=base["coordinate_frame"],
                           observation_count=len(operation["views"]), gaussian_count=len(xyz),
                           source_backend="paired_robot_rgbd", color=describe_color(rgb),
                           median_rgb=np.median(rgb, axis=0).astype(int).tolist(), representative_views=[])
            updated_clusters.append(cluster)
        if len(xyz):
            for name, tensor in added_splats(xyz, rgb, splats).items():
                pieces[name].append(tensor)
        label_rows.append(np.full(len(xyz), row_id, dtype=np.int32))
        confidence_rows.append(np.full(len(xyz), strength, dtype=np.float32))
        statistics.append({"id": key, "kind": "scene_fill" if index < 0 else "object", "created_rows": len(xyz)})
    tensors = {k: torch.cat(tensor) for k, tensor in pieces.items()}
    return tensors, np.concatenate(label_rows), np.concatenate(confidence_rows), updated_clusters, statistics


def add_keyframe(folder, cluster, pairs, case):
    view = cluster["views"][0]
    image = Frame.read(pairs[case][view][0][1])
    support = world_mask(image.depth, image, cluster["bbox_world_m"], .04)
    v, u = np.nonzero(support)
    if len(u) < 4:
        raise ValueError("New cluster lacks a sensor keyframe crop")
    x0, y0, x1, y1 = max(0, min(u) - 5), max(0, min(v) - 5), max(u) + 6, max(v) + 6
    dst = Path("representative_views") / cluster["cluster_id"]
    (folder / dst).mkdir(parents=True)
    name = (dst / "observed.png").as_posix()
    png = Image.fromarray(image.rgb)
    png.crop((x0, y0, x1, y1)).save(folder / name)
    overlay = (dst / "view.png").as_posix()
    png.save(folder / overlay)
    cluster["representative_views"] = [{"crop": name, "overlay": overlay, "view": view,
                                       "camera_world_m": image.camera[:3, 3].tolist(), "confidence": cluster["confidence"]}]


def publish(folder, original, memory, base_manifest, edited, pairs, case):
    base, semantic, *_ = original
    tensors, ids, confidence, clusters, _ = edited
    pending = folder.with_name(folder.name + ".pending")
    semantic_output = pending / "semantic_memory"
    semantic_output.mkdir(parents=True)
    for cluster in clusters:
        if cluster["representative_views"]:
            for path in {view[k] for view in cluster["representative_views"] for k in ("crop", "overlay")}:
                destination = semantic_output / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(memory / path, destination)
        else:
            add_keyframe(semantic_output, cluster, pairs, case)
    torch.save({"splats": tensors, "base_checkpoint_sha256": base["checkpoint_sha256"]}, pending / "scene.pt")
    fields = ("coordinate_frame", "length_unit", "axes", "backend", "backend_version", "projection",
              "camera_model", "parser_world_transform", "source_manifest_sha256")
    update = {**{field: base[field] for field in fields}, "checkpoint": "scene.pt",
              "checkpoint_sha256": sha256(pending / "scene.pt"),
              "gaussian_count": len(ids), "gaussian_order": "base survivor order followed by observed surfaces",
              "parent_manifest_sha256": sha256(base_manifest), "snapshot": folder.parent.name}
    write_json(pending / "model_manifest.json", update)
    write_json(semantic_output / "semantic_clusters.json", clusters)
    np.save(semantic_output / "gaussian_cluster_ids.npy", ids, allow_pickle=False)
    np.save(semantic_output / "gaussian_semantic_confidence.npy", confidence, allow_pickle=False)
    np.savez_compressed(semantic_output / "cluster_features.npz",
                        cluster_id=np.asarray([row["cluster_id"] for row in clusters]),
                        label=np.asarray([row["label"] for row in clusters]),
                        center_world_m=np.asarray([row["center_world_m"] for row in clusters], dtype=np.float32),
                        median_rgb=np.asarray([row["median_rgb"] for row in clusters], dtype=np.uint8),
                        dominant_color=np.asarray([row["color"]["name"] for row in clusters]),
                        confidence=np.asarray([row["confidence"] for row in clusters], dtype=np.float32))
    names = ("semantic_clusters.json", "gaussian_cluster_ids.npy", "gaussian_semantic_confidence.npy", "cluster_features.npz")
    write_json(semantic_output / "manifest.json", {**semantic, "base_checkpoint_sha256": update["checkpoint_sha256"],
               "base_manifest_sha256": sha256(pending / "model_manifest.json"), "gaussian_count": len(ids),
               "gaussian_order": update["gaussian_order"], "assigned_gaussians": int((ids >= 0).sum()),
               "cluster_id_by_index": [row["cluster_id"] for row in clusters],
               "artifact_sha256": {name: sha256(semantic_output / name) for name in names}})
    pending.rename(folder)
    return update


class Render:
    def __init__(self, tensors, ids):
        device = torch.device("cuda")
        self.geometry = tuple(value.to(device) for value in (
            tensors["means"], tensors["quats"], tensors["scales"].exp(), tensors["opacities"].sigmoid()))
        self.features = torch.cat((tensors["sh0"], tensors["shN"]), dim=1).to(device)
        self.ids = torch.from_numpy(ids).to(device)

    @torch.inference_mode()
    def view(self, frame, label_index):
        k = frame.intrinsic
        view = torch.tensor(np.linalg.inv(frame.camera)[None], device="cuda", dtype=torch.float32)
        intrinsic = torch.tensor([[[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]],
                                 device="cuda", dtype=torch.float32)
        options = dict(viewmats=view, Ks=intrinsic, width=k["width"], height=k["height"], packed=True,
                       near_plane=.10, far_plane=25.)
        value, alpha, _ = gsplat.rasterization(*self.geometry, self.features, sh_degree=int(self.features.shape[1] ** .5) - 1,
                                                render_mode="RGB+ED", **options)
        image = (value[0, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        depth = value[0, ..., 3].cpu().numpy()
        if label_index is None:
            surface = np.zeros(depth.shape, dtype=np.float32)
        else:
            marked, _, _ = gsplat.rasterization(*self.geometry, (self.ids == label_index).float()[:, None], **options)
            surface = marked[0, ..., 0].cpu().numpy()
        return image, depth, alpha[0, ..., 0].cpu().numpy(), surface


def process(input_dir, base_path, memory, evidence, output):
    origin = read_base(base_path, memory)
    base, _, splats, ids, _, starting_clusters = origin
    previous = Render(splats, ids)
    pairs, views = prepare(input_dir)
    output.mkdir(parents=True)
    for case in sorted(set(pairs) - {"reference"}):
        started = perf_counter()
        dst = output / case
        dst.mkdir()
        decision = read_json(evidence / case / "evidence.json")
        operations = decision["operations"]
        target = operations[0]["id"] if len(operations) == 1 else None
        old_id = next((index for index, row in enumerate(starting_clusters) if row["cluster_id"] == target), None)
        if operations:
            updated = edit(origin, evidence / case)
            updated_tensors, updated_ids, _, updated_clusters, statistics = updated
            manifest = publish(dst / "snapshot", origin, memory, base_path, updated, pairs, case)
            latest = Render(updated_tensors, updated_ids)
        else:
            latest, manifest, statistics, updated_clusters = previous, base, [], starting_clusters
        new_id = next((index for index, row in enumerate(updated_clusters) if row["cluster_id"] == target), None)
        edit_seconds = perf_counter() - started
        for view in views:
            frame = Frame.read(pairs[case][view][0][1])
            before = previous.view(frame, old_id)
            after = latest.view(frame, new_id) if operations else before
            loc = dst / f"view_{view:02}"
            loc.mkdir()
            for name, result in (("before", before), ("after", after)):
                Image.fromarray(result[0]).save(loc / f"{name}.png")
                np.savez_compressed(loc / f"{name}.npz", depth=result[1], alpha=result[2], object_alpha=result[3])
            Image.fromarray(frame.rgb).save(loc / "live.png")
        write_json(dst / "update.json", {"operations": operations, "patch_statistics": statistics,
                   "source_checkpoint_sha256": base["checkpoint_sha256"], "checkpoint_sha256": manifest["checkpoint_sha256"],
                   "base_rows": base["gaussian_count"], "final_rows": manifest["gaussian_count"],
                   "edit_seconds": edit_seconds, "render_seconds": perf_counter() - started - edit_seconds,
                   "additional_training_steps": 0, "snapshot": "snapshot" if operations else None})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "base-manifest", "memory", "evidence", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    process(args.input_dir, args.base_manifest, args.memory, args.evidence, args.output)
