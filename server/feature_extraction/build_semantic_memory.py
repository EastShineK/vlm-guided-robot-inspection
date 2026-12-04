"""Build a semantic memory from Step 05 RGB-D and the frozen Step 06 map."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .associate import associate, describe_cluster
from .evaluate_semantic_memory import evaluate
from .gaussian_memory import attach, load_base, sha256
from .rgbd import Capture, geometry, project, read_json, write_json
from .segment_image import Segmenter


def infer_frame(segment, capture, frame_id, evidence, config):
    started = perf_counter()
    frame = capture.load(frame_id)
    rgb, _, _, pose = frame
    image = Image.fromarray(rgb)
    detections = []
    for index, (record, mask) in enumerate(segment(image)):
        detection_id = f"{frame_id}_{index:03}"
        record.update({
            "frame_id": frame_id,
            "detection_id": detection_id,
            "mask_path": f"masks/{detection_id}.png",
            "camera_world_m": pose[:3, 3].tolist(),
            "mask_area_px": int(mask.sum()),
        })
        Image.fromarray(mask.astype(np.uint8) * 255).save(evidence / record["mask_path"])
        _, extent = config["geometry"][record["label"]]
        payload, valid_ratio = project(mask, frame, config["voxel_m"], extent)
        record["valid_depth_ratio"] = valid_ratio
        points = payload["xyz_world"]
        record["point_count"] = len(points)
        if len(points):
            record.update(geometry(points))
            record["points_path"] = f"detection_points/{detection_id}.npz"
            np.savez_compressed(evidence / record["points_path"], **payload)
            record["frame_geometry_usable"] = bool(
                record["mask_score"] >= config["mask_threshold"]
                and len(points) >= 6 and valid_ratio >= 0.3
                and np.ptp(record["bbox_world_m"], axis=0).max() <= extent
            )
            record["confidence"] = float(np.clip(record["box_score"] * record["mask_score"], 0, 1))
        else:
            record["frame_geometry_usable"] = False
        detections.append(record)
    duration = perf_counter() - started
    write_json(evidence / "detections" / f"{frame_id}.json", {
        "source_backend": "grounding_dino_sam2", "frame_id": frame_id,
        "detections": detections, "runtime_sec": duration,
    })
    return detections, duration


def prepare_evidence(directory):
    for name in ("detections", "masks", "detection_points"):
        (directory / name).mkdir(parents=True, exist_ok=False)


def export_view(capture, evidence, memory, cluster, item, rank):
    stem = f"representative_views/{cluster['cluster_id']}/{rank:02}_{item['detection_id']}"
    (memory / stem).parent.mkdir(parents=True, exist_ok=True)
    rgb = capture.load(item["frame_id"])[0]
    with Image.open(evidence / item["mask_path"]) as source:
        mask = np.asarray(source) > 0
    image = Image.fromarray(rgb)
    image.crop(tuple(item["box_xyxy"])).save(memory / f"{stem}_crop.png")
    pixels = np.array(rgb)
    pixels[mask] = pixels[mask] * 0.57 + np.array([36, 220, 110]) * 0.43
    overlay = Image.fromarray(pixels)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(item["box_xyxy"], outline=(255, 170, 30), width=2)
    draw.rectangle((0, 0, image.width, 18), fill="black")
    draw.text((5, 3), f"{cluster['label']} | {item['detection_id']} | {item['confidence']:.3f}", fill="white")
    overlay.save(memory / f"{stem}_overlay.png")
    return {
        "frame_id": item["frame_id"], "detection_id": item["detection_id"],
        "camera_world_m": item["camera_world_m"], "confidence": item["confidence"],
        "crop": f"{stem}_crop.png", "overlay": f"{stem}_overlay.png",
        "mask": f"../frame_evidence/{item['mask_path']}",
    }


def validate_sidecars(memory, base):
    manifest = read_json(memory / "manifest.json")
    if (
        manifest["base_checkpoint_sha256"] != base["checkpoint_sha256"]
        or manifest["gaussian_count"] != base["gaussian_count"]
    ):
        raise ValueError("Semantic memory is incompatible with the base map")
    for name, expected in manifest["artifact_sha256"].items():
        if sha256(memory / name) != expected:
            raise ValueError(f"Semantic memory artifact checksum mismatch: {name}")
    ids = np.load(memory / "gaussian_cluster_ids.npy", allow_pickle=False)
    confidence = np.load(memory / "gaussian_semantic_confidence.npy", allow_pickle=False)
    clusters = read_json(memory / "semantic_clusters.json")
    if (
        ids.shape != (manifest["gaussian_count"],) or confidence.shape != ids.shape
        or ids.dtype != np.int32 or confidence.dtype != np.float32
        or np.any((ids < -1) | (ids >= len(clusters)))
        or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))
        or np.any((ids == -1) != (confidence == 0))
        or manifest["cluster_id_by_index"] != [cluster["cluster_id"] for cluster in clusters]
    ):
        raise ValueError("Invalid semantic arrays or cluster ordering")


def build(args):
    import torch

    config = read_json(args.config)
    capture = Capture(args.capture)
    frame_ids = sorted(capture.frames)[::config["frame_stride"]]
    selected = set(frame_ids)
    eval_ids = []
    if args.evaluation:
        annotations = read_json(args.evaluation)
        eval_ids = sorted({item["frame_id"] for item in annotations["instances"]} | set(annotations["negative_frames"]))
        if selected.intersection(eval_ids) or not set(eval_ids).issubset(capture.frames):
            raise ValueError("Evaluation frames must exist and be excluded from multi-view association")
    args.output.mkdir(parents=True, exist_ok=False)

    def progress(phase, **detail):
        write_json(args.output / "progress.json", {"phase": phase, **detail})
        print(phase, detail, flush=True)

    base, means, opacity = load_base(args.gs_manifest, args.capture / "manifest.json")
    frames = args.output / "frame_evidence"
    memory = args.output / "semantic_memory"
    prepare_evidence(frames)
    memory.mkdir()
    progress("loading pinned models", frame_total=len(frame_ids), prompts=config["prompts"])
    segment = Segmenter(config, args.device)
    smoke = args.output / "smoke"
    prepare_evidence(smoke)
    smoke_results, smoke_time = infer_frame(segment, capture, args.smoke_frame, smoke, config)
    if not any(item["frame_geometry_usable"] for item in smoke_results):
        raise RuntimeError("The reference smoke frame produced no usable 3D observation")
    progress("RGB-D smoke passed", frame_id=args.smoke_frame, detections=len(smoke_results), sec=smoke_time)

    observations, durations = [], []
    detection_counts = Counter()
    for index, frame_id in enumerate(frame_ids, 1):
        records, duration = infer_frame(segment, capture, frame_id, frames, config)
        observations.extend(item for item in records if item["frame_geometry_usable"])
        detection_counts.update(item["label"] for item in records)
        durations.append(duration)
        if index == 1 or index % 5 == 0 or index == len(frame_ids):
            progress("frame inference", frames_done=index, frame_total=len(frame_ids), frame_id=frame_id,
                     usable_observations=len(observations))

    progress("multi-view association", usable_observations=len(observations))
    groups, rejected = associate(observations, config)
    write_json(args.output / "rejected_groups.json", rejected)
    clusters, support = [], []
    for group, span in groups:
        cluster, surface, views = describe_cluster(group, span, config, frames)
        cluster["cluster_id"] = f"cluster_{len(clusters):04}"
        cluster["representative_views"] = [
            export_view(capture, frames, memory, cluster, view, index)
            for index, view in enumerate(views)
        ]
        clusters.append(cluster)
        support.append((surface, views))
    if not clusters:
        raise RuntimeError("No cross-view object clusters met the support requirements")
    progress("projecting and voting on frozen Gaussians", clusters=len(clusters), gaussians=len(means))
    ids, confidence = attach(capture, means, opacity, clusters, support, frames, config)
    if not np.any(ids >= 0):
        raise RuntimeError("No Gaussian received consistent object votes from two representative views")
    cluster_labels = Counter(cluster["label"] for cluster in clusters)
    write_json(memory / "semantic_clusters.json", clusters)
    np.save(memory / "gaussian_cluster_ids.npy", ids, allow_pickle=False)
    np.save(memory / "gaussian_semantic_confidence.npy", confidence, allow_pickle=False)
    np.savez_compressed(
        memory / "cluster_features.npz",
        cluster_id=np.asarray([cluster["cluster_id"] for cluster in clusters]),
        label=np.asarray([cluster["label"] for cluster in clusters]),
        center_world_m=np.asarray([cluster["center_world_m"] for cluster in clusters], dtype=np.float32),
        median_rgb=np.asarray([cluster["median_rgb"] for cluster in clusters], dtype=np.uint8),
        dominant_color=np.asarray([cluster["color"]["name"] for cluster in clusters]),
        confidence=np.asarray([cluster["confidence"] for cluster in clusters], dtype=np.float32),
    )
    manifest = {
        "schema_version": 1,
        "capture_source_manifest_sha256": base["source_manifest_sha256"],
        "base_checkpoint_sha256": base["checkpoint_sha256"],
        "base_manifest_sha256": sha256(args.gs_manifest),
        "gaussian_count": base["gaussian_count"],
        "gaussian_order": base["gaussian_order"],
        "coordinate_frame": base["coordinate_frame"],
        "length_unit": base["length_unit"],
        "cluster_id_by_index": [cluster["cluster_id"] for cluster in clusters],
        "unassigned_cluster_id": -1,
        "projection": "local masked surface, center visibility and optical-depth agreement, two-view voting weighted by opacity; no rasterized alpha accumulation",
        "feature_type": "geometry, RGB statistics, canonical open-vocabulary labels and confidence",
        "assigned_gaussians": int((ids >= 0).sum()),
        "artifact_sha256": {
            name: sha256(memory / name) for name in (
                "semantic_clusters.json", "gaussian_cluster_ids.npy",
                "gaussian_semantic_confidence.npy", "cluster_features.npz",
            )
        },
    }
    write_json(memory / "manifest.json", manifest)
    validate_sidecars(memory, base)

    if eval_ids:
        progress("held-out evaluation", frames=eval_ids)
        evaluation = args.output / "evaluation"
        prepare_evidence(evaluation / "frame_evidence")
        (evaluation / "review").mkdir()
        for frame_id in eval_ids:
            infer_frame(segment, capture, frame_id, evaluation / "frame_evidence", config)
        evaluate(capture, args.evaluation, evaluation / "frame_evidence", clusters, config, evaluation)

    summary = {
        "frame_count": len(frame_ids), "mean_runtime_sec_per_frame": float(np.mean(durations)),
        "median_runtime_sec_per_frame": float(np.median(durations)),
        "detection_counts_by_label": dict(detection_counts),
        "cluster_count_by_label": dict(cluster_labels), "cluster_count": len(clusters),
        "assigned_gaussians": manifest["assigned_gaussians"],
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "config": config, "evaluation_frame_count": len(eval_ids),
    }
    write_json(args.output / "run_summary.json", summary)
    progress("artifacts validated", **{key: summary[key] for key in ("frame_count", "cluster_count", "assigned_gaussians")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "gs-manifest", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--smoke-frame", default="000038")
    parser.add_argument("--device", default="cuda")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
