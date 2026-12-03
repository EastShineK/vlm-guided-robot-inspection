"""Run the pinned gsplat trainer and evaluate its frozen checkpoint."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import gsplat
import numpy as np
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch.utils.data import Subset

from convert_isaac_capture import read_json, restore_colmap_pose, write_json


def kernel_check():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the project environment")
    d = "cuda:0"
    xyz = torch.tensor([[0.0, 0.0, 2.0]], device=d, requires_grad=True)
    rgb, alpha, _ = gsplat.rasterization(
        means=xyz, quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=d),
        scales=torch.full((1, 3), 0.15, device=d),
        opacities=torch.tensor([0.7], device=d), colors=torch.ones((1, 3), device=d),
        viewmats=torch.eye(4, device=d)[None],
        Ks=torch.tensor([[[25, 0, 16], [0, 25, 16], [0, 0, 1]]], dtype=torch.float32, device=d),
        width=32, height=32,
    )
    rgb.square().sum().backward()
    torch.cuda.synchronize()
    if not (torch.isfinite(rgb).all() and torch.isfinite(xyz.grad).all() and alpha.max() > 0):
        raise RuntimeError("CUDA rasterization/backpropagation produced invalid values")
    return dict(torch=torch.__version__, torch_cuda=torch.version.cuda,
                gsplat=gsplat.__version__, device=torch.cuda.get_device_name(0),
                capability=list(torch.cuda.get_device_capability(0)), differentiable_cuda=True)


def validate_trainer_input(runner, data):
    partition = read_json(data / "rx_metadata/split.json")
    items = runner.parser.image_names
    for key, subset in (("train", runner.trainset), ("test", runner.valset)):
        actual = [items[i] for i in subset.indices]
        if actual != partition[key]:
            raise ValueError(f"Trainer {key} images differ from the verified partition")
    with (data / "sparse/0/images.txt").open(encoding="utf-8") as source:
        entries = {}
        for line in source:
            parts = line.split()
            encoded = np.array(parts[1:8], dtype=float)
            entries[parts[9]] = restore_colmap_pose(encoded[:4], encoded[4:])
            next(source)  # per-image observation line
    original = np.stack([entries[name] for name in items])
    error = float(np.max(np.abs(original - runner.parser.camtoworlds)))
    if not np.allclose(runner.parser.transform, np.eye(4), atol=1e-7) or error > 1e-6:
        raise ValueError("The gsplat parser did not preserve the verified Isaac world poses")
    report = read_json(data / "rx_metadata/transform_report.json")
    if len(runner.parser.points) != report["depth_seed_points"]:
        raise ValueError("COLMAP importer dropped depth seeds")
    for key, value in runner.parser.Ks_dict.items():
        if not np.isfinite(value).all() or min(value[0, 0], value[1, 1]) <= 0:
            raise ValueError(f"Invalid loaded intrinsics: {key}")
    return dict(max_matrix_delta=error, rgb_count=len(items), train_count=len(partition["train"]),
                test_count=len(partition["test"]), seed_count=len(runner.parser.points),
                parser_world_transform=runner.parser.transform.tolist())


def digest(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def ply_preserves_order(path, means):
    with path.open("rb") as reader:
        columns, vertex_count = [], None
        for raw in reader:
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
            if line.startswith("property float "):
                columns.append(line.split()[-1])
        if vertex_count != len(means) or columns[:3] != ["x", "y", "z"]:
            return False
        raw = np.fromfile(reader, dtype="<f4", count=vertex_count * len(columns))
    return raw.size == vertex_count * len(columns) and np.array_equal(raw.reshape(vertex_count, -1)[:, :3], means)


def loss_summary(log_dir):
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    events.Reload()
    values = np.array([event.value for event in events.Scalars("train/loss")])
    if len(values) < 8 or not np.isfinite(values).all():
        raise ValueError("Insufficient finite optimizer loss samples")
    width = max(4, len(values) // 8)
    return dict(samples=len(values), early_median=float(np.median(values[:width])),
                late_median=float(np.median(values[-width:])))


def nonblank(paths):
    for path in paths:
        with Image.open(path) as image:
            pixels = np.asarray(image)
        render = pixels[:, pixels.shape[1]//2:, :3].astype(float) / 255
        if render.mean() <= 0.025 or render.std() <= 0.015:
            return False
    return bool(paths)


def train(args):
    sys.path.insert(0, str(args.gsplat_repo / "examples"))
    from simple_trainer import Config, DefaultStrategy, Runner

    kernels = kernel_check()
    write_json(args.output / "cuda_probe.json", kernels)
    print(json.dumps(kernels), flush=True)
    cfg = Config(
        disable_viewer=True, disable_video=True, data_dir=str(args.data), result_dir=str(args.output),
        normalize_world_space=False, data_factor=1, test_every=8, camera_model="pinhole", pose_opt=False,
        max_steps=args.steps, eval_steps=[], save_steps=[args.steps], save_ply=False,
        init_type="sfm", tb_every=25, far_plane=50.0,
        strategy=DefaultStrategy(
            refine_start_iter=150 if args.mode == "smoke" else 500,
            refine_stop_iter=800 if args.mode == "smoke" else min(9000, args.steps - 1),
            verbose=True,
        ),
    )
    runner = Runner(0, 0, 1, cfg)
    loader_report = validate_trainer_input(runner, args.data)
    write_json(args.output / "trainer_input_report.json", loader_report)
    began = time.monotonic()
    write_json(args.output / "TRAIN_STARTED.json", dict(
        started_at=datetime.now(timezone.utc).isoformat(), steps=args.steps, **loader_report,
    ))
    runner.train()
    duration = time.monotonic() - began
    step = args.steps - 1
    checkpoint = Path(runner.ckpt_dir) / f"ckpt_{step}_rank0.pt"
    frozen = torch.load(checkpoint, map_location=runner.device, weights_only=True)
    splats = frozen["splats"]
    if frozen["step"] != step or not all(torch.isfinite(value).all() for value in splats.values()):
        raise ValueError("Final checkpoint contains invalid parameters")
    runner.splats.load_state_dict(splats)
    count = len(splats["means"])
    ply = Path(runner.ply_dir) / "frozen.ply"
    gsplat.export_splats(**{k: splats[k].detach() for k in
                           ("means", "scales", "quats", "opacities", "sh0", "shN")},
                         format="ply", save_to=str(ply))
    if not ply_preserves_order(ply, splats["means"].cpu().numpy()):
        raise ValueError("PLY vertex order differs from the canonical checkpoint row order")
    runner.eval(step, stage="test")
    sample = np.linspace(0, len(runner.trainset) - 1, min(len(runner.trainset), 16), dtype=int)
    runner.valset = Subset(runner.trainset, sample.tolist())
    runner.eval(step, stage="train_sample")
    runner.writer.close()
    loss = loss_summary(args.output / "tb")
    test_metrics = read_json(Path(runner.stats_dir) / f"test_step{step:04d}.json")
    train_metrics = read_json(Path(runner.stats_dir) / f"train_sample_step{step:04d}.json")
    test_renders = sorted(Path(runner.render_dir).glob(f"test_step{step}_*.png"))
    train_renders = sorted(Path(runner.render_dir).glob(f"train_sample_step{step}_*.png"))
    train_stats = read_json(Path(runner.stats_dir) / f"train_step{step:04d}_rank0.json")
    metrics_valid = all(np.isfinite(m[k]) for m in (test_metrics, train_metrics)
                        for k in ("psnr", "ssim", "lpips"))
    checks = {
        "loss_decreased": loss["late_median"] < loss["early_median"] * 0.95,
        "test_renders": len(test_renders) == loader_report["test_count"] and nonblank(test_renders),
        "train_renders": len(train_renders) == len(sample) and nonblank(train_renders),
        "metrics_finite": bool(metrics_valid),
        "held_out_quality": test_metrics["psnr"] >= 13,
        "frozen_gaussians": count == test_metrics["num_GS"] == train_metrics["num_GS"] and count > 0,
    }
    manifest = dict(
        passed=all(checks.values()), checks=checks, mode=args.mode, **kernels, **loader_report,
        backend="gsplat", backend_version=gsplat.__version__, backend_commit=subprocess.check_output(
            ["git", "-C", str(args.gsplat_repo), "rev-parse", "HEAD"], text=True).strip(),
        projection="3dgs", camera_model="pinhole", coordinate_frame="Isaac Sim world",
        axes="Z-up", length_unit="m", initialization="voxel-filtered training RGB-D depth",
        steps=args.steps, gaussian_count=count, gaussian_order="checkpoint row; identical PLY vertex position order",
        checkpoint=checkpoint.relative_to(args.output).as_posix(), checkpoint_sha256=digest(checkpoint),
        ply=ply.relative_to(args.output).as_posix(), ply_sha256=digest(ply),
        source_manifest_sha256=digest(args.data / "rx_metadata/source_manifest.json"),
        training_duration_sec=duration, peak_allocated_vram_gib=train_stats["mem"], loss=loss,
        test_metrics=test_metrics, train_sample_metrics=train_metrics,
        train_sample_indices=sample.tolist(),
    )
    write_json(args.output / "model_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["passed"]:
        raise RuntimeError(f"{args.mode} training checks failed: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsplat-repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["smoke", "full"])
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train(args)


if __name__ == "__main__":
    main()
