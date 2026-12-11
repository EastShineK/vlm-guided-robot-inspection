"""Refine the warehouse twin and optimize observed changes with RGB-D supervision."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import monotonic

from fused_ssim import fused_ssim
import gsplat
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import geometry, read_json, write_json
from server.twin_update.evidence import prepare, signed_changes, world_mask, world_points
from server.twin_update.quality_data import (
    context_seeds, edit_window, image, legacy_views, outside_region, patch_evidence, patch_samples, read_manifest,
)
from server.twin_update.update_scene import added_splats, edit, publish, read_base


DEVICE = "cuda:0"
RATES = {"means": 4.5e-5, "opacities": .009, "quats": .00042, "scales": .0011,
         "sh0": .0015, "shN": .000085}


def render(splats, frame, window=None, *, return_info=False):
    k = frame.intrinsic
    if window is None:
        window = (0, k["height"], 0, k["width"])
    y0, y1, x0, x1 = window
    matrix = torch.tensor(np.linalg.inv(frame.camera)[None], device=DEVICE, dtype=torch.float32)
    camera = torch.tensor([[[k["fx"], 0, k["cx"] - x0], [0, k["fy"], k["cy"] - y0], [0, 0, 1]]],
                          device=DEVICE, dtype=torch.float32)
    colors = torch.cat((splats["sh0"], splats["shN"]), dim=1)
    rgbd, alpha, info = gsplat.rasterization(
        splats["means"], F.normalize(splats["quats"], dim=1), splats["scales"].exp(),
        splats["opacities"].sigmoid(), colors, matrix, camera, x1 - x0, y1 - y0,
        packed=True, render_mode="RGB+ED", sh_degree=3, near_plane=.10, far_plane=25.,
    )
    if return_info:
        return rgbd[0], alpha[0, ..., 0], info
    return rgbd[0], alpha[0, ..., 0]


def objective(prediction, opacity, frame, window, region, *, depth_weight=.18):
    y0, y1, x0, x1 = window
    target = torch.as_tensor(np.ascontiguousarray(frame.rgb[y0:y1, x0:x1]), device=DEVICE).float() / 255.
    depth = torch.as_tensor(np.ascontiguousarray(frame.depth[y0:y1, x0:x1]), device=DEVICE)
    visible = torch.isfinite(depth) & (depth >= .12) & (depth < 24.)
    rgb = prediction[..., :3]
    if region is None:
        pixel_weight = torch.ones_like(depth)
    else:
        pixel_weight = .15 + .85 * torch.as_tensor(np.ascontiguousarray(region[y0:y1, x0:x1]), device=DEVICE).float()
    rgb_l1 = ((rgb - target).abs().mean(-1) * pixel_weight).sum() / pixel_weight.sum()
    ssim = fused_ssim(rgb.movedim(-1, 0)[None].contiguous(), target.movedim(-1, 0)[None].contiguous(), padding="valid")
    valid = visible & (opacity.detach() > .20)
    residual = prediction[..., 3][valid] / depth[valid].clamp_min(.2) - 1.
    depth_loss = (F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.04, reduction="none")
                  * pixel_weight[valid]).sum() / pixel_weight[valid].sum().clamp_min(1.)
    coverage = ((1 - opacity[visible]) * pixel_weight[visible]).sum() / pixel_weight[visible].sum().clamp_min(1.)
    return .80 * rgb_l1 + .20 * (1 - ssim) + depth_weight * depth_loss + .035 * coverage


def save_checkpoint(folder, name, parameters, step):
    filepath = folder / name
    temporary = filepath.with_suffix(".tmp")
    torch.save({"splats": {key: value.detach().cpu() for key, value in parameters.items()}, "step": step}, temporary)
    temporary.replace(filepath)


def optimize(initial, append_count, sampler, steps, progress, folder, rng, *, rates=None,
             loss_function=objective, validation=None, preserve_initial_depth=False, render_loss=None, rank_validation=None):
    if not 0 < append_count <= len(initial["means"]):
        raise ValueError("No editable Gaussian rows")
    prefix = len(initial["means"]) - append_count
    fixed = {key: value[:prefix].to(DEVICE) for key, value in initial.items()}
    rates = RATES if rates is None else rates
    params = {key: torch.nn.Parameter(value[prefix:].to(DEVICE), requires_grad=rates[key] > 0)
              for key, value in initial.items()}
    anchor = params["means"].detach().clone()
    optimizer = torch.optim.Adam([{"params": [params[key]], "lr": rate, "name": key} for key, rate in rates.items()], eps=1e-10)
    started = monotonic()
    folder.mkdir(parents=True)
    method = "local_rgbd" if prefix else "global_rgbd"
    first_loss, checkpoint_at = None, max(2500, steps // 6)
    history, best, best_score, selected_step = [], None, None, None

    @torch.inference_mode()
    def validate(step):
        nonlocal best, best_score, selected_step
        model = {key: torch.cat((fixed[key], value)) if prefix else value.detach() for key, value in params.items()}
        row = {"step": step, **validation(model)}
        history.append(row)
        if preserve_initial_depth:
            row["depth_eligible"] = row["depth_mae_m"] <= history[0]["depth_mae_m"] + 1e-7
        score = rank_validation(row) if rank_validation is not None else row["psnr"]
        if row.get("depth_eligible", True) and (best_score is None or score > best_score):
            best_score = score
            selected_step = step
            best = {key: value.detach().to("cpu", copy=True) for key, value in model.items()}

    if validation is not None:
        validate(0)
    for step in range(1, steps + 1):
        frame, window, region = sampler(rng)
        trainable = {key: torch.cat((fixed[key], value)) if prefix else value for key, value in params.items()}
        if render_loss is None:
            rgb, alpha = render(trainable, frame, window)
            loss = loss_function(rgb, alpha, frame, window, region)
        else:
            loss = render_loss(trainable, frame, window, region)
        loss = loss + (.04 if prefix else .09) * (params["means"] - anchor).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Decay the geometry and scale learning rates over the full schedule.
        schedule = .12 + .88 * .5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]] * schedule
        optimizer.step()
        with torch.no_grad():
            if rates["scales"] > 0:
                params["scales"].clamp_(-9.5, .5)
            if rates["opacities"] > 0:
                params["opacities"].clamp_(-12, 12)
        if step == 1 or step % 100 == 0 or step == steps:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {method} loss at {step}")
            if first_loss is None:
                first_loss = value
            meta = {"step": step, "steps": steps, "loss": value, "first_loss": first_loss,
                    "elapsed_sec": monotonic() - started, "trainable_gaussians": append_count,
                    "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3}
            progress("running", f"{method} optimizing", meta)
            with (folder / "loss.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(meta) + "\n")
        if step % checkpoint_at == 0 and step != steps:
            # Keep one recent recovery checkpoint plus the final scene.
            save_checkpoint(folder, "resume_scene.pt", {key: torch.cat((fixed[key], value)) if prefix else value
                                                        for key, value in params.items()}, step)
        if validation is not None and (step % max(1, steps // 5) == 0 or step == steps):
            validate(step)
    stats = {"steps": steps, "seconds": monotonic() - started, "final_loss": value}
    if validation is not None:
        stats.update(selected_step=selected_step, validation=history)
        return best, stats
    return {key: torch.cat((fixed[key], value.detach())).cpu() if prefix else value.detach().cpu()
            for key, value in params.items()}, stats


def sample_context(groups, rng):
    group = rng.choice(("legacy", "context", "focus"), p=(.26, .36, .38))
    item = image(groups[group][rng.integers(len(groups[group]))])
    height, width = item.depth.shape
    # Native-resolution crops retain detail and bound per-frame memory.
    dh, dw = min(height, 696), min(width, 928)
    y, x = rng.integers(max(1, height - dh + 1)), rng.integers(max(1, width - dw + 1))
    return item, (int(y), int(y + dh), int(x), int(x + dw)), None


def select_patch(views, refs, bounds, rng):
    view = views[int(rng.integers(len(views)))]
    current, _, mask = patch_evidence(view, refs[view.name[:-1] + "reference"], bounds)
    return current, edit_window(mask), mask


def metric(prediction, frame, mask):
    depth = frame.depth
    true = frame.rgb.astype(np.float32) / 255.
    rgb_error = prediction[..., :3].clip(0., 1.)[mask] - true[mask]
    valid = mask & np.isfinite(depth) & (depth >= .12) & (depth < 24.)
    mse = float(np.square(rgb_error).mean())
    return {"psnr": -10 * math.log10(max(1e-10, mse)), "rgb_mae": float(np.abs(rgb_error).mean()),
            "depth_mae_m": float(np.abs(prediction[..., 3][valid] - depth[valid]).mean()) if valid.any() else None}


def preview(path, items):
    width, height = 512, 384
    panel = Image.new("RGB", (width * len(items), height + 25), "#161a21")
    draw = ImageDraw.Draw(panel)
    for i, (label, array) in enumerate(items):
        pixels = (array[..., :3].clip(0., 1.) * 255 + .5).astype(np.uint8)
        tile = Image.fromarray(pixels)
        tile.thumbnail((width, height), Image.Resampling.LANCZOS)
        panel.paste(tile, (i * width, 25))
        draw.text((i * width + 8, 7), label, fill="white")
    panel.save(path)


def mean_metrics(items):
    return {key: float(np.mean(values)) if (values := [row[key] for row in items if row[key] is not None]) else None
            for key in items[0]}


@torch.inference_mode()
def evaluate(group, views, models, output, refs=None, bounds=None):
    results = {key: [] for key in models}
    collateral = []
    converted = {name: {k: value.to(DEVICE) for k, value in tensors.items()} for name, tensors in models.items()}
    used = 0
    for view in views:
        frame = image(view)
        mask = np.ones(frame.depth.shape, dtype=bool)
        if refs is not None:
            _, roi, mask = patch_evidence(view, refs[view.name[:-1] + "reference"], bounds)
            if mask.sum() < 120:
                continue
        predictions = {name: render(tensors, frame)[0].cpu().numpy() for name, tensors in converted.items()}
        for name, value in predictions.items():
            results[name].append(metric(value, frame, mask))
        if refs is not None:
            outside = outside_region(roi)
            collateral.append(float(np.abs(predictions["refined"][outside, :3]
                                           - predictions["unchanged_twin"][outside, :3]).mean()))
        if used < 4:
            preview(output / f"{group}_{view.name}.png",
                    [("Robotic RGB-D", frame.rgb.astype(np.float32) / 255.), *predictions.items()])
        used += 1
    if not used:
        raise ValueError(f"Cannot evaluate {group}: all independent views lack observed support")
    return {"evaluated_views": used, "metrics": {name: mean_metrics(items) for name, items in results.items()},
            "outside_edit_rgb_mae": float(np.mean(collateral)) if collateral else None}


def run(args):
    capture, output = args.capture, args.output
    output.mkdir(parents=True)
    config = read_json(args.settings)
    scene_steps = args.scene_steps or config["scene_steps"]
    patch_steps = args.patch_steps or config["patch_steps"]
    rng = np.random.default_rng(20261205)
    torch.manual_seed(20261205)
    base_manifest, memory, previous = args.base_manifest, args.memory, args.previous
    status_file = output.parent / "STATUS.json"

    def progress(state, phase, extra=None):
        write_json(status_file, {"state": state, "phase": phase, "run_dir": str(output.parent),
                   "updated_at": datetime.now(timezone.utc).isoformat(), **(extra or {})})

    progress("running", "validating survey groups and original checkpoints")
    original = read_base(base_manifest, memory)
    base, _, old_splats, old_ids, confidence, clusters = original
    reference = [view for view in read_manifest(capture) if view.case == "reference"]
    all_views = read_manifest(capture)
    references = {view.name: view for view in reference}
    legacy = legacy_views(args.legacy_capture, args.legacy_split)
    groups = defaultdict(list)
    for view in [*reference, *legacy]:
        if view.split == "train":
            groups[view.group].append(view)
    if min(len(groups[name]) for name in ("legacy", "context", "focus")) < 15:
        raise ValueError("Insufficient independent training views in a survey group")
    progress("running", "seeding high-resolution surfaces in the base scene")
    xyz, rgb = context_seeds(reference, old_splats["means"].numpy(), 230000, rng)
    extras = added_splats(xyz, rgb, old_splats) if len(xyz) else None
    initial = {key: torch.cat((value, extras[key])) if extras else value for key, value in old_splats.items()}
    ids = np.concatenate((old_ids, np.full(len(xyz), -1, dtype=np.int32)))
    strengths = np.concatenate((confidence, np.zeros(len(xyz), dtype=np.float32)))
    renders = output / "comparisons"
    renders.mkdir()
    refined, stats = optimize(initial, len(ids), lambda rand: sample_context(groups, rand), scene_steps,
                              progress, output / "base_training", rng)
    version = output / "reference/snapshot"
    existing_pairs, _ = prepare(previous / "observations")
    publish(version, original, memory, base_manifest, (refined, ids, strengths, clusters, []), existing_pairs, "reference")
    progress("running", "evaluating the re-trained warehouse from unused views")
    reobserved = read_base(version / "model_manifest.json", version / "semantic_memory")
    report = {"scene_training": stats, "added_base_seeds": len(xyz), "base_comparison": {}, "patches": {},
              "capture_manifest_sha256": sha256(capture / "sensor_manifest.json")}
    for zone, views in (("context", reference), ("focus", reference), ("legacy", legacy)):
        test = [view for view in views if view.group == zone and view.split == "test"]
        report["base_comparison"][zone] = evaluate("base_" + zone, test, {"old_twin": old_splats, "refined": refined}, renders)
    for case in ("a", "b"):
        progress("running", f"locating sensor-supported surfaces for {case}")
        evidence = read_json(previous / "evidence" / case / "evidence.json")
        if len(evidence["operations"]) != 1:
            raise ValueError("Expected one independently confirmed object change per case")
        op = evidence["operations"][0]
        bounds = tuple(tuple(row) for row in op["bbox_world_m"])
        candidates = [view for view in all_views if view.case == case]
        xyz, rgb, usable = patch_samples(candidates, references, bounds)
        if case == "a":
            op.update(geometry(xyz))
        patch_dir = output / case
        ev = patch_dir / "evidence"
        ev.mkdir(parents=True)
        write_json(ev / "evidence.json", evidence)
        old = []
        if case == "b":
            for view in usable:
                frame = image(view)
                ref = image(references[view.name[:-1] + "reference"])
                depth, _, far = signed_changes(ref, frame)
                mask = far & world_mask(depth, frame, bounds, .10)
                xyz_old, _ = world_points(depth, frame, mask)
                old.append(xyz_old[::3])
        np.savez_compressed(ev / f"{op['id']}.npz", xyz=xyz, rgb=rgb,
                            old=np.concatenate(old) if old else np.empty((0, 3)))
        seeded, edited_ids, strength, objects, changes = edit(reobserved, ev)
        n = sum(row.get("created_rows", 0) for row in changes)
        improved, metrics = optimize(seeded, n, lambda rand: select_patch(usable, references, bounds, rand),
                                    patch_steps, progress, patch_dir / "training", rng)
        snapshot = patch_dir / "snapshot"
        publish(snapshot, reobserved, version / "semantic_memory", version / "model_manifest.json",
                (improved, edited_ids, strength, objects, changes), existing_pairs, case)
        old_edit = torch.load(previous / "edits" / case / "snapshot/scene.pt", weights_only=True, map_location="cpu")["splats"]
        progress("running", f"evaluating held-out update {case}")
        test_views = [view for view in candidates if view.split == "test"]
        metrics["baseline_gaussians_frozen"] = all(torch.equal(seeded[key][:-n], improved[key][:-n]) for key in seeded)
        metrics["training_views"] = len(usable)
        report["patches"][case] = {**metrics, "gaussian_changes": changes,
             **evaluate(case, test_views, {"previous_patch": old_edit, "unchanged_twin": refined,
                         "seeded_only": seeded, "refined": improved}, renders, refs=references, bounds=bounds)}
        write_json(output / "report.json", {**report, "state": "running"})
    focus = report["base_comparison"]["focus"]["metrics"]
    context = report["base_comparison"]["context"]["metrics"]
    checks = {"focus_psnr_improved": focus["refined"]["psnr"] >= focus["old_twin"]["psnr"] + 1.0,
              "context_psnr_preserved": context["refined"]["psnr"] >= context["old_twin"]["psnr"] - .4}
    for case, data in report["patches"].items():
        candidates = data["metrics"]
        refined_metric, seeded_metric, old_metric = (candidates[k] for k in ("refined", "seeded_only", "previous_patch"))
        checks[f"{case}_rgb_improves_over_prior"] = refined_metric["rgb_mae"] < .95 * old_metric["rgb_mae"]
        checks[f"{case}_training_improves_rgb_or_depth"] = (
            refined_metric["rgb_mae"] < .97 * seeded_metric["rgb_mae"]
            or refined_metric["depth_mae_m"] < .95 * seeded_metric["depth_mae_m"])
        checks[f"{case}_unaffected_region_preserved"] = data["outside_edit_rgb_mae"] < .012 and data["baseline_gaussians_frozen"]
    state = "passed" if all(checks.values()) else "review_required"
    write_json(output / "report.json", {**report, "state": state, "checks": checks})
    progress(state, "high-resolution held-out comparison saved", {"checks": checks})


def smoke(args):
    result = args.output
    original = read_base(args.base_manifest, args.memory)
    original_splats = original[2]
    legacy = legacy_views(args.legacy_capture, args.legacy_split)
    frame = image(next(view for view in legacy if view.split == "train"))
    rng = np.random.default_rng(22)

    def update(state, phase, extra):
        write_json(result / "PRECHECK.json", {"state": state, "phase": phase, **extra})

    def sample(_):
        h, w = frame.depth.shape
        return frame, (0, h, 0, w), None

    _, global_stats = optimize(original_splats, len(original_splats["means"]), sample, 4, update, result / "smoke_base", rng)
    _, local_stats = optimize(original_splats, 8192, sample, 4, update, result / "smoke_patch", rng)
    write_json(result / "PRECHECK.json", {"state": "passed", "phase": "native gsplat RGB-D optimizer verified",
               "base": global_stats, "patch": local_stats})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-manifest", type=Path, required=True)
    cli.add_argument("--memory", type=Path, required=True)
    cli.add_argument("--legacy-capture", type=Path, required=True)
    cli.add_argument("--legacy-split", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--settings", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--scene-steps", type=int)
    cli.add_argument("--patch-steps", type=int)
    args = cli.parse_args()
    if args.smoke:
        smoke(args)
    else:
        if not all((args.capture, args.settings, args.previous)):
            cli.error("--capture, --settings and --previous are required for full refinement")
        run(args)
