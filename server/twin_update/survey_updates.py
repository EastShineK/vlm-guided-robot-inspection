"""Fit and score sequential updates from disjoint RGB-D survey partitions."""

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import re

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import geometry, read_json, write_json
from server.twin_update.evidence import aligned_depth, downsample, signed_changes, world_mask, world_points
from server.twin_update.quality_data import context_seeds, edit_window, image, outside_region, read_manifest
from server.twin_update.train_quality import DEVICE, RATES, evaluate, mean_metrics, metric, objective, optimize, preview, render, save_checkpoint
from server.twin_update.update_scene import SPLAT_KEYS, added_splats


CASES = tuple(f"capture{i}" for i in range(5))
CONTROL_CASES = ("capture2", "capture3", "capture4")


def pairs(folder, split):
    groups = defaultdict(lambda: defaultdict(dict))
    for view in read_manifest(folder):
        match = re.fullmatch(r"(trial\d{2})_(\d{3})_(capture[0-4])", view.name)
        if not match or (view.group, view.case, view.split) != (match[1], match[3], split):
            raise ValueError(f"Unexpected {split} frame {view.name}")
        groups[view.group][int(match[2])][view.case] = view
    if not groups:
        raise ValueError(f"No {split} frames")
    for group, visits in groups.items():
        for visit in visits.values():
            if set(visit) != set(CASES) or len({view.k for view in visit.values()}) != 1:
                raise ValueError(f"Incomplete or misregistered exposure pair in {group}")
            reference = np.asarray(visit["capture0"].camera)
            for view in visit.values():
                pose = np.asarray(view.camera)
                if (np.linalg.norm(reference[:3, 3] - pose[:3, 3]) > .035
                        or np.trace(reference[:3, :3].T @ pose[:3, :3]) < 1 + 2 * np.cos(.035)):
                    raise ValueError(f"Camera moved between paired exposures in {group}")
    return groups


def checkpoint(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    scene = torch.load(path, weights_only=True, map_location="cpu")["splats"]
    if set(scene) != SPLAT_KEYS or len({len(value) for value in scene.values()}) != 1:
        raise ValueError(f"Invalid Gaussian tensor layout in {path}")
    return scene


def reference_model(folder):
    baseline = folder / "report.json"
    manifest = read_json(baseline if baseline.is_file() else folder / "model_manifest.json")
    if (manifest["coordinate_frame"], manifest["length_unit"]) != ("Isaac Sim world", "m"):
        raise ValueError("The reference model uses a different world coordinate system")
    return checkpoint(folder / manifest["checkpoint"], manifest["checkpoint_sha256"])


def observations(visits):
    observed = []
    for index, visit in sorted(visits.items()):
        current = image(visit["capture1"])
        _, near, _ = signed_changes(image(visit["capture0"]), current)
        if near.sum() >= 80:
            observed.append((index, visit, current, near))
    positions = np.array([frame.camera[:3, 3] for _, _, frame, _ in observed])
    if len(positions) < 3 or np.max(np.linalg.norm(positions - positions[0], axis=1)) < .25:
        raise ValueError("Addition lacks independent RGB-D support")
    xyz, rgb = [], []
    for _, _, frame, near in observed:
        points, uv = world_points(frame.depth, frame, near)
        xyz.append(points[::3])
        rgb.append(frame.rgb[uv][::3])
    points, colors = downsample(np.concatenate(xyz), np.concatenate(rgb), .009)
    low, high = np.quantile(points, [.01, .99], axis=0)
    keep = np.all((points >= low - .03) & (points <= high + .03), axis=1)
    if keep.sum() < 50 or np.max(high - low) > 2.8:
        raise ValueError("Addition lacks a compact metric surface")
    return observed, points[keep], colors[keep], [low.tolist(), high.tolist()]


def control_decision(observed, bounds, case):
    votes = []
    for index, visit, previous, addition in observed:
        supported_object = addition & world_mask(previous.depth, previous, bounds, .06)
        current = image(visit[case])
        if not np.array_equal(previous.camera, current.camera):
            foreground = replace(previous, depth=np.where(supported_object, previous.depth, np.inf))
            supported_object = np.isfinite(aligned_depth(foreground, current))
        size = int(supported_object.sum())
        if size < 80:
            continue
        _, near, far = signed_changes(previous, current)
        front = int((near & supported_object).sum())
        behind = int((far & supported_object).sum())
        votes.append({"view": index, "object_pixels": size, "front_fraction": front / size,
                      "behind_fraction": behind / size})
    absent = sum(row["behind_fraction"] >= .55 and row["front_fraction"] < .12 for row in votes)
    covered = sum(row["front_fraction"] >= .12 for row in votes)
    if absent >= max(3, (len(votes) + 1) // 2):
        decision = "remove"
    elif covered >= 2:
        decision = "occluded"
    else:
        decision = "retain"
    return {"decision": decision, "support": votes, "removal_votes": absent, "occlusion_votes": covered}


def detail_objective(prediction, opacity, frame, window, region, *, depth_weight=.18):
    loss = objective(prediction, opacity, frame, window, region, depth_weight=depth_weight)
    y0, y1, x0, x1 = window
    target = torch.as_tensor(np.ascontiguousarray(frame.rgb[y0:y1, x0:x1]), device=DEVICE).float() / 255.
    residual = prediction[..., :3] - target
    if region is None:
        return loss + .07 * sum(torch.diff(residual, dim=axis).abs().mean() for axis in (0, 1))
    mask = torch.as_tensor(np.ascontiguousarray(region[y0:y1, x0:x1]), device=DEVICE)
    for axis in (0, 1):
        interior = mask[1:, :] & mask[:-1, :] if axis == 0 else mask[:, 1:] & mask[:, :-1]
        gradient = torch.diff(residual, dim=axis).abs().mean(-1)
        loss = loss + .07 * (gradient * interior).sum() / interior.sum().clamp_min(1)
    return loss


def validation_metric(visits, bounds):
    samples = []
    for visit in visits.values():
        frame = image(visit["capture1"])
        _, foreground, _ = signed_changes(image(visit["capture0"]), frame)
        mask = foreground & world_mask(frame.depth, frame, bounds, .08)
        if mask.sum() >= 80:
            samples.append((frame, mask))
    if len(samples) < 2:
        raise ValueError("At least two independent validation poses must see the change")

    def check(splats):
        return mean_metrics([metric(render(splats, frame)[0].cpu().numpy(), frame, mask) for frame, mask in samples])

    return check


def fit_case(visits, base, folder, group, steps, progress, validation_views=None, *, profile="standard"):
    track_id = f"{group}_object"
    observed, xyz, rgb, bounds = observations(visits)
    samples = []
    for _, _, frame, near in observed:
        mask = near & world_mask(frame.depth, frame, bounds, .06)
        if mask.sum() >= 80:
            samples.append((frame, edit_window(mask), mask))
    if len(samples) < 3:
        raise ValueError("Addition bounds lack enough training views")

    decisions = {case: control_decision(observed, bounds, case) for case in CONTROL_CASES}
    added = added_splats(xyz, rgb, base)
    initial = {key: torch.cat((value, added[key])) for key, value in base.items()}
    save_checkpoint(folder, "seeded.pt", initial, 0)

    def sample(rng):
        return samples[int(rng.integers(len(samples)))]

    settings = {}
    if validation_views is not None:
        settings = {"rates": {**RATES, "means": 1.5e-5, "shN": 0.}, "loss_function": detail_objective,
                    "validation": validation_metric(validation_views, bounds)}
    if profile == "color_only":
        settings.update(rates={key: rate if key == "sh0" else 0. for key, rate in RATES.items()},
                        preserve_initial_depth=True)
    if profile == "depth_constrained":
        settings.update(rates={**RATES, "means": 7.5e-6, "shN": 0.},
                        loss_function=partial(detail_objective, depth_weight=.54), preserve_initial_depth=True)
    refined, stats = optimize(initial, len(xyz), sample, steps, progress, folder / "training",
                              np.random.default_rng(19), **settings)
    base_count = len(base["means"])
    restored = {key: value[:base_count] for key, value in refined.items()}
    if not all(torch.equal(base[key], restored[key]) for key in base):
        raise RuntimeError("The reference Gaussian rows changed during local training")
    if profile == "color_only" and any(not torch.equal(initial[key], refined[key]) for key in initial if key != "sh0"):
        raise RuntimeError("Color-only training changed a frozen parameter")
    save_checkpoint(folder, "added.pt", refined, stats.get("selected_step", steps))
    files = {"seeded": "seeded.pt", "added": "added.pt"}
    if any(row["decision"] == "remove" for row in decisions.values()):
        save_checkpoint(folder, "removed.pt", {key: tensor.clone() for key, tensor in restored.items()}, steps)
        files["removed"] = "removed.pt"
    for decision in decisions.values():
        removed = decision["decision"] == "remove"
        decision["model"] = "removed" if removed else "added"
        decision["object_ids"] = [] if removed else [track_id]
    return {"addition": "add", "track_id": track_id, "grounded_geometry": geometry(xyz), "fit_bounds_m": bounds,
            "base_rows": base_count, "added_rows": len(xyz), "object_row_range": [base_count, base_count + len(xyz)],
            "addition_views": [index for index, _, _, _ in observed], "training_views": len(samples),
            "fit": stats, "fit_profile": profile, "controls": decisions, "base_rows_preserved": True,
            "artifacts": {key: {"file": file, "sha256": sha256(folder / file)} for key, file in files.items()}}


def status(output, state, phase, **fields):
    write_json(output / "STATUS.json", {"state": state, "phase": phase,
               "updated_at": datetime.now(timezone.utc).isoformat(), **fields})


def reference_views(groups):
    return [visit["capture0"] for visits in groups.values() for visit in visits.values()]


def refine_reference(args):
    status(args.output, "running", "preparing low-angle robot RGB-D and background replay")
    train = reference_views(pairs(args.input, "train"))
    validation = reference_views(pairs(args.validation, "validation"))
    replay = [view for view in read_manifest(args.replay) if view.case == "reference" and view.split == "train"]
    if len(validation) < 2 or not replay:
        raise ValueError("Background refinement requires new validation poses and original training observations")
    base = reference_model(args.baseline)
    rng = np.random.default_rng(42)
    xyz, rgb = context_seeds(train, base["means"].numpy(), 60000, rng)
    if len(xyz):
        extra = added_splats(xyz, rgb, base)
        initial = {key: torch.cat((value, extra[key])) for key, value in base.items()}
    else:
        initial = base

    def sample(random):
        candidates = train if random.random() < .65 else replay
        frame = image(candidates[int(random.integers(len(candidates)))])
        h, w = frame.depth.shape
        dh, dw = min(h, 696), min(w, 928)
        y, x = int(random.integers(h - dh + 1)), int(random.integers(w - dw + 1))
        return frame, (y, y + dh, x, x + dw), None

    @torch.inference_mode()
    def select(splats):
        rows = []
        for view in validation:
            frame = image(view)
            prediction = render(splats, frame)[0].cpu().numpy()
            rows.append(metric(prediction, frame, np.ones(frame.depth.shape, dtype=bool)))
        return mean_metrics(rows)

    def progress(state, phase, extra=None):
        status(args.output, state, phase, **(extra or {}))

    selected, stats = optimize(initial, len(initial["means"]), sample, args.steps, progress, args.output / "training",
                               rng, rates={name: rate * .35 for name, rate in RATES.items()},
                               loss_function=detail_objective, validation=select)
    base_score = select({name: value.to(DEVICE) for name, value in base.items()})
    stats["original_reference_validation"] = base_score
    if base_score["psnr"] >= max(row["psnr"] for row in stats["validation"]):
        selected = base
        stats["selected_step"] = 0
        stats["selected_reference"] = "original"
    else:
        stats["selected_reference"] = "refined" if stats["selected_step"] else "seeded"
    save_checkpoint(args.output, "scene.pt", selected, stats["selected_step"])
    write_json(args.output / "report.json", {"checkpoint": "scene.pt", "checkpoint_sha256": sha256(args.output / "scene.pt"),
               "coordinate_frame": "Isaac Sim world", "length_unit": "m", "training": stats,
               "robot_training_views": len(train), "replayed_training_views": len(replay),
               "validation_views": len(validation), "new_initialization_rows": len(xyz),
               "selected_gaussians": len(selected["means"])})
    status(args.output, "passed", "reference checkpoint selected using robot validation viewpoints",
           selected_step=stats["selected_step"])


def fit(args):
    groups = pairs(args.input, "train")
    validation_views = pairs(args.validation, "validation") if args.validation is not None else {}
    base = reference_model(args.baseline)
    selected = sorted(groups)[:args.limit] if args.limit else sorted(groups)
    for index, group in enumerate(selected):
        folder = args.output / group
        folder.mkdir()

        def progress(state, phase, extra=None):
            status(args.output, state, phase, group=group, completed_fits=index,
                   planned_fits=len(selected), **(extra or {}))

        progress("running", "confirming paired RGB-D surface changes")
        try:
            evidence = fit_case(groups[group], base, folder, group, args.steps, progress,
                                validation_views[group] if validation_views else None)
        except ValueError as error:
            evidence = {"addition": "unconfirmed", "detail": str(error)}
        write_json(folder / "decision.json", evidence)
    return len(selected)


@torch.inference_mode()
def score_case(known, views, base, fitted, folder, renders, quality=False):
    if fitted["addition"] != "add":
        return {"passed": False, "decision": fitted}
    models = {"reference": base}
    for key, artifact in fitted["artifacts"].items():
        models[key] = checkpoint(folder / artifact["file"], artifact["sha256"])
    tensors = {key: {name: value.to(DEVICE) for name, value in model.items()} for key, model in models.items()}
    gt_cases = known["cases"]
    bounds = known["bbox_world_m"]
    tracked = np.asarray(fitted["grounded_geometry"]["center_world_m"])
    located = bool(np.all(tracked >= np.asarray(bounds[0]) - .10) and np.all(tracked <= np.asarray(bounds[1]) + .10))
    outcomes = {name: fitted["controls"][after]["decision"] for name, (_, after) in gt_cases.items()
                if name != "addition"}
    removed_model = fitted["controls"][gt_cases["removal"][1]]["model"]
    addition, removal, collateral = defaultdict(list), defaultdict(list), []
    checks = []
    for index, visit in sorted(views.items()):
        before, after = (image(visit[key]) for key in gt_cases["addition"])
        withdrawn = image(visit[gt_cases["removal"][1]])
        _, appear, _ = signed_changes(before, after)
        old_depth, _, disappear = signed_changes(after, withdrawn)
        roi = world_mask(after.depth, after, bounds, .08)
        removal_roi = world_mask(old_depth, withdrawn, bounds, .08)
        mask_add, mask_remove = appear & roi, disappear & removal_roi
        if min(mask_add.sum(), mask_remove.sum()) < 80:
            checks.append({"view": index, "scored": False})
            continue
        prediction = {name: render(tensors[name], after)[0].cpu().numpy() for name in tensors}
        for name in ("reference", "seeded", "added"):
            addition[name].append(metric(prediction[name], after, mask_add))
        removal_prediction = prediction
        if not np.array_equal(after.camera, withdrawn.camera):
            removal_prediction = {name: render(tensors[name], withdrawn)[0].cpu().numpy()
                                  for name in {"added", removed_model}}
        for name, use in (("before_removal", "added"), ("after_decision", removed_model)):
            removal[name].append(metric(removal_prediction[use], withdrawn, mask_remove))
        outside = outside_region(roi)
        drift = float(np.abs(prediction["added"][outside, :3] - prediction["reference"][outside, :3]).mean())
        collateral.append(drift)
        checks.append({"view": index, "scored": True, "addition_pixels": int(mask_add.sum()),
                       "removal_pixels": int(mask_remove.sum()), "outside_rgb_mae": drift,
                       "addition_rgb_gain_from_initialization_db": addition["added"][-1]["psnr"] - addition["seeded"][-1]["psnr"]})
        if len(collateral) <= (3 if quality else 2):
            group = known["group"]
            preview(renders / f"{group}_{index:03}_addition.png", [
                ("Observed", after.rgb.astype(np.float32) / 255.), ("Reference", prediction["reference"]),
                ("Seeded", prediction["seeded"]), ("Refined", prediction["added"])])
            preview(renders / f"{group}_{index:03}_removal.png", [
                ("Observed", withdrawn.rgb.astype(np.float32) / 255.), ("Before removal", removal_prediction["added"]),
                ("After decision", removal_prediction[removed_model])])
    add_stats = {key: mean_metrics(values) for key, values in addition.items()}
    rem_stats = {key: mean_metrics(values) for key, values in removal.items()}
    gates = {"correct_location": located, "removal_confirmed": outcomes["removal"] == "remove",
             "occlusion_preserved": outcomes["occlusion"] in {"retain", "occluded"},
             "unchanged_preserved": outcomes["unchanged"] == "retain", "at_least_three_holdouts": len(collateral) >= 3,
             "addition_rgb_improved": bool(add_stats and add_stats["added"]["psnr"] > add_stats["reference"]["psnr"]),
             "removal_rgb_improved": bool(rem_stats and rem_stats["after_decision"]["psnr"] > rem_stats["before_removal"]["psnr"]),
             "outside_rgb_preserved": bool(collateral and np.mean(collateral) <= .02)}
    if quality:
        gates.update(all_holdouts_scored=len(collateral) == len(views),
                     addition_rgb_better_than_initialization=bool(
                         add_stats and add_stats["added"]["psnr"] > add_stats["seeded"]["psnr"]),
                     addition_depth_at_least_initialization=bool(
                         add_stats and add_stats["added"]["depth_mae_m"] <= add_stats["seeded"]["depth_mae_m"]))
    return {"passed": all(gates.values()), "gates": gates, "decision": fitted, "controls": outcomes,
            "addition_metrics": add_stats, "removal_metrics": rem_stats, "views": checks,
            "outside_rgb_mae": float(np.mean(collateral)) if collateral else None}


def score(args):
    groups = pairs(args.input, args.score_split)
    truth = read_json(args.oracle)
    base = reference_model(args.baseline)
    renders = args.output / "comparisons"
    renders.mkdir()
    selected = sorted(groups)[:args.limit] if args.limit else sorted(groups)
    evaluations = {}
    for known in truth["trials"]:
        group = known["group"]
        if group not in selected:
            continue
        status(args.output, "running", "scoring RGB-D viewpoints", group=group, split=args.score_split,
               completed_scores=len(evaluations), planned_scores=len(selected))
        folder = args.output / group
        report = score_case(known, groups[group], base, read_json(folder / "decision.json"), folder, renders, args.quality)
        evaluations[group] = {"object": known["kind"], **report}
    if set(evaluations) != set(selected):
        raise ValueError("USD evaluation record does not cover the held-out groups")
    passed = sum(row["passed"] for row in evaluations.values())
    reference = None
    if args.original_baseline is not None:
        source = reference_model(args.original_baseline)
        unchanged = reference_views({group: groups[group] for group in selected})
        reference = evaluate("background", unchanged, {"original": source, "refined": base}, renders)
    working_background = reference is None or reference["metrics"]["refined"]["psnr"] >= reference["metrics"]["original"]["psnr"]
    state = "passed" if passed == len(selected) and working_background else "review_required"
    write_json(args.output / "report.json", {"state": state, "scene": truth["scene"], "passed_cases": passed,
               "evaluated_cases": len(selected), "split": args.score_split, "trials": evaluations, "background": reference})
    status(args.output, state, "held-out update evaluation finished", passed_cases=passed, evaluated_cases=len(selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "refine-reference"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--original-baseline", type=Path)
    parser.add_argument("--score-split", choices=("test", "validation"), default="test")
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Steps and case limit must be positive")
    if (args.stage == "score") != (args.oracle is not None):
        parser.error("Only independent scoring accepts a USD oracle")
    if args.stage == "score" and args.validation is not None:
        parser.error("Scoring receives its observations through --input")
    if args.score_split == "validation" and (args.stage != "score" or args.quality or args.original_baseline is not None):
        parser.error("Validation scoring is only available for smoke tests")
    if args.stage == "refine-reference" and (args.validation is None or args.replay is None):
        parser.error("Background refinement requires validation and replay sources")
    args.output.mkdir(parents=True, exist_ok=args.stage == "score")
    try:
        if args.stage == "fit":
            count = fit(args)
            status(args.output, "running", "sensor fitting finished, awaiting held-out scoring", completed_fits=count)
        elif args.stage == "score":
            score(args)
        else:
            refine_reference(args)
    except Exception as error:
        status(args.output, "failed", f"update {args.stage} stopped", detail=str(error))
        raise
