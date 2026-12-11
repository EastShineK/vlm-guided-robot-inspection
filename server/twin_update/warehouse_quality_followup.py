"""Patch warehouse background regions and score the selected object update on new views."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import read_json, write_json
from server.twin_update.evidence import world_mask
from server.twin_update.quality_data import context_seeds, edit_window, image, read_manifest
from server.twin_update.survey_updates import (
    checkpoint, detail_objective, pairs, reference_model, score_case, status,
)
from server.twin_update.train_quality import DEVICE, RATES, mean_metrics, metric, optimize, preview, render, save_checkpoint
from server.twin_update.update_scene import added_splats


def background_views(folder, split):
    rows = read_manifest(folder)
    if not rows or any(row.split != split for row in rows):
        raise ValueError(f"Expected {split} RGB-D in {folder}")
    return [row for row in rows if row.case == "capture0"]


def spatial_masks(frame, regions):
    masks = {name: world_mask(frame.depth, frame, bounds, 0.) for name, bounds in regions.items()}
    return {name: mask for name, mask in masks.items() if mask.sum() >= 300}


def inside_regions(points, regions):
    xyz = np.asarray(points)
    masks = [((xyz >= np.asarray(low)) & (xyz <= np.asarray(high))).all(axis=1)
             for low, high in regions.values()]
    return np.logical_or.reduce(masks)


@torch.inference_mode()
def background_metrics(views, models, regions, output=None):
    results = {name: {region: [] for region in (*regions, "full_image")} for name in models}
    for view in views:
        frame = image(view)
        masks = spatial_masks(frame, regions)
        masks["full_image"] = np.ones(frame.depth.shape, dtype=bool)
        variants = {}
        for name, scene in models.items():
            rendered = render(scene, frame)[0].cpu().numpy()
            variants[name] = rendered
            for part, mask in masks.items():
                results[name][part].append(metric(rendered, frame, mask))
        if output:
            preview(output / f"background_{view.name}.png",
                    [("Robot RGB-D", frame.rgb.astype(np.float32) / 255.), *variants.items()])
    stats = {}
    for name, scores in results.items():
        if any(len(scores[region]) < 2 for region in regions):
            raise ValueError("At least two views must observe each background region")
        stats[name] = {region: {**mean_metrics(items), "views": len(items)} for region, items in scores.items()}
    return stats


def train_background(run, source, original, settings, output, *, color_only=False, publish_progress=None):
    regions = settings["background_regions"]
    train = background_views(run / "input/train", "train")
    previous_train = background_views(source / "input/train", "train") if source is not None else []
    validation = background_views(run / "input/validation", "validation")
    base = reference_model(original)
    editable = torch.as_tensor(inside_regions(base["means"], regions))
    if not editable.any():
        raise ValueError("The focus regions contain no editable reference Gaussians")
    rng = np.random.default_rng(20261208)
    xyz, rgb = (np.empty((0, 3)), np.empty((0, 3))) if color_only else context_seeds(
        train, base["means"].numpy(), 50000, rng)
    keep = inside_regions(xyz, regions)
    added = added_splats(xyz[keep], rgb[keep], base) if keep.any() else {}
    fixed = {name: tensor[~editable] for name, tensor in base.items()}
    model = {name: torch.cat((fixed[name], value[editable], added[name])) if added
             else torch.cat((fixed[name], value[editable])) for name, value in base.items()}

    def samples(views):
        usable = []
        for view in views:
            frame = image(view)
            masks = spatial_masks(frame, regions)
            if masks:
                region = np.logical_or.reduce(list(masks.values()))
                usable.append((frame, edit_window(region), region))
        return usable

    local, replay = samples(train), samples(previous_train)
    if len(local) < settings["minimum_views"]["train"] or (source is not None and not replay):
        raise ValueError("Insufficient new or prior RGB-D observes the background focus regions")

    def sample(random):
        candidates = local if not replay or random.random() < .75 else replay
        return candidates[int(random.integers(len(candidates)))]

    @torch.inference_mode()
    def validate(splats):
        row = background_metrics(validation, {"candidate": splats}, regions)["candidate"]
        return mean_metrics([row[name] for name in regions])

    def progress(state, phase, details=None):
        status(output, state, f"background patch: {phase}", **(details or {}))
        if publish_progress is not None:
            publish_progress(state, phase, details)

    rates = {name: rate * .35 for name, rate in RATES.items()}
    rates["shN"] = 0.
    if color_only:
        rates = {name: rate if name == "sh0" else 0. for name, rate in rates.items()}
    fitted, training = optimize(model, int(editable.sum()) + int(keep.sum()), sample, settings["background_steps"],
                                progress, output / "background_training", rng, rates=rates,
                                loss_function=partial(detail_objective, depth_weight=.36), validation=validate,
                                preserve_initial_depth=True)
    if any(not torch.equal(fitted[name][:len(rows)], rows) for name, rows in fixed.items()):
        raise RuntimeError("Background training changed rows outside the edited regions")
    if color_only:
        indices = torch.cat((torch.where(~editable)[0], torch.where(editable)[0]))
        order = torch.argsort(indices)
        fitted = {name: value[order] for name, value in fitted.items()}
        if any(not torch.equal(fitted[name], value) for name, value in base.items() if name != "sh0"):
            raise RuntimeError("Floor color fitting modified geometry or opacity")
    candidates = {"original": base, "patch": fitted}
    gpu_models = {key: {name: value.to(DEVICE) for name, value in scene.items()} for key, scene in candidates.items()}
    results = background_metrics(validation, gpu_models, regions)
    use_patch = all(results["patch"][name]["psnr"] >= results["original"][name]["psnr"] for name in regions)
    selected = "patch" if use_patch else "original"
    save_checkpoint(output, "background_patch.pt", fitted, training["selected_step"])
    report = {"selected": selected, "edited_rows": int(editable.sum()), "new_rows": int(keep.sum()),
              "training_views": len(local), "replayed_training_views": len(replay),
              "training": training, "regions": regions, "validation": results,
              "patch_sha256": sha256(output / "background_patch.pt")}
    return candidates, selected, report


def compose_update(run, output, base, group, study):
    label = study["trials"][group]["selected_profile"]
    folder = run / "object_study" / label / group
    decision = read_json(folder / "decision.json")
    target = output / group
    target.mkdir()
    artifacts = {}
    for key, artifact in decision["artifacts"].items():
        original = checkpoint(folder / artifact["file"], artifact["sha256"])
        combined = base if key == "removed" else {
            name: torch.cat((value, original[name][decision["base_rows"]:])) for name, value in base.items()
        }
        path = target / artifact["file"]
        step = decision["fit"]["selected_step"] if key == "added" else 0
        save_checkpoint(target, path.name, combined, step)
        artifacts[key] = {"file": path.name, "sha256": sha256(path)}
    updated = {**decision, "base_rows": len(base["means"]), "artifacts": artifacts,
               "object_row_range": [len(base["means"]), len(base["means"]) + decision["added_rows"]]}
    write_json(target / "decision.json", updated)
    return updated


def score(run, source, original, output):
    settings = read_json(run / "followup_settings.json")
    study = read_json(run / "object_study/report.json")
    status(output, "running", "training the localized warehouse background patch")
    candidates, selected, background = train_background(run, source, original, settings, output)
    base = candidates[selected]
    old_truth = read_json(source / "truth/oracle.json")
    truth = read_json(run / "oracle/warehouse_navigation.json")
    if old_truth != truth:
        raise ValueError("The new survey changed the warehouse or the object conditions")
    fresh = pairs(run / "input/test", "test")
    regression = pairs(source / "input/test", "test")
    if set(fresh) != set(study["trials"]) or set(fresh) != set(regression):
        raise ValueError("The object sets differ across evaluation datasets")

    render_dir = output / "comparisons"
    render_dir.mkdir()
    regression_dir = render_dir / "regression"
    regression_dir.mkdir()
    status(output, "running", "scoring fresh and regression RGB-D viewpoints")
    assessments, regressions = {}, {}
    for known in truth["trials"]:
        group = known["group"]
        decision = compose_update(run, output, base, group, study)
        assessments[group] = score_case(known, fresh[group], base, decision, output / group, render_dir, True)
        regressions[group] = score_case(known, regression[group], base, decision, output / group, regression_dir, True)
    if set(assessments) != set(fresh):
        raise ValueError("The evaluation oracle does not cover every object")
    device_models = {label: {key: value.to(DEVICE) for key, value in scene.items()} for label, scene in candidates.items()}
    background["test"] = background_metrics(background_views(run / "input/test", "test"), device_models,
                                           settings["background_regions"], render_dir)
    raw, patched = background["test"]["original"], background["test"]["patch"]
    gates = {name: patched[name]["psnr"] > raw[name]["psnr"] for name in settings["background_regions"]}
    gates["full_image_preserved"] = patched["full_image"]["psnr"] >= raw["full_image"]["psnr"]
    gates["patch_selected_using_validation"] = selected == "patch"
    state = "passed" if all(gates.values()) and all(trial["passed"] for trial in assessments.values()) else "review_required"
    write_json(output / "report.json", {"state": state, "scene": truth["scene"], "object_study": study,
                                      "fresh_evaluation": assessments, "regression_evaluation": regressions,
                                      "background": background, "background_gates": gates})
    status(output, state, "new-view qualification and regression evaluation finished", background_gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "source-run", "original", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    try:
        score(args.run, args.source_run, args.original, args.output)
    except Exception as error:
        status(args.output, "failed", "warehouse quality follow-up stopped", detail=str(error))
        raise
