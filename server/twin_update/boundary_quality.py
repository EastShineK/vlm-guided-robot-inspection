"""Fit observed silhouette coverage and evaluate full-scene depth at object boundaries."""

import argparse
from collections import namedtuple
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from torch.nn import functional as F

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import read_json, write_json
from server.twin_update.evidence import signed_changes, world_mask
from server.twin_update.quality_data import edit_window, image
from server.twin_update.survey_updates import (
    checkpoint, detail_objective, observations, pairs, reference_model, score_case, status,
)
from server.twin_update.train_quality import DEVICE, RATES, mean_metrics, metric, optimize, render, save_checkpoint
from server.twin_update.warehouse_quality_followup import background_metrics, background_views, train_background


Observation = namedtuple("Observation", "frame foreground inside_edge outside_edge")


def observed_silhouette(visit, bounds):
    before = image(visit["capture0"])
    after = image(visit["capture1"])
    aligned_before, appeared, _ = signed_changes(before, after)
    foreground = appeared & world_mask(after.depth, after, bounds, .08)
    core = binary_erosion(foreground, iterations=12)
    outside = binary_dilation(foreground, iterations=12) & ~binary_dilation(foreground, iterations=2)
    stable = np.isfinite(aligned_before) & np.isfinite(after.depth)
    unchanged = np.zeros_like(stable)
    unchanged[stable] = np.abs(aligned_before[stable] - after.depth[stable]) < .035
    return Observation(after, foreground, foreground & ~core, outside & unchanged)


def tensors_for(sample, window):
    y0, y1, x0, x1 = window
    cut = np.s_[y0:y1, x0:x1]
    return tuple(torch.as_tensor(np.ascontiguousarray(field[cut]), device=DEVICE)
                 for field in (sample.frame.depth, sample.inside_edge, sample.outside_edge))


@torch.inference_mode()
def measure(splats, samples):
    rows = []
    for index, sample in samples.items():
        frame, mask, inside, outside = sample
        pixels = render(splats, frame)[0].cpu().numpy()
        rows.append({"view": index, **metric(pixels, frame, mask),
                     "edge_mae_m": metric(pixels, frame, inside)["depth_mae_m"],
                     "interior_mae_m": metric(pixels, frame, mask & ~inside)["depth_mae_m"]})
    average = mean_metrics([{key: value for key, value in row.items() if key != "view"} for row in rows])
    return average, rows


def samples_from(views, bounds):
    samples = {index: observed_silhouette(visit, bounds) for index, visit in views.items()}
    return {index: sample for index, sample in samples.items()
            if sample.inside_edge.sum() >= 80 and (sample.foreground & ~sample.inside_edge).sum() >= 80}


def load_update(folder):
    decision = read_json(folder / "decision.json")
    scenes = {name: checkpoint(folder / artifact["file"], artifact["sha256"])
              for name, artifact in decision["artifacts"].items()}
    return decision, scenes


def save_update(folder, decision, scenes, selected_step):
    folder.mkdir()
    artifacts = {}
    for name, scene in scenes.items():
        path = folder / f"{name}.pt"
        save_checkpoint(folder, path.name, scene, selected_step if name == "added" else 0)
        artifacts[name] = {"file": path.name, "sha256": sha256(path)}
    decision = {**decision, "artifacts": artifacts}
    write_json(folder / "decision.json", decision)
    return decision


def onto_background(scenes, background, old_count):
    return {label: background if label == "removed" else {
        key: torch.cat((value, scene[key][old_count:])) for key, value in background.items()}
        for label, scene in scenes.items()}


def fit_boundary(history, folder, output, steps, supplement=None):
    decision, scenes = load_update(folder)
    train = dict(pairs(history / "input/train", "train")["trial00"])
    validation = dict(pairs(history / "input/validation", "validation")["trial00"])
    _, _, _, bounds = observations(train)
    if supplement:
        train.update({1000 + index: row for index, row in pairs(supplement / "input/train", "train")["trial00"].items()})
        validation.update({1000 + index: row for index, row in
                           pairs(supplement / "input/validation", "validation")["trial00"].items()})
    return fit_prepared_boundary(decision, scenes, output, steps,
                                 samples_from(train, bounds), samples_from(validation, bounds))


def fit_prepared_boundary(decision, scenes, output, steps, prepared, valid, *, publish_progress=None):
    old_count = decision["base_rows"]
    if len(scenes["seeded"]["means"]) != len(scenes["added"]["means"]):
        raise ValueError("Warm start and initialization disagree on the object Gaussian count")
    if len(prepared) < 3 or len(valid) < 2:
        raise ValueError("The silhouette experiment lacks independent RGB-D support")
    views = []
    for sample in prepared.values():
        window = edit_window(sample.foreground)
        depth, edge, exterior = tensors_for(sample, window)
        views.append((sample.frame, window, sample.foreground, depth, edge, exterior))
    targets = {id(frame): (depth, edge, exterior) for frame, _, _, depth, edge, exterior in views}

    def sample(random):
        return views[int(random.integers(len(views)))][:3]

    def loss(splats, frame, window, mask):
        depth, edge, exterior = targets[id(frame)]
        full, alpha = render(splats, frame, window)
        _, object_alpha = render({key: value[old_count:] for key, value in splats.items()}, frame, window)
        coverage = (1 - object_alpha[edge]).abs().mean()
        spill = (object_alpha * exterior).sum() / exterior.sum().clamp_min(1)
        edge_depth = F.smooth_l1_loss(full[..., 3][edge], depth[edge], beta=.025)
        return (detail_objective(full, alpha, frame, window, mask, depth_weight=.45)
                + .35 * coverage + .25 * spill + .65 * edge_depth)

    def validate(model):
        return measure(model, valid)[0]

    seed_gpu = {key: value.to(DEVICE) for key, value in scenes["seeded"].items()}
    baseline = validate(seed_gpu)
    del seed_gpu

    def rank(row):
        both = row["depth_mae_m"] <= baseline["depth_mae_m"] and row["edge_mae_m"] <= baseline["edge_mae_m"]
        return (True, row["psnr"]) if both else (False, -row["edge_mae_m"])

    def progress(state, phase, details=None):
        status(output, state, f"object boundary: {phase}", **(details or {}))
        if publish_progress is not None:
            publish_progress(state, phase, details)

    rates = {**RATES, "means": 5e-6, "scales": .00055, "opacities": .0045, "shN": 0.}
    fixed = {key: value[:old_count] for key, value in scenes["added"].items()}
    model, training = optimize(scenes["added"], decision["added_rows"], sample, steps, progress,
                               output / "boundary_training", np.random.default_rng(413), rates=rates,
                               render_loss=loss, validation=validate, rank_validation=rank)
    if any(not torch.equal(model[key][:old_count], value) for key, value in fixed.items()):
        raise RuntimeError("Silhouette learning modified the background")
    return ({**decision, "fit": training, "fit_profile": "silhouette", "seed_validation": baseline},
            {**scenes, "added": model})


def assess(label, folder, truth, decision, scenes, results, *, background=None, split="test"):
    if background is None:
        background = {key: value[:decision["base_rows"]] for key, value in scenes["seeded"].items()}
    draws = results / label
    draws.mkdir(parents=True)
    views = pairs(folder, split)["trial00"]
    known = truth["trials"][0]
    samples = samples_from(views, known["bbox_world_m"])
    if set(samples) != set(views):
        raise ValueError(f"Not every {label} pose has visible ground-truth silhouette support")
    compiled = {}
    for name in ("seeded", "added"):
        stats, rows = measure({key: value.to(DEVICE) for key, value in scenes[name].items()}, samples)
        compiled[name] = {"average": stats, "views": rows}
    item = results.parent / "trial00"
    gates = score_case(known, views, background, decision, item, draws, True)
    return {**gates, "boundary": compiled}


def floor_fit(history, recent, original, output, steps):
    config = read_json(recent / "followup_settings.json")
    config["background_regions"] = {"floor": config["background_regions"]["floor"]}
    config["background_steps"] = steps
    target = output / "floor"
    target.mkdir()
    scenes, selected, report = train_background(recent, history, original, config, target, color_only=True)
    render_dir = output / "comparisons/floor"
    render_dir.mkdir(parents=True)
    models = {name: {key: tensor.to(DEVICE) for key, tensor in scene.items()} for name, scene in scenes.items()}
    report["test"] = background_metrics(background_views(recent / "input/test", "test"), models,
                                        config["background_regions"], render_dir)
    return scenes[selected], report


def south_issue(recent, assessment):
    rows = read_json(recent / "input/test/sensor_manifest.json")["frames"]
    indices = {row["view"] for row in rows if row["source"].startswith("routes/south_aisle/")}
    measurements = assessment["boundary"]
    seeded = {row["view"]: row for row in measurements["seeded"]["views"]}
    return any(row["view"] in indices and (row["depth_mae_m"] > seeded[row["view"]]["depth_mae_m"]
                                           or row["edge_mae_m"] > seeded[row["view"]]["edge_mae_m"]
                                           or row["psnr"] < seeded[row["view"]]["psnr"])
               for row in measurements["added"]["views"])


def repair(args):
    output = args.output
    history, recent = args.history, args.recent
    status(output, "running", "preparing observed silhouette masks")
    decision, scenes = fit_boundary(history, recent / "result/trial00", output, args.steps)
    decision = save_update(output / "trial00", decision, scenes, decision["fit"]["selected_step"])
    status(output, "running", "scoring rendered depth at the object edge and interior")
    truth = read_json(recent / "oracle/warehouse_navigation.json")
    audit = assess("boundary_regression", recent / "input/test", truth, decision, scenes, output / "comparisons")
    next_capture = south_issue(recent, audit)
    write_json(output / "boundary_report.json", {"assessment": audit, "south_reobservation_required": next_capture})
    status(output, "running", "preparing floor appearance-only fitting", south_reobservation_required=next_capture)
    _, floor = floor_fit(history, recent, args.original, output, args.floor_steps)
    write_json(output / "report.json", {"state": "review_required", "assessment": audit, "floor": floor,
                                      "south_reobservation_required": next_capture})
    status(output, "review_required", "regression evaluation finished; new viewpoints are required",
           south_reobservation_required=next_capture)


def confirm(args):
    output = args.output
    previous = args.previous
    report = read_json(previous / "report.json")
    truth = read_json(args.confirmation / "oracle/warehouse_navigation.json")
    if truth != read_json(args.recent / "oracle/warehouse_navigation.json"):
        raise ValueError("The independent survey changes the warehouse test conditions")
    if report["south_reobservation_required"]:
        status(output, "running", "refitting the silhouette with the targeted south observations")
        decision, scenes = fit_boundary(args.history, previous / "trial00", output, args.steps, args.confirmation)
    else:
        decision, scenes = load_update(previous / "trial00")
    floor = report["floor"]
    original = reference_model(args.original)
    reference = (checkpoint(previous / "floor/background_patch.pt", floor["patch_sha256"])
                 if floor["selected"] == "patch" else original)
    scenes = onto_background(scenes, reference, decision["base_rows"])
    decision = {**decision, "base_rows": len(reference["means"]),
                "object_row_range": [len(reference["means"]), len(reference["means"]) + decision["added_rows"]]}
    decision = save_update(output / "trial00", decision, scenes, decision["fit"]["selected_step"])
    status(output, "running", "evaluating depth, color and controls on new viewpoints")
    evaluated = assess("confirmation", args.confirmation / "input/test", truth,
                       decision, scenes, output / "comparisons", background=reference)
    edge = evaluated["boundary"]
    manifests = read_json(args.confirmation / "input/test/sensor_manifest.json")["frames"]
    south_indices = {row["view"] for row in manifests if row["source"].startswith("routes/south_")}
    seeded_by_view = {row["view"]: row for row in edge["seeded"]["views"]}
    south = [row for row in edge["added"]["views"] if row["view"] in south_indices]
    gates = {
        "full_twin_passed": evaluated["passed"],
        "edge_depth_preserved": edge["added"]["average"]["edge_mae_m"] <= edge["seeded"]["average"]["edge_mae_m"],
        "south_edge_depth_preserved": bool(south) and all(
            row["edge_mae_m"] <= seeded_by_view[row["view"]]["edge_mae_m"] for row in south),
    }
    background = {"original": original, "selected": reference}
    floor_metrics = background_metrics(background_views(args.confirmation / "input/test", "test"),
                                       {label: {key: value.to(DEVICE) for key, value in model.items()}
                                        for label, model in background.items()}, floor["regions"], output / "comparisons")
    gates["floor_rgb_improved"] = floor_metrics["selected"]["floor"]["psnr"] > floor_metrics["original"]["floor"]["psnr"]
    gates["floor_depth_preserved"] = (floor_metrics["selected"]["floor"]["depth_mae_m"]
                                      <= floor_metrics["original"]["floor"]["depth_mae_m"] + 1e-7)
    state = "passed" if all(gates.values()) else "review_required"
    write_json(output / "report.json", {"state": state, "gates": gates, "fresh_evaluation": evaluated,
                                      "floor": floor_metrics, "prior_regression": report["assessment"]})
    status(output, state, "new combined scene evaluated", gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("repair", "confirm"))
    for name in ("history", "recent", "original", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--floor-steps", type=int, default=6000)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    try:
        {"repair": repair, "confirm": confirm}[args.stage](args)
    except Exception as error:
        status(args.output, "failed", "silhouette experiment stopped", detail=str(error))
        raise
