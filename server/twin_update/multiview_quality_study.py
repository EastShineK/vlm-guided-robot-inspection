"""Compare registered camera coverage from one initialization and evaluate a floor color update."""

import argparse
from pathlib import Path
import platform

import gsplat
import numpy as np
import torch

from server.feature_extraction.rgbd import read_json, write_json
from server.twin_update.boundary_quality import (
    assess, fit_prepared_boundary, load_update, onto_background, samples_from, save_update,
)
from server.twin_update.quality_data import image
from server.twin_update.survey_updates import control_decision, observations, pairs, reference_model, status
from server.twin_update.train_quality import DEVICE, preview, render
from server.twin_update.warehouse_quality_followup import background_metrics, background_views, train_background


def diverse_order(views, center):
    indices = sorted(views)
    vectors = np.array([np.asarray(views[index]["capture0"].camera)[:3, 3] for index in indices]) - center
    distances = np.linalg.norm(vectors, axis=1)
    if np.any(distances <= .2):
        raise ValueError("Survey contains a camera inside the object")
    features = np.column_stack((vectors / distances[:, None], .75 * np.log(distances)))
    nearest = np.linalg.norm(features - features.mean(0), axis=1)
    ordered = []
    for _ in indices:
        current = int(np.argmax(nearest))
        ordered.append(indices[current])
        nearest = np.minimum(nearest, np.linalg.norm(features - features[current], axis=1))
        nearest[current] = -np.inf
    return ordered


def study_decision(decision, visits):
    observed, _, _, _ = observations(visits)
    controls = {}
    for case in ("capture2", "capture3", "capture4"):
        outcome = control_decision(observed, decision["fit_bounds_m"], case)
        remove = outcome["decision"] == "remove"
        controls[case] = {**outcome, "model": "removed" if remove else "added",
                          "object_ids": [] if remove else [decision["track_id"]]}
    return {**decision, "controls": controls, "training_views": len(visits), "addition_views": sorted(visits)}


def validation_rank(record):
    start = record["seed_validation"]
    chosen = next(row for row in record["fit"]["validation"] if row["step"] == record["fit"]["selected_step"])
    sound = chosen["depth_mae_m"] <= start["depth_mae_m"] and chosen["edge_mae_m"] <= start["edge_mae_m"]
    return sound, chosen["psnr"] if sound else -chosen["edge_mae_m"]


@torch.inference_mode()
def compare_all(folder, models, output, split):
    output.mkdir()
    gpu = {label: {key: value.to(DEVICE) for key, value in model.items()} for label, model in models.items()}
    for index, visit in sorted(pairs(folder, split)["trial00"].items()):
        frame = image(visit["capture1"])
        outputs = [(label, render(model, frame)[0].cpu().numpy()) for label, model in gpu.items()]
        preview(output / f"trial00_{index:03}_view_counts.png",
                [("Observed RGB", frame.rgb.astype(np.float32) / 255.), *outputs])


def run(args):
    output, source = args.output, args.input
    config = read_json(args.settings)
    steps = 2 if args.smoke else config["object_steps"]
    floor_settings = {**config, "background_steps": 2 if args.smoke else config["background_steps"]}
    subsets = config["subset_sizes"][:1] if args.smoke else config["subset_sizes"]
    groups = {split: pairs(source / "input" / split, split)["trial00"] for split in ("train", "validation", "test")}
    if any(len(group) != config["minimum_views"][split] for split, group in groups.items()):
        raise ValueError("The verified 40/6/8 study partitions do not match the data")
    status(output, "running", "checking actual RGB-D support in the three recorded partitions")
    previous, old_models = load_update(args.initial)
    base = reference_model(args.original)
    seed = onto_background({"seeded": old_models["seeded"]}, base, previous["base_rows"])["seeded"]
    decision = {**previous, "base_rows": len(base["means"]),
                "object_row_range": [len(base["means"]), len(seed["means"])]}
    initial = {"seeded": seed, "added": seed, "removed": base}
    bounds = decision["fit_bounds_m"]
    train, validation = groups["train"], groups["validation"]
    samples = samples_from(train, bounds)
    validation_samples = samples_from(validation, bounds)
    if set(samples) != set(train) or set(validation_samples) != set(validation):
        raise ValueError(f"Insufficient silhouette support. Training: {sorted(set(train)-set(samples))}; "
                         f"validation: {sorted(set(validation)-set(validation_samples))}")
    order = diverse_order(train, np.asarray(decision["grounded_geometry"]["center_world_m"]))
    write_json(output / "view_subsets.json", {str(size): order[:size] for size in config["subset_sizes"]})
    truth = read_json(source / "oracle/warehouse_navigation.json")
    evaluation_split = "validation" if args.smoke else "test"
    folder = source / "input" / evaluation_split
    comparisons = output / "comparisons"
    comparisons.mkdir()
    fitted_models, results = {}, {}
    for size in subsets:
        label = f"views_{size:02}"
        result_dir = output / label
        result_dir.mkdir()
        selected = order[:size]
        status(output, "running", f"training the {size}-view model", training_views=size, steps=steps)
        variant = study_decision(decision, {index: train[index] for index in selected})

        def progress(state, phase, detail=None):
            status(output, state, f"{size}-view drum: {phase}", training_views=size, **(detail or {}))

        variant, scenes = fit_prepared_boundary(variant, initial, result_dir, steps,
                                                {index: samples[index] for index in selected}, validation_samples,
                                                publish_progress=progress)
        variant = save_update(result_dir / "trial00", variant, scenes, variant["fit"]["selected_step"])
        fitted_models[label] = (variant, scenes)

    winner = max(fitted_models, key=lambda label: validation_rank(fitted_models[label][0]))
    floor = output / "floor"
    floor.mkdir()
    status(output, "running", "fitting floor color using the 40 unchanged training views")

    def floor_progress(state, phase, detail=None):
        status(output, state, f"40-view floor: {phase}", training_views=40, **(detail or {}))

    backgrounds, chosen_floor, floor_report = train_background(
        source, None, args.original, floor_settings, floor, color_only=True, publish_progress=floor_progress)

    status(output, "running", "scoring the fitted models on the registered RGB-D", split=evaluation_split)
    for label, (variant, scenes) in fitted_models.items():
        renders = output / label / "comparisons"
        results[label] = assess(label, folder, truth, variant, scenes, renders, background=base, split=evaluation_split)
    compare_all(folder, {"Reference before addition": base, "Seeded": seed,
                         **{label: scenes["added"] for label, (_, scenes) in fitted_models.items()}},
                comparisons / "object", evaluation_split)
    floor_images = comparisons / "floor"
    floor_images.mkdir()
    floor_test = background_metrics(background_views(folder, evaluation_split),
                                    {name: {key: value.to(DEVICE) for key, value in scene.items()}
                                     for name, scene in backgrounds.items()}, floor_settings["background_regions"], floor_images)
    variant, scenes = fitted_models[winner]
    chosen = backgrounds[chosen_floor]
    combined_scenes = onto_background(scenes, chosen, variant["base_rows"])
    combined = save_update(output / "trial00", variant, combined_scenes, variant["fit"]["selected_step"])
    final = assess("combined", folder, truth, combined, combined_scenes, comparisons, background=chosen, split=evaluation_split)
    count = len(groups[evaluation_split])
    initial_floor, patch_floor = floor_test["original"]["floor"], floor_test["patch"]["floor"]
    edge = final["boundary"]
    gates = {
        "combined_object_passed": final["passed"],
        "combined_edge_depth_preserved": edge["added"]["average"]["edge_mae_m"] <= edge["seeded"]["average"]["edge_mae_m"],
        "floor_all_holdouts_evaluated": initial_floor["views"] == patch_floor["views"] == count,
        "floor_rgb_improved": chosen_floor == "patch" and patch_floor["psnr"] > initial_floor["psnr"],
        "floor_depth_preserved": patch_floor["depth_mae_m"] <= initial_floor["depth_mae_m"] + 1e-7,
    }
    state = "passed" if all(gates.values()) else "review_required"
    write_json(output / "report.json", {"state": state, "gates": gates, "partition_views": config["minimum_views"],
               "evaluation_split": evaluation_split,
               "runtime": {"python": platform.python_version(), "torch": torch.__version__, "gsplat": gsplat.__version__},
               "view_order": order, "object_steps": steps, "variants": results, "selected_variant": winner,
               "floor": {**floor_report, "test": floor_test}, "combined": final})
    status(output, state, "view-count and floor comparisons finished", selected_variant=winner, gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "initial", "original", "settings", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    try:
        run(args)
    except Exception as error:
        status(args.output, "failed", "multiview quality study stopped", detail=str(error))
        raise
