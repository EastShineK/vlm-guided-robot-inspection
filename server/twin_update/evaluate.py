"""Score saved changes against the private USD oracle, independently of inference."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import read_json, write_json
from server.twin_update.evidence import prepare, visit, world_mask


def match(operation, truth):
    if operation["kind"] != truth["operation"] or operation["label"] != truth.get("label"):
        return False
    point = np.asarray(operation["center_world_m"])
    low, high = np.asarray(truth["bbox_world_m"])
    return bool(np.all((point >= low - .18) & (point <= high + .18)))


def validate_snapshot(scene, decision, original_memory):
    current = scene / "snapshot"
    original = {row["cluster_id"] for row in read_json(original_memory / "semantic_clusters.json")}
    adds = {op["id"] for op in decision["operations"] if op["kind"] == "add"}
    removed = {op["id"] for op in decision["operations"] if op["kind"] == "remove"}
    if not adds and not removed:
        return not current.exists() and decision["checkpoint_sha256"] == decision["source_checkpoint_sha256"]
    base = read_json(current / "model_manifest.json")
    memory = current / "semantic_memory"
    semantic = read_json(memory / "manifest.json")
    ids = np.load(memory / "gaussian_cluster_ids.npy", allow_pickle=False)
    names = semantic["cluster_id_by_index"]
    return (sha256(current / base["checkpoint"]) == decision["checkpoint_sha256"] == base["checkpoint_sha256"]
            == semantic["base_checkpoint_sha256"] and sha256(current / "model_manifest.json") == semantic["base_manifest_sha256"]
            and len(ids) == base["gaussian_count"] == semantic["gaussian_count"]
            and bool(np.all((ids >= -1) & (ids < len(names))))
            and set(names) == ((original - removed) | adds)
            and all(np.any(ids == names.index(key)) for key in adds)
            and all(sha256(memory / name) == digest for name, digest in semantic["artifact_sha256"].items()))


def image_mae(a, b, mask):
    return float(np.mean(np.abs(a[mask].astype(np.float32) - b[mask].astype(np.float32))) / 255.) if mask.any() else None


def score_view(frame, old, near, far, oracle, render):
    with Image.open(render / "before.png") as img:
        before = np.asarray(img.convert("RGB"))
    with Image.open(render / "after.png") as img:
        after = np.asarray(img.convert("RGB"))
    if oracle["operation"] == "add":
        roi = world_mask(frame.depth, frame, oracle["bbox_world_m"], .06)
        change = roi & near
    elif oracle["operation"] == "remove":
        roi = world_mask(old, frame, oracle["bbox_world_m"], .06)
        change = roi & far
    else:
        roi = change = np.zeros(frame.depth.shape, dtype=bool)
    with np.load(render / "before.npz", allow_pickle=False) as orig, np.load(render / "after.npz", allow_pickle=False) as latest:
        usable = change & (orig["alpha"] > .2) & (latest["alpha"] > .2) & np.isfinite(frame.depth)
        background = ~binary_dilation(roi | change, iterations=12)
        return {
            "changed_pixels": int(change.sum()), "compared_depth_pixels": int(usable.sum()),
            "rgb_mae_before": image_mae(before, frame.rgb, change), "rgb_mae_after": image_mae(after, frame.rgb, change),
            "outside_edit_rgb_mae": image_mae(before, after, background),
            "depth_mae_before_m": float(np.abs(orig["depth"][usable] - frame.depth[usable]).mean()) if usable.any() else None,
            "depth_mae_after_m": float(np.abs(latest["depth"][usable] - frame.depth[usable]).mean()) if usable.any() else None,
            "object_alpha_before": float(orig["object_alpha"][change].sum()),
            "object_alpha_after": float(latest["object_alpha"][change].sum()),
        }


def quality_gate(views, operation):
    if operation == "none":
        return all(view["outside_edit_rgb_mae"] == 0 for view in views)
    holdout = [view for view in views if view["holdout"]]
    if not holdout:
        raise ValueError("The survey needs at least one held-out viewpoint")
    meaningful = False
    for view in holdout:
        if view["compared_depth_pixels"] < 20:
            continue
        count = view["changed_pixels"]
        appearance = view["rgb_mae_after"] < .90 * view["rgb_mae_before"]
        depth = view["depth_mae_after_m"] < .85 * view["depth_mae_before_m"]
        alpha = (view["object_alpha_after"] > .14 * count if operation == "add"
                 else view["object_alpha_before"] > .025 * count and view["object_alpha_after"] <= 1e-6)
        meaningful |= (appearance or depth) and alpha
    return bool(meaningful and max(view["outside_edit_rgb_mae"] for view in views) <= .012)


def comparison(output, edits, chosen):
    width, height, banner = 640, 480, 34
    canvas = Image.new("RGB", (width * 3, (height + banner) * len(chosen)), "#111419")
    draw = ImageDraw.Draw(canvas)
    for row, (case, view, title) in enumerate(chosen):
        y = row * (height + banner)
        for col, (name, caption) in enumerate((("before", "Frozen 3DGS"), ("after", "Updated 3DGS"), ("live", "Robot RGB"))):
            with Image.open(edits / case / f"view_{view:02}" / f"{name}.png") as picture:
                canvas.paste(picture, (col * width, y + banner))
            draw.text((col * width + 12, y + 10), title + " - " + caption, fill="white")
    canvas.save(output)


def evaluate(input_dir, truth_path, source_memory, evidence, edits, output):
    pairs, viewpoints = prepare(input_dir)
    truth = read_json(truth_path)
    if set(truth) != set(pairs) - {"reference"}:
        raise ValueError("The private evaluator did not receive exactly the captured exposures")
    output.mkdir(parents=True)
    details, chosen = [], []
    tp = fp = fn = 0
    for case, oracle in sorted(truth.items()):
        expected = oracle["operation"]
        predicted = read_json(edits / case / "update.json")
        proof = read_json(evidence / case / "evidence.json")
        operations = predicted["operations"]
        positives = sum(match(op, oracle) for op in operations)
        annotated = int(expected != "none")
        tp += min(positives, annotated)
        fp += len(operations) - min(positives, annotated)
        fn += annotated - min(positives, annotated)
        view_scores = []
        for view in viewpoints:
            frame, old, near, far = visit(pairs, case, view)
            scores = score_view(frame, old, near, far, oracle, edits / case / f"view_{view:02}")
            view_scores.append({**scores, "view": view, "holdout": pairs[case][view][0][0]})
        bypass = [row for view in proof["observations"] for row in view["old_map"]
                  if row["foreground_pixels"] >= 8 and row["far_pixels"] < row["foreground_pixels"]]
        valid_occlusion = not oracle.get("transient_occlusion") or bool(bypass)
        correct = positives == annotated == len(operations)
        consistent = validate_snapshot(edits / case, predicted, source_memory)
        quality = quality_gate(view_scores, expected)
        spatial_error = None
        if correct and annotated:
            low, high = np.asarray(oracle["bbox_world_m"])
            spatial_error = float(np.linalg.norm(np.asarray(operations[0]["center_world_m"]) - (low + high) / 2))
        details.append({"case": case, "expected": expected, "operations": operations, "classification_passed": correct,
                        "scene_map_consistent": consistent, "heldout_render_passed": quality,
                        "temporary_occlusion_observed": valid_occlusion if oracle.get("transient_occlusion") else None,
                        "center_error_m": spatial_error, "scene": predicted, "views": view_scores,
                        "tentative_decisions": proof["tentative"], "passed": correct and consistent and quality and valid_occlusion})
        view = 0 if oracle.get("transient_occlusion") else next(i for i in viewpoints if pairs[case][i][0][0])
        title = "Temporary occlusion" if oracle.get("transient_occlusion") else {"add": "Addition", "remove": "Removal", "none": "Unchanged"}[expected]
        chosen.append((case, view, title))
    if all((edits / case / f"view_{view:02}" / "before.png").exists() for case, view, _ in chosen):
        comparison(output / "comparison.png", edits, chosen)
    for name in ("episode_result.json", "navigation.json"):
        if (input_dir / name).exists():
            copyfile(input_dir / name, output / name)
    write_json(output / "report.json", {
        "state": "passed" if all(case["passed"] for case in details) else "review_required", "cases": details,
        "change_precision": tp / (tp + fp) if tp + fp else None, "change_recall": tp / (tp + fn) if tp + fn else None,
        "false_positives": fp, "false_negatives": fn, "confirmed_changes": tp,
        "survey": read_json(input_dir / "episode_result.json"),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "truth", "memory", "evidence", "edits", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    evaluate(args.input_dir, args.truth, args.memory, args.evidence, args.edits, args.output)
