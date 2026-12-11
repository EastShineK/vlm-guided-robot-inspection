"""Train a metric reference 3DGS for a multi-scene RGB-D survey."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import write_json
from server.twin_update.quality_data import context_seeds, image, read_manifest
from server.twin_update.train_quality import evaluate, optimize, save_checkpoint
from server.twin_update.update_scene import added_splats


def run(capture, output, steps, points):
    output.mkdir(parents=True)
    rng = np.random.default_rng(19)
    torch.manual_seed(19)

    def status(state, phase, extra=None):
        write_json(output / "STATUS.json", {"state": state, "phase": phase,
                   "updated_at": datetime.now(timezone.utc).isoformat(), **(extra or {})})

    try:
        status("running", "reading pre-change RGB-D and seeding the reference scene")
        # The capture protocol records the pre-intervention visit as capture0.
        # The manifest only supplies sensor observations and camera calibration.
        baseline = [view for view in read_manifest(capture) if view.case in {"reference", "capture0"}]
        training = [view for view in baseline if view.split == "train"]
        testing = [view for view in baseline if view.split == "test"]
        if not training or not testing:
            raise ValueError("Expected independent training and test RGB-D views")
        xyz, colors = context_seeds(training, np.empty((0, 3)), points, rng)
        if len(xyz) < 100:
            raise ValueError("Insufficient metric depth to seed the reference scene")
        template = {"means": torch.empty((0, 3)), "opacities": torch.empty(0),
                    "quats": torch.empty((0, 4)), "scales": torch.empty((0, 3)),
                    "sh0": torch.empty((0, 1, 3)), "shN": torch.empty((0, 15, 3))}
        initial = added_splats(xyz, colors, template)

        def sample(random):
            frame = image(training[int(random.integers(len(training)))])
            height, width = frame.depth.shape
            crop_height, crop_width = min(height, 696), min(width, 928)
            y = int(random.integers(height - crop_height + 1))
            x = int(random.integers(width - crop_width + 1))
            return frame, (y, y + crop_height, x, x + crop_width), None

        status("running", "initializing CUDA optimizer for reference training", {"planned_steps": steps})
        trained, stats = optimize(initial, len(xyz), sample, steps, status, output / "training", rng)
        save_checkpoint(output, "scene.pt", trained, steps)
        previews = output / "comparisons"
        previews.mkdir()
        status("running", "evaluating independent reference views")
        scores = evaluate("baseline", testing, {"seeded_only": initial, "refined": trained}, previews)
        report = {"training": stats, "training_views": len(training), "gaussian_count": len(xyz),
                  "checkpoint": "scene.pt", "checkpoint_sha256": sha256(output / "scene.pt"),
                  "coordinate_frame": "Isaac Sim world", "length_unit": "m", **scores}
        write_json(output / "report.json", report)
        status("passed", "reference scene trained and evaluated", {"evaluated_views": scores["evaluated_views"]})
    except Exception as error:
        status("failed", "reference scene training stopped", {"detail": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--points", type=int, default=230000)
    args = parser.parse_args()
    if args.steps < 1 or args.points < 100:
        parser.error("Expected positive steps and at least 100 initial points")
    run(args.capture, args.output, args.steps, args.points)
